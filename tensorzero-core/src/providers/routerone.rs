use lazy_static::lazy_static;
use schemars::JsonSchema;
use secrecy::{ExposeSecret, SecretString};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::sync::Arc;
use std::time::Duration;
use tokio::time::Instant;
use url::Url;
use uuid::Uuid;

use crate::endpoints::inference::InferenceCredentials;
use crate::error::{Error, ErrorDetails};
use crate::http::TensorzeroHttpClient;
use crate::utils::spawn_ignoring_shutdown;

const PROVIDER_NAME: &str = "Routerone";
const PROVIDER_TYPE: &str = "routerone";
/// Per-HTTP-request timeout for individual calls to Routerone (submit, one poll
/// fetch). Bounds a single network round-trip, not the whole generation.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(300);
/// Total wall-clock budget for one async video generation to reach a terminal
/// state. Mirrors the Novita provider's 1h ceiling; the RouterBase worker does
/// not retry (`MAX_ATTEMPTS = 1`), so this is the only budget.
const ASYNC_TASK_TIMEOUT: Duration = Duration::from_secs(3600);
/// One status read. A slow read is retried, not fatal.
const POLL_REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
const POLL_INTERVAL: Duration = Duration::from_secs(4);
/// How long status reads may keep failing before the task's state is given up
/// as unknown. A single failed read used to end the generation while the task
/// went on running (and billing) upstream.
pub(crate) const POLL_ERROR_WINDOW: Duration = Duration::from_secs(15 * 60);
/// A definite failure is returned as an error, which lets the gateway's
/// `fallback_variants` resubmit to the model's direct upstream, only this
/// soon after submitting: the fallback must still finish inside RouterBase's
/// 70-minute claim on the generation. A later failure goes to the failure
/// callback instead.
const FALLBACK_WINDOW: Duration = Duration::from_secs(15 * 60);
/// Shown to the caller when it is not known whether the task ran.
const OUTCOME_UNKNOWN: &str = "The provider did not confirm the task. Please try again.";
/// Attempts to deliver the success callback, `CALLBACK_RETRY_DELAY` x attempt
/// apart: the video has been generated and billed by then.
const CALLBACK_ATTEMPTS: u32 = 3;
const CALLBACK_RETRY_DELAY: Duration = Duration::from_secs(2);

lazy_static! {
    // `unwrap_or_else` only fires on `Err`; an env var set to an empty string
    // (e.g. docker-compose's `ROUTERONE_API_BASE: ${ROUTERONE_API_BASE:-}` when unset)
    // comes back as `Ok("")` and would otherwise become an empty base URL.
    // Filter empties so the public default still wins.
    static ref ROUTERONE_API_BASE: String = std::env::var("ROUTERONE_API_BASE")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "https://gateway.routerone.ai".to_string());
}

pub struct RouteroneProvider;

#[cfg_attr(feature = "ts-bindings", derive(ts_rs::TS))]
#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[cfg_attr(feature = "ts-bindings", ts(export))]
pub struct RouteroneMediaProxyConfig {
    /// For Routerone this carries the upstream model id (e.g.
    /// `bytedance/seedance-2.0`), which is sent in the request body as
    /// `model` — the v3 tasks endpoint is fixed, unlike Novita's per-model
    /// URL path.
    pub path: Arc<str>,
    #[serde(default)]
    pub async_submission: bool,
    pub request_shape: RouteroneRequestShape,
}

#[cfg_attr(feature = "ts-bindings", derive(ts_rs::TS))]
#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[cfg_attr(feature = "ts-bindings", ts(export))]
#[serde(rename_all = "snake_case")]
pub enum RouteroneRequestShape {
    /// Seedance text-to-video, via the v3 tasks endpoint
    /// `POST /api/v3/contents/generations/tasks`: model, a `content` array
    /// carrying the prompt, and top-level `duration`/`resolution`/`ratio`/
    /// `generate_audio`/`watermark`. Used by both the standard and `-fast`
    /// model ids — they differ only by the model in `path`.
    #[serde(rename = "seedance2_text_to_video")]
    Seedance2TextToVideo,
    /// Seedance image-to-video: same v3 endpoint plus a first-frame
    /// `{type:"image_url", role:"first_frame"}` content item (remapped from
    /// `image` / `image_urls[0]`) and, when `last_frame_url` is given, a
    /// `role:"last_frame"` item (first-last-frame mode).
    #[serde(rename = "seedance2_image_to_video")]
    Seedance2ImageToVideo,
    /// Seedance multimodal reference-to-video: same v3 endpoint, with every
    /// `image_urls` entry as a `reference_image` item, every `video_urls`
    /// entry as a `reference_video` item and every `audio_urls` entry as a
    /// `reference_audio` item. Reference mode cannot be mixed with a first
    /// frame upstream, so no `first_frame` item is ever sent here.
    #[serde(rename = "seedance2_reference_to_video")]
    Seedance2ReferenceToVideo,
}

impl RouteroneProvider {
    /// Submit a Seedance task, wait for it, and deliver the video to
    /// RouterBase's media callback.
    ///
    /// An `Err` is returned only for a definite failure: a refused submission,
    /// or a task that ended `failed` / `cancelled` / `expired` within
    /// [`FALLBACK_WINDOW`] of submitting. Neither is billed (Routerone creates
    /// the ByteDance task after accepting ours, so ByteDance's own refusals,
    /// such as `InvalidParameter`, arrive as a failed task). The gateway's
    /// `fallback_variants` may then resubmit the same request to Ark directly.
    ///
    /// When the outcome is unknown (a submission without an answer, a status
    /// that can no longer be read, a finished task without a video, a late
    /// failure), a task may still be running or billed, and resubmitting could
    /// pay twice. Those are reported through the failure callback and the
    /// call returns `Ok`, so no fallback runs.
    pub async fn infer_media_proxy(
        proxy: &RouteroneMediaProxyConfig,
        callback_url: Option<&str>,
        input: &Value,
        http_client: &TensorzeroHttpClient,
        dynamic_api_keys: &InferenceCredentials,
    ) -> Result<String, Error> {
        let callback_url = callback_url.ok_or_else(|| {
            Error::new(ErrorDetails::InvalidRequest {
                message: "media proxy requires a callback_url".to_string(),
            })
        })?;
        let api_key = get_api_key(dynamic_api_keys)?;
        let body = build_body(&proxy.request_shape, &proxy.path, input)?;
        let tasks = SeedanceTasks {
            name: PROVIDER_NAME,
            provider_type: PROVIDER_TYPE,
            tasks_url: format!("{}/api/v3/contents/generations/tasks", *ROUTERONE_API_BASE),
            api_key: api_key.expose_secret(),
        };
        run_task(&tasks, http_client, callback_url, &body, ASYNC_TASK_TIMEOUT).await
    }
}

/// Run one Routerone task to the end; see [`RouteroneProvider::infer_media_proxy`]
/// for which outcomes are errors.
async fn run_task(
    tasks: &SeedanceTasks<'_>,
    http_client: &TensorzeroHttpClient,
    callback_url: &str,
    body: &Value,
    timeout: Duration,
) -> Result<String, Error> {
    let submitted = Instant::now();
    let task_id = match tasks.submit(http_client, body).await {
        Ok(task_id) => task_id,
        Err(SubmitFailure::Refused(error)) => return Err(error),
        Err(SubmitFailure::Unknown(reason)) => {
            let task_id = format!("routerone-unconfirmed-{}", Uuid::now_v7());
            tracing::error!("{PROVIDER_NAME} submission {task_id} has no answer: {reason}");
            post_media_callback_failure(http_client, callback_url, &task_id, OUTCOME_UNKNOWN).await;
            return Ok(task_id);
        }
    };

    match tasks.wait(http_client, &task_id, timeout).await {
        Ok(result) => {
            deliver_result(http_client, callback_url, &task_id, &result).await;
            Ok(task_id)
        }
        Err(TaskFailure::Failed(reason)) if submitted.elapsed() < FALLBACK_WINDOW => {
            Err(Error::new(ErrorDetails::InferenceServer {
                message: format!("{PROVIDER_NAME} generation failed: {reason}"),
                provider_type: PROVIDER_TYPE.to_string(),
                raw_request: None,
                raw_response: None,
            }))
        }
        Err(TaskFailure::Failed(reason)) => {
            let message = format!("{PROVIDER_NAME} generation failed: {reason}");
            tracing::error!("{PROVIDER_NAME} task {task_id} failed late: {reason}");
            post_media_callback_failure(http_client, callback_url, &task_id, &message).await;
            Ok(task_id)
        }
        Err(TaskFailure::Unknown(reason)) => {
            tracing::error!("{PROVIDER_NAME} task {task_id}: {reason}");
            post_media_callback_failure(http_client, callback_url, &task_id, &reason).await;
            Ok(task_id)
        }
    }
}

/// A Seedance v3 tasks endpoint: `POST {tasks_url}` creates a task and
/// `GET {tasks_url}/{id}` reads it. Routerone relays ByteDance's own API, so
/// the same client serves Routerone and Ark (BytePlus ModelArk / Volcengine
/// Ark) directly; only the URL, the key and the model id differ.
pub(crate) struct SeedanceTasks<'a> {
    /// Names the upstream in errors and logs (`Routerone`, `Ark`).
    pub name: &'static str,
    pub provider_type: &'static str,
    pub tasks_url: String,
    pub api_key: &'a str,
}

/// Why a submission did not yield a task.
pub(crate) enum SubmitFailure {
    /// The upstream answered with a refusal, or the request never left: no
    /// task exists.
    Refused(Error),
    /// No usable answer: the request timed out or the connection dropped
    /// after it was sent, or the upstream accepted it (2xx) but its reply
    /// could not be read or named no task id. A task may exist.
    Unknown(String),
}

/// Why a task did not deliver a video.
pub(crate) enum TaskFailure {
    /// The task ended `failed` / `cancelled` / `expired`, with the upstream's
    /// reason. Not billed.
    Failed(String),
    /// Its state is unknown: the deadline passed, or its status could not be
    /// read for [`POLL_ERROR_WINDOW`].
    Unknown(String),
}

impl SeedanceTasks<'_> {
    /// Create the task and return its id.
    pub(crate) async fn submit(
        &self,
        http_client: &TensorzeroHttpClient,
        body: &Value,
    ) -> Result<String, SubmitFailure> {
        let raw_request = serde_json::to_string(body).unwrap_or_default();
        let url = self.tasks_url.parse::<Url>().map_err(|e| {
            SubmitFailure::Refused(Error::new(ErrorDetails::InvalidBaseUrl {
                message: format!("Failed to construct {} URL: {e}", self.name),
            }))
        })?;
        let response = match http_client
            .post(url)
            .bearer_auth(self.api_key)
            .json(body)
            .timeout(REQUEST_TIMEOUT)
            .send()
            .await
        {
            Ok(response) => response,
            Err(e) if e.is_connect() => {
                return Err(SubmitFailure::Refused(Error::new(
                    ErrorDetails::InferenceClient {
                        message: format!("{} request failed: {e}", self.name),
                        status_code: e.status(),
                        provider_type: self.provider_type.to_string(),
                        raw_request: Some(raw_request),
                        raw_response: None,
                    },
                )));
            }
            Err(e) => {
                return Err(SubmitFailure::Unknown(format!(
                    "{} request failed: {e}",
                    self.name
                )));
            }
        };

        let status = response.status();
        // A 2xx means the upstream accepted the task: from here on, a reply we
        // cannot read is an unknown outcome, never a refusal, or the next
        // upstream would render (and bill) the same video again.
        if status.is_success() {
            let raw = response.text().await.map_err(|e| {
                SubmitFailure::Unknown(format!(
                    "{} accepted the task ({status}) but its reply could not be read: {e}",
                    self.name
                ))
            })?;
            return submitted_task_id(&raw).ok_or_else(|| {
                SubmitFailure::Unknown(format!(
                    "{} accepted the task ({status}) but named no task id: {}",
                    self.name,
                    raw.chars().take(300).collect::<String>()
                ))
            });
        }
        let raw = response.text().await.unwrap_or_default();
        // The raw body stays in the message: RouterBase classifies the
        // upstream error (moderation, invalid input) from its JSON.
        Err(SubmitFailure::Refused(Error::new(
            ErrorDetails::InferenceServer {
                message: format!("{} returned {status}: {raw}", self.name),
                provider_type: self.provider_type.to_string(),
                raw_request: Some(raw_request),
                raw_response: Some(raw),
            },
        )))
    }

    /// Poll until the task finishes or `timeout` passes. Failed reads are
    /// retried for [`POLL_ERROR_WINDOW`].
    pub(crate) async fn wait(
        &self,
        http_client: &TensorzeroHttpClient,
        task_id: &str,
        timeout: Duration,
    ) -> Result<Value, TaskFailure> {
        let url = format!("{}/{task_id}", self.tasks_url);
        let deadline = Instant::now() + timeout;
        let mut failing_since: Option<Instant> = None;
        loop {
            if Instant::now() >= deadline {
                return Err(TaskFailure::Unknown(format!(
                    "{} async task {task_id} did not complete within {}s",
                    self.name,
                    timeout.as_secs()
                )));
            }
            match self.read(http_client, &url).await {
                Ok(body) => {
                    failing_since = None;
                    match classify_poll(&body) {
                        PollOutcome::Done => return Ok(body),
                        PollOutcome::Failed(reason) => return Err(TaskFailure::Failed(reason)),
                        PollOutcome::Pending => {}
                    }
                }
                Err(reason) => {
                    let since = *failing_since.get_or_insert_with(Instant::now);
                    tracing::warn!(
                        "{} poll for task {task_id} failed ({}s into a run of errors): {reason}",
                        self.name,
                        since.elapsed().as_secs()
                    );
                    if since.elapsed() >= POLL_ERROR_WINDOW {
                        return Err(TaskFailure::Unknown(format!(
                            "{} task {task_id} status could not be read: {reason}",
                            self.name
                        )));
                    }
                }
            }
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    }

    /// One status read; every failure is an `Err` the caller tolerates.
    async fn read(&self, http_client: &TensorzeroHttpClient, url: &str) -> Result<Value, String> {
        let response = http_client
            .get(url)
            .bearer_auth(self.api_key)
            .timeout(POLL_REQUEST_TIMEOUT)
            .send()
            .await
            .map_err(|e| e.to_string())?;
        let status = response.status();
        let raw = response.text().await.unwrap_or_default();
        if !status.is_success() {
            return Err(format!("HTTP {status}: {raw}"));
        }
        serde_json::from_str(&raw).map_err(|e| format!("unparseable poll response: {e}"))
    }
}

/// Send a finished task's video to RouterBase, or a failure when it finished
/// without one. The video is billed by then, so the callback is retried.
pub(crate) async fn deliver_result(
    http_client: &TensorzeroHttpClient,
    callback_url: &str,
    task_id: &str,
    result: &Value,
) {
    let urls = parse_urls(result);
    if urls.is_empty() {
        tracing::error!("Seedance task {task_id} completed but returned no video URL: {result}");
        post_media_callback_failure(
            http_client,
            callback_url,
            task_id,
            "Generation completed but returned no video",
        )
        .await;
        return;
    }
    let usage = task_usage(result);
    let mut attempt = 1;
    loop {
        match post_media_callback(http_client, callback_url, task_id, &urls, usage.as_ref()).await {
            Ok(()) => return,
            Err(e) if attempt < CALLBACK_ATTEMPTS => {
                tracing::warn!(
                    "Success callback for task {task_id} failed (attempt {attempt}/{CALLBACK_ATTEMPTS}): {e}"
                );
                tokio::time::sleep(CALLBACK_RETRY_DELAY * attempt).await;
                attempt += 1;
            }
            Err(e) => {
                tracing::error!("Success callback for task {task_id} failed: {e}");
                return;
            }
        }
    }
}

/// The task id in a submit reply: `{ id, ... }` (Routerone also sends
/// `task_id`).
fn submitted_task_id(raw: &str) -> Option<String> {
    let json: Value = serde_json::from_str(raw).ok()?;
    json.get("task_id")
        .or_else(|| json.get("id"))
        .and_then(Value::as_str)
        .filter(|id| !id.is_empty())
        .map(str::to_string)
}

/// Submit a Seedance task to a direct upstream (Ark, Xiaosu) and finish it:
/// poll until it ends, then send the video, or the failure, to RouterBase's
/// media callback. With `background` the task id is returned as soon as the
/// upstream accepts the task.
///
/// Only a refused submission is an error, so only then does the function's
/// `fallback_variants` try the next upstream: no task exists and nothing is
/// billed. A submission without an answer may have created a task, so it is
/// reported through the failure callback and returns `Ok`; resubmitting it
/// elsewhere could pay twice.
#[expect(clippy::too_many_arguments)]
pub(crate) async fn submit_seedance_task(
    name: &'static str,
    provider_type: &'static str,
    tasks_url: String,
    api_key: String,
    http_client: &TensorzeroHttpClient,
    callback_url: &str,
    body: &Value,
    timeout: Duration,
    background: bool,
) -> Result<String, Error> {
    let tasks = SeedanceTasks {
        name,
        provider_type,
        tasks_url: tasks_url.clone(),
        api_key: &api_key,
    };
    let task_id = match tasks.submit(http_client, body).await {
        Ok(task_id) => task_id,
        Err(SubmitFailure::Refused(error)) => return Err(error),
        Err(SubmitFailure::Unknown(reason)) => {
            let task_id = format!("{provider_type}-unconfirmed-{}", Uuid::now_v7());
            tracing::error!("{name} submission {task_id} has no answer: {reason}");
            post_media_callback_failure(http_client, callback_url, &task_id, OUTCOME_UNKNOWN).await;
            return Ok(task_id);
        }
    };

    let http_client_bg = http_client.clone();
    let callback_url_bg = callback_url.to_string();
    let task_id_bg = task_id.clone();
    let finish = async move {
        let tasks = SeedanceTasks {
            name,
            provider_type,
            tasks_url,
            api_key: &api_key,
        };
        let failure = match tasks.wait(&http_client_bg, &task_id_bg, timeout).await {
            Ok(result) => {
                deliver_result(&http_client_bg, &callback_url_bg, &task_id_bg, &result).await;
                return;
            }
            Err(TaskFailure::Failed(reason)) => format!("{name} generation failed: {reason}"),
            Err(TaskFailure::Unknown(reason)) => reason,
        };
        tracing::error!("{name} task {task_id_bg}: {failure}");
        post_media_callback_failure(&http_client_bg, &callback_url_bg, &task_id_bg, &failure).await;
    };
    if background {
        spawn_ignoring_shutdown(finish);
    } else {
        finish.await;
    }
    Ok(task_id)
}

fn get_api_key(dynamic_api_keys: &InferenceCredentials) -> Result<SecretString, Error> {
    if let Some(key) = dynamic_api_keys.get("ROUTERONE_API_KEY") {
        return Ok(SecretString::from(key.expose_secret().to_string()));
    }

    std::env::var("ROUTERONE_API_KEY")
        .map(SecretString::from)
        .map_err(|_| {
            Error::new(ErrorDetails::ApiKeyMissing {
                provider_name: PROVIDER_NAME.to_string(),
                message: "ROUTERONE_API_KEY is not configured".to_string(),
            })
        })
}

/// Build the `POST /api/v3/contents/generations/tasks` body (Routerone's
/// ByteDance/Ark-native async video endpoint). `model` is the upstream id
/// carried in `proxy.path` (e.g. `bytedance/seedance-2.0`).
///
/// Shape (per the Routerone OpenAPI): `prompt` and any input material live in one
/// `content` array — a `{type:"text", text}` item, plus, for image-to-video,
/// a `{type:"image_url", image_url:{url}, role:"first_frame"}` item. `resolution`,
/// `duration` (an INTEGER count of seconds, not the old string `seconds`),
/// `ratio`, `generate_audio`, `watermark` and (2.5 only) `output_format` are
/// top-level. `seed` is not part of this endpoint and is dropped.
///
/// The prompt is required for text-to-video only: with an image or reference
/// media "Text (optional)" is all Ark asks for, so an empty prompt sends no
/// text item. Reference-to-video also forwards `omni_reference_task_type`
/// (Seedance 2.5: `auto` / `reference` / `edit` / `extend`).
pub(crate) fn build_body(
    shape: &RouteroneRequestShape,
    model: &str,
    input: &Value,
) -> Result<Value, Error> {
    let prompt = input
        .get("prompt")
        .and_then(Value::as_str)
        .filter(|prompt| !prompt.trim().is_empty());
    if prompt.is_none() && matches!(shape, RouteroneRequestShape::Seedance2TextToVideo) {
        return Err(Error::new(ErrorDetails::InvalidRequest {
            message: "Routerone text-to-video requires a prompt".to_string(),
        }));
    }

    let mut body = serde_json::Map::new();
    body.insert("model".into(), Value::from(model));

    // `content`: the prompt as a text item (when there is one), plus the
    // first-frame image for image-to-video or the references.
    let mut content: Vec<Value> = prompt
        .map(|prompt| json!({ "type": "text", "text": prompt }))
        .into_iter()
        .collect();
    if matches!(shape, RouteroneRequestShape::Seedance2ImageToVideo) {
        let first_frame = input
            .get("image")
            .and_then(Value::as_str)
            .or_else(|| {
                input
                    .get("image_urls")
                    .and_then(Value::as_array)
                    .and_then(|arr| arr.first())
                    .and_then(Value::as_str)
            })
            .ok_or_else(|| {
                Error::new(ErrorDetails::InvalidRequest {
                    message: "Routerone image-to-video requires a first-frame image URL"
                        .to_string(),
                })
            })?;
        content.push(serde_json::json!({
            "type": "image_url",
            "image_url": { "url": first_frame },
            "role": "first_frame",
        }));
        // Optional last frame (Ark first-last-frame mode).
        if let Some(last_frame) = input
            .get("last_frame_url")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|url| !url.is_empty())
        {
            content.push(json!({
                "type": "image_url",
                "image_url": { "url": last_frame },
                "role": "last_frame",
            }));
        }
    }
    if matches!(shape, RouteroneRequestShape::Seedance2ReferenceToVideo) {
        let references = reference_items(input);
        if references.is_empty() {
            return Err(Error::new(ErrorDetails::InvalidRequest {
                message: "Routerone reference-to-video requires at least one reference image, video or audio URL"
                    .to_string(),
            }));
        }
        content.extend(references);
        if let Some(task_type) = input
            .get("omni_reference_task_type")
            .and_then(Value::as_str)
            .filter(|t| !t.trim().is_empty())
        {
            body.insert("omni_reference_task_type".into(), Value::from(task_type));
        }
    }
    body.insert("content".into(), Value::Array(content));

    // Duration → integer `duration` (seconds). Accept a numeric or a numeric
    // string from the RouterBase video surface, which ships duration as a
    // string; a non-numeric value is simply omitted (upstream default).
    if let Some(seconds) = input.get("duration").and_then(|d| match d {
        Value::Number(n) => n.as_i64(),
        Value::String(s) => s.trim().parse::<i64>().ok(),
        _ => None,
    }) {
        body.insert("duration".into(), Value::from(seconds));
    }

    // Top-level upstream knobs (renamed off the old `metadata` bag). `seed`
    // is intentionally omitted — the v3 endpoint has no such field.
    // `output_format` (mp4/mov) exists only on bytedance/seedance-2.5; it is
    // forwarded when present, and the 2.0 models never receive it because
    // their RouterBase parameter_schema does not offer the field.
    for key in [
        "resolution",
        "ratio",
        "generate_audio",
        "watermark",
        "output_format",
    ] {
        if let Some(value) = input.get(key) {
            body.insert(key.to_string(), value.clone());
        }
    }

    Ok(Value::Object(body))
}

/// Every URL in `input[field]`, whether a single string or an array of them;
/// blank entries are dropped.
fn urls_in(input: &Value, field: &str) -> Vec<String> {
    match input.get(field) {
        Some(Value::String(s)) if !s.trim().is_empty() => vec![s.trim().to_string()],
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .collect(),
        _ => Vec::new(),
    }
}

/// The reference-to-video `content` items, in the order images, videos,
/// audio (the prompt addresses them as "image 1", "video 1", ...). Each uses
/// Ark's nested media shape `{type, <type>: {url}, role}`.
fn reference_items(input: &Value) -> Vec<Value> {
    let mut items = Vec::new();
    for (field, kind, role) in [
        ("image_urls", "image_url", "reference_image"),
        ("video_urls", "video_url", "reference_video"),
        ("audio_urls", "audio_url", "reference_audio"),
    ] {
        for url in urls_in(input, field) {
            let mut item = serde_json::Map::new();
            item.insert("type".into(), Value::from(kind));
            item.insert(kind.into(), json!({ "url": url }));
            item.insert("role".into(), Value::from(role));
            items.push(Value::Object(item));
        }
    }
    items
}

/// The upstream usage from a completed task (`usage.completion_tokens` is
/// what the platform bills), plus the delivered length as `output_seconds`
/// when the task reports `duration`. RouterBase settles token-billed
/// Seedance rows on it; `None` when the task reported neither.
fn task_usage(body: &Value) -> Option<Value> {
    let mut usage = body
        .get("usage")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    if let Some(duration) = body
        .get("duration")
        .and_then(Value::as_f64)
        .filter(|d| d.is_finite() && *d > 0.0)
    {
        usage.insert("output_seconds".into(), json!(duration));
    }
    (!usage.is_empty()).then_some(Value::Object(usage))
}

/// Extract the result video URL from a completed task response.
/// The v3 completed shape is `{ status: "succeeded", content: { video_url },
/// … }`, so the URL lives at `content.video_url`; tolerate a few common
/// nestings (and the legacy root `url`) for defensiveness.
fn parse_urls(body: &Value) -> Vec<String> {
    // v3 completed shape: `content.video_url`.
    if let Some(url) = body
        .get("content")
        .and_then(|c| c.get("video_url"))
        .and_then(Value::as_str)
    {
        return vec![url.to_string()];
    }
    // Root-level `url` (legacy universal shape).
    if let Some(url) = body.get("url").and_then(Value::as_str) {
        return vec![url.to_string()];
    }
    // Tolerate `data.url` / arrays, mirroring the Novita parser's leniency.
    let containers = [body, body.get("data").unwrap_or(&Value::Null)];
    for container in containers {
        if let Some(url) = container.get("url").and_then(Value::as_str) {
            return vec![url.to_string()];
        }
        for key in ["video_urls", "videos", "urls"] {
            if let Some(arr) = container.get(key).and_then(Value::as_array) {
                let urls: Vec<String> = arr
                    .iter()
                    .filter_map(|item| {
                        item.as_str().map(ToString::to_string).or_else(|| {
                            item.get("url")
                                .and_then(Value::as_str)
                                .map(ToString::to_string)
                        })
                    })
                    .collect();
                if !urls.is_empty() {
                    return urls;
                }
            }
        }
    }
    Vec::new()
}

/// Terminal classification of a single poll response.
enum PollOutcome {
    Done,
    Failed(String),
    Pending,
}

/// Classify a Routerone poll response into a terminal/pending state.
///
/// The v3 poll endpoint returns the task at the root:
/// `{ id, model, status, content: { video_url }, usage, error }`. `status` is
/// one of `queued`/`running`/`succeeded`/`failed`/`cancelled`/`expired`. We
/// still fall back to a `data`-nested status so a legacy/flat shape keeps
/// working, and accept `completed`/`error` spellings defensively.
fn classify_poll(body: &Value) -> PollOutcome {
    let task = body.get("data").unwrap_or(body);
    let status = task
        .get("status")
        .or_else(|| body.get("status"))
        .and_then(Value::as_str)
        .unwrap_or("");
    match status {
        "succeeded" | "completed" => PollOutcome::Done,
        "failed" | "error" | "cancelled" | "expired" => {
            PollOutcome::Failed(extract_failure_reason(body, task))
        }
        _ => PollOutcome::Pending,
    }
}

/// Pull a human-readable failure reason out of a Routerone poll response.
///
/// The live envelope is `{ code, message, data: { error, status, url } }`, and
/// `data.error` is `null` while the task runs. Observed failures do NOT always
/// nest the reason under `data.error.message` (the shape the first cut assumed):
/// routerone may hand back a bare string in `data.error`, an object with `reason`/
/// `code`, or carry the text in the envelope `message`. Reading only
/// `data.error.message` collapsed every one of those to "(no reason given)",
/// which is exactly what users saw. Probe each known location in turn so the
/// real reason survives, and only fall back when routerone genuinely says nothing.
fn extract_failure_reason(body: &Value, task: &Value) -> String {
    let non_empty = |v: &Value| {
        v.as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
    };

    // 1) `data.error` as a bare string.
    if let Some(s) = task.get("error").and_then(&non_empty) {
        return s;
    }
    // 2) `data.error` as an object: message / reason / detail / code.
    if let Some(err) = task.get("error").filter(|e| e.is_object()) {
        for key in ["message", "reason", "detail", "code"] {
            if let Some(s) = err.get(key).and_then(&non_empty) {
                return s;
            }
        }
    }
    // 3) Envelope `message` (the `{ code, message }` wrapper) or `data.message`.
    for candidate in [body.get("message"), task.get("message")] {
        if let Some(s) = candidate.and_then(&non_empty) {
            return s;
        }
    }
    "(no reason given)".to_string()
}

/// The success body POSTed to RouterBase's media callback. `usage` rides at
/// the top level and under `data` when the task reported one.
fn media_callback_body(
    task_id: &str,
    urls: &[String],
    usage: Option<&Value>,
) -> Result<Value, Error> {
    let result_json = serde_json::to_string(&json!({ "resultUrls": urls })).map_err(|e| {
        Error::new(ErrorDetails::Serialization {
            message: format!("Failed to serialize callback payload: {e}"),
        })
    })?;
    let mut body = json!({
        "taskId": task_id,
        "task_id": task_id,
        "state": "success",
        "resultJson": result_json,
        "resultUrls": urls,
        "data": {
            "taskId": task_id,
            "task_id": task_id,
            "resultJson": result_json,
            "resultUrls": urls,
        }
    });
    if let Some(usage) = usage {
        body["usage"] = usage.clone();
        body["data"]["usage"] = usage.clone();
    }
    Ok(body)
}

async fn post_media_callback(
    http_client: &TensorzeroHttpClient,
    callback_url: &str,
    task_id: &str,
    urls: &[String],
    usage: Option<&Value>,
) -> Result<(), Error> {
    let body = media_callback_body(task_id, urls, usage)?;
    let response = http_client
        .post(callback_url)
        .json(&body)
        .send()
        .await
        .map_err(|e| {
            Error::new(ErrorDetails::InferenceClient {
                message: format!("RouterBase media callback failed: {e}"),
                status_code: e.status(),
                provider_type: PROVIDER_TYPE.to_string(),
                raw_request: Some(body.to_string()),
                raw_response: None,
            })
        })?;

    if !response.status().is_success() {
        let status = response.status();
        let raw = response.text().await.unwrap_or_default();
        return Err(Error::new(ErrorDetails::InferenceServer {
            message: format!("RouterBase media callback returned {status}: {raw}"),
            provider_type: PROVIDER_TYPE.to_string(),
            raw_request: Some(body.to_string()),
            raw_response: Some(raw),
        }));
    }

    Ok(())
}

/// Tell RouterBase the task failed. RouterBase cleans the text (provider
/// names, gateway wrappers) before showing it.
pub(crate) async fn post_media_callback_failure(
    http_client: &TensorzeroHttpClient,
    callback_url: &str,
    task_id: &str,
    error_message: &str,
) {
    let body = media_callback_failure_body(task_id, error_message);
    match http_client.post(callback_url).json(&body).send().await {
        Ok(response) if response.status().is_success() => {}
        Ok(response) => {
            let status = response.status();
            let raw = response.text().await.unwrap_or_default();
            tracing::error!(
                "RouterBase media failure-callback returned {status} for task {task_id}: {raw}"
            );
        }
        Err(e) => {
            tracing::error!(
                "RouterBase media failure-callback request failed for task {task_id}: {e}"
            );
        }
    }
}

fn media_callback_failure_body(task_id: &str, error_message: &str) -> Value {
    json!({
        "taskId": task_id,
        "task_id": task_id,
        "state": "fail",
        "errorMessage": error_message,
        "data": {
            "taskId": task_id,
            "task_id": task_id,
            "failMsg": error_message,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn classify_poll_detects_nested_succeeded() {
        // The real Routerone universal poll shape nests status under `data` and
        // reports success as "succeeded" — the bug this fixes: the old code
        // read root `status` and only matched "completed", so it never
        // terminated and timed out after the full async budget.
        let body = json!({
            "code": "success",
            "data": { "status": "succeeded", "url": "https://cdn.routerone.ai/x.mp4" }
        });
        assert!(
            matches!(classify_poll(&body), PollOutcome::Done),
            "nested data.status=succeeded must classify as Done"
        );
    }

    #[test]
    fn classify_poll_detects_nested_failed_with_reason() {
        let body = json!({
            "code": "success",
            "data": { "status": "failed", "error": { "message": "render blew up" } }
        });
        match classify_poll(&body) {
            PollOutcome::Failed(reason) => assert_eq!(
                reason, "render blew up",
                "failure reason must come from data.error.message"
            ),
            _ => panic!("nested data.status=failed must classify as Failed"),
        }
    }

    #[test]
    fn classify_poll_reads_bare_string_error() {
        // Routerone hands failure reasons back as a bare string in `data.error`
        // (not an object), which the message-only probe missed -> "(no reason
        // given)". The reason string must survive.
        let body = json!({
            "code": "success",
            "data": { "status": "failed", "error": "content policy violation" }
        });
        match classify_poll(&body) {
            PollOutcome::Failed(reason) => assert_eq!(
                reason, "content policy violation",
                "a bare-string data.error must be surfaced verbatim"
            ),
            _ => panic!("data.status=failed must classify as Failed"),
        }
    }

    #[test]
    fn classify_poll_falls_back_to_envelope_message() {
        // Failure with a null `data.error` but a populated envelope `message`
        // (the `{ code, message }` wrapper) must surface that message rather
        // than collapsing to "(no reason given)".
        let body = json!({
            "code": "task_failed",
            "message": "upstream capacity exceeded",
            "data": { "status": "failed", "error": null }
        });
        match classify_poll(&body) {
            PollOutcome::Failed(reason) => assert_eq!(
                reason, "upstream capacity exceeded",
                "envelope message must be used when data.error is null"
            ),
            _ => panic!("data.status=failed must classify as Failed"),
        }
    }

    #[test]
    fn classify_poll_failed_without_any_reason_falls_back() {
        // Only when routerone genuinely provides nothing do we keep the sentinel.
        let body = json!({ "data": { "status": "failed", "error": null } });
        match classify_poll(&body) {
            PollOutcome::Failed(reason) => assert_eq!(
                reason, "(no reason given)",
                "absent reason everywhere must fall back to the sentinel"
            ),
            _ => panic!("data.status=failed must classify as Failed"),
        }
    }

    #[test]
    fn classify_poll_treats_in_progress_as_pending() {
        for status in ["queued", "in_progress", "unknown", ""] {
            let body = json!({ "data": { "status": status } });
            assert!(
                matches!(classify_poll(&body), PollOutcome::Pending),
                "status={status:?} must keep polling (Pending)"
            );
        }
    }

    #[test]
    fn classify_poll_tolerates_flat_shape() {
        // Defensive fallback: if Routerone ever returns a flat (un-nested) body,
        // the root-level status is still honored.
        let body = json!({ "status": "completed", "url": "https://cdn.routerone.ai/x.mp4" });
        assert!(
            matches!(classify_poll(&body), PollOutcome::Done),
            "flat root status=completed must classify as Done"
        );
    }

    #[test]
    fn parse_urls_reads_nested_data_url() {
        let body = json!({
            "code": "success",
            "data": { "status": "succeeded", "url": "https://cdn.routerone.ai/x.mp4" }
        });
        assert_eq!(
            parse_urls(&body),
            vec!["https://cdn.routerone.ai/x.mp4".to_string()],
            "the completed video URL must be extracted from data.url"
        );
    }

    // ── v3 tasks endpoint (`/api/v3/contents/generations/tasks`) shape ──

    #[test]
    fn classify_poll_detects_v3_root_succeeded() {
        // The v3 poll shape puts status and content at the root, with the
        // result at content.video_url.
        let body = json!({
            "id": "task_1", "model": "bytedance/seedance-2.0", "status": "succeeded",
            "content": { "video_url": "https://cdn.routerone.ai/v3.mp4" }
        });
        assert!(
            matches!(classify_poll(&body), PollOutcome::Done),
            "v3 root status=succeeded must classify as Done"
        );
    }

    #[test]
    fn classify_poll_treats_cancelled_and_expired_as_failed() {
        for status in ["cancelled", "expired"] {
            let body = json!({ "status": status, "error": "task did not finish" });
            match classify_poll(&body) {
                PollOutcome::Failed(reason) => assert_eq!(
                    reason, "task did not finish",
                    "v3 terminal status={status:?} must be Failed with its reason"
                ),
                _ => panic!("v3 status={status:?} must classify as Failed"),
            }
        }
    }

    #[test]
    fn parse_urls_reads_v3_content_video_url() {
        let body = json!({
            "status": "succeeded",
            "content": { "video_url": "https://cdn.routerone.ai/v3.mp4" }
        });
        assert_eq!(
            parse_urls(&body),
            vec!["https://cdn.routerone.ai/v3.mp4".to_string()],
            "the v3 result URL must be read from content.video_url"
        );
    }

    #[test]
    fn build_body_t2v_uses_content_array_and_integer_duration() {
        let input = json!({
            "prompt": "a cat", "duration": "5", "resolution": "1080p",
            "ratio": "16:9", "seed": 42, "generate_audio": true
        });
        let body = build_body(
            &RouteroneRequestShape::Seedance2TextToVideo,
            "bytedance/seedance-2.0",
            &input,
        )
        .expect("t2v body builds");
        assert_eq!(
            body["model"],
            json!("bytedance/seedance-2.0"),
            "model is the upstream id"
        );
        assert_eq!(
            body["content"],
            json!([{ "type": "text", "text": "a cat" }]),
            "prompt rides in a single text content item"
        );
        assert_eq!(
            body["duration"],
            json!(5),
            "duration is an integer, not the string \"5\""
        );
        assert_eq!(
            body["resolution"],
            json!("1080p"),
            "resolution is top-level"
        );
        assert_eq!(body["ratio"], json!("16:9"), "ratio is top-level");
        assert_eq!(
            body["generate_audio"],
            json!(true),
            "generate_audio is top-level"
        );
        assert!(
            body.get("seed").is_none(),
            "seed is dropped — the v3 endpoint has no such field"
        );
        assert!(body.get("metadata").is_none(), "no legacy metadata bag");
    }

    #[test]
    fn build_body_forwards_output_format_when_present() {
        // `output_format` is a Seedance 2.5-only knob (mp4/mov); it must ride
        // along at the top level like the other passthrough keys.
        let input = serde_json::json!({
            "prompt": "a cat",
            "resolution": "1080p",
            "output_format": "mov",
        });
        let body = build_body(
            &RouteroneRequestShape::Seedance2TextToVideo,
            "bytedance/seedance-2.5",
            &input,
        )
        .expect("body builds");
        assert_eq!(body["output_format"], serde_json::json!("mov"));
        assert_eq!(body["resolution"], serde_json::json!("1080p"));
    }

    #[test]
    fn build_body_omits_output_format_when_absent() {
        let input = serde_json::json!({ "prompt": "a cat" });
        let body = build_body(
            &RouteroneRequestShape::Seedance2TextToVideo,
            "bytedance/seedance-2.0",
            &input,
        )
        .expect("body builds");
        assert!(body.get("output_format").is_none());
    }

    #[test]
    fn build_body_i2v_appends_first_frame_image_item() {
        let input = json!({ "prompt": "walk", "image_urls": ["https://x/first.png"] });
        let body = build_body(
            &RouteroneRequestShape::Seedance2ImageToVideo,
            "bytedance/seedance-2.0",
            &input,
        )
        .expect("i2v body builds");
        assert_eq!(
            body["content"],
            json!([
                { "type": "text", "text": "walk" },
                { "type": "image_url", "image_url": { "url": "https://x/first.png" }, "role": "first_frame" }
            ]),
            "i2v adds a first_frame image_url content item after the text"
        );
    }

    #[test]
    fn build_body_i2v_accepts_single_image_url() {
        let body = build_body(
            &RouteroneRequestShape::Seedance2ImageToVideo,
            "bytedance/seedance-2.0",
            &json!({ "prompt": "walk", "image": "https://x/first.png" }),
        )
        .expect("i2v body builds from a single image URL");
        assert_eq!(
            body["content"][1],
            json!({
                "type": "image_url",
                "image_url": { "url": "https://x/first.png" },
                "role": "first_frame"
            }),
            "both image input forms must produce the nested upstream media shape"
        );
    }

    #[test]
    fn build_body_preserves_boolean_watermark_and_480p() {
        for model in ["bytedance/seedance-2.0", "bytedance/seedance-2.0-fast"] {
            for watermark in [false, true] {
                let body = build_body(
                    &RouteroneRequestShape::Seedance2TextToVideo,
                    model,
                    &json!({
                        "prompt": "walk",
                        "watermark": watermark,
                        "generate_audio": false,
                        "resolution": "480p",
                        "duration": 4
                    }),
                )
                .expect("documented Seedance parameters build");
                assert_eq!(
                    body["watermark"],
                    json!(watermark),
                    "watermark stays boolean"
                );
                assert_eq!(
                    body["generate_audio"],
                    json!(false),
                    "false audio is retained"
                );
                assert_eq!(
                    body["resolution"],
                    json!("480p"),
                    "480p is forwarded unchanged"
                );
                assert_eq!(body["duration"], json!(4), "duration stays integer");
            }
        }
    }

    #[test]
    fn build_body_r2v_maps_every_reference_kind_to_its_role() {
        let input = json!({
            "prompt": "the man from image 1 walks like video 1",
            "image_urls": ["https://x/a.png", "https://x/b.png"],
            "video_urls": ["https://x/v.mp4"],
            "audio_urls": "https://x/s.mp3",
            "resolution": "720p",
            "ratio": "16:9",
            "duration": 4
        });
        let body = build_body(
            &RouteroneRequestShape::Seedance2ReferenceToVideo,
            "bytedance/seedance-2.0",
            &input,
        )
        .expect("r2v body builds");
        assert_eq!(
            body["content"],
            json!([
                { "type": "text", "text": "the man from image 1 walks like video 1" },
                { "type": "image_url", "image_url": { "url": "https://x/a.png" }, "role": "reference_image" },
                { "type": "image_url", "image_url": { "url": "https://x/b.png" }, "role": "reference_image" },
                { "type": "video_url", "video_url": { "url": "https://x/v.mp4" }, "role": "reference_video" },
                { "type": "audio_url", "audio_url": { "url": "https://x/s.mp3" }, "role": "reference_audio" }
            ]),
            "images, videos and audio ride as nested reference items, in that order, never as a first frame"
        );
        assert_eq!(body["ratio"], json!("16:9"), "r2v keeps an explicit ratio");
        assert_eq!(body["duration"], json!(4), "duration stays an integer");
    }

    #[test]
    fn build_body_r2v_accepts_images_alone_and_skips_blank_urls() {
        let body = build_body(
            &RouteroneRequestShape::Seedance2ReferenceToVideo,
            "bytedance/seedance-2.5",
            &json!({ "prompt": "p", "image_urls": ["https://x/a.png", " "], "video_urls": [] }),
        )
        .expect("an image-only reference request builds");
        assert_eq!(
            body["content"].as_array().map(Vec::len),
            Some(2),
            "the prompt plus the one non-blank image; blank and empty inputs add nothing"
        );
        assert_eq!(body["content"][1]["role"], json!("reference_image"));
    }

    #[test]
    fn build_body_r2v_without_references_is_rejected() {
        assert!(
            build_body(
                &RouteroneRequestShape::Seedance2ReferenceToVideo,
                "bytedance/seedance-2.0",
                &json!({ "prompt": "p", "image_urls": [] }),
            )
            .is_err(),
            "reference-to-video without any reference must be a clean error"
        );
    }

    #[test]
    fn r2v_request_shape_deserializes_from_config_name() {
        let shape: RouteroneRequestShape =
            serde_json::from_value(json!("seedance2_reference_to_video"))
                .expect("the TOML name parses");
        assert!(
            matches!(shape, RouteroneRequestShape::Seedance2ReferenceToVideo),
            "`seedance2_reference_to_video` selects the reference shape"
        );
    }

    #[test]
    fn task_usage_carries_tokens_and_output_seconds() {
        let body = json!({
            "status": "succeeded",
            "duration": 4,
            "usage": { "completion_tokens": 302400, "total_tokens": 302400 },
            "content": { "video_url": "https://cdn/x.mp4" }
        });
        assert_eq!(
            task_usage(&body),
            Some(
                json!({ "completion_tokens": 302400, "total_tokens": 302400, "output_seconds": 4.0 })
            ),
            "billed tokens pass through and the delivered length is added as output_seconds"
        );
        assert_eq!(
            task_usage(&json!({ "status": "succeeded" })),
            None,
            "no usage and no duration: nothing to report"
        );
    }

    #[test]
    fn callback_body_includes_usage_only_when_known() {
        let urls = vec!["https://cdn/x.mp4".to_string()];
        let usage = json!({ "completion_tokens": 10 });
        let with = media_callback_body("t1", &urls, Some(&usage)).expect("body builds");
        assert_eq!(with["usage"], usage, "usage at the top level");
        assert_eq!(with["data"]["usage"], usage, "and under data");
        let without = media_callback_body("t1", &urls, None).expect("body builds");
        assert!(
            without.get("usage").is_none() && without["data"].get("usage").is_none(),
            "no usage key when the task reported none"
        );
        assert_eq!(without["state"], json!("success"));
    }

    #[test]
    fn build_body_i2v_appends_last_frame_when_given() {
        let body = build_body(
            &RouteroneRequestShape::Seedance2ImageToVideo,
            "bytedance/seedance-2.5",
            &json!({
                "prompt": "turn",
                "image_urls": ["https://x/first.png"],
                "last_frame_url": "https://x/last.png"
            }),
        )
        .expect("first-last-frame body builds");
        assert_eq!(
            body["content"],
            json!([
                { "type": "text", "text": "turn" },
                { "type": "image_url", "image_url": { "url": "https://x/first.png" }, "role": "first_frame" },
                { "type": "image_url", "image_url": { "url": "https://x/last.png" }, "role": "last_frame" }
            ]),
            "the last frame follows the first frame as a `last_frame` item"
        );
        let first_only = build_body(
            &RouteroneRequestShape::Seedance2ImageToVideo,
            "bytedance/seedance-2.0",
            &json!({ "prompt": "turn", "image_urls": ["https://x/first.png"], "last_frame_url": " " }),
        )
        .expect("i2v body builds");
        assert_eq!(
            body_len(&first_only),
            2,
            "a blank last_frame_url leaves the request first-frame only, as before"
        );
    }

    fn body_len(body: &Value) -> usize {
        body["content"].as_array().map_or(0, Vec::len)
    }

    #[test]
    fn build_body_t2v_ignores_media_fields() {
        let body = build_body(
            &RouteroneRequestShape::Seedance2TextToVideo,
            "bytedance/seedance-2.0",
            &json!({
                "prompt": "p",
                "image_urls": ["https://x/a.png"],
                "video_urls": ["https://x/v.mp4"],
                "last_frame_url": "https://x/l.png"
            }),
        )
        .expect("t2v body builds");
        assert_eq!(
            body["content"],
            json!([{ "type": "text", "text": "p" }]),
            "text-to-video stays text-only whatever else the input carries"
        );
    }

    #[test]
    fn build_body_i2v_without_image_is_rejected() {
        let input = json!({ "prompt": "walk" });
        assert!(
            build_body(
                &RouteroneRequestShape::Seedance2ImageToVideo,
                "bytedance/seedance-2.0",
                &input
            )
            .is_err(),
            "image-to-video without a first-frame URL must be a clean error"
        );
    }

    #[test]
    fn build_body_prompt_is_optional_with_media_only() {
        for prompt in [json!(""), json!("  "), Value::Null] {
            let i2v = build_body(
                &RouteroneRequestShape::Seedance2ImageToVideo,
                "bytedance/seedance-2.5",
                &json!({ "prompt": prompt, "image_urls": ["https://x/first.png"] }),
            )
            .expect("image-to-video without a prompt builds");
            assert_eq!(
                i2v["content"],
                json!([{
                    "type": "image_url", "image_url": { "url": "https://x/first.png" },
                    "role": "first_frame"
                }]),
                "no text item for {prompt}"
            );
            let r2v = build_body(
                &RouteroneRequestShape::Seedance2ReferenceToVideo,
                "bytedance/seedance-2.5",
                &json!({ "prompt": prompt, "audio_urls": ["https://x/s.mp3"] }),
            )
            .expect("reference-to-video without a prompt builds");
            assert_eq!(r2v["content"][0]["role"], json!("reference_audio"));
            assert!(
                build_body(
                    &RouteroneRequestShape::Seedance2TextToVideo,
                    "bytedance/seedance-2.5",
                    &json!({ "prompt": prompt }),
                )
                .is_err(),
                "text-to-video still needs its prompt ({prompt})"
            );
        }
    }

    #[test]
    fn build_body_r2v_forwards_the_omni_reference_task_type() {
        let input = json!({
            "prompt": "Replace the car in video 1 with the car in image 1",
            "image_urls": ["https://x/car.png"],
            "video_urls": ["https://x/v.mp4"],
            "omni_reference_task_type": "edit",
            "ratio": "adaptive",
            "duration": -1
        });
        let body = build_body(
            &RouteroneRequestShape::Seedance2ReferenceToVideo,
            "bytedance/seedance-2.5",
            &input,
        )
        .unwrap();
        assert_eq!(body["omni_reference_task_type"], json!("edit"));
        assert_eq!(
            body["duration"],
            json!(-1),
            "-1 lets the model pick the length"
        );
        assert_eq!(body["ratio"], json!("adaptive"));
        let t2v = build_body(
            &RouteroneRequestShape::Seedance2TextToVideo,
            "bytedance/seedance-2.5",
            &json!({ "prompt": "p", "omni_reference_task_type": "edit" }),
        )
        .unwrap();
        assert!(
            t2v.get("omni_reference_task_type").is_none(),
            "only reference-to-video has a task type"
        );
    }
}

#[cfg(test)]
mod routerone_provider_name_tests {
    use super::*;

    #[test]
    fn the_pre_rename_provider_name_still_parses() {
        let cfg: crate::variant::media::MediaProxyConfig = serde_json::from_value(json!({
            "provider": "amux",
            "path": "bytedance/seedance-2.0",
            "async_submission": true,
            "request_shape": "seedance2_text_to_video",
        }))
        .expect("`provider = \"amux\"` must keep loading");
        assert!(
            matches!(cfg, crate::variant::media::MediaProxyConfig::Routerone(_)),
            "the legacy name maps to the routerone provider"
        );
    }

    #[test]
    fn proxy_config_parses_from_the_routerone_toml_name() {
        // The rendered TOML carries `provider = "routerone"` (tz_config_render
        // emits `proxy.provider = <models.source>`); the serde tag must match.
        let cfg: RouteroneMediaProxyConfig = serde_json::from_value(json!({
            "provider": "routerone",
            "path": "bytedance/seedance-2.0",
            "request_shape": "seedance2_text_to_video",
        }))
        .expect("`provider = \"routerone\"` must deserialize into the media proxy config");
        assert_eq!(cfg.path.as_ref(), "bytedance/seedance-2.0");
    }
}

/// A local stand-in for a Seedance v3 tasks API and RouterBase's media
/// callback, for the submit / poll / callback paths shared with Ark.
#[cfg(test)]
pub(crate) mod mock_tasks {
    use axum::extract::{Path, State};
    use axum::http::StatusCode;
    use axum::routing::{get, post};
    use axum::{Json, Router};
    use serde_json::{Value, json};
    use std::collections::VecDeque;
    use std::sync::{Arc, Mutex};

    use crate::utils::spawn_ignoring_shutdown;

    #[derive(Clone)]
    pub struct Upstream {
        /// Status and body answered to every submission.
        pub submit: Arc<Mutex<(u16, Value)>>,
        /// Status and body answered to each poll in turn; the last one repeats.
        pub polls: Arc<Mutex<VecDeque<(u16, Value)>>>,
        pub submitted: Arc<Mutex<Vec<Value>>>,
        pub callbacks: Arc<Mutex<Vec<Value>>>,
    }

    impl Upstream {
        pub fn new(submit: (u16, Value), polls: Vec<(u16, Value)>) -> Self {
            Self {
                submit: Arc::new(Mutex::new(submit)),
                polls: Arc::new(Mutex::new(polls.into())),
                submitted: Arc::default(),
                callbacks: Arc::default(),
            }
        }

        pub fn accepting(task_id: &str, polls: Vec<(u16, Value)>) -> Self {
            Self::new((200, json!({ "id": task_id, "status": "queued" })), polls)
        }

        pub fn callbacks(&self) -> Vec<Value> {
            self.callbacks.lock().unwrap().clone()
        }

        /// Serve on a free local port and return its base URL.
        pub async fn serve(&self) -> String {
            let app = Router::new()
                .route("/tasks", post(submit))
                .route("/tasks/{id}", get(poll))
                // Ark's path under its `api_base`.
                .route("/contents/generations/tasks", post(submit))
                .route("/contents/generations/tasks/{id}", get(poll))
                // Xiaosu's, under its host.
                .route("/api/v3/contents/generations/tasks", post(submit))
                .route("/api/v3/contents/generations/tasks/{id}", get(poll))
                // MAGI-2.5 behind xiaosuai's relay.
                .route(
                    "/compatible/ark/api/v3/contents/generations/tasks",
                    post(submit),
                )
                .route(
                    "/compatible/ark/api/v3/contents/generations/tasks/{id}",
                    get(poll),
                )
                .route("/callback", post(callback))
                .with_state(self.clone());
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            spawn_ignoring_shutdown(async move {
                axum::serve(listener, app).await.unwrap();
            });
            format!("http://{addr}")
        }
    }

    fn reply((status, body): (u16, Value)) -> (StatusCode, Json<Value>) {
        (StatusCode::from_u16(status).unwrap(), Json(body))
    }

    async fn submit(
        State(up): State<Upstream>,
        Json(body): Json<Value>,
    ) -> (StatusCode, Json<Value>) {
        up.submitted.lock().unwrap().push(body);
        reply(up.submit.lock().unwrap().clone())
    }

    async fn poll(
        State(up): State<Upstream>,
        Path(_id): Path<String>,
    ) -> (StatusCode, Json<Value>) {
        let mut polls = up.polls.lock().unwrap();
        let next = if polls.len() > 1 {
            polls.pop_front().unwrap()
        } else {
            polls.front().cloned().unwrap()
        };
        reply(next)
    }

    async fn callback(State(up): State<Upstream>, Json(body): Json<Value>) -> StatusCode {
        up.callbacks.lock().unwrap().push(body);
        StatusCode::OK
    }
}

#[cfg(test)]
mod seedance_task_tests {
    use super::mock_tasks::Upstream;
    use super::*;
    use tokio::io::AsyncReadExt;

    fn succeeded() -> (u16, Value) {
        (
            200,
            json!({
                "id": "t1",
                "status": "succeeded",
                "content": { "video_url": "https://cdn.example/v.mp4" },
                "usage": { "completion_tokens": 108900 },
                "duration": 5
            }),
        )
    }

    fn failed(message: &str) -> (u16, Value) {
        (
            200,
            json!({ "id": "t1", "status": "failed", "error": { "code": "InvalidParameter", "message": message } }),
        )
    }

    async fn run(up: &Upstream, timeout: Duration) -> Result<String, Error> {
        let base = up.serve().await;
        let tasks = SeedanceTasks {
            name: PROVIDER_NAME,
            provider_type: PROVIDER_TYPE,
            tasks_url: format!("{base}/tasks"),
            api_key: "key",
        };
        let http = TensorzeroHttpClient::new_testing().unwrap();
        run_task(
            &tasks,
            &http,
            &format!("{base}/callback"),
            &json!({ "model": "m" }),
            timeout,
        )
        .await
    }

    #[tokio::test]
    async fn a_finished_task_delivers_its_video_and_usage() {
        let up = Upstream::accepting("t1", vec![succeeded()]);
        let task_id = run(&up, ASYNC_TASK_TIMEOUT)
            .await
            .expect("a finished task is Ok");
        assert_eq!(task_id, "t1");
        let callbacks = up.callbacks();
        assert_eq!(callbacks.len(), 1, "one success callback: {callbacks:?}");
        assert_eq!(callbacks[0]["state"], "success");
        assert_eq!(callbacks[0]["resultUrls"][0], "https://cdn.example/v.mp4");
        assert_eq!(
            callbacks[0]["usage"]["completion_tokens"], 108900,
            "the billed tokens reach RouterBase"
        );
    }

    #[tokio::test]
    async fn an_early_task_failure_is_an_error_so_the_fallback_can_run() {
        let up = Upstream::accepting(
            "t1",
            vec![failed("The specified asset asset-1 is not found.")],
        );
        let err = run(&up, ASYNC_TASK_TIMEOUT)
            .await
            .expect_err("a failed task must be an error for `fallback_variants`");
        assert!(
            err.to_string().contains("asset asset-1 is not found"),
            "the upstream reason survives: {err}"
        );
        assert!(
            up.callbacks().is_empty(),
            "no callback: the fallback variant (or RouterBase) handles it"
        );
    }

    #[tokio::test]
    async fn a_refused_submission_is_an_error_with_the_raw_body() {
        let up = Upstream::new(
            (
                400,
                json!({ "error": { "code": "InvalidParameter", "message": "bad ratio" } }),
            ),
            vec![succeeded()],
        );
        let err = run(&up, ASYNC_TASK_TIMEOUT)
            .await
            .expect_err("a refused submission must be an error");
        assert!(
            err.to_string().contains(r#""code":"InvalidParameter""#),
            "RouterBase classifies from the raw JSON, so it stays in the message: {err}"
        );
    }

    #[tokio::test]
    async fn an_unfinished_task_fails_through_the_callback_not_an_error() {
        let up = Upstream::accepting(
            "t1",
            vec![(200, json!({ "id": "t1", "status": "running" }))],
        );
        let task_id = run(&up, Duration::ZERO)
            .await
            .expect("a task that may still run must not trigger the fallback");
        assert_eq!(task_id, "t1");
        let callbacks = up.callbacks();
        assert_eq!(callbacks.len(), 1, "one failure callback: {callbacks:?}");
        assert_eq!(callbacks[0]["state"], "fail");
        assert!(
            callbacks[0]["data"]["failMsg"]
                .as_str()
                .unwrap()
                .contains("did not complete within"),
            "RouterBase maps this wording to a timeout: {callbacks:?}"
        );
    }

    #[tokio::test]
    async fn a_failed_status_read_is_retried() {
        let up = Upstream::accepting(
            "t1",
            vec![(502, json!({ "error": "bad gateway" })), succeeded()],
        );
        run(&up, ASYNC_TASK_TIMEOUT)
            .await
            .expect("one bad read must not end the task");
        assert_eq!(up.callbacks()[0]["state"], "success");
    }

    #[tokio::test]
    async fn a_finished_task_without_a_video_fails_through_the_callback() {
        let up = Upstream::accepting(
            "t1",
            vec![(
                200,
                json!({ "id": "t1", "status": "succeeded", "content": {} }),
            )],
        );
        run(&up, ASYNC_TASK_TIMEOUT)
            .await
            .expect("a finished (billed) task must not trigger the fallback");
        assert_eq!(up.callbacks()[0]["state"], "fail");
    }

    /// `submit_seedance_task` as Ark and Xiaosu call it, in-line.
    async fn submit_direct(tasks_url: String, callback_base: &str) -> Result<String, Error> {
        let http = TensorzeroHttpClient::new_testing().unwrap();
        submit_seedance_task(
            "Ark",
            "ark",
            tasks_url,
            "key".to_string(),
            &http,
            &format!("{callback_base}/callback"),
            &json!({ "model": "m" }),
            ASYNC_TASK_TIMEOUT,
            false,
        )
        .await
    }

    fn assert_unconfirmed(result: Result<String, Error>, up: &Upstream) {
        let task_id =
            result.expect("an accepted or unanswered submit must not trigger the fallback");
        assert!(
            task_id.starts_with("ark-unconfirmed-"),
            "no upstream id, so a local one: {task_id}"
        );
        let callbacks = up.callbacks();
        assert_eq!(callbacks.len(), 1, "one failure callback: {callbacks:?}");
        assert_eq!(callbacks[0]["state"], "fail");
        assert_eq!(callbacks[0]["data"]["failMsg"], OUTCOME_UNKNOWN);
    }

    #[tokio::test]
    async fn an_accepted_submit_without_a_task_id_is_unknown_not_refused() {
        // A 2xx in a shape we do not read: the task exists upstream.
        let up = Upstream::new((200, json!({ "data": { "id": "t1" } })), vec![]);
        let base = up.serve().await;
        let result = submit_direct(format!("{base}/tasks"), &base).await;
        assert_unconfirmed(result, &up);
        assert_eq!(up.submitted.lock().unwrap().len(), 1, "submitted once");
    }

    #[tokio::test]
    async fn a_submit_without_an_answer_is_unknown_not_refused() {
        // The upstream takes the request and hangs up without replying.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let tasks_url = format!("http://{}/tasks", listener.local_addr().unwrap());
        spawn_ignoring_shutdown(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut buf = [0_u8; 4096];
            let _ = socket.read(&mut buf).await;
        });
        let up = Upstream::new((500, json!({})), vec![]);
        let base = up.serve().await;
        let result = submit_direct(tasks_url, &base).await;
        assert_unconfirmed(result, &up);
    }

    #[tokio::test]
    async fn a_refused_submit_is_an_error_without_a_callback() {
        let up = Upstream::new(
            (400, json!({ "error": { "code": "InvalidParameter" } })),
            vec![],
        );
        let base = up.serve().await;
        submit_direct(format!("{base}/tasks"), &base)
            .await
            .expect_err("a refusal created no task, so the next upstream may take it");
        assert!(up.callbacks().is_empty(), "the fallback reports, not us");
    }

    #[test]
    fn failure_callback_carries_the_reason_where_routerbase_reads_it() {
        let body = media_callback_failure_body("t1", "boom");
        assert_eq!(body["state"], "fail");
        assert_eq!(body["data"]["failMsg"], "boom");
        assert_eq!(body["task_id"], "t1");
    }
}
