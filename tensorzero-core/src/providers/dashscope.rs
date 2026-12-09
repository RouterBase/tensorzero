//! Aliyun Model Studio (Bailian / DashScope) video generation, called directly
//! on the account's workspace host.
//!
//! `proxy.provider = "dashscope"` media variants speak DashScope's native async
//! video protocol:
//!
//! - Submit: `POST {base}/api/v1/services/aigc/video-generation/video-synthesis`
//!   with `X-DashScope-Async: enable` and `{model, input: {prompt, media[]},
//!   parameters{}}`; answers `{output: {task_id, task_status}, request_id}`.
//! - Poll: `GET {base}/api/v1/tasks/{task_id}` until `output.task_status` is
//!   terminal. Success carries `output.video_url` and `usage.{duration,
//!   input_video_duration, output_video_duration}` (seconds, floats).
//!
//! `{base}` is the variant's `api_base`, and the key is read from the env var
//! named by `api_key_env` (default `DASHSCOPE_API_KEY`). Any upstream speaking
//! this protocol works: Aliyun's own host (`https://dashscope.aliyuncs.com`) or a
//! reseller's pass-through of it (Novita / PPIO
//! `https://api.novita.ai/v3/aliyun-cn`, `NOVITA_API_KEY`). For a variant keyed
//! by `DASHSCOPE_API_KEY`, `DASHSCOPE_WORKSPACE_API_BASE` overrides the host
//! with a workspace-specific one (`https://{WorkspaceId}.{region}.maas.aliyuncs.com`).
//! Failover between upstreams is the function's job (TensorZero's
//! `experimentation` with `fallback_variants`), not this provider's.
//!
//! The task is polled in the background (the protocol has no upstream callback)
//! and reported to RouterBase's media callback. The success callback carries
//! the billed seconds as `usage.{input_seconds, output_seconds, seconds}`, so
//! the generation settles on what the upstream rendered (input video read +
//! video produced) instead of the submit-time hold.
//!
//! Request shapes (the variant's `proxy.path` is the body `model`, e.g.
//! `happywan` / `happywan-prime`):
//! - `happywan_text_to_video`: `prompt` only.
//! - `happywan_image_to_video`: a `first_frame` (`image_urls[0]` or `image`)
//!   and/or a `last_frame` (`last_frame_url`, `end_image` or `last_image`).
//! - `happywan_reference_to_video`: `reference_image` per `image_urls`,
//!   `reference_video` per `video_urls`, `reference_audio` per `audio_urls`.
//!
//! Every request carries an explicit `duration`: the upstream default (`-1`)
//! lets the model pick any length up to 45 s, which a hold sized for the
//! requested length would not cover.

use schemars::JsonSchema;
use secrecy::{ExposeSecret, SecretString};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::sync::{Arc, LazyLock};
use std::time::Duration;
use tokio::time::Instant;
use url::Url;

use crate::endpoints::inference::InferenceCredentials;
use crate::error::{Error, ErrorDetails};
use crate::http::TensorzeroHttpClient;
use crate::utils::spawn_ignoring_shutdown;

const PROVIDER_NAME: &str = "DashScope";
const PROVIDER_TYPE: &str = "dashscope";
const API_KEY_ENV: &str = "DASHSCOPE_API_KEY";
const API_BASE_ENV: &str = "DASHSCOPE_WORKSPACE_API_BASE";
const CREATE_PATH: &str = "api/v1/services/aigc/video-generation/video-synthesis";
/// Bounds one HTTP round-trip (the submit), not the whole render.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(300);
/// Bounds one status read.
const POLL_REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
/// Wall-clock budget for a task to reach a terminal state. RouterBase does not
/// retry a submit, so this is the only budget.
const ASYNC_TASK_TIMEOUT: Duration = Duration::from_secs(3600);
/// The API reference suggests polling about every 15 s (the status API's
/// default limit is 20 requests per second per account).
const POLL_INTERVAL: Duration = Duration::from_secs(15);
/// How long status reads may fail in a row before the task is given up. A read
/// failing does not mean the upstream stopped rendering (or billing), so a
/// status outage gets minutes rather than a few attempts.
const POLL_ERROR_WINDOW: Duration = Duration::from_secs(15 * 60);
/// A task reported `UNKNOWN` (not found) this soon after submit is still
/// polled: the status API can lag the create call.
const UNKNOWN_GRACE: Duration = Duration::from_secs(120);
/// Attempts to deliver the success callback, `CALLBACK_RETRY_DELAY` x attempt
/// apart. The video is rendered and billed by then; RouterBase's callback
/// handler is idempotent.
const CALLBACK_ATTEMPTS: u32 = 4;
const CALLBACK_RETRY_DELAY: Duration = Duration::from_secs(10);
/// Output length sent when the caller names none (seconds).
const DEFAULT_DURATION: i64 = 5;

// Empty counts as unset: docker-compose passes `${DASHSCOPE_WORKSPACE_API_BASE:-}`.
// A `LazyLock`, not `lazy_static!`: the macro's generated `Deref` returns
// `&Option<String>`, which clippy's `ref_option` rejects.
static DASHSCOPE_WORKSPACE_API_BASE: LazyLock<Option<String>> = LazyLock::new(|| {
    std::env::var(API_BASE_ENV)
        .ok()
        .map(|s| s.trim().trim_end_matches('/').to_string())
        .filter(|s| !s.is_empty())
});

pub struct DashscopeProvider;

#[cfg_attr(feature = "ts-bindings", derive(ts_rs::TS))]
#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[cfg_attr(feature = "ts-bindings", ts(export))]
pub struct DashscopeMediaProxyConfig {
    /// The upstream model id, sent as the body `model` (e.g. `happywan`,
    /// `happywan-prime`). The create and task routes are fixed.
    pub path: Arc<str>,
    /// The upstream host. `DASHSCOPE_WORKSPACE_API_BASE` wins when set and the
    /// variant is keyed by `DASHSCOPE_API_KEY`.
    #[serde(default)]
    pub api_base: Option<String>,
    /// The env var holding this variant's key (default `DASHSCOPE_API_KEY`).
    #[serde(default)]
    pub api_key_env: Option<String>,
    /// Return the task id as soon as the upstream accepts the task and poll in
    /// the background. Without it the inference call blocks until the video is
    /// done (minutes).
    #[serde(default)]
    pub async_submission: bool,
    pub request_shape: DashscopeRequestShape,
}

#[cfg_attr(feature = "ts-bindings", derive(ts_rs::TS))]
#[derive(Clone, Copy, Debug, Deserialize, JsonSchema, PartialEq, Serialize)]
#[cfg_attr(feature = "ts-bindings", ts(export))]
#[serde(rename_all = "snake_case")]
pub enum DashscopeRequestShape {
    /// HappyWan text-to-video: `input.prompt`, no media.
    #[serde(rename = "happywan_text_to_video")]
    HappywanTextToVideo,
    /// HappyWan image-to-video: a `first_frame` and/or a `last_frame` media
    /// item; `prompt` optional.
    #[serde(rename = "happywan_image_to_video")]
    HappywanImageToVideo,
    /// HappyWan reference-to-video: `reference_image` / `reference_video` /
    /// `reference_audio` media items; `prompt` optional (it names them as
    /// "图1", "视频1", "音频1" in order).
    #[serde(rename = "happywan_reference_to_video")]
    HappywanReferenceToVideo,
}

impl DashscopeProvider {
    pub async fn infer_media_proxy(
        proxy: &DashscopeMediaProxyConfig,
        callback_url: Option<&str>,
        input: &Value,
        http_client: &TensorzeroHttpClient,
        dynamic_api_keys: &InferenceCredentials,
    ) -> Result<String, Error> {
        let callback_url =
            callback_url.ok_or_else(|| invalid("media proxy requires a callback_url"))?;
        let key_env = proxy
            .api_key_env
            .as_deref()
            .map(str::trim)
            .filter(|k| !k.is_empty())
            .unwrap_or(API_KEY_ENV);
        let api_key = get_api_key(dynamic_api_keys, key_env)?;
        let base = api_base(proxy.api_base.as_deref(), key_env)?;
        let body = build_body(proxy.request_shape, &proxy.path, input)?;
        let raw_request = serde_json::to_string(&body).unwrap_or_default();

        let response = http_client
            .post(create_url(&base)?)
            .bearer_auth(api_key.expose_secret())
            .header("X-DashScope-Async", "enable")
            .json(&body)
            .timeout(REQUEST_TIMEOUT)
            .send()
            .await
            .map_err(|e| {
                Error::new(ErrorDetails::InferenceClient {
                    message: format!("{PROVIDER_NAME} request failed: {e}"),
                    status_code: e.status(),
                    provider_type: PROVIDER_TYPE.to_string(),
                    raw_request: Some(raw_request.clone()),
                    raw_response: None,
                })
            })?;
        let status = response.status();
        let raw = response.text().await.unwrap_or_default();
        let task_id = parse_submit(status.as_u16(), &raw).map_err(|message| {
            Error::new(ErrorDetails::InferenceServer {
                message,
                provider_type: PROVIDER_TYPE.to_string(),
                raw_request: Some(raw_request.clone()),
                raw_response: Some(raw.clone()),
            })
        })?;

        let poll_url = task_url(&base, &task_id);
        if proxy.async_submission {
            // Return the task id now and finish out-of-band: holding the
            // submit open for the whole render trips the origin timeout in
            // front of RouterBase.
            let http_client_bg = http_client.clone();
            let api_key_bg = api_key.expose_secret().to_string();
            let callback_url_bg = callback_url.to_string();
            let task_id_bg = task_id.clone();
            spawn_ignoring_shutdown(async move {
                finish_task(
                    &http_client_bg,
                    &api_key_bg,
                    &poll_url,
                    &callback_url_bg,
                    &task_id_bg,
                )
                .await;
            });
            return Ok(task_id);
        }

        finish_task(
            http_client,
            api_key.expose_secret(),
            &poll_url,
            callback_url,
            &task_id,
        )
        .await;
        Ok(task_id)
    }
}

fn invalid(message: impl Into<String>) -> Error {
    Error::new(ErrorDetails::InvalidRequest {
        message: message.into(),
    })
}

fn get_api_key(
    dynamic_api_keys: &InferenceCredentials,
    key_env: &str,
) -> Result<SecretString, Error> {
    if let Some(key) = dynamic_api_keys.get(key_env) {
        return Ok(SecretString::from(key.expose_secret().to_string()));
    }
    std::env::var(key_env)
        .ok()
        .filter(|k| !k.trim().is_empty())
        .map(SecretString::from)
        .ok_or_else(|| {
            Error::new(ErrorDetails::ApiKeyMissing {
                provider_name: PROVIDER_NAME.to_string(),
                message: format!("{key_env} is not configured"),
            })
        })
}

/// The workspace override is a DashScope host, so it only applies to a
/// variant keyed by the DashScope key.
fn api_base(configured: Option<&str>, key_env: &str) -> Result<String, Error> {
    let workspace = (key_env == API_KEY_ENV)
        .then(|| DASHSCOPE_WORKSPACE_API_BASE.as_deref())
        .flatten();
    resolve_base(workspace, configured).ok_or_else(|| {
        Error::new(ErrorDetails::InvalidBaseUrl {
            message: format!(
                "no DashScope host: the variant has no `api_base` and {API_BASE_ENV} is not set"
            ),
        })
    })
}

/// The env override when set, else the variant's host; trailing `/` trimmed.
fn resolve_base(env: Option<&str>, configured: Option<&str>) -> Option<String> {
    env.or(configured)
        .map(|s| s.trim().trim_end_matches('/').to_string())
        .filter(|s| !s.is_empty())
}

fn create_url(base: &str) -> Result<Url, Error> {
    format!("{base}/{CREATE_PATH}").parse::<Url>().map_err(|e| {
        Error::new(ErrorDetails::InvalidBaseUrl {
            message: format!("Failed to construct the {PROVIDER_NAME} URL: {e}"),
        })
    })
}

fn task_url(base: &str, task_id: &str) -> String {
    format!("{base}/api/v1/tasks/{task_id}")
}

fn str_field<'a>(input: &'a Value, key: &str) -> Option<&'a str> {
    input
        .get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

/// Every non-empty string in an array field (a bare string counts as one).
fn url_list<'a>(input: &'a Value, key: &str) -> Vec<&'a str> {
    match input.get(key) {
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect(),
        Some(Value::String(s)) if !s.trim().is_empty() => vec![s.trim()],
        _ => Vec::new(),
    }
}

/// An integer option sent as a number or a numeric string (RouterBase ships
/// some, e.g. `duration: "5"`, as strings).
fn int_field(input: &Value, key: &str) -> Option<i64> {
    match input.get(key)? {
        Value::Number(n) => n
            .as_i64()
            .or_else(|| n.as_f64().filter(|f| f.fract() == 0.0).map(|f| f as i64)),
        Value::String(s) => s.trim().parse::<i64>().ok(),
        _ => None,
    }
}

fn bool_field(input: &Value, key: &str) -> Option<bool> {
    match input.get(key)? {
        Value::Bool(b) => Some(*b),
        Value::String(s) => match s.trim().to_ascii_lowercase().as_str() {
            "true" => Some(true),
            "false" => Some(false),
            _ => None,
        },
        _ => None,
    }
}

fn media_item(kind: &str, url: &str) -> Value {
    json!({ "type": kind, "url": url })
}

/// The image-to-video end frame, under any of the names RouterBase schemas
/// use for it.
fn last_frame(input: &Value) -> Option<&str> {
    ["last_frame_url", "end_image", "last_image"]
        .iter()
        .find_map(|k| str_field(input, k))
}

/// Build the create-task body. Only documented fields are forwarded; the body
/// is built from known keys, so RouterBase-internal fields never leak upstream.
fn build_body(shape: DashscopeRequestShape, model: &str, input: &Value) -> Result<Value, Error> {
    let prompt = str_field(input, "prompt");
    let mut media: Vec<Value> = Vec::new();
    match shape {
        DashscopeRequestShape::HappywanTextToVideo => {
            if prompt.is_none() {
                return Err(invalid("HappyWan text-to-video requires a prompt"));
            }
        }
        DashscopeRequestShape::HappywanImageToVideo => {
            let first = url_list(input, "image_urls")
                .into_iter()
                .next()
                .or_else(|| str_field(input, "image"));
            if let Some(first) = first {
                media.push(media_item("first_frame", first));
            }
            if let Some(last) = last_frame(input) {
                media.push(media_item("last_frame", last));
            }
            if media.is_empty() {
                return Err(invalid(
                    "HappyWan image-to-video requires a first frame (`image_urls`) or a last frame (`last_frame_url`)",
                ));
            }
        }
        DashscopeRequestShape::HappywanReferenceToVideo => {
            for (field, kind) in [
                ("image_urls", "reference_image"),
                ("video_urls", "reference_video"),
                ("audio_urls", "reference_audio"),
            ] {
                for url in url_list(input, field) {
                    media.push(media_item(kind, url));
                }
            }
            if media.is_empty() {
                return Err(invalid(
                    "HappyWan reference-to-video requires at least one of `image_urls`, `video_urls` or `audio_urls`",
                ));
            }
        }
    }

    let mut upstream_input = Map::new();
    if let Some(prompt) = prompt {
        upstream_input.insert("prompt".into(), json!(prompt));
    }
    if !media.is_empty() {
        upstream_input.insert("media".into(), Value::Array(media));
    }

    let mut parameters = Map::new();
    if matches!(shape, DashscopeRequestShape::HappywanReferenceToVideo)
        && let Some(task_type) = str_field(input, "reference_task_type")
    {
        parameters.insert("reference_task_type".into(), json!(task_type));
    }
    if let Some(resolution) = str_field(input, "resolution") {
        parameters.insert("resolution".into(), json!(resolution.to_ascii_uppercase()));
    }
    if let Some(ratio) = str_field(input, "ratio").or_else(|| str_field(input, "aspect_ratio")) {
        parameters.insert("ratio".into(), json!(ratio));
    }
    parameters.insert(
        "duration".into(),
        json!(int_field(input, "duration").unwrap_or(DEFAULT_DURATION)),
    );
    for (key, aliases) in [
        ("audio", &["audio", "generate_audio"][..]),
        ("watermark", &["watermark"][..]),
    ] {
        if let Some(v) = aliases.iter().find_map(|k| bool_field(input, k)) {
            parameters.insert(key.into(), json!(v));
        }
    }

    Ok(json!({
        "model": model,
        "input": upstream_input,
        "parameters": parameters,
    }))
}

/// The upstream's rejection text, `<code>: <message>` (plus the request id),
/// as RouterBase's error mapping expects for DashScope (`Arrearage: Access
/// denied...` is our account's balance, `InvalidApiKey: ...` our key).
fn rejection_text(raw: Option<&Value>) -> String {
    let code = raw
        .and_then(|v| v.get("code"))
        .and_then(Value::as_str)
        .filter(|c| !c.is_empty());
    let message = raw
        .and_then(|v| v.get("message"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|m| !m.is_empty())
        .unwrap_or("(no message)");
    let text = match code {
        Some(code) => format!("{code}: {message}"),
        None => message.to_string(),
    };
    match raw
        .and_then(|v| v.get("request_id"))
        .and_then(Value::as_str)
        .filter(|id| !id.is_empty())
    {
        Some(id) => format!("{text} [request_id: {id}]"),
        None => text,
    }
}

/// The task id of an accepted submit, or the error message to report.
fn parse_submit(status: u16, raw: &str) -> Result<String, String> {
    let json: Option<Value> = serde_json::from_str(raw).ok();
    if !(200..300).contains(&status) {
        return Err(format!(
            "{PROVIDER_NAME} returned {status}: {}",
            rejection_text(json.as_ref())
        ));
    }
    // A 2xx can still carry an error envelope instead of a task.
    if json.as_ref().and_then(|v| v.get("code")).is_some()
        && json
            .as_ref()
            .and_then(|v| v.pointer("/output/task_id"))
            .is_none()
    {
        return Err(format!(
            "{PROVIDER_NAME} rejected the request: {}",
            rejection_text(json.as_ref())
        ));
    }
    json.as_ref()
        .and_then(|v| v.pointer("/output/task_id"))
        .and_then(Value::as_str)
        .filter(|id| !id.is_empty())
        .map(ToString::to_string)
        .ok_or_else(|| format!("{PROVIDER_NAME} submit response is missing the task id"))
}

/// A seconds figure sent as a number or a decimal string (`"10.041"`).
fn seconds(v: Option<&Value>) -> Option<f64> {
    let s = match v? {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.trim().parse::<f64>().ok(),
        _ => None,
    }?;
    (s.is_finite() && s >= 0.0).then_some(s)
}

/// Billed seconds in the shape RouterBase's media callback reads.
fn usage_value(input: Option<f64>, output: Option<f64>, total: Option<f64>) -> Option<Value> {
    let mut usage = Map::new();
    if let Some(v) = input {
        usage.insert("input_seconds".into(), json!(v));
    }
    if let Some(v) = output {
        usage.insert("output_seconds".into(), json!(v));
    }
    if let Some(v) = total {
        usage.insert("seconds".into(), json!(v));
    }
    (!usage.is_empty()).then_some(Value::Object(usage))
}

/// A finished task: the video URL(s) and the billed usage in seconds.
#[derive(Debug, Default, PartialEq)]
struct TaskOutput {
    urls: Vec<String>,
    usage: Option<Value>,
}

#[derive(Debug, PartialEq)]
enum PollOutcome {
    Done(TaskOutput),
    Failed(String),
    /// The status API does not know the task (`UNKNOWN`): terminal once the
    /// submit is older than `UNKNOWN_GRACE`, still pending before.
    Unknown(String),
    Pending,
}

/// `PENDING` / `RUNNING` keep polling; `SUCCEEDED` is done; `FAILED` and
/// `CANCELED` are terminal; `UNKNOWN` (expired or not found) is terminal only
/// after `UNKNOWN_GRACE`.
fn classify_poll(body: &Value) -> PollOutcome {
    let output = body.get("output").unwrap_or(&Value::Null);
    let status = output
        .get("task_status")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_ascii_uppercase();
    match status.as_str() {
        "SUCCEEDED" => {
            let urls = output
                .get("video_url")
                .and_then(Value::as_str)
                .filter(|u| !u.is_empty())
                .map(|u| vec![u.to_string()])
                .unwrap_or_default();
            let usage = body.get("usage");
            PollOutcome::Done(TaskOutput {
                urls,
                usage: usage_value(
                    seconds(usage.and_then(|u| u.get("input_video_duration"))),
                    seconds(usage.and_then(|u| u.get("output_video_duration"))),
                    seconds(usage.and_then(|u| u.get("duration"))),
                ),
            })
        }
        "FAILED" | "CANCELED" | "CANCELLED" | "UNKNOWN" => {
            let message = output
                .get("message")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|m| !m.is_empty());
            let code = output
                .get("code")
                .and_then(Value::as_str)
                .filter(|c| !c.is_empty());
            let reason = match (code, message) {
                (Some(c), Some(m)) => format!("{c}: {m}"),
                (None, Some(m)) => m.to_string(),
                (Some(c), None) => format!("task {status} ({c})"),
                (None, None) => format!("task {status}"),
            };
            if status == "UNKNOWN" {
                PollOutcome::Unknown(reason)
            } else {
                PollOutcome::Failed(reason)
            }
        }
        _ => PollOutcome::Pending,
    }
}

async fn finish_task(
    http_client: &TensorzeroHttpClient,
    api_key: &str,
    poll_url: &str,
    callback_url: &str,
    task_id: &str,
) {
    match poll_until_done(http_client, api_key, poll_url, task_id).await {
        Ok(output) if output.urls.is_empty() => {
            tracing::error!("{PROVIDER_NAME} task {task_id} completed but returned no video URL");
            post_media_callback_failure(
                http_client,
                callback_url,
                task_id,
                "Generation completed but returned no media",
            )
            .await;
        }
        Ok(output) => deliver_success(http_client, callback_url, task_id, &output).await,
        Err(reason) => {
            tracing::error!("{PROVIDER_NAME} task {task_id} failed: {reason}");
            post_media_callback_failure(http_client, callback_url, task_id, &reason).await;
        }
    }
}

/// Poll until the task finishes. `Err` is the reason RouterBase shows the
/// caller: the upstream's own failure message, or a neutral one when the task
/// timed out or its status could not be read. It never carries the provider
/// name or a URL; those go to the log.
async fn poll_until_done(
    http_client: &TensorzeroHttpClient,
    api_key: &str,
    url: &str,
    task_id: &str,
) -> Result<TaskOutput, String> {
    let submitted = Instant::now();
    let deadline = submitted + ASYNC_TASK_TIMEOUT;
    let mut failing_since: Option<Instant> = None;
    loop {
        // Before every read, the first one included: the task was only just
        // created, and the status API may not know it yet.
        tokio::time::sleep(POLL_INTERVAL).await;
        if Instant::now() >= deadline {
            tracing::error!(
                "{PROVIDER_NAME} task {task_id} did not complete within {}s",
                ASYNC_TASK_TIMEOUT.as_secs()
            );
            return Err(format!(
                "the task did not finish within {} minutes",
                ASYNC_TASK_TIMEOUT.as_secs() / 60
            ));
        }
        match poll_once(http_client, api_key, url).await {
            Ok(body) => {
                failing_since = None;
                match classify_poll(&body) {
                    PollOutcome::Done(output) => return Ok(output),
                    PollOutcome::Failed(reason) => return Err(reason),
                    PollOutcome::Unknown(reason) if submitted.elapsed() >= UNKNOWN_GRACE => {
                        return Err(reason);
                    }
                    PollOutcome::Unknown(_) | PollOutcome::Pending => {}
                }
            }
            Err(reason) => {
                let since = *failing_since.get_or_insert_with(Instant::now);
                tracing::warn!(
                    "{PROVIDER_NAME} poll for task {task_id} failed ({}s into a run of errors): {reason}",
                    since.elapsed().as_secs()
                );
                if since.elapsed() >= POLL_ERROR_WINDOW {
                    return Err("the task status could not be read".to_string());
                }
            }
        }
    }
}

/// One status read. Every failure is an `Err` the caller tolerates for
/// `POLL_ERROR_WINDOW`, 4xx included.
async fn poll_once(
    http_client: &TensorzeroHttpClient,
    api_key: &str,
    url: &str,
) -> Result<Value, String> {
    let response = http_client
        .get(url)
        .bearer_auth(api_key)
        .timeout(POLL_REQUEST_TIMEOUT)
        .send()
        .await
        .map_err(|e| e.to_string())?;
    let status = response.status();
    let raw = response.text().await.unwrap_or_default();
    let body: Option<Value> = serde_json::from_str(&raw).ok();
    if !status.is_success() {
        return Err(format!("HTTP {status}: {}", rejection_text(body.as_ref())));
    }
    body.ok_or_else(|| "unparseable poll response".to_string())
}

/// Success payload for RouterBase's media callback, with the billed seconds
/// at the top level and under `data`, like the other fields.
fn media_callback_success_body(task_id: &str, urls: &[String], usage: Option<&Value>) -> Value {
    let result_json = json!({ "resultUrls": urls }).to_string();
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
    body
}

/// Deliver the success callback, retrying on failure (see `CALLBACK_ATTEMPTS`).
async fn deliver_success(
    http_client: &TensorzeroHttpClient,
    callback_url: &str,
    task_id: &str,
    output: &TaskOutput,
) {
    let body = media_callback_success_body(task_id, &output.urls, output.usage.as_ref());
    for attempt in 1..=CALLBACK_ATTEMPTS {
        let delivered = match http_client.post(callback_url).json(&body).send().await {
            Ok(response) if response.status().is_success() => Ok(()),
            Ok(response) => {
                let status = response.status();
                let raw = response.text().await.unwrap_or_default();
                Err(format!(
                    "RouterBase media callback returned {status}: {raw}"
                ))
            }
            Err(e) => Err(format!("RouterBase media callback failed: {e}")),
        };
        match delivered {
            Ok(()) => return,
            Err(e) if attempt < CALLBACK_ATTEMPTS => {
                tracing::warn!(
                    "Success callback for {PROVIDER_NAME} task {task_id} failed (attempt {attempt}/{CALLBACK_ATTEMPTS}): {e}"
                );
                tokio::time::sleep(CALLBACK_RETRY_DELAY * attempt).await;
            }
            Err(e) => tracing::error!(
                "Failed to deliver success callback for {PROVIDER_NAME} task {task_id} after {CALLBACK_ATTEMPTS} attempts: {e}"
            ),
        }
    }
}

/// Deliver a `fail` callback once a task has failed after its id was returned.
/// Best-effort: there is no caller left to receive an error, so a delivery
/// failure is logged.
async fn post_media_callback_failure(
    http_client: &TensorzeroHttpClient,
    callback_url: &str,
    task_id: &str,
    error_message: &str,
) {
    let body = json!({
        "taskId": task_id,
        "task_id": task_id,
        "state": "fail",
        "errorMessage": error_message,
        "data": {
            "taskId": task_id,
            "task_id": task_id,
            "failMsg": error_message,
        }
    });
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_to_video_sends_prompt_and_parameters() {
        let body = build_body(
            DashscopeRequestShape::HappywanTextToVideo,
            "happywan-prime",
            &json!({
                "prompt": "a cat runs across a moonlit roof",
                "resolution": "720p",
                "aspect_ratio": "16:9",
                "duration": "8",
                "audio": "false",
            }),
        )
        .unwrap();
        assert_eq!(
            body,
            json!({
                "model": "happywan-prime",
                "input": {"prompt": "a cat runs across a moonlit roof"},
                "parameters": {
                    "resolution": "720P",
                    "ratio": "16:9",
                    "duration": 8,
                    "audio": false,
                },
            }),
            "the variant path is the body model, resolution is upper-cased, aspect_ratio maps to ratio, and string numbers / booleans are coerced"
        );
    }

    #[test]
    fn duration_defaults_to_five_seconds() {
        let body = build_body(
            DashscopeRequestShape::HappywanTextToVideo,
            "happywan",
            &json!({"prompt": "waves"}),
        )
        .unwrap();
        assert_eq!(
            body["parameters"]["duration"], 5,
            "an omitted duration must be sent as 5, never left to the upstream's model-picked default"
        );
        assert!(
            body["input"].get("media").is_none(),
            "text-to-video must not send a media array"
        );
    }

    #[test]
    fn text_to_video_requires_a_prompt() {
        let err = build_body(
            DashscopeRequestShape::HappywanTextToVideo,
            "happywan",
            &json!({"prompt": "  "}),
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("requires a prompt"),
            "a blank prompt must be rejected before submit: {err}"
        );
    }

    #[test]
    fn image_to_video_sends_first_and_last_frames() {
        let body = build_body(
            DashscopeRequestShape::HappywanImageToVideo,
            "happywan",
            &json!({
                "image_urls": ["https://x/first.png"],
                "last_frame_url": "https://x/last.png",
            }),
        )
        .unwrap();
        assert_eq!(
            body["input"]["media"],
            json!([
                {"type": "first_frame", "url": "https://x/first.png"},
                {"type": "last_frame", "url": "https://x/last.png"},
            ]),
            "image_urls[0] is the first frame and last_frame_url the last"
        );
        assert!(
            body["input"].get("prompt").is_none(),
            "the prompt is optional for image-to-video"
        );
    }

    #[test]
    fn image_to_video_accepts_a_last_frame_alone_and_rejects_no_frame() {
        let body = build_body(
            DashscopeRequestShape::HappywanImageToVideo,
            "happywan",
            &json!({"prompt": "zoom out", "end_image": "https://x/end.png"}),
        )
        .unwrap();
        assert_eq!(
            body["input"]["media"],
            json!([{"type": "last_frame", "url": "https://x/end.png"}]),
            "a last frame alone is a valid image-to-video request"
        );
        let err = build_body(
            DashscopeRequestShape::HappywanImageToVideo,
            "happywan",
            &json!({"prompt": "zoom out"}),
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("first frame"),
            "image-to-video without any frame must be rejected: {err}"
        );
    }

    #[test]
    fn reference_to_video_lists_every_reference_in_order() {
        let body = build_body(
            DashscopeRequestShape::HappywanReferenceToVideo,
            "happywan",
            &json!({
                "prompt": "图1 walks into 视频1 while 音频1 plays",
                "image_urls": ["https://x/a.png", "https://x/b.png"],
                "video_urls": ["https://x/v.mp4"],
                "audio_urls": "https://x/s.mp3",
                "reference_task_type": "reference",
                "ratio": "9:16",
            }),
        )
        .unwrap();
        assert_eq!(
            body["input"]["media"],
            json!([
                {"type": "reference_image", "url": "https://x/a.png"},
                {"type": "reference_image", "url": "https://x/b.png"},
                {"type": "reference_video", "url": "https://x/v.mp4"},
                {"type": "reference_audio", "url": "https://x/s.mp3"},
            ]),
            "images, videos and audio are forwarded as typed references, each type in its own order"
        );
        assert_eq!(
            body["parameters"]["reference_task_type"], "reference",
            "reference_task_type is forwarded for reference-to-video"
        );
        assert_eq!(body["parameters"]["ratio"], "9:16");
    }

    #[test]
    fn reference_to_video_requires_a_reference() {
        let err = build_body(
            DashscopeRequestShape::HappywanReferenceToVideo,
            "happywan",
            &json!({"prompt": "x"}),
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("at least one of"),
            "reference-to-video without media must be rejected: {err}"
        );
    }

    #[test]
    fn internal_fields_never_reach_the_upstream() {
        let body = build_body(
            DashscopeRequestShape::HappywanImageToVideo,
            "happywan",
            &json!({
                "image_urls": ["https://x/f.png"],
                "input_video_seconds": 12,
                "reference_task_type": "edit",
                "seed": 7,
            }),
        )
        .unwrap();
        let params = body["parameters"].as_object().unwrap();
        assert!(
            !params.contains_key("input_video_seconds") && !params.contains_key("seed"),
            "only documented parameters are forwarded: {body}"
        );
        assert!(
            !params.contains_key("reference_task_type"),
            "reference_task_type is a reference-to-video option only: {body}"
        );
    }

    #[test]
    fn submit_success_returns_the_task_id() {
        let raw =
            r#"{"output":{"task_status":"PENDING","task_id":"0385dc79"},"request_id":"4909100c"}"#;
        assert_eq!(parse_submit(200, raw), Ok("0385dc79".to_string()));
    }

    #[test]
    fn submit_rejection_reads_as_code_and_message() {
        let raw = r#"{"code":"Arrearage","message":"Access denied, please make sure your account is in good standing.","request_id":"r1"}"#;
        let err = parse_submit(400, raw).unwrap_err();
        assert!(
            err.contains("Arrearage: Access denied"),
            "RouterBase recognizes an overdue account by `Arrearage: Access denied`: {err}"
        );
        assert!(
            err.ends_with("[request_id: r1]"),
            "the upstream request id is kept for support: {err}"
        );
        let err = parse_submit(
            401,
            r#"{"code":"InvalidApiKey","message":"Invalid API-key provided."}"#,
        )
        .unwrap_err();
        assert!(
            err.contains("InvalidApiKey: Invalid API-key provided."),
            "{err}"
        );
    }

    #[test]
    fn submit_without_task_id_is_an_error() {
        assert!(
            parse_submit(200, r#"{"output":{}}"#).is_err(),
            "a 2xx without a task id must not be treated as accepted"
        );
        assert!(
            parse_submit(200, r#"{"code":"InvalidParameter","message":"bad ratio"}"#)
                .unwrap_err()
                .contains("InvalidParameter: bad ratio"),
            "a 2xx error envelope is a rejection"
        );
        assert!(parse_submit(502, "<html>bad gateway</html>").is_err());
    }

    #[test]
    fn poll_classifies_running_success_failure_and_unknown() {
        assert_eq!(
            classify_poll(&json!({"output": {"task_id": "t", "task_status": "RUNNING"}})),
            PollOutcome::Pending
        );
        assert_eq!(
            classify_poll(&json!({"output": {"task_id": "t", "task_status": "PENDING"}})),
            PollOutcome::Pending
        );
        let done = classify_poll(&json!({
            "output": {"task_id": "t", "task_status": "SUCCEEDED", "video_url": "https://r/v.mp4"},
            "usage": {"duration": 15.0, "input_video_duration": 10.0, "output_video_duration": 5.0,
                       "video_count": 1, "SR": 720},
        }));
        assert_eq!(
            done,
            PollOutcome::Done(TaskOutput {
                urls: vec!["https://r/v.mp4".to_string()],
                usage: Some(json!({"input_seconds": 10.0, "output_seconds": 5.0, "seconds": 15.0})),
            }),
            "success carries the video URL and the billed input / output / total seconds"
        );
        assert_eq!(
            classify_poll(
                &json!({"output": {"task_status": "FAILED", "code": "DataInspectionFailed",
                                             "message": "Input data may contain inappropriate content."}})
            ),
            PollOutcome::Failed(
                "DataInspectionFailed: Input data may contain inappropriate content.".to_string()
            ),
            "a failure reads as `<code>: <message>`"
        );
        assert!(
            matches!(
                classify_poll(&json!({"output": {"task_status": "UNKNOWN"}})),
                PollOutcome::Unknown(_)
            ),
            "UNKNOWN is terminal only after the grace period"
        );
    }

    #[test]
    fn success_callback_carries_usage_in_both_places() {
        let usage = json!({"input_seconds": 0.0, "output_seconds": 5.041, "seconds": 5.041});
        let body =
            media_callback_success_body("t1", &["https://r/v.mp4".to_string()], Some(&usage));
        assert_eq!(body["state"], "success");
        assert_eq!(body["resultUrls"], json!(["https://r/v.mp4"]));
        assert_eq!(body["usage"], usage, "usage rides at the top level");
        assert_eq!(body["data"]["usage"], usage, "and under `data`");
    }

    #[test]
    fn urls_follow_the_workspace_host() {
        let base = "https://ws-123.ap-southeast-1.maas.aliyuncs.com";
        assert_eq!(
            create_url(base).unwrap().as_str(),
            "https://ws-123.ap-southeast-1.maas.aliyuncs.com/api/v1/services/aigc/video-generation/video-synthesis"
        );
        assert_eq!(
            task_url(base, "t9"),
            "https://ws-123.ap-southeast-1.maas.aliyuncs.com/api/v1/tasks/t9"
        );
    }

    #[test]
    fn the_env_host_overrides_the_rendered_one() {
        assert_eq!(
            resolve_base(None, Some("https://dashscope.aliyuncs.com/")).as_deref(),
            Some("https://dashscope.aliyuncs.com"),
            "the rendered region host is used when no override is set"
        );
        assert_eq!(
            resolve_base(
                Some("https://ws-1.cn-beijing.maas.aliyuncs.com"),
                Some("https://dashscope.aliyuncs.com")
            )
            .as_deref(),
            Some("https://ws-1.cn-beijing.maas.aliyuncs.com"),
            "a workspace host in the env wins"
        );
        assert_eq!(resolve_base(None, Some("  ")), None, "blank is no host");
        assert_eq!(resolve_base(None, None), None);
    }

    #[test]
    fn a_variant_names_its_own_key() {
        let proxy: DashscopeMediaProxyConfig = serde_json::from_value(json!({
            "path": "happywan",
            "api_base": "https://api.novita.ai/v3/aliyun-cn",
            "api_key_env": "NOVITA_API_KEY",
            "async_submission": true,
            "request_shape": "happywan_text_to_video",
        }))
        .unwrap();
        assert_eq!(proxy.api_key_env.as_deref(), Some("NOVITA_API_KEY"));
        assert_eq!(
            api_base(proxy.api_base.as_deref(), "NOVITA_API_KEY").unwrap(),
            "https://api.novita.ai/v3/aliyun-cn",
            "a reseller variant keeps its own host"
        );
        assert_eq!(
            task_url("https://api.novita.ai/v3/aliyun-cn", "t1"),
            "https://api.novita.ai/v3/aliyun-cn/api/v1/tasks/t1",
            "the task is polled on the same pass-through"
        );
    }

    #[test]
    fn request_shapes_parse_from_the_rendered_config() {
        for (name, shape) in [
            (
                "happywan_text_to_video",
                DashscopeRequestShape::HappywanTextToVideo,
            ),
            (
                "happywan_image_to_video",
                DashscopeRequestShape::HappywanImageToVideo,
            ),
            (
                "happywan_reference_to_video",
                DashscopeRequestShape::HappywanReferenceToVideo,
            ),
        ] {
            let proxy: DashscopeMediaProxyConfig = serde_json::from_value(json!({
                "path": "happywan",
                "api_base": "https://dashscope.aliyuncs.com",
                "async_submission": true,
                "request_shape": name,
            }))
            .unwrap();
            assert_eq!(proxy.request_shape, shape, "{name} must deserialize");
            assert!(proxy.async_submission);
            assert_eq!(
                proxy.api_base.as_deref(),
                Some("https://dashscope.aliyuncs.com")
            );
        }
    }
}
