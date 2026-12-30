//! Sand AI MAGI-2, ByteDance Seedance 2.x and PixVerse V7 video through
//! xiaosuai (Cloudsway / FUMO Lab).
//!
//! PixVerse shapes (`pixverse_*`) use PixVerse's own API; see `pixverse`.
//!
//! Seedance shapes (`seedance2_*`) use the host's Ark-compatible v3 tasks API,
//! `POST {base}/api/v3/contents/generations/tasks` and `GET .../{id}`, with
//! the same body as Ark and Routerone (`routerone::build_body`) and the
//! upstream model in `proxy.path` (`seedance-2.5`, `seedance-2.0`,
//! `seedance-2.0-fast`). It relays Volcengine Ark. Only a refused submission
//! is an error, so the function's next upstream takes the request; see
//! `routerone::submit_seedance_task`.
//!
//! MAGI-2:
//!
//! `proxy.provider = "xiaosuai"` media variants speak the reseller's V0 task
//! protocol:
//!
//! - Submit: `POST {base}/api/v0/tasks` with `{model, operate: "video.generate",
//!   parameters: {model, content[], duration, ratio, resolution, ...}}`;
//!   answers `{task_id, status: "submitted"}`.
//! - Poll: `GET {base}/api/v0/tasks/{task_id}` until `status` is `completed`
//!   or `failed`. Success carries `raw_response.content.video_url` and
//!   `raw_response.duration` (the rendered seconds).
//!
//! `{base}` is the variant's `api_base` (default
//! `https://model-api-m2.xiaosuai.com`), and the key is read from the env var
//! named by `api_key_env` (default `XIAOSU_API_KEY`). The task is polled in
//! the background and reported to RouterBase's media callback; the success
//! callback carries the rendered seconds as `usage.{output_seconds, seconds}`.
//!
//! Request shapes (the variant's `proxy.path` is the upstream model, `magi-2`):
//! - `magi_text_to_video`: `prompt` only (every shape requires one).
//! - `magi_image_to_video`: a `first_frame` (`image_urls[0]` or `image`) and/or
//!   a `last_frame` (`last_frame_url`, `end_image` or `last_image`).
//! - `magi_reference_to_video`: `reference_image` per `image_urls`,
//!   `reference_video` per `video_urls`, `reference_audio` per `audio_urls`.
//!
//! MAGI-2.5 (`magi_ark_*` shapes, model `magi-2.5`) takes the same content and
//! options, but the V0 API does not serve it. It uses the host's relay of Sand
//! AI's Ark-compatible API, `POST {base}/compatible/ark/api/v3/contents/
//! generations/tasks` and `GET .../{id}`: the V0 `parameters` object is the
//! whole body, the answer is `{id}`, and a finished task carries
//! `content.video_url` and the billed seconds as
//! `usage.details.{input_video_duration, output_video_duration}`. Its success
//! callback adds `usage.input_seconds`: input video is billed too.
//!
//! MAGI renders 1080p only, so `resolution` is always `1080p`. Every request
//! carries an explicit `duration` (default 5 s) and `ratio` (default `16:9`):
//! the upstream requires both, and a model-picked length would not match the
//! hold sized for the requested one.

use schemars::JsonSchema;
use secrecy::{ExposeSecret, SecretString};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::sync::Arc;
use std::time::Duration;
use tokio::time::Instant;
use url::Url;

use crate::endpoints::inference::InferenceCredentials;
use crate::error::{Error, ErrorDetails};
use crate::http::TensorzeroHttpClient;
use crate::providers::routerone::{self, RouteroneRequestShape};
use crate::utils::spawn_ignoring_shutdown;

mod pixverse;

const PROVIDER_NAME: &str = "xiaosuai";
const PROVIDER_TYPE: &str = "xiaosuai";
const API_KEY_ENV: &str = "XIAOSU_API_KEY";
const DEFAULT_API_BASE: &str = "https://model-api-m2.xiaosuai.com";
const TASKS_PATH: &str = "api/v0/tasks";
/// Seedance is served on the same host through an Ark-compatible v3 tasks API
/// (`POST` to create, `GET {path}/{id}` to read), relaying Volcengine Ark.
const SEEDANCE_TASKS_PATH: &str = "api/v3/contents/generations/tasks";
/// MAGI-2.5 on the host's relay of Sand AI's Ark-compatible API.
const MAGI_ARK_TASKS_PATH: &str = "compatible/ark/api/v3/contents/generations/tasks";
/// Wall-clock budget for a Seedance task once accepted. Kept inside
/// RouterBase's 70-minute claim on the generation, like Ark's.
const SEEDANCE_TASK_TIMEOUT: Duration = Duration::from_secs(50 * 60);
/// Bounds one HTTP round-trip (the submit), not the whole render.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(180);
/// Bounds one status read.
const POLL_REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
/// Wall-clock budget for a task to reach a terminal state. RouterBase does not
/// retry a submit, so this is the only budget.
const ASYNC_TASK_TIMEOUT: Duration = Duration::from_secs(3600);
/// The status API allows 10 reads per second per account; a 4 s 1080p render
/// takes about a minute.
const POLL_INTERVAL: Duration = if cfg!(test) {
    Duration::from_millis(20)
} else {
    Duration::from_secs(10)
};
/// How long status reads may fail in a row before the task is given up. A read
/// failing does not mean the upstream stopped rendering (or billing).
const POLL_ERROR_WINDOW: Duration = Duration::from_secs(15 * 60);
/// Attempts to deliver the success callback, `CALLBACK_RETRY_DELAY` x attempt
/// apart. RouterBase's callback handler is idempotent.
const CALLBACK_ATTEMPTS: u32 = 4;
const CALLBACK_RETRY_DELAY: Duration = Duration::from_secs(10);
/// Output length sent when the caller names none (seconds; MAGI-2 takes 4-30).
const DEFAULT_DURATION: i64 = 5;
const DEFAULT_RATIO: &str = "16:9";
const RESOLUTION: &str = "1080p";

pub struct XiaosuaiProvider;

#[cfg_attr(feature = "ts-bindings", derive(ts_rs::TS))]
#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[cfg_attr(feature = "ts-bindings", ts(export))]
pub struct XiaosuaiMediaProxyConfig {
    /// The upstream model id (`magi-2`, `magi-2.5`, `seedance-2.5`,
    /// `pixverse-v7`).
    pub path: Arc<str>,
    /// The upstream host (default `https://model-api-m2.xiaosuai.com`).
    #[serde(default)]
    pub api_base: Option<String>,
    /// The env var holding this variant's key (default `XIAOSU_API_KEY`).
    #[serde(default)]
    pub api_key_env: Option<String>,
    /// Return the task id as soon as the upstream accepts the task and poll in
    /// the background. Without it the inference call blocks until the video is
    /// done.
    #[serde(default)]
    pub async_submission: bool,
    pub request_shape: XiaosuaiRequestShape,
}

#[cfg_attr(feature = "ts-bindings", derive(ts_rs::TS))]
#[derive(Clone, Copy, Debug, Deserialize, JsonSchema, PartialEq, Serialize)]
#[cfg_attr(feature = "ts-bindings", ts(export))]
#[serde(rename_all = "snake_case")]
pub enum XiaosuaiRequestShape {
    /// MAGI-2 text-to-video: a text item only.
    MagiTextToVideo,
    /// MAGI-2 image-to-video: a `first_frame` and/or a `last_frame` image.
    MagiImageToVideo,
    /// MAGI-2 reference-to-video: reference images / videos / audio.
    MagiReferenceToVideo,
    /// MAGI-2.5 text-to-video on the Ark-compatible API.
    MagiArkTextToVideo,
    /// MAGI-2.5 image-to-video: a first frame, optionally with a last one.
    MagiArkImageToVideo,
    /// MAGI-2.5 reference-to-video (reference images / videos / audio).
    MagiArkReferenceToVideo,
    /// Seedance 2.x text-to-video on the Ark-compatible v3 tasks API.
    Seedance2TextToVideo,
    /// Seedance 2.x image-to-video (first / last frame).
    Seedance2ImageToVideo,
    /// Seedance 2.x reference-to-video (reference images / videos / audio).
    Seedance2ReferenceToVideo,
    /// PixVerse text-to-video.
    PixverseTextToVideo,
    /// PixVerse image-to-video: one image.
    PixverseImageToVideo,
    /// PixVerse reference-to-video (Fusion): reference images / videos / audio.
    PixverseReferenceToVideo,
}

/// Which media a MAGI request carries.
#[derive(Clone, Copy, Debug, PartialEq)]
enum MagiMode {
    Text,
    Image,
    Reference,
}

/// The two task APIs that serve MAGI, which wrap the same parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
enum MagiApi {
    /// The reseller's V0 protocol: MAGI-2 only.
    V0,
    /// Sand AI's Ark-compatible API: MAGI-2.5.
    Ark,
}

impl XiaosuaiRequestShape {
    /// The MAGI API and mode these shapes use; `None` for the others.
    fn magi(self) -> Option<(MagiApi, MagiMode)> {
        match self {
            Self::MagiTextToVideo => Some((MagiApi::V0, MagiMode::Text)),
            Self::MagiImageToVideo => Some((MagiApi::V0, MagiMode::Image)),
            Self::MagiReferenceToVideo => Some((MagiApi::V0, MagiMode::Reference)),
            Self::MagiArkTextToVideo => Some((MagiApi::Ark, MagiMode::Text)),
            Self::MagiArkImageToVideo => Some((MagiApi::Ark, MagiMode::Image)),
            Self::MagiArkReferenceToVideo => Some((MagiApi::Ark, MagiMode::Reference)),
            _ => None,
        }
    }

    /// The PixVerse endpoint these shapes call; `None` for the others.
    fn pixverse(self) -> Option<pixverse::Mode> {
        match self {
            Self::PixverseTextToVideo => Some(pixverse::Mode::Text),
            Self::PixverseImageToVideo => Some(pixverse::Mode::Image),
            Self::PixverseReferenceToVideo => Some(pixverse::Mode::Reference),
            _ => None,
        }
    }

    /// The Seedance body these shapes send; `None` for the others.
    fn seedance(self) -> Option<RouteroneRequestShape> {
        match self {
            Self::Seedance2TextToVideo => Some(RouteroneRequestShape::Seedance2TextToVideo),
            Self::Seedance2ImageToVideo => Some(RouteroneRequestShape::Seedance2ImageToVideo),
            Self::Seedance2ReferenceToVideo => {
                Some(RouteroneRequestShape::Seedance2ReferenceToVideo)
            }
            Self::MagiTextToVideo
            | Self::MagiImageToVideo
            | Self::MagiReferenceToVideo
            | Self::MagiArkTextToVideo
            | Self::MagiArkImageToVideo
            | Self::MagiArkReferenceToVideo
            | Self::PixverseTextToVideo
            | Self::PixverseImageToVideo
            | Self::PixverseReferenceToVideo => None,
        }
    }
}

impl XiaosuaiProvider {
    pub async fn infer_media_proxy(
        proxy: &XiaosuaiMediaProxyConfig,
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
        let base = api_base(proxy.api_base.as_deref());
        if let Some(shape) = proxy.request_shape.seedance() {
            let body = routerone::build_body(&shape, &proxy.path, input)?;
            return routerone::submit_seedance_task(
                PROVIDER_NAME,
                PROVIDER_TYPE,
                seedance_tasks_url(&base),
                api_key.expose_secret().to_string(),
                http_client,
                callback_url,
                &body,
                SEEDANCE_TASK_TIMEOUT,
                proxy.async_submission,
            )
            .await;
        }
        if let Some(mode) = proxy.request_shape.pixverse() {
            let (task_id, poll_url) =
                pixverse::submit(mode, &proxy.path, input, &base, &api_key, http_client).await?;
            return Ok(follow_task(
                proxy.async_submission,
                http_client,
                &api_key,
                poll_url,
                callback_url,
                task_id,
                pixverse::classify_poll,
            )
            .await);
        }
        let (api, mode) = proxy
            .request_shape
            .magi()
            .ok_or_else(|| invalid("unsupported xiaosuai request shape"))?;
        let body = build_body(api, mode, &proxy.path, input)?;
        let raw_request = serde_json::to_string(&body).unwrap_or_default();

        let response = http_client
            .post(create_url(&base, api)?)
            .bearer_auth(api_key.expose_secret())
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
        let task_id = parse_submit(status.as_u16(), &raw, api).map_err(|message| {
            Error::new(ErrorDetails::InferenceServer {
                message,
                provider_type: PROVIDER_TYPE.to_string(),
                raw_request: Some(raw_request.clone()),
                raw_response: Some(raw.clone()),
            })
        })?;

        let poll_url = task_url(&base, &task_id, api);
        Ok(follow_task(
            proxy.async_submission,
            http_client,
            &api_key,
            poll_url,
            callback_url,
            task_id,
            match api {
                MagiApi::V0 => classify_poll,
                MagiApi::Ark => classify_ark_poll,
            },
        )
        .await)
    }
}

/// See an accepted task through to its callback: in the background when the
/// submission is async, else before returning. Returns the task id.
async fn follow_task(
    async_submission: bool,
    http_client: &TensorzeroHttpClient,
    api_key: &SecretString,
    poll_url: String,
    callback_url: &str,
    task_id: String,
    classify: fn(&Value) -> PollOutcome,
) -> String {
    let http_client = http_client.clone();
    let api_key = api_key.expose_secret().to_string();
    let callback_url = callback_url.to_string();
    let id = task_id.clone();
    let finish = async move {
        finish_task(
            &http_client,
            &api_key,
            &poll_url,
            &callback_url,
            &id,
            classify,
        )
        .await;
    };
    if async_submission {
        spawn_ignoring_shutdown(finish);
    } else {
        finish.await;
    }
    task_id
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

fn api_base(configured: Option<&str>) -> String {
    configured
        .map(|s| s.trim().trim_end_matches('/'))
        .filter(|s| !s.is_empty())
        .unwrap_or(DEFAULT_API_BASE)
        .to_string()
}

impl MagiApi {
    fn tasks_path(self) -> &'static str {
        match self {
            Self::V0 => TASKS_PATH,
            Self::Ark => MAGI_ARK_TASKS_PATH,
        }
    }

    /// The field of a create answer that holds the task id.
    fn task_id_field(self) -> &'static str {
        match self {
            Self::V0 => "task_id",
            Self::Ark => "id",
        }
    }
}

fn create_url(base: &str, api: MagiApi) -> Result<Url, Error> {
    let path = api.tasks_path();
    format!("{base}/{path}").parse::<Url>().map_err(|e| {
        Error::new(ErrorDetails::InvalidBaseUrl {
            message: format!("Failed to construct the {PROVIDER_NAME} URL: {e}"),
        })
    })
}

fn task_url(base: &str, task_id: &str, api: MagiApi) -> String {
    format!("{base}/{}/{task_id}", api.tasks_path())
}

/// Seedance's create endpoint; a task is read at `{this}/{id}`.
fn seedance_tasks_url(base: &str) -> String {
    format!("{base}/{SEEDANCE_TASKS_PATH}")
}

/// The image-to-video end frame, under any of the names RouterBase schemas
/// use for it.
fn last_frame(input: &Value) -> Option<&str> {
    ["last_frame_url", "end_image", "last_image"]
        .iter()
        .find_map(|k| str_field(input, k))
}

/// One media content item, Ark style: `{type: "<kind>_url", "<kind>_url":
/// {url}, role}`.
fn media_item(kind: &str, url: &str, role: &str) -> Value {
    let field = format!("{kind}_url");
    let mut item = Map::new();
    item.insert("type".into(), json!(field));
    item.insert(field, json!({ "url": url }));
    item.insert("role".into(), json!(role));
    Value::Object(item)
}

/// Build the create-task body. Only documented fields are forwarded; the body
/// is built from known keys, so RouterBase-internal fields never leak upstream.
fn build_body(api: MagiApi, mode: MagiMode, model: &str, input: &Value) -> Result<Value, Error> {
    // MAGI takes exactly one non-blank text item, for every task.
    let prompt = str_field(input, "prompt").ok_or_else(|| invalid("MAGI requires a prompt"))?;
    let mut content: Vec<Value> = vec![json!({ "type": "text", "text": prompt })];
    match mode {
        MagiMode::Text => {}
        MagiMode::Image => {
            let first = url_list(input, "image_urls")
                .into_iter()
                .next()
                .or_else(|| str_field(input, "image"));
            let last = last_frame(input);
            if first.is_none() && api == MagiApi::Ark {
                return Err(invalid(
                    "MAGI-2.5 image-to-video requires a first frame (`image_urls`)",
                ));
            }
            if first.is_none() && last.is_none() {
                return Err(invalid(
                    "MAGI image-to-video requires a first frame (`image_urls`) or a last frame (`last_frame_url`)",
                ));
            }
            if let Some(first) = first {
                content.push(media_item("image", first, "first_frame"));
            }
            if let Some(last) = last {
                content.push(media_item("image", last, "last_frame"));
            }
        }
        MagiMode::Reference => {
            let before = content.len();
            for (field, kind, role) in [
                ("image_urls", "image", "reference_image"),
                ("video_urls", "video", "reference_video"),
                ("audio_urls", "audio", "reference_audio"),
            ] {
                for url in url_list(input, field) {
                    content.push(media_item(kind, url, role));
                }
            }
            if content.len() == before {
                return Err(invalid(
                    "MAGI reference-to-video requires at least one of `image_urls`, `video_urls` or `audio_urls`",
                ));
            }
        }
    }

    let mut parameters = Map::new();
    parameters.insert("model".into(), json!(model));
    parameters.insert("content".into(), Value::Array(content));
    parameters.insert(
        "duration".into(),
        json!(int_field(input, "duration").unwrap_or(DEFAULT_DURATION)),
    );
    parameters.insert(
        "ratio".into(),
        json!(
            str_field(input, "ratio")
                .or_else(|| str_field(input, "aspect_ratio"))
                .unwrap_or(DEFAULT_RATIO)
        ),
    );
    parameters.insert("resolution".into(), json!(RESOLUTION));
    if let Some(seed) = int_field(input, "seed").filter(|s| *s >= 0) {
        parameters.insert("seed".into(), json!(seed));
    }
    for (key, aliases) in [
        ("generate_audio", &["generate_audio", "audio"][..]),
        ("enhance_prompt", &["enhance_prompt"][..]),
        ("watermark", &["watermark"][..]),
    ] {
        if let Some(v) = aliases.iter().find_map(|k| bool_field(input, k)) {
            parameters.insert(key.into(), json!(v));
        }
    }

    Ok(match api {
        MagiApi::V0 => json!({
            "model": model,
            "operate": "video.generate",
            "parameters": parameters,
        }),
        MagiApi::Ark => Value::Object(parameters),
    })
}

/// The upstream's rejection text, `<code>: <message>` (plus the request id).
/// The envelope is `{error: {code, message, type}, request_id}`.
fn rejection_text(raw: Option<&Value>) -> String {
    let err = raw.and_then(|v| v.get("error"));
    let code = err
        .and_then(|e| e.get("code"))
        .and_then(Value::as_str)
        .filter(|c| !c.is_empty());
    let message = err
        .and_then(|e| e.get("message"))
        .and_then(Value::as_str)
        .or_else(|| err.and_then(Value::as_str))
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
fn parse_submit(status: u16, raw: &str, api: MagiApi) -> Result<String, String> {
    let json: Option<Value> = serde_json::from_str(raw).ok();
    if !(200..300).contains(&status) {
        return Err(format!(
            "{PROVIDER_NAME} returned {status}: {}",
            rejection_text(json.as_ref())
        ));
    }
    let task_id = json
        .as_ref()
        .and_then(|v| v.get(api.task_id_field()))
        .and_then(Value::as_str)
        .filter(|id| !id.is_empty());
    match task_id {
        Some(id) => Ok(id.to_string()),
        None if json.as_ref().and_then(|v| v.get("error")).is_some() => Err(format!(
            "{PROVIDER_NAME} rejected the request: {}",
            rejection_text(json.as_ref())
        )),
        None => Err(format!(
            "{PROVIDER_NAME} submit response is missing the task id"
        )),
    }
}

/// A seconds figure sent as a number or a decimal string.
fn seconds(v: Option<&Value>) -> Option<f64> {
    let s = match v? {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.trim().parse::<f64>().ok(),
        _ => None,
    }?;
    (s.is_finite() && s > 0.0).then_some(s)
}

/// A finished task: the video URL(s) and the rendered seconds.
#[derive(Debug, Default, PartialEq)]
struct TaskOutput {
    urls: Vec<String>,
    usage: Option<Value>,
}

#[derive(Debug, PartialEq)]
enum PollOutcome {
    Done(TaskOutput),
    Failed(String),
    Pending,
}

/// A failure reason, as `<code>: <message>` when both are present. The
/// upstream's own `raw_response.error` wins: the outer `error` wraps it in
/// reseller plumbing (`provider submit: API_AUTH_FAILED: ...`).
fn failure_reason(body: &Value) -> String {
    let err = body
        .pointer("/raw_response/error")
        .filter(|e| !e.is_null())
        .or_else(|| body.get("error").filter(|e| !e.is_null()));
    match err {
        Some(Value::String(s)) if !s.trim().is_empty() => s.trim().to_string(),
        Some(e) => {
            let code = e
                .get("code")
                .and_then(Value::as_str)
                .filter(|c| !c.is_empty());
            let message = e
                .get("message")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|m| !m.is_empty());
            match (code, message) {
                (Some(c), Some(m)) => format!("{c}: {m}"),
                (None, Some(m)) => m.to_string(),
                (Some(c), None) => format!("task failed ({c})"),
                (None, None) => "task failed".to_string(),
            }
        }
        None => "task failed".to_string(),
    }
}

/// `submitted` / `running` keep polling; `completed` is done; `failed` (and
/// any cancel / expiry spelling) is terminal.
fn classify_poll(body: &Value) -> PollOutcome {
    let status = body
        .get("status")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    match status.as_str() {
        "completed" | "succeeded" => {
            let raw = body.get("raw_response").unwrap_or(&Value::Null);
            let urls = raw
                .pointer("/content/video_url")
                .and_then(Value::as_str)
                .filter(|u| !u.is_empty())
                .map(|u| vec![u.to_string()])
                .unwrap_or_default();
            let usage =
                seconds(raw.get("duration")).map(|s| json!({ "output_seconds": s, "seconds": s }));
            PollOutcome::Done(TaskOutput { urls, usage })
        }
        "failed" | "canceled" | "cancelled" | "expired" => {
            PollOutcome::Failed(failure_reason(body))
        }
        _ => PollOutcome::Pending,
    }
}

/// The Ark-compatible answer: `queued` / `running` keep polling. The billed
/// seconds come from `usage.details`, which leaves the input length out when
/// the clips were not billed: that is a zero here, or RouterBase would charge
/// the length it measured. Without `details` the input stays unreported.
fn classify_ark_poll(body: &Value) -> PollOutcome {
    let status = body
        .get("status")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    match status.as_str() {
        "succeeded" => {
            let urls = body
                .pointer("/content/video_url")
                .and_then(Value::as_str)
                .filter(|u| !u.is_empty())
                .map(|u| vec![u.to_string()])
                .unwrap_or_default();
            let details = body.pointer("/usage/details").filter(|d| d.is_object());
            let output = seconds(details.and_then(|d| d.get("output_video_duration")))
                .or_else(|| seconds(body.get("duration")));
            let input = details.and_then(|d| match d.get("input_video_duration") {
                None | Some(Value::Null) => Some(0.0),
                Some(s) => s.as_f64().filter(|s| s.is_finite() && *s >= 0.0),
            });
            let usage = output.map(|output| {
                let mut usage = json!({
                    "output_seconds": output,
                    "seconds": output + input.unwrap_or(0.0),
                });
                if let Some(input) = input {
                    usage["input_seconds"] = json!(input);
                }
                usage
            });
            PollOutcome::Done(TaskOutput { urls, usage })
        }
        "failed" | "canceled" | "cancelled" | "expired" => {
            PollOutcome::Failed(failure_reason(body))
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
    classify: fn(&Value) -> PollOutcome,
) {
    match poll_until_done(http_client, api_key, poll_url, task_id, classify).await {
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
    classify: fn(&Value) -> PollOutcome,
) -> Result<TaskOutput, String> {
    let deadline = Instant::now() + ASYNC_TASK_TIMEOUT;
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
                match classify(&body) {
                    PollOutcome::Done(output) => return Ok(output),
                    PollOutcome::Failed(reason) => return Err(reason),
                    PollOutcome::Pending => {}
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
    // PixVerse reports a failed read inside an HTTP 200 too.
    if let Some(error) = body.as_ref().and_then(pixverse::envelope_error) {
        return Err(format!("HTTP {status}: {error}"));
    }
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
    fn text_to_video_sends_the_v0_task_body() {
        let body = build_body(
            MagiApi::V0,
            MagiMode::Text,
            "magi-2",
            &json!({
                "prompt": "a red kite over a windy beach",
                "aspect_ratio": "9:16",
                "duration": "8",
                "generate_audio": "false",
                "seed": 42,
                "resolution": "720p",
            }),
        )
        .unwrap();
        assert_eq!(
            body,
            json!({
                "model": "magi-2",
                "operate": "video.generate",
                "parameters": {
                    "model": "magi-2",
                    "content": [{"type": "text", "text": "a red kite over a windy beach"}],
                    "duration": 8,
                    "ratio": "9:16",
                    "resolution": "1080p",
                    "seed": 42,
                    "generate_audio": false,
                },
            }),
            "the model goes at both levels, aspect_ratio maps to ratio, string numbers / booleans are coerced, and resolution is always 1080p"
        );
    }

    #[test]
    fn duration_and_ratio_always_go_upstream() {
        let body = build_body(
            MagiApi::V0,
            MagiMode::Text,
            "magi-2",
            &json!({"prompt": "waves"}),
        )
        .unwrap();
        assert_eq!(
            body["parameters"]["duration"], 5,
            "an omitted duration is sent as 5, never left to the model"
        );
        assert_eq!(
            body["parameters"]["ratio"], "16:9",
            "the upstream requires a ratio"
        );
    }

    #[test]
    fn text_to_video_requires_a_prompt() {
        let err = build_body(
            MagiApi::V0,
            MagiMode::Text,
            "magi-2",
            &json!({"prompt": " "}),
        )
        .unwrap_err();
        assert!(err.to_string().contains("requires a prompt"), "{err}");
    }

    #[test]
    fn image_to_video_sends_first_and_last_frames_with_roles() {
        let body = build_body(
            MagiApi::V0,
            MagiMode::Image,
            "magi-2",
            &json!({
                "prompt": "zoom in",
                "image_urls": ["https://x/first.png"],
                "last_frame_url": "https://x/last.png",
            }),
        )
        .unwrap();
        assert_eq!(
            body["parameters"]["content"],
            json!([
                {"type": "text", "text": "zoom in"},
                {"type": "image_url", "image_url": {"url": "https://x/first.png"}, "role": "first_frame"},
                {"type": "image_url", "image_url": {"url": "https://x/last.png"}, "role": "last_frame"},
            ]),
            "frames are image_url items with first_frame / last_frame roles"
        );
        let err = build_body(
            MagiApi::V0,
            MagiMode::Image,
            "magi-2",
            &json!({"prompt": "zoom in"}),
        )
        .unwrap_err();
        assert!(err.to_string().contains("first frame"), "{err}");
    }

    #[test]
    fn reference_to_video_lists_every_reference_after_the_prompt() {
        let body = build_body(
            MagiApi::V0,
            MagiMode::Reference,
            "magi-2",
            &json!({
                "prompt": "image 1 dances to audio 1",
                "image_urls": ["https://x/a.png"],
                "video_urls": "https://x/v.mp4",
                "audio_urls": ["https://x/s.mp3"],
            }),
        )
        .unwrap();
        assert_eq!(
            body["parameters"]["content"],
            json!([
                {"type": "text", "text": "image 1 dances to audio 1"},
                {"type": "image_url", "image_url": {"url": "https://x/a.png"}, "role": "reference_image"},
                {"type": "video_url", "video_url": {"url": "https://x/v.mp4"}, "role": "reference_video"},
                {"type": "audio_url", "audio_url": {"url": "https://x/s.mp3"}, "role": "reference_audio"},
            ]),
            "the prompt comes first, then every reference in order"
        );
        assert!(
            build_body(
                MagiApi::V0,
                MagiMode::Reference,
                "magi-2",
                &json!({"image_urls": ["https://x/a.png"]}),
            )
            .is_err(),
            "the upstream takes exactly one non-blank text item, so a missing prompt is rejected"
        );
        assert!(
            build_body(
                MagiApi::V0,
                MagiMode::Reference,
                "magi-2",
                &json!({"prompt": "x"}),
            )
            .is_err(),
            "reference-to-video without media must be rejected"
        );
    }

    #[test]
    fn internal_fields_never_reach_the_upstream() {
        let body = build_body(
            MagiApi::V0,
            MagiMode::Text,
            "magi-2",
            &json!({"prompt": "p", "input_video_seconds": 3, "draft": true, "seed": -1}),
        )
        .unwrap();
        let params = body["parameters"].as_object().unwrap();
        assert!(
            !params.contains_key("input_video_seconds")
                && !params.contains_key("draft")
                && !params.contains_key("seed"),
            "only documented fields are forwarded, and seed -1 (random) is left out: {body}"
        );
    }

    #[test]
    fn submit_parses_task_id_and_rejections() {
        assert_eq!(
            parse_submit(
                200,
                r#"{"task_id":"magi2-libtv-1a61ff44","status":"submitted"}"#,
                MagiApi::V0,
            ),
            Ok("magi2-libtv-1a61ff44".to_string())
        );
        let err = parse_submit(
            401,
            r#"{"error":{"message":"api key is error","type":"invalid_authentication","code":"401"},"request_id":"300e49e2"}"#,
            MagiApi::V0,
        )
        .unwrap_err();
        assert!(
            err.contains("401: api key is error") && err.ends_with("[request_id: 300e49e2]"),
            "a rejection reads as `<code>: <message> [request_id: ...]`: {err}"
        );
        assert!(parse_submit(200, r#"{"status":"submitted"}"#, MagiApi::V0).is_err());
        assert!(parse_submit(502, "<html>bad gateway</html>", MagiApi::V0).is_err());
    }

    #[test]
    fn poll_classifies_pending_success_and_failure() {
        for s in ["submitted", "running"] {
            assert_eq!(
                classify_poll(&json!({"task_id": "t", "status": s})),
                PollOutcome::Pending
            );
        }
        assert_eq!(
            classify_poll(&json!({
                "task_id": "t",
                "status": "completed",
                "raw_response": {"status": "succeeded", "duration": 4, "resolution": "1080p",
                                  "content": {"video_url": "https://r/v.mp4"}},
            })),
            PollOutcome::Done(TaskOutput {
                urls: vec!["https://r/v.mp4".to_string()],
                usage: Some(json!({"output_seconds": 4.0, "seconds": 4.0})),
            }),
            "success carries the video URL and the rendered seconds"
        );
        assert_eq!(
            classify_poll(&json!({"status": "failed",
                "error": {"code": "content_policy_violation", "message": "blocked"}})),
            PollOutcome::Failed("content_policy_violation: blocked".to_string())
        );
        assert_eq!(
            classify_poll(&json!({"status": "failed",
                "raw_response": {"error": {"message": "Video generation failed."}}})),
            PollOutcome::Failed("Video generation failed.".to_string()),
            "a failure under raw_response is read too"
        );
        assert_eq!(
            classify_poll(&json!({"status": "failed",
                "raw_response": {"error": {"code": "InvalidParameter", "message": "The image at the provided URL is not accessible."}},
                "error": {"code": "API_AUTH_FAILED", "message": "provider submit: API_AUTH_FAILED: The image at the provided URL is not accessible."}})),
            PollOutcome::Failed(
                "InvalidParameter: The image at the provided URL is not accessible.".to_string()
            ),
            "the upstream's own error wins over the reseller's wrapper"
        );
    }

    #[test]
    fn urls_and_config() {
        assert_eq!(api_base(None), "https://model-api-m2.xiaosuai.com");
        assert_eq!(
            api_base(Some("https://h/ ")),
            "https://h/ ".trim().trim_end_matches('/')
        );
        assert_eq!(
            create_url("https://model-api-m2.xiaosuai.com", MagiApi::V0)
                .unwrap()
                .as_str(),
            "https://model-api-m2.xiaosuai.com/api/v0/tasks"
        );
        assert_eq!(
            task_url("https://model-api-m2.xiaosuai.com", "t1", MagiApi::V0),
            "https://model-api-m2.xiaosuai.com/api/v0/tasks/t1"
        );
        for (name, shape) in [
            ("magi_text_to_video", XiaosuaiRequestShape::MagiTextToVideo),
            (
                "magi_image_to_video",
                XiaosuaiRequestShape::MagiImageToVideo,
            ),
            (
                "magi_reference_to_video",
                XiaosuaiRequestShape::MagiReferenceToVideo,
            ),
        ] {
            let proxy: XiaosuaiMediaProxyConfig = serde_json::from_value(json!({
                "path": "magi-2", "async_submission": true, "request_shape": name,
            }))
            .unwrap();
            assert_eq!(proxy.request_shape, shape, "{name} must deserialize");
        }
    }
}

#[cfg(test)]
mod seedance_tests {
    use super::*;
    use crate::providers::routerone::mock_tasks::Upstream;

    fn proxy(api_base: &str, async_submission: bool) -> XiaosuaiMediaProxyConfig {
        XiaosuaiMediaProxyConfig {
            path: "seedance-2.5".into(),
            api_base: Some(api_base.to_string()),
            api_key_env: Some("XIAOSU_SEEDANCE_TEST_KEY".to_string()),
            async_submission,
            request_shape: XiaosuaiRequestShape::Seedance2ImageToVideo,
        }
    }

    async fn submit(up: &Upstream, async_submission: bool) -> Result<String, Error> {
        let base = up.serve().await;
        let http = TensorzeroHttpClient::new_testing().unwrap();
        let mut credentials = InferenceCredentials::new();
        credentials.insert(
            "XIAOSU_SEEDANCE_TEST_KEY".to_string(),
            SecretString::from("key".to_string()),
        );
        XiaosuaiProvider::infer_media_proxy(
            &proxy(&base, async_submission),
            Some(&format!("{base}/callback")),
            &json!({
                "prompt": "the cat turns its head",
                "image_urls": ["https://example.com/cat.png"],
                "resolution": "480p",
                "duration": "5",
                "ratio": "adaptive",
            }),
            &http,
            &credentials,
        )
        .await
    }

    #[test]
    fn seedance_shapes_deserialize_and_map_to_the_seedance_body() {
        for name in [
            "seedance2_text_to_video",
            "seedance2_image_to_video",
            "seedance2_reference_to_video",
        ] {
            let proxy: XiaosuaiMediaProxyConfig = serde_json::from_value(json!({
                "path": "seedance-2.5", "async_submission": true, "request_shape": name,
            }))
            .unwrap();
            assert!(
                proxy.request_shape.seedance().is_some(),
                "{name} must take the Seedance path"
            );
        }
        assert!(
            XiaosuaiRequestShape::MagiTextToVideo.seedance().is_none(),
            "MAGI-2 stays on the V0 protocol"
        );
        assert_eq!(
            seedance_tasks_url("https://model-api-m2.xiaosuai.com"),
            "https://model-api-m2.xiaosuai.com/api/v3/contents/generations/tasks"
        );
    }

    #[test]
    fn only_magi_shapes_reach_the_magi_body_builder() {
        assert_eq!(XiaosuaiRequestShape::Seedance2TextToVideo.magi(), None);
        assert_eq!(XiaosuaiRequestShape::PixverseTextToVideo.magi(), None);
        assert_eq!(
            XiaosuaiRequestShape::MagiTextToVideo.magi(),
            Some((MagiApi::V0, MagiMode::Text)),
            "MAGI-2 stays on the V0 protocol"
        );
    }

    #[tokio::test]
    async fn a_seedance_task_sends_xiaosu_its_model_and_delivers_the_video() {
        let up = Upstream::accepting(
            "cgt-x1",
            vec![(
                200,
                json!({
                    "id": "cgt-x1",
                    "status": "succeeded",
                    "content": { "video_url": "https://files.example/v.mp4" },
                    "usage": { "completion_tokens": 48600 }
                }),
            )],
        );
        let task_id = submit(&up, false).await.expect("Xiaosu accepted the task");
        assert_eq!(task_id, "cgt-x1");
        let sent = up.submitted.lock().unwrap()[0].clone();
        assert_eq!(
            sent["model"], "seedance-2.5",
            "Xiaosu gets its own model id"
        );
        assert_eq!(sent["content"][1]["role"], "first_frame");
        assert_eq!(
            sent["content"][1]["image_url"]["url"], "https://example.com/cat.png",
            "the image goes as a plain URL"
        );
        assert_eq!(sent["resolution"], "480p");
        assert_eq!(sent["duration"], 5);
        let callbacks = up.callbacks();
        assert_eq!(callbacks[0]["state"], "success");
        assert_eq!(callbacks[0]["usage"]["completion_tokens"], 48600);
    }

    #[tokio::test]
    async fn background_submission_returns_before_the_task_finishes() {
        let up = Upstream::accepting(
            "cgt-x2",
            vec![(200, json!({ "id": "cgt-x2", "status": "running" }))],
        );
        let task_id = submit(&up, true).await.expect("Xiaosu accepted the task");
        assert_eq!(task_id, "cgt-x2");
        assert!(
            up.callbacks().is_empty(),
            "the task is still running in the background"
        );
    }

    #[tokio::test]
    async fn a_refused_submission_is_an_error_so_the_next_upstream_runs() {
        let up = Upstream::new(
            (
                401,
                json!({ "error": { "message": "api key is error", "type": "invalid_authentication", "code": "401" } }),
            ),
            vec![],
        );
        let err = submit(&up, true)
            .await
            .expect_err("a refused submission must be an error");
        assert!(err.to_string().contains("api key is error"), "{err}");
        assert!(
            up.callbacks().is_empty(),
            "no callback: the fallback variant reports the outcome"
        );
    }

    #[tokio::test]
    async fn a_failed_seedance_task_reaches_routerbase_through_the_failure_callback() {
        let up = Upstream::accepting(
            "cgt-x3",
            vec![(
                200,
                json!({
                    "id": "cgt-x3",
                    "status": "failed",
                    "error": { "code": "InputImageSensitiveContentDetected", "message": "The input image may contain a real person." }
                }),
            )],
        );
        let task_id = submit(&up, false)
            .await
            .expect("an accepted task is not an error");
        assert_eq!(task_id, "cgt-x3");
        let callbacks = up.callbacks();
        assert_eq!(callbacks[0]["state"], "fail");
        assert!(
            callbacks[0]["data"]["failMsg"]
                .as_str()
                .unwrap()
                .contains("may contain a real person"),
            "the upstream reason reaches the caller: {callbacks:?}"
        );
    }
}

/// MAGI-2.5. The answers are the ones the upstream gave on 2026-12-30.
#[cfg(test)]
mod magi_ark_tests {
    use super::*;
    use crate::providers::routerone::mock_tasks::Upstream;

    fn finished(details: Value) -> Value {
        json!({
            "id": "magi2-task-1", "model": "magi-2.5", "status": "succeeded",
            "content": { "video_url": "https://r/v.mp4" },
            "usage": { "details": details },
            "resolution": "1080p", "ratio": "16:9", "duration": 4, "framespersecond": 25,
        })
    }

    #[test]
    fn the_body_is_flat_with_the_same_content_as_magi_2() {
        for (name, mode) in [
            ("magi_ark_text_to_video", MagiMode::Text),
            ("magi_ark_image_to_video", MagiMode::Image),
            ("magi_ark_reference_to_video", MagiMode::Reference),
        ] {
            let shape: XiaosuaiRequestShape = serde_json::from_value(json!(name)).unwrap();
            assert_eq!(shape.magi(), Some((MagiApi::Ark, mode)), "{name}");
        }
        let input = json!({
            "prompt": "zoom in", "duration": "8", "seed": 7, "generate_audio": false,
            "image_urls": ["https://x/first.png"], "last_frame_url": "https://x/last.png",
            "input_video_seconds": 3,
        });
        let ark = build_body(MagiApi::Ark, MagiMode::Image, "magi-2.5", &input).unwrap();
        assert_eq!(
            ark,
            json!({
                "model": "magi-2.5",
                "content": [
                    {"type": "text", "text": "zoom in"},
                    {"type": "image_url", "image_url": {"url": "https://x/first.png"}, "role": "first_frame"},
                    {"type": "image_url", "image_url": {"url": "https://x/last.png"}, "role": "last_frame"},
                ],
                "duration": 8, "ratio": "16:9", "resolution": "1080p",
                "seed": 7, "generate_audio": false,
            }),
            "only documented fields, at the top level"
        );
        assert_eq!(
            build_body(MagiApi::V0, MagiMode::Image, "magi-2.5", &input).unwrap()["parameters"],
            ark,
            "both APIs take the same parameters"
        );
        let last_only = json!({"prompt": "zoom in", "last_frame_url": "https://x/last.png"});
        assert!(
            build_body(MagiApi::Ark, MagiMode::Image, "magi-2.5", &last_only).is_err(),
            "MAGI-2.5 takes a last frame only with a first one"
        );
    }

    #[test]
    fn billed_seconds_come_from_the_usage_details() {
        let with_clip = finished(json!({
            "input_image_count": 0, "input_video_count": 1,
            "input_video_duration": 2.5, "output_video_duration": 4,
        }));
        assert_eq!(
            classify_ark_poll(&with_clip),
            PollOutcome::Done(TaskOutput {
                urls: vec!["https://r/v.mp4".to_string()],
                usage: Some(json!({"input_seconds": 2.5, "output_seconds": 4.0, "seconds": 6.5})),
            }),
            "the input length keeps its fraction"
        );
        let usage = |body: &Value| match classify_ark_poll(body) {
            PollOutcome::Done(output) => output.usage,
            other => panic!("expected a finished task, got {other:?}"),
        };
        assert_eq!(
            usage(&finished(
                json!({"input_video_duration": 0, "output_video_duration": 4})
            )),
            Some(json!({"input_seconds": 0.0, "output_seconds": 4.0, "seconds": 4.0})),
            "no input video is a reported zero"
        );
        assert_eq!(
            usage(&finished(
                json!({"input_video_count": 1, "output_video_duration": 4})
            )),
            Some(json!({"input_seconds": 0.0, "output_seconds": 4.0, "seconds": 4.0})),
            "a clip the upstream did not bill is not charged"
        );
        assert_eq!(
            usage(&finished(Value::Null)),
            Some(json!({"output_seconds": 4.0, "seconds": 4.0})),
            "without details the rendered length is the output and the input is unreported"
        );
    }

    #[test]
    fn pending_and_failed_tasks_are_told_apart() {
        for s in ["queued", "running"] {
            assert_eq!(
                classify_ark_poll(&json!({"id": "t", "status": s})),
                PollOutcome::Pending
            );
        }
        assert_eq!(
            classify_ark_poll(&json!({"status": "failed",
                "error": {"code": "InputSensitiveContentDetected", "message": "blocked"}})),
            PollOutcome::Failed("InputSensitiveContentDetected: blocked".to_string())
        );
    }

    #[tokio::test]
    async fn a_task_is_sent_once_and_its_video_and_seconds_are_delivered() {
        let up = Upstream::accepting(
            "magi2-task-1",
            vec![(
                200,
                finished(json!({"input_video_duration": 2.5, "output_video_duration": 4})),
            )],
        );
        let base = up.serve().await;
        let http = TensorzeroHttpClient::new_testing().unwrap();
        let mut credentials = InferenceCredentials::new();
        credentials.insert(
            "XIAOSU_MAGI_TEST_KEY".to_string(),
            SecretString::from("key".to_string()),
        );
        let task_id = XiaosuaiProvider::infer_media_proxy(
            &XiaosuaiMediaProxyConfig {
                path: "magi-2.5".into(),
                api_base: Some(base.clone()),
                api_key_env: Some("XIAOSU_MAGI_TEST_KEY".to_string()),
                async_submission: false,
                request_shape: XiaosuaiRequestShape::MagiArkReferenceToVideo,
            },
            Some(&format!("{base}/callback")),
            &json!({"prompt": "same motion", "video_urls": ["https://x/v.mp4"]}),
            &http,
            &credentials,
        )
        .await
        .expect("the upstream accepted the task");
        assert_eq!(task_id, "magi2-task-1");
        let sent = up.submitted.lock().unwrap().clone();
        assert_eq!(sent.len(), 1, "a submit is never repeated");
        assert_eq!(sent[0]["model"], "magi-2.5");
        assert_eq!(sent[0]["content"][1]["role"], "reference_video");
        let callbacks = up.callbacks();
        assert_eq!(callbacks[0]["state"], "success");
        assert_eq!(callbacks[0]["resultUrls"][0], "https://r/v.mp4");
        assert_eq!(callbacks[0]["usage"]["input_seconds"], 2.5);
        assert_eq!(callbacks[0]["usage"]["output_seconds"], 4.0);
    }
}
