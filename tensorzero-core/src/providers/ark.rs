//! ByteDance Ark image generation (Seedream), served by BytePlus ModelArk
//! (`ark.ap-southeast.bytepluses.com`, global) and Volcengine Ark
//! (`ark.cn-beijing.volces.com`, mainland China). Both speak the same API and
//! the key is bound to its host, so the base URL comes with each variant
//! (`proxy.api_base`, rendered per region) and the key from `ARK_API_KEY`,
//! the same variable the Ark chat providers use.
//!
//! `POST {api_base}/images/generations` with the model id in the body. The call
//! is synchronous: it answers `{data: [{url, size} | {error}], usage:
//! {generated_images, output_tokens, total_tokens}}`, or `{error: {code,
//! message}}` when the request is rejected. The images are handed to
//! RouterBase's media callback before returning, like Novita's synchronous
//! image routes; RouterBase submits from a background worker, so the wait
//! never sits behind a browser connection.
//!
//! Seedance video (the `seedance2_*` shapes) uses Ark's v3 tasks endpoint,
//! `POST {api_base}/contents/generations/tasks`, the API Routerone relays: the
//! same body ([`routerone::build_body`]) with Ark's own model id. The call
//! returns the task id once Ark accepts it; the task is then polled and its
//! video delivered to the media callback in the background. RouterBase uses
//! these variants as the fallback for Routerone's Seedance.

use schemars::JsonSchema;
use secrecy::{ExposeSecret, SecretString};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::sync::Arc;
use std::time::Duration;
use url::Url;
use uuid::Uuid;

use crate::endpoints::inference::InferenceCredentials;
use crate::error::{Error, ErrorDetails};
use crate::http::TensorzeroHttpClient;
use crate::providers::routerone::{
    self, RouteroneRequestShape, SeedanceTasks, SubmitFailure, TaskFailure, deliver_result,
    post_media_callback_failure,
};
use crate::utils::spawn_ignoring_shutdown;

const PROVIDER_NAME: &str = "Ark";
const PROVIDER_TYPE: &str = "ark";
const API_KEY_ENV: &str = "ARK_API_KEY";
/// One synchronous generation: a 4K image takes a minute or two, a group of
/// 15 images or a split into 100 layers several.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(600);
/// Attempts to deliver the success callback, `CALLBACK_RETRY_DELAY` x attempt
/// apart: Ark has already generated and billed the image by then.
/// RouterBase's callback handler is idempotent.
const CALLBACK_ATTEMPTS: u32 = 3;
const CALLBACK_RETRY_DELAY: Duration = Duration::from_secs(2);
/// Budget for one Seedance task. Ark runs as Routerone's fallback, which
/// starts at most 15 minutes after the request did; 50 more keep the whole
/// generation inside RouterBase's 70-minute claim.
const VIDEO_TASK_TIMEOUT: Duration = Duration::from_secs(50 * 60);

pub struct ArkProvider;

#[cfg_attr(feature = "ts-bindings", derive(ts_rs::TS))]
#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[cfg_attr(feature = "ts-bindings", ts(export))]
pub struct ArkMediaProxyConfig {
    /// The Ark model id sent as the body `model`
    /// (e.g. `seedream-4-5-251128`, `doubao-seedream-5-5-261028`).
    pub path: Arc<str>,
    /// The region's Ark API base, e.g. `https://ark.ap-southeast.bytepluses.com/api/v3`.
    pub api_base: Arc<str>,
    /// Seedance video: return the task id once Ark accepts the task and
    /// finish it in the background, instead of holding the call open for the
    /// whole render. Images are always synchronous.
    #[serde(default)]
    pub async_submission: bool,
    pub request_shape: ArkRequestShape,
}

#[cfg_attr(feature = "ts-bindings", derive(ts_rs::TS))]
#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize, PartialEq)]
#[cfg_attr(feature = "ts-bindings", ts(export))]
pub enum ArkRequestShape {
    /// Seedream text-to-image: `prompt`, optional `size` and `watermark`, and
    /// optional reference images (`image_urls`, sent as Ark's `image` array
    /// like an edit; the same Ark model takes both). No layer mode.
    #[serde(rename = "seedream_text_to_image")]
    SeedreamTextToImage,
    /// Seedream edit: as above plus the reference images (`image_urls`, sent
    /// as Ark's `image` array), at least one. With `layer_decomposition: true`
    /// (Seedream 5.5) the one input image is split into a base image plus
    /// layers instead, each a PNG with its position, name and, optionally,
    /// the text it carries; the prompt is then optional.
    #[serde(rename = "seedream_edit")]
    SeedreamEdit,
    /// Seedance text-to-video on the v3 tasks endpoint (Routerone's shape).
    #[serde(rename = "seedance2_text_to_video")]
    Seedance2TextToVideo,
    /// Seedance image-to-video: a first frame, optionally a last frame.
    #[serde(rename = "seedance2_image_to_video")]
    Seedance2ImageToVideo,
    /// Seedance reference-to-video: reference images, videos and audio.
    #[serde(rename = "seedance2_reference_to_video")]
    Seedance2ReferenceToVideo,
}

impl ArkRequestShape {
    /// The Seedance body shape, for the video shapes.
    fn seedance(&self) -> Option<RouteroneRequestShape> {
        match self {
            Self::Seedance2TextToVideo => Some(RouteroneRequestShape::Seedance2TextToVideo),
            Self::Seedance2ImageToVideo => Some(RouteroneRequestShape::Seedance2ImageToVideo),
            Self::Seedance2ReferenceToVideo => {
                Some(RouteroneRequestShape::Seedance2ReferenceToVideo)
            }
            Self::SeedreamTextToImage | Self::SeedreamEdit => None,
        }
    }
}

impl ArkProvider {
    pub async fn infer_media_proxy(
        proxy: &ArkMediaProxyConfig,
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
        if let Some(shape) = proxy.request_shape.seedance() {
            return infer_seedance(proxy, &shape, callback_url, input, http_client, &api_key).await;
        }
        let body = build_body(&proxy.request_shape, &proxy.path, input)?;
        let raw_request = serde_json::to_string(&body).unwrap_or_default();
        let url = format!(
            "{}/images/generations",
            proxy.api_base.trim_end_matches('/')
        )
        .parse::<Url>()
        .map_err(|e| {
            Error::new(ErrorDetails::InvalidBaseUrl {
                message: format!("Failed to construct Ark URL: {e}"),
            })
        })?;

        let response = http_client
            .post(url)
            .bearer_auth(api_key.expose_secret())
            .json(&body)
            .timeout(REQUEST_TIMEOUT)
            .send()
            .await
            .map_err(|e| {
                Error::new(ErrorDetails::InferenceClient {
                    message: format!("Ark request failed: {e}"),
                    status_code: e.status(),
                    provider_type: PROVIDER_TYPE.to_string(),
                    raw_request: Some(raw_request.clone()),
                    raw_response: None,
                })
            })?;
        let status = response.status();
        let raw = response.text().await.unwrap_or_default();
        let parsed: Option<Value> = serde_json::from_str(&raw).ok();
        if !status.is_success() {
            let message = parsed
                .as_ref()
                .and_then(rejection)
                .unwrap_or_else(|| format!("Ark returned {status}: {raw}"));
            return Err(Error::new(ErrorDetails::InferenceServer {
                message,
                provider_type: PROVIDER_TYPE.to_string(),
                raw_request: Some(raw_request),
                raw_response: Some(raw),
            }));
        }
        let parsed = parsed.ok_or_else(|| {
            Error::new(ErrorDetails::InferenceServer {
                message: "Failed to parse Ark response".to_string(),
                provider_type: PROVIDER_TYPE.to_string(),
                raw_request: Some(raw_request.clone()),
                raw_response: Some(raw.clone()),
            })
        })?;
        let items = result_items(&parsed);
        let urls: Vec<String> = items
            .iter()
            .filter_map(|item| item["url"].as_str().map(str::to_string))
            .collect();
        if urls.is_empty() {
            // Every image failed (e.g. an output moderation hit): Ark puts the
            // reason on the item instead of failing the request.
            let message = parsed["data"]
                .as_array()
                .and_then(|items| items.iter().find_map(rejection))
                .or_else(|| rejection(&parsed))
                .unwrap_or_else(|| "Ark generation failed: no image returned".to_string());
            return Err(Error::new(ErrorDetails::InferenceServer {
                message,
                provider_type: PROVIDER_TYPE.to_string(),
                raw_request: Some(raw_request),
                raw_response: Some(raw),
            }));
        }

        let task_id = format!("ark-{}", Uuid::now_v7());
        let usage = callback_usage(&parsed, &items);
        let mut attempt = 1;
        loop {
            match post_media_callback(
                http_client,
                callback_url,
                &task_id,
                &urls,
                &items,
                usage.as_ref(),
            )
            .await
            {
                Ok(()) => return Ok(task_id),
                Err(e) if attempt < CALLBACK_ATTEMPTS => {
                    tracing::warn!(
                        "Success callback for Ark task {task_id} failed (attempt {attempt}/{CALLBACK_ATTEMPTS}): {e}"
                    );
                    tokio::time::sleep(CALLBACK_RETRY_DELAY * attempt).await;
                    attempt += 1;
                }
                Err(e) => return Err(e),
            }
        }
    }
}

/// Submit a Seedance task to Ark and finish it: poll until it ends, then send
/// the video (or the failure) to RouterBase's media callback. With
/// `async_submission` the task id is returned as soon as Ark accepts the task.
async fn infer_seedance(
    proxy: &ArkMediaProxyConfig,
    shape: &RouteroneRequestShape,
    callback_url: &str,
    input: &Value,
    http_client: &TensorzeroHttpClient,
    api_key: &SecretString,
) -> Result<String, Error> {
    let body = routerone::build_body(shape, &proxy.path, input)?;
    let tasks_url = format!(
        "{}/contents/generations/tasks",
        proxy.api_base.trim_end_matches('/')
    );
    let tasks = SeedanceTasks {
        name: PROVIDER_NAME,
        provider_type: PROVIDER_TYPE,
        tasks_url: tasks_url.clone(),
        api_key: api_key.expose_secret(),
    };
    let task_id = match tasks.submit(http_client, &body).await {
        Ok(task_id) => task_id,
        Err(SubmitFailure::Refused(error)) => return Err(error),
        // Ark is the last upstream tried, so nothing resubmits after this.
        Err(SubmitFailure::Unknown(reason)) => {
            return Err(Error::new(ErrorDetails::InferenceServer {
                message: reason,
                provider_type: PROVIDER_TYPE.to_string(),
                raw_request: Some(serde_json::to_string(&body).unwrap_or_default()),
                raw_response: None,
            }));
        }
    };

    let http_client_bg = http_client.clone();
    let api_key_bg = api_key.expose_secret().to_string();
    let callback_url_bg = callback_url.to_string();
    let task_id_bg = task_id.clone();
    let finish = async move {
        let tasks = SeedanceTasks {
            name: PROVIDER_NAME,
            provider_type: PROVIDER_TYPE,
            tasks_url,
            api_key: &api_key_bg,
        };
        let failure = match tasks
            .wait(&http_client_bg, &task_id_bg, VIDEO_TASK_TIMEOUT)
            .await
        {
            Ok(result) => {
                deliver_result(&http_client_bg, &callback_url_bg, &task_id_bg, &result).await;
                return;
            }
            Err(TaskFailure::Failed(reason)) => {
                format!("{PROVIDER_NAME} generation failed: {reason}")
            }
            Err(TaskFailure::Unknown(reason)) => reason,
        };
        tracing::error!("{PROVIDER_NAME} task {task_id_bg}: {failure}");
        post_media_callback_failure(&http_client_bg, &callback_url_bg, &task_id_bg, &failure).await;
    };
    if proxy.async_submission {
        spawn_ignoring_shutdown(finish);
    } else {
        finish.await;
    }
    Ok(task_id)
}

fn get_api_key(dynamic_api_keys: &InferenceCredentials) -> Result<SecretString, Error> {
    if let Some(key) = dynamic_api_keys.get(API_KEY_ENV) {
        return Ok(SecretString::from(key.expose_secret().to_string()));
    }
    std::env::var(API_KEY_ENV)
        .ok()
        .filter(|k| !k.trim().is_empty())
        .map(SecretString::from)
        .ok_or_else(|| {
            Error::new(ErrorDetails::ApiKeyMissing {
                provider_name: PROVIDER_NAME.to_string(),
                message: format!("{API_KEY_ENV} is not configured"),
            })
        })
}

/// Build the generation body. Only what Ark documents for Seedream is sent:
/// anything else in `input` (RouterBase bookkeeping such as `n`,
/// `resolution`, `aspect_ratio`) is dropped rather than tripping validation.
/// RouterBase resolves the size (a preset or `WIDTHxHEIGHT`) and only sends
/// the options the model's schema offers.
///
/// - `sequential_image_generation` is sent only when RouterBase asks for a
///   group (`max_images` > 1, Seedream 4.x / 5.0 lite): Ark then returns up to
///   that many images and bills each one. Seedream 5.5 rejects the field
///   outright, so it is otherwise left out (Ark's default: one image).
/// - `watermark` defaults to `false`; Ark's own default stamps a visible
///   "AI generated" label. A caller can still ask for it.
/// - `background` / `output_format` (5.5, 5.0 pro / flash) and
///   `optimize_prompt_mode` (4.0) pass through; `safety_identifier`
///   (RouterBase's hashed caller id) only to the models Ark documents it for
///   ([`takes_safety_identifier`]).
/// - Layer decomposition (edit with `layer_decomposition: true`, Seedream
///   5.5): exactly one image, sent as a string; `max_layers` and
///   `text_recognition` become `layer_decomposition_options`; no
///   `background` or group (Ark rejects both in this mode).
/// - `response_format` is `url`; RouterBase mirrors the files to its storage.
fn build_body(shape: &ArkRequestShape, model: &str, input: &Value) -> Result<Value, Error> {
    let layers = *shape == ArkRequestShape::SeedreamEdit
        && input
            .get("layer_decomposition")
            .and_then(Value::as_bool)
            .unwrap_or(false);
    let prompt = input
        .get("prompt")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|p| !p.is_empty());
    if prompt.is_none() && !layers {
        return Err(Error::new(ErrorDetails::InvalidRequest {
            message: "`prompt` is required".to_string(),
        }));
    }
    let mut body = Map::new();
    body.insert("model".into(), Value::from(model));
    if let Some(prompt) = prompt {
        body.insert("prompt".into(), Value::from(prompt));
    }
    for key in ["size", "output_format"] {
        if let Some(value) = input.get(key).and_then(Value::as_str) {
            body.insert(key.into(), Value::from(value));
        }
    }
    if takes_safety_identifier(model)
        && let Some(id) = input.get("safety_identifier").and_then(Value::as_str)
    {
        body.insert("safety_identifier".into(), Value::from(id));
    }
    // Not allowed in layer mode (Ark rejects it there).
    if !layers && let Some(background) = input.get("background").and_then(Value::as_str) {
        body.insert("background".into(), Value::from(background));
    }
    if let Some(mode) = input.get("optimize_prompt_mode").and_then(Value::as_str) {
        body.insert("optimize_prompt_options".into(), json!({ "mode": mode }));
    }
    let watermark = input
        .get("watermark")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    body.insert("watermark".into(), Value::from(watermark));
    body.insert("response_format".into(), json!("url"));

    let images: Vec<Value> = input
        .get("image_urls")
        .and_then(Value::as_array)
        .map(|urls| {
            urls.iter()
                .filter_map(Value::as_str)
                .filter(|u| !u.trim().is_empty())
                .map(Value::from)
                .collect()
        })
        .unwrap_or_default();
    match shape {
        // Ark serves both modes from one model: optional reference images
        // turn a text-to-image call into image-to-image / multi-image fusion.
        // Without them the body is unchanged.
        ArkRequestShape::Seedance2TextToVideo
        | ArkRequestShape::Seedance2ImageToVideo
        | ArkRequestShape::Seedance2ReferenceToVideo => {
            return Err(Error::new(ErrorDetails::InvalidRequest {
                message: "Seedance shapes are sent to the video tasks endpoint".to_string(),
            }));
        }
        ArkRequestShape::SeedreamTextToImage => {
            if !images.is_empty() {
                body.insert("image".into(), Value::Array(images));
            }
        }
        ArkRequestShape::SeedreamEdit if !layers => {
            if images.is_empty() {
                return Err(Error::new(ErrorDetails::InvalidRequest {
                    message: "`image_urls` needs at least one image".to_string(),
                }));
            }
            body.insert("image".into(), Value::Array(images));
        }
        ArkRequestShape::SeedreamEdit => {
            let [image] = images.as_slice() else {
                return Err(Error::new(ErrorDetails::InvalidRequest {
                    message: "layer decomposition takes exactly one image in `image_urls`"
                        .to_string(),
                }));
            };
            body.insert("image".into(), image.clone());
            body.insert("layer_decomposition".into(), Value::Bool(true));
            let mut options = Map::new();
            if let Some(max) = input.get("max_layers").and_then(Value::as_u64) {
                options.insert("max_images".into(), Value::from(max));
            }
            if let Some(ocr) = input.get("text_recognition").and_then(Value::as_bool) {
                options.insert("text_recognition".into(), Value::Bool(ocr));
            }
            if !options.is_empty() {
                body.insert("layer_decomposition_options".into(), Value::Object(options));
            }
        }
    }
    // A group of images (Seedream 4.x / 5.0 lite), asked for as `max_images`.
    if !layers
        && let Some(max) = input
            .get("max_images")
            .and_then(Value::as_u64)
            .filter(|m| *m > 1)
    {
        body.insert("sequential_image_generation".into(), json!("auto"));
        body.insert(
            "sequential_image_generation_options".into(),
            json!({ "max_images": max }),
        );
    }
    Ok(Value::Object(body))
}

/// Ark documents `safety_identifier` for "Seedream 5.5, Seedream 5.0 pro,
/// Seedream 5.0 flash" only (image generation API reference, "Supported
/// models"). Matched on the model id, which carries the family on both hosts
/// (`dola-seedream-5-5-261028`, `doubao-seedream-5-0-pro-260628`,
/// `seedream-4-5-251128`, ...).
fn takes_safety_identifier(model: &str) -> bool {
    ["seedream-5-5", "seedream-5-0-pro", "seedream-5-0-flash"]
        .iter()
        .any(|family| model.contains(family))
}

/// Per successful image: its URL and the metadata RouterBase keeps with it
/// (size, format and, for layers, z-index, name, bounding box and text).
fn result_items(response: &Value) -> Vec<Value> {
    const KEPT: [&str; 7] = [
        "size",
        "output_format",
        "z_index",
        "name",
        "description",
        "bounding_box",
        "text_recognition",
    ];
    response["data"]
        .as_array()
        .map(|items| {
            items
                .iter()
                .filter(|item| item["url"].as_str().is_some_and(|u| !u.is_empty()))
                .map(|item| {
                    let mut kept = Map::new();
                    kept.insert("url".into(), item["url"].clone());
                    for key in KEPT {
                        if let Some(v) = item.get(key).filter(|v| !v.is_null()) {
                            kept.insert(key.into(), v.clone());
                        }
                    }
                    Value::Object(kept)
                })
                .collect()
        })
        .unwrap_or_default()
}

/// The pixel count of each image Ark returned (`size` is `WIDTHxHEIGHT`), so
/// RouterBase can price every output by its resolution tier.
fn output_pixels(items: &[Value]) -> Vec<u64> {
    items
        .iter()
        .filter_map(|item| {
            let (w, h) = item["size"].as_str()?.split_once('x')?;
            Some(w.trim().parse::<u64>().ok()? * h.trim().parse::<u64>().ok()?)
        })
        .collect()
}

/// Ark's `usage` plus `output_pixels` (one entry per returned image).
fn callback_usage(response: &Value, items: &[Value]) -> Option<Value> {
    let mut usage = response
        .get("usage")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let pixels = output_pixels(items);
    if !pixels.is_empty() {
        usage.insert("output_pixels".into(), json!(pixels));
    }
    (!usage.is_empty()).then_some(Value::Object(usage))
}

/// Ark's reason for rejecting a request or an image, worded so RouterBase
/// shows the caller the upstream message itself:
/// `Ark rejected the request (<code>): <message>`.
fn rejection(value: &Value) -> Option<String> {
    let error = value.get("error")?;
    let message = error["message"].as_str().unwrap_or_default().trim();
    let code = error["code"].as_str().unwrap_or_default();
    if message.is_empty() && code.is_empty() {
        return None;
    }
    Some(match (code.is_empty(), message.is_empty()) {
        (false, false) => format!("Ark rejected the request ({code}): {message}"),
        (true, _) => format!("Ark rejected the request: {message}"),
        (false, true) => format!("Ark rejected the request: {code}"),
    })
}

async fn post_media_callback(
    http_client: &TensorzeroHttpClient,
    callback_url: &str,
    task_id: &str,
    urls: &[String],
    items: &[Value],
    usage: Option<&Value>,
) -> Result<(), Error> {
    let body = media_callback_success_body(task_id, urls, items, usage);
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

/// The success callback in the shape RouterBase's `media_callback` reads (the
/// same as the other media providers), with Ark's `usage` (plus
/// `output_pixels`) passed through and each image's metadata as
/// `resultItems`.
fn media_callback_success_body(
    task_id: &str,
    urls: &[String],
    items: &[Value],
    usage: Option<&Value>,
) -> Value {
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
    if let Some(usage) = usage.filter(|u| u.is_object()) {
        body["usage"] = usage.clone();
        body["data"]["usage"] = usage.clone();
    }
    if !items.is_empty() {
        body["resultItems"] = json!(items);
        body["data"]["resultItems"] = json!(items);
    }
    body
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_to_image_body_keeps_only_documented_fields() {
        let input = json!({
            "prompt": " a red cube ",
            "size": "2560x1440",
            "n": 1,
            "resolution": "1K",
            "aspect_ratio": "16:9",
            "sequential_image_generation": "auto",
        });
        let body = build_body(
            &ArkRequestShape::SeedreamTextToImage,
            "seedream-4-5-251128",
            &input,
        )
        .unwrap();
        assert_eq!(
            body,
            json!({
                "model": "seedream-4-5-251128",
                "prompt": "a red cube",
                "size": "2560x1440",
                "watermark": false,
                "response_format": "url",
            }),
            "RouterBase bookkeeping is dropped, a caller's sequential flag isn't forwarded, watermark defaults off"
        );
    }

    #[test]
    fn model_options_pass_through() {
        let input = json!({
            "prompt": "x", "watermark": true, "background": "transparent", "output_format": "png",
            "optimize_prompt_mode": "fast", "safety_identifier": "u-abc",
        });
        let body = build_body(
            &ArkRequestShape::SeedreamTextToImage,
            "dola-seedream-5-5-261028",
            &input,
        )
        .unwrap();
        assert_eq!(
            body["watermark"],
            json!(true),
            "an explicit watermark=true is forwarded"
        );
        assert_eq!(
            body["background"],
            json!("transparent"),
            "5.5's background is forwarded"
        );
        assert_eq!(
            body["output_format"],
            json!("png"),
            "output_format is forwarded"
        );
        assert_eq!(
            body["optimize_prompt_options"],
            json!({"mode": "fast"}),
            "optimize_prompt_mode becomes Ark's optimize_prompt_options.mode"
        );
        assert_eq!(
            body["safety_identifier"],
            json!("u-abc"),
            "the hashed caller id is forwarded"
        );
    }

    #[test]
    fn safety_identifier_reaches_only_the_models_that_document_it() {
        let input = json!({"prompt": "x", "safety_identifier": "u-abc"});
        for model in [
            "dola-seedream-5-5-261028",
            "doubao-seedream-5-5-261028",
            "dola-seedream-5-0-pro-260628",
            "doubao-seedream-5-0-flash-260915",
        ] {
            let body = build_body(&ArkRequestShape::SeedreamTextToImage, model, &input).unwrap();
            assert_eq!(body["safety_identifier"], json!("u-abc"), "{model}");
        }
        for model in [
            "seedream-4-0-20260415",
            "doubao-seedream-4-0-20260415",
            "seedream-4-5-251128",
            "seedream-5-0-260128",
        ] {
            let body = build_body(
                &ArkRequestShape::SeedreamEdit,
                model,
                &json!({
                    "prompt": "x", "safety_identifier": "u-abc", "image_urls": ["https://a/1.png"]
                }),
            )
            .unwrap();
            assert!(
                body.get("safety_identifier").is_none(),
                "{model}: not a documented field there"
            );
        }
    }

    #[test]
    fn a_group_is_asked_for_with_max_images() {
        let body = build_body(
            &ArkRequestShape::SeedreamTextToImage,
            "m",
            &json!({"prompt": "a 4-panel comic", "max_images": 4}),
        )
        .unwrap();
        assert_eq!(
            body["sequential_image_generation"],
            json!("auto"),
            "max_images > 1 turns the group on"
        );
        assert_eq!(
            body["sequential_image_generation_options"],
            json!({"max_images": 4}),
            "the group is capped at what RouterBase held for"
        );
        let single = build_body(
            &ArkRequestShape::SeedreamTextToImage,
            "m",
            &json!({"prompt": "x", "max_images": 1}),
        )
        .unwrap();
        assert!(
            single.get("sequential_image_generation").is_none(),
            "one image needs no group (Seedream 5.5 rejects the field)"
        );
    }

    #[test]
    fn edit_sends_reference_images_and_requires_one() {
        let input = json!({"prompt": "make it blue", "image_urls": ["https://a/1.png", "", "https://a/2.png"]});
        let body = build_body(&ArkRequestShape::SeedreamEdit, "m", &input).unwrap();
        assert_eq!(
            body["image"],
            json!(["https://a/1.png", "https://a/2.png"]),
            "reference images go out as Ark's `image` array, blanks dropped"
        );
        assert!(
            build_body(&ArkRequestShape::SeedreamEdit, "m", &json!({"prompt": "x"})).is_err(),
            "an edit without images is rejected before calling Ark"
        );
        assert!(
            build_body(
                &ArkRequestShape::SeedreamTextToImage,
                "m",
                &json!({"prompt": "  "})
            )
            .is_err(),
            "a blank prompt is rejected"
        );
    }

    #[test]
    fn text_to_image_takes_optional_reference_images() {
        let plain = json!({"prompt": "a red cube", "size": "2048x2048"});
        let without = build_body(&ArkRequestShape::SeedreamTextToImage, "m", &plain).unwrap();
        assert_eq!(
            without,
            json!({
                "model": "m",
                "prompt": "a red cube",
                "size": "2048x2048",
                "watermark": false,
                "response_format": "url",
            }),
            "without images the text-to-image body is unchanged (no `image` key)"
        );
        for empty in [json!([]), json!(["", "  "])] {
            let body = build_body(
                &ArkRequestShape::SeedreamTextToImage,
                "m",
                &json!({"prompt": "a red cube", "size": "2048x2048", "image_urls": empty}),
            )
            .unwrap();
            assert_eq!(
                body, without,
                "an empty or all-blank `image_urls` sends no `image`: {empty}"
            );
        }
        let with = build_body(
            &ArkRequestShape::SeedreamTextToImage,
            "m",
            &json!({"prompt": "fuse them", "image_urls": ["https://a/1.png", "", "https://a/2.png"]}),
        )
        .unwrap();
        assert_eq!(
            with["image"],
            json!(["https://a/1.png", "https://a/2.png"]),
            "reference images go out as Ark's `image` array, blanks dropped, like an edit"
        );
        let single = build_body(
            &ArkRequestShape::SeedreamTextToImage,
            "m",
            &json!({"prompt": "x", "image_urls": ["https://a/1.png"]}),
        )
        .unwrap();
        assert_eq!(
            single["image"],
            json!(["https://a/1.png"]),
            "one reference image is still an array"
        );
        let no_layers = build_body(
            &ArkRequestShape::SeedreamTextToImage,
            "m",
            &json!({"prompt": "x", "image_urls": ["https://a/1.png"],
                    "layer_decomposition": true, "max_layers": 12}),
        )
        .unwrap();
        assert!(
            no_layers.get("layer_decomposition").is_none()
                && no_layers.get("layer_decomposition_options").is_none(),
            "text-to-image never forwards layer decomposition"
        );
    }

    #[test]
    fn layer_decomposition_is_an_edit_mode_on_exactly_one_image() {
        let body = build_body(
            &ArkRequestShape::SeedreamEdit,
            "doubao-seedream-5-5-261028",
            &json!({"layer_decomposition": true, "image_urls": ["https://a/poster.png"],
                    "max_layers": 12, "text_recognition": true,
                    "size": "auto", "background": "transparent", "max_images": 5}),
        )
        .unwrap();
        assert_eq!(
            body,
            json!({
                "model": "doubao-seedream-5-5-261028",
                "image": "https://a/poster.png",
                "size": "auto",
                "layer_decomposition": true,
                "layer_decomposition_options": {"max_images": 12, "text_recognition": true},
                "watermark": false,
                "response_format": "url",
            }),
            "no prompt needed; one image as a string; no background or group in layer mode"
        );
        for images in [json!([]), json!(["https://a/1.png", "https://a/2.png"])] {
            assert!(
                build_body(
                    &ArkRequestShape::SeedreamEdit,
                    "m",
                    &json!({"layer_decomposition": true, "image_urls": images})
                )
                .is_err(),
                "layer decomposition takes exactly one image: {images}"
            );
        }
        let plain = build_body(
            &ArkRequestShape::SeedreamEdit,
            "m",
            &json!({"prompt": "x", "layer_decomposition": false,
                    "image_urls": ["https://a/1.png"], "max_layers": 12}),
        )
        .unwrap();
        assert!(
            plain.get("layer_decomposition").is_none()
                && plain.get("layer_decomposition_options").is_none(),
            "off: a plain edit, the layer options are ignored"
        );
        assert!(
            build_body(
                &ArkRequestShape::SeedreamTextToImage,
                "m",
                &json!({"layer_decomposition": true, "image_urls": ["https://a/1.png"]})
            )
            .is_err(),
            "text-to-image has no layer mode, so it still needs a prompt"
        );
    }

    #[test]
    fn response_items_keep_metadata_and_skip_failures() {
        let response = json!({
            "data": [
                {"url": "https://out/0.png", "size": "2048x2048", "output_format": "png", "z_index": 0},
                {"error": {"code": "OutputImageSensitiveContentDetected", "message": "blocked"}},
                {"url": "https://out/1.png", "size": "1024x512", "z_index": 1, "name": "title",
                 "bounding_box": {"absolute": [10, 20, 1034, 532]}, "description": null}
            ],
            "usage": {"generated_images": 2, "output_tokens": 18432}
        });
        let items = result_items(&response);
        assert_eq!(
            items,
            vec![
                json!({"url": "https://out/0.png", "size": "2048x2048", "output_format": "png", "z_index": 0}),
                json!({"url": "https://out/1.png", "size": "1024x512", "z_index": 1, "name": "title",
                       "bounding_box": {"absolute": [10, 20, 1034, 532]}}),
            ],
            "failed items are skipped, null fields dropped, layer metadata kept"
        );
        assert_eq!(
            callback_usage(&response, &items),
            Some(json!({"generated_images": 2, "output_tokens": 18432,
                        "output_pixels": [2048 * 2048, 1024 * 512]})),
            "every returned image's pixel count rides on the usage, for tier billing"
        );

        let rejected = json!({"error": {"code": "InvalidParameter", "message": "size is invalid", "type": "BadRequest"}});
        assert_eq!(
            rejection(&rejected).as_deref(),
            Some("Ark rejected the request (InvalidParameter): size is invalid"),
            "RouterBase strips the `Ark ... : ` prefix and shows the upstream message"
        );
        assert_eq!(
            rejection(&json!({"data": []})),
            None,
            "a body without an error is not a rejection"
        );
    }

    #[test]
    fn callback_carries_urls_items_and_usage() {
        let urls = vec!["https://out/1.jpeg".to_string()];
        let items = vec![json!({"url": "https://out/1.jpeg", "size": "1024x1024"})];
        let usage = json!({"generated_images": 1, "output_pixels": [1048576]});
        let body = media_callback_success_body("ark-1", &urls, &items, Some(&usage));
        assert_eq!(body["state"], "success", "a success callback");
        assert_eq!(
            body["resultUrls"],
            json!(urls),
            "the image URLs RouterBase mirrors"
        );
        assert_eq!(body["resultItems"], json!(items), "each image's metadata");
        assert_eq!(body["usage"], usage, "the usage RouterBase settles from");
        assert_eq!(
            body["data"]["usage"], usage,
            "and mirrored under data, like the other providers"
        );
        let bare = media_callback_success_body("ark-1", &urls, &[], None);
        assert!(
            bare.get("usage").is_none() && bare.get("resultItems").is_none(),
            "no usage or items keys when there are none"
        );
    }

    #[test]
    fn rendered_shape_names_deserialize() {
        for (name, shape) in [
            (
                "seedream_text_to_image",
                ArkRequestShape::SeedreamTextToImage,
            ),
            ("seedream_edit", ArkRequestShape::SeedreamEdit),
            (
                "seedance2_text_to_video",
                ArkRequestShape::Seedance2TextToVideo,
            ),
            (
                "seedance2_image_to_video",
                ArkRequestShape::Seedance2ImageToVideo,
            ),
            (
                "seedance2_reference_to_video",
                ArkRequestShape::Seedance2ReferenceToVideo,
            ),
        ] {
            let proxy: ArkMediaProxyConfig = serde_json::from_value(json!({
                "path": "doubao-seedream-5-5-261028",
                "api_base": "https://ark.cn-beijing.volces.com/api/v3",
                "request_shape": name,
            }))
            .unwrap_or_else(|e| panic!("`{name}` must deserialize: {e}"));
            assert_eq!(
                proxy.request_shape, shape,
                "`{name}` is the shape RouterBase renders"
            );
        }
    }
}

#[cfg(test)]
mod seedance_tests {
    use super::*;
    use crate::providers::routerone::mock_tasks::Upstream;

    fn proxy(api_base: &str, async_submission: bool) -> ArkMediaProxyConfig {
        ArkMediaProxyConfig {
            path: "dreamina-seedance-2-5-260628".into(),
            api_base: api_base.into(),
            async_submission,
            request_shape: ArkRequestShape::Seedance2ImageToVideo,
        }
    }

    fn input() -> Value {
        json!({
            "prompt": "the cat turns its head",
            "image_urls": ["https://example.com/cat.png"],
            "resolution": "720p",
            "duration": "5",
            "generate_audio": true
        })
    }

    async fn submit(up: &Upstream, async_submission: bool) -> Result<String, Error> {
        let base = up.serve().await;
        let http = TensorzeroHttpClient::new_testing().unwrap();
        infer_seedance(
            &proxy(&base, async_submission),
            &RouteroneRequestShape::Seedance2ImageToVideo,
            &format!("{base}/callback"),
            &input(),
            &http,
            &SecretString::from("key".to_string()),
        )
        .await
    }

    #[test]
    fn video_shapes_map_to_the_seedance_body_and_images_do_not() {
        assert!(ArkRequestShape::Seedance2ImageToVideo.seedance().is_some());
        assert!(
            ArkRequestShape::SeedreamEdit.seedance().is_none(),
            "Seedream stays on the images endpoint"
        );
    }

    #[test]
    fn async_submission_defaults_off_for_image_variants() {
        let proxy: ArkMediaProxyConfig = serde_json::from_value(json!({
            "path": "seedream-4-5-251128",
            "api_base": "https://ark.ap-southeast.bytepluses.com/api/v3",
            "request_shape": "seedream_text_to_image",
        }))
        .unwrap();
        assert!(
            !proxy.async_submission,
            "rendered image variants omit the field"
        );
    }

    #[tokio::test]
    async fn a_task_sends_ark_its_own_model_and_delivers_the_video() {
        let up = Upstream::accepting(
            "cgt-1",
            vec![(
                200,
                json!({
                    "id": "cgt-1",
                    "status": "succeeded",
                    "content": { "video_url": "https://ark.example/v.mp4" },
                    "usage": { "completion_tokens": 108900 }
                }),
            )],
        );
        let task_id = submit(&up, false).await.expect("Ark accepted the task");
        assert_eq!(task_id, "cgt-1");
        let sent = up.submitted.lock().unwrap()[0].clone();
        assert_eq!(
            sent["model"], "dreamina-seedance-2-5-260628",
            "Ark gets its own model id, not Routerone's"
        );
        assert_eq!(sent["content"][1]["role"], "first_frame");
        assert_eq!(sent["duration"], 5);
        let callbacks = up.callbacks();
        assert_eq!(callbacks[0]["state"], "success");
        assert_eq!(callbacks[0]["usage"]["completion_tokens"], 108900);
    }

    #[tokio::test]
    async fn async_submission_returns_before_the_task_finishes() {
        let up = Upstream::accepting(
            "cgt-2",
            vec![(200, json!({ "id": "cgt-2", "status": "running" }))],
        );
        let task_id = submit(&up, true).await.expect("Ark accepted the task");
        assert_eq!(task_id, "cgt-2");
        assert!(
            up.callbacks().is_empty(),
            "the task is still running in the background"
        );
    }

    #[tokio::test]
    async fn a_failed_task_reaches_routerbase_through_the_failure_callback() {
        let up = Upstream::accepting(
            "cgt-3",
            vec![(
                200,
                json!({
                    "id": "cgt-3",
                    "status": "failed",
                    "error": { "code": "InputImageSensitiveContentDetected", "message": "The input image may contain a real person." }
                }),
            )],
        );
        submit(&up, false).await.expect("the task was accepted");
        let callbacks = up.callbacks();
        assert_eq!(callbacks[0]["state"], "fail");
        assert!(
            callbacks[0]["data"]["failMsg"]
                .as_str()
                .unwrap()
                .contains("may contain a real person"),
            "Ark's reason reaches the caller: {callbacks:?}"
        );
    }

    #[tokio::test]
    async fn a_refused_submission_is_an_error() {
        let up = Upstream::new(
            (
                400,
                json!({ "error": { "code": "InvalidParameter", "message": "duration 99 is not valid" } }),
            ),
            vec![],
        );
        let err = submit(&up, true)
            .await
            .expect_err("a refused submission is an error");
        assert!(
            err.to_string().contains("duration 99 is not valid"),
            "{err}"
        );
        assert!(up.callbacks().is_empty());
    }
}
