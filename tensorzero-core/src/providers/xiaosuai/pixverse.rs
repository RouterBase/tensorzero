//! PixVerse V7 on Xiaosu: PixVerse's own OpenAPI under the reseller's host.
//!
//! - Submit: `POST {base}/openapi/v2/video/{text|img|fusion}/generate`, answers
//!   `{ErrCode: 0, Resp: {video_id}}`.
//! - Poll: `GET {base}/openapi/v2/video/result/{video_id}` until `Resp.status`
//!   is 1 (done), 7 (moderation) or 8 (failed); 5 is still rendering.
//! - Every body is `{ErrCode, ErrMsg, Error?, Resp}`, and a nonzero `ErrCode`
//!   is a failure whatever the HTTP status says.
//!
//! PixVerse itself takes media URLs in the generate body. Xiaosu does not
//! (`img_id must be a positive integer`), so each image, clip and audio track
//! is first uploaded by URL (`image/upload`, `media/upload`) and passed by id.
//!
//! Request shapes (`proxy.path` is the upstream model, `pixverse-v7`):
//! - `pixverse_text_to_video`: `prompt`.
//! - `pixverse_image_to_video`: one image (`image_urls[0]` or `image`),
//!   optional `prompt`. The output follows the image's ratio, so no
//!   `aspect_ratio` is sent.
//! - `pixverse_reference_to_video`: `image_urls`, `video_urls`, `audio_urls`.
//!   They are named `image1..`, `video1..`, `audio1..` in list order, so a
//!   prompt can say `@image1 `.
//!
//! `resolution` is sent as `quality`. `duration`, `quality` and
//! `generate_audio_switch` always go upstream: the caller is billed for the
//! length and resolution, and V7's own audio default is undocumented.

use futures::stream::{self, StreamExt, TryStreamExt};

use super::*;

const GENERATE_PATH: &str = "openapi/v2/video";
const DEFAULT_QUALITY: &str = "720p";
/// Bounds one upload. PixVerse downloads the file before it answers.
const UPLOAD_TIMEOUT: Duration = Duration::from_secs(90);
/// Uploads in flight at once for one request (it may carry up to 40 files).
const UPLOAD_CONCURRENCY: usize = 6;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Mode {
    Text,
    Image,
    Reference,
}

/// A file to upload, and where its id goes in the generate body.
#[derive(Debug, PartialEq)]
struct Upload {
    url: String,
    slot: Slot,
}

#[derive(Clone, Debug, PartialEq)]
enum Slot {
    /// Top-level `img_id`.
    Image,
    /// An item of `list`, as `{id_key: id, ref_name: name}`.
    Reference {
        list: &'static str,
        id_key: &'static str,
        name: String,
    },
}

impl Slot {
    fn is_image(&self) -> bool {
        match self {
            Slot::Image => true,
            Slot::Reference { list, .. } => *list == "image_references",
        }
    }
}

/// The generate body without its uploads, and the files to upload for it.
fn build(
    mode: Mode,
    model: &str,
    input: &Value,
) -> Result<(Map<String, Value>, Vec<Upload>), Error> {
    let prompt = str_field(input, "prompt");
    let mut uploads = Vec::new();
    match mode {
        Mode::Text => {
            if prompt.is_none() {
                return Err(invalid("PixVerse text-to-video requires a prompt"));
            }
        }
        Mode::Image => {
            let url = url_list(input, "image_urls")
                .into_iter()
                .next()
                .or_else(|| str_field(input, "image"))
                .ok_or_else(|| {
                    invalid("PixVerse image-to-video requires an image (`image_urls`)")
                })?;
            uploads.push(Upload {
                url: url.to_string(),
                slot: Slot::Image,
            });
        }
        Mode::Reference => {
            for (field, kind, list, id_key) in [
                ("image_urls", "image", "image_references", "img_id"),
                ("video_urls", "video", "video_references", "video_media_id"),
                ("audio_urls", "audio", "audio_references", "audio_media_id"),
            ] {
                for (i, url) in url_list(input, field).into_iter().enumerate() {
                    uploads.push(Upload {
                        url: url.to_string(),
                        slot: Slot::Reference {
                            list,
                            id_key,
                            name: format!("{kind}{}", i + 1),
                        },
                    });
                }
            }
            if uploads.is_empty() {
                return Err(invalid(
                    "PixVerse reference-to-video requires at least one of `image_urls`, `video_urls` or `audio_urls`",
                ));
            }
        }
    }

    let mut body = Map::new();
    body.insert("model".into(), json!(model));
    if let Some(prompt) = prompt {
        body.insert("prompt".into(), json!(prompt));
    }
    body.insert(
        "duration".into(),
        json!(int_field(input, "duration").unwrap_or(DEFAULT_DURATION)),
    );
    body.insert(
        "quality".into(),
        json!(
            str_field(input, "resolution")
                .unwrap_or(DEFAULT_QUALITY)
                .to_ascii_lowercase()
        ),
    );
    if mode != Mode::Image {
        body.insert(
            "aspect_ratio".into(),
            json!(
                str_field(input, "aspect_ratio")
                    .or_else(|| str_field(input, "ratio"))
                    .unwrap_or(DEFAULT_RATIO)
            ),
        );
    }
    body.insert(
        "generate_audio_switch".into(),
        json!(
            ["generate_audio", "audio"]
                .iter()
                .find_map(|k| bool_field(input, k))
                .unwrap_or(true)
        ),
    );
    if let Some(seed) = int_field(input, "seed").filter(|s| *s >= 0) {
        body.insert("seed".into(), json!(seed));
    }
    Ok((body, uploads))
}

/// Put an uploaded file's id where the generate body wants it. Called in
/// request order, so `@image1` stays the caller's first image.
fn place(body: &mut Map<String, Value>, slot: Slot, id: i64) {
    match slot {
        Slot::Image => {
            body.insert("img_id".into(), json!(id));
        }
        Slot::Reference { list, id_key, name } => {
            let mut item = Map::new();
            item.insert(id_key.into(), json!(id));
            item.insert("ref_name".into(), json!(name));
            if let Some(items) = body.entry(list).or_insert_with(|| json!([])).as_array_mut() {
                items.push(Value::Object(item));
            }
        }
    }
}

/// The error in a PixVerse envelope, as `<ErrCode>: <message>`; `None` when
/// the request succeeded or the body is not such an envelope.
pub(super) fn envelope_error(body: &Value) -> Option<String> {
    let code = body.get("ErrCode").and_then(Value::as_i64)?;
    if code == 0 {
        return None;
    }
    let message = body
        .pointer("/Error/Message")
        .and_then(Value::as_str)
        .or_else(|| body.get("ErrMsg").and_then(Value::as_str))
        .map(str::trim)
        .filter(|m| !m.is_empty())
        .unwrap_or("(no message)");
    Some(format!("{code}: {message}"))
}

/// The HTTP status a PixVerse `ErrCode` amounts to. The code is more precise
/// than the status it arrives with: moderation is a 5xxxxx code, and any code
/// can come with an HTTP 200.
fn status_for(code: i64, http_status: u16) -> u16 {
    match code {
        // Moderation of an image or another input: the caller's to change.
        500_052 | 500_054 | 500_063 => 400,
        // Concurrent generation limit.
        500_044 => 429,
        // High load.
        500_069 => 503,
        _ if http_status >= 400 => http_status,
        400_000..=499_999 | 4_000_000..=4_999_999 => 400,
        _ => 500,
    }
}

/// `Resp` of a successful call, or the message to report.
fn parse_envelope(status: u16, raw: &str) -> Result<Value, String> {
    let body: Value = serde_json::from_str(raw).unwrap_or(Value::Null);
    let error = envelope_error(&body);
    if (200..300).contains(&status) && error.is_none() {
        return match body.get("Resp") {
            Some(resp) if !resp.is_null() => Ok(resp.clone()),
            _ => Err(format!("{PROVIDER_NAME} answered without a result")),
        };
    }
    let status = match body.get("ErrCode").and_then(Value::as_i64) {
        Some(code) => status_for(code, status),
        None => status,
    };
    Err(format!(
        "{PROVIDER_NAME} returned {status}: {}",
        error.unwrap_or_else(|| rejection_text(Some(&body)))
    ))
}

/// A positive id sent as a number (or a numeric string).
fn id_field(resp: &Value, key: &str) -> Option<i64> {
    int_field(resp, key).filter(|id| *id > 0)
}

pub(super) fn classify_poll(body: &Value) -> PollOutcome {
    let resp = body.get("Resp").unwrap_or(&Value::Null);
    match int_field(resp, "status") {
        Some(1) => {
            let urls = str_field(resp, "url")
                .map(|u| vec![u.to_string()])
                .unwrap_or_default();
            let usage = seconds(resp.get("output_video_duration"))
                .or_else(|| seconds(resp.get("duration")))
                .map(|output| {
                    let mut usage = json!({ "output_seconds": output, "seconds": output });
                    // Reference clips, which PixVerse bills too. 0 without any.
                    if let Some(input) = seconds(resp.get("input_video_duration")) {
                        usage["input_seconds"] = json!(input);
                    }
                    usage
                });
            PollOutcome::Done(TaskOutput { urls, usage })
        }
        Some(7) => PollOutcome::Failed(
            "The video was rejected by content moderation. Change the prompt or the input media."
                .to_string(),
        ),
        Some(8) => PollOutcome::Failed("The video could not be generated".to_string()),
        _ => PollOutcome::Pending,
    }
}

struct Client<'a> {
    http: &'a TensorzeroHttpClient,
    base: &'a str,
    api_key: &'a SecretString,
}

impl Client<'_> {
    fn post(&self, path: &str) -> crate::http::TensorzeroRequestBuilder<'_> {
        self.http
            .post(format!("{}/{path}", self.base))
            .bearer_auth(self.api_key.expose_secret())
            // PixVerse asks for a new UUID v4 on every request.
            .header("Ai-trace-id", uuid::Uuid::new_v4().to_string())
    }

    async fn send(
        &self,
        request: crate::http::TensorzeroRequestBuilder<'_>,
        raw_request: &str,
    ) -> Result<(Value, String), Error> {
        let response = request.send().await.map_err(|e| {
            Error::new(ErrorDetails::InferenceClient {
                message: format!("{PROVIDER_NAME} request failed: {e}"),
                status_code: e.status(),
                provider_type: PROVIDER_TYPE.to_string(),
                raw_request: Some(raw_request.to_string()),
                raw_response: None,
            })
        })?;
        let status = response.status().as_u16();
        let raw = response.text().await.unwrap_or_default();
        match parse_envelope(status, &raw) {
            Ok(resp) => Ok((resp, raw)),
            Err(message) => Err(server_error(message, raw_request, raw)),
        }
    }

    /// Upload one file by URL and return its id.
    async fn upload(&self, upload: &Upload) -> Result<i64, Error> {
        let (path, field, id_key) = if upload.slot.is_image() {
            ("openapi/v2/image/upload", "image_url", "img_id")
        } else {
            ("openapi/v2/media/upload", "file_url", "media_id")
        };
        let form = reqwest::multipart::Form::new().text(field, upload.url.clone());
        let raw_request = json!({ field: upload.url }).to_string();
        let request = self.post(path).multipart(form).timeout(UPLOAD_TIMEOUT);
        let (resp, raw) = self.send(request, &raw_request).await?;
        id_field(&resp, id_key).ok_or_else(|| {
            server_error(
                format!("{PROVIDER_NAME} upload response is missing the file id"),
                &raw_request,
                raw,
            )
        })
    }
}

fn server_error(message: String, raw_request: &str, raw_response: String) -> Error {
    Error::new(ErrorDetails::InferenceServer {
        message,
        provider_type: PROVIDER_TYPE.to_string(),
        raw_request: Some(raw_request.to_string()),
        raw_response: Some(raw_response),
    })
}

/// Upload the inputs and submit the task. Returns its id and status URL.
pub(super) async fn submit(
    mode: Mode,
    model: &str,
    input: &Value,
    base: &str,
    api_key: &SecretString,
    http: &TensorzeroHttpClient,
) -> Result<(String, String), Error> {
    let (mut body, uploads) = build(mode, model, input)?;
    let client = Client {
        http,
        base,
        api_key,
    };
    // Collected first: a lazy `map` over borrowed uploads isn't `Send` enough
    // for the handler that awaits this.
    let pending: Vec<_> = uploads.iter().map(|u| client.upload(u)).collect();
    let ids: Vec<i64> = stream::iter(pending)
        .buffered(UPLOAD_CONCURRENCY)
        .try_collect()
        .await?;
    for (upload, id) in uploads.into_iter().zip(ids) {
        place(&mut body, upload.slot, id);
    }

    let endpoint = match mode {
        Mode::Text => "text",
        Mode::Image => "img",
        Mode::Reference => "fusion",
    };
    let body = Value::Object(body);
    let raw_request = body.to_string();
    let request = client
        .post(&format!("{GENERATE_PATH}/{endpoint}/generate"))
        .json(&body)
        .timeout(REQUEST_TIMEOUT);
    let (resp, raw) = client.send(request, &raw_request).await?;
    let id = id_field(&resp, "video_id").ok_or_else(|| {
        server_error(
            format!("{PROVIDER_NAME} submit response is missing the task id"),
            &raw_request,
            raw,
        )
    })?;
    Ok((
        id.to_string(),
        format!("{base}/{GENERATE_PATH}/result/{id}"),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::extract::State;
    use axum::http::{HeaderMap, StatusCode, Uri};
    use axum::{Json, Router};
    use std::sync::Mutex;

    /// Every call the mock received, as (path, body), and what it answers.
    #[derive(Clone, Default)]
    struct Mock {
        calls: Arc<Mutex<Vec<(String, String)>>>,
        trace_ids: Arc<Mutex<Vec<String>>>,
        submit: Arc<Mutex<Option<(u16, Value)>>>,
        upload: Arc<Mutex<Option<(u16, Value)>>>,
        result: Arc<Mutex<Value>>,
    }

    async fn answer(
        State(mock): State<Mock>,
        uri: Uri,
        headers: HeaderMap,
        body: String,
    ) -> (StatusCode, Json<Value>) {
        let path = uri.path().to_string();
        let calls = {
            let mut calls = mock.calls.lock().unwrap();
            calls.push((path.clone(), body.clone()));
            calls.len()
        };
        if let Some(id) = headers.get("ai-trace-id") {
            let id = id.to_str().unwrap().to_string();
            mock.trace_ids.lock().unwrap().push(id);
        }
        let ok = |resp: Value| {
            (
                200,
                json!({ "ErrCode": 0, "ErrMsg": "Success", "Resp": resp }),
            )
        };
        let (status, body) = if path.ends_with("/upload") {
            // The first uploads answer last, so ids must be matched by request
            // order and not by arrival.
            tokio::time::sleep(Duration::from_millis(
                60_u64.saturating_sub(calls as u64 * 10),
            ))
            .await;
            let n: i64 = body
                .split("https://cdn.example/")
                .nth(1)
                .and_then(|s| s.split('.').next())
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
            let key = if path.contains("/image/") {
                "img_id"
            } else {
                "media_id"
            };
            let reply = mock.upload.lock().unwrap().clone();
            reply.unwrap_or_else(|| ok(json!({ key: n })))
        } else if path.ends_with("/generate") {
            let reply = mock.submit.lock().unwrap().clone();
            reply.unwrap_or_else(|| {
                ok(json!({ "video_id": 441_972_056_273_236_i64, "credits": 24 }))
            })
        } else if path.contains("/result/") {
            ok(mock.result.lock().unwrap().clone())
        } else {
            (200, json!({}))
        };
        (StatusCode::from_u16(status).unwrap(), Json(body))
    }

    impl Mock {
        async fn run(&self, shape: &str, input: Value) -> Result<String, Error> {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let base = format!("http://{}", listener.local_addr().unwrap());
            let app = Router::new().fallback(answer).with_state(self.clone());
            spawn_ignoring_shutdown(async move {
                axum::serve(listener, app).await.unwrap();
            });
            let proxy: XiaosuaiMediaProxyConfig = serde_json::from_value(json!({
                "path": "pixverse-v7", "request_shape": shape, "api_base": base,
                "api_key_env": "XIAOSU_PIXVERSE_TEST_KEY",
            }))
            .unwrap();
            let mut credentials = InferenceCredentials::new();
            credentials.insert(
                "XIAOSU_PIXVERSE_TEST_KEY".to_string(),
                SecretString::from("key".to_string()),
            );
            XiaosuaiProvider::infer_media_proxy(
                &proxy,
                Some(&format!("{base}/callback")),
                &input,
                &TensorzeroHttpClient::new_testing().unwrap(),
                &credentials,
            )
            .await
        }

        fn bodies(&self, path_end: &str) -> Vec<Value> {
            let calls = self.calls.lock().unwrap();
            calls
                .iter()
                .filter(|(path, _)| path.ends_with(path_end))
                .map(|(_, body)| serde_json::from_str(body).unwrap())
                .collect()
        }
    }

    fn done() -> Value {
        json!({
            "id": 441_972_056_273_236_i64, "status": 1, "url": "https://media.example/v.mp4",
            "duration": 5, "output_video_duration": 5, "input_video_duration": 10
        })
    }

    #[test]
    fn text_to_video_sends_every_billed_option() {
        let input = json!({
            "prompt": " a cat ", "duration": "12", "resolution": "2K", "aspect_ratio": "9:16",
            "generate_audio": false, "seed": 7, "callback_url": "x", "user_id": "u"
        });
        let (body, uploads) = build(Mode::Text, "pixverse-v7", &input).unwrap();
        assert!(uploads.is_empty());
        assert_eq!(
            Value::Object(body),
            json!({
                "model": "pixverse-v7", "prompt": "a cat", "duration": 12, "quality": "2k",
                "aspect_ratio": "9:16", "generate_audio_switch": false, "seed": 7
            })
        );

        let (body, _) = build(Mode::Text, "pixverse-v7", &json!({ "prompt": "a cat" })).unwrap();
        assert_eq!(
            Value::Object(body),
            json!({
                "model": "pixverse-v7", "prompt": "a cat", "duration": 5, "quality": "720p",
                "aspect_ratio": "16:9", "generate_audio_switch": true
            })
        );
    }

    #[test]
    fn missing_inputs_are_refused_before_any_upload() {
        for (mode, input, needle) in [
            (Mode::Text, json!({}), "requires a prompt"),
            (Mode::Image, json!({ "prompt": "x" }), "requires an image"),
            (Mode::Reference, json!({ "prompt": "x" }), "at least one of"),
        ] {
            let err = build(mode, "pixverse-v7", &input).unwrap_err();
            assert!(err.to_string().contains(needle), "{err}");
        }
    }

    #[tokio::test]
    async fn an_image_is_uploaded_and_sent_by_id_without_a_ratio() {
        let mock = Mock::default();
        *mock.result.lock().unwrap() = done();
        let id = mock
            .run(
                "pixverse_image_to_video",
                json!({ "image_urls": ["https://cdn.example/11.png"], "aspect_ratio": "1:1" }),
            )
            .await
            .unwrap();
        assert_eq!(id, "441972056273236", "a 64-bit id survives as text");
        let sent = &mock.bodies("/video/img/generate")[0];
        assert_eq!(sent["img_id"], 11);
        assert!(sent.get("aspect_ratio").is_none(), "{sent}");
        assert!(
            sent.get("prompt").is_none(),
            "the prompt is optional: {sent}"
        );

        let callback = &mock.bodies("/callback")[0];
        assert_eq!(callback["state"], "success");
        assert_eq!(callback["resultUrls"][0], "https://media.example/v.mp4");
        assert_eq!(callback["usage"]["output_seconds"], 5.0);
        assert_eq!(callback["usage"]["input_seconds"], 10.0);

        let ids = mock.trace_ids.lock().unwrap().clone();
        assert_eq!(ids.len(), 2, "the upload and the submit");
        assert_ne!(ids[0], ids[1]);
    }

    #[tokio::test]
    async fn references_keep_the_callers_order_and_get_names() {
        let mock = Mock::default();
        *mock.result.lock().unwrap() = done();
        mock.run(
            "pixverse_reference_to_video",
            json!({
                "prompt": "@image2 follows @video1 ",
                "image_urls": ["https://cdn.example/1.png", "https://cdn.example/2.png", "https://cdn.example/3.png"],
                "video_urls": ["https://cdn.example/4.mp4"],
                "audio_urls": ["https://cdn.example/5.mp3"],
            }),
        )
        .await
        .unwrap();
        let sent = &mock.bodies("/video/fusion/generate")[0];
        assert_eq!(
            sent["image_references"],
            json!([
                { "img_id": 1, "ref_name": "image1" },
                { "img_id": 2, "ref_name": "image2" },
                { "img_id": 3, "ref_name": "image3" }
            ])
        );
        assert_eq!(
            sent["video_references"],
            json!([{ "video_media_id": 4, "ref_name": "video1" }])
        );
        assert_eq!(
            sent["audio_references"],
            json!([{ "audio_media_id": 5, "ref_name": "audio1" }])
        );
    }

    #[tokio::test]
    async fn a_refused_upload_or_submit_is_an_error_and_nothing_is_delivered() {
        let mock = Mock::default();
        *mock.upload.lock().unwrap() = Some((
            200,
            json!({ "ErrCode": 500_054, "ErrMsg": "Content moderation failure." }),
        ));
        let err = mock
            .run(
                "pixverse_image_to_video",
                json!({ "image_urls": ["https://cdn.example/1.png"] }),
            )
            .await
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("returned 400: 500054: Content moderation"),
            "{err}"
        );
        assert!(
            mock.bodies("/generate").is_empty(),
            "no task without its image"
        );

        let mock = Mock::default();
        *mock.submit.lock().unwrap() = Some((
            400,
            json!({
                "ErrCode": 400_017, "ErrMsg": "invalid param", "Resp": null,
                "Error": { "Type": "DURATION_OUT_OF_RANGE", "Message": "Field 'duration' is outside the supported range." }
            }),
        ));
        let err = mock
            .run(
                "pixverse_text_to_video",
                json!({ "prompt": "x", "duration": 99 }),
            )
            .await
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("returned 400: 400017: Field 'duration' is outside"),
            "{err}"
        );
        assert!(mock.bodies("/callback").is_empty());
    }

    #[test]
    fn an_error_inside_a_200_is_never_read_as_a_task() {
        for (http, code, want) in [
            (200, 400_017, 400),
            (200, 500_044, 429),
            (200, 500_063, 400),
            (500, 500_052, 400),
            (200, 500_069, 503),
            (200, 500_090, 500),
            (403, 403, 403),
        ] {
            let raw = json!({ "ErrCode": code, "ErrMsg": "m", "Resp": { "video_id": 1 } });
            assert_eq!(
                parse_envelope(http, &raw.to_string()).unwrap_err(),
                format!("xiaosuai returned {want}: {code}: m")
            );
        }
        assert!(parse_envelope(200, r#"{"ErrCode":0,"Resp":null}"#).is_err());
        assert!(parse_envelope(502, "<html>bad gateway</html>").is_err());
    }

    #[test]
    fn polls_follow_the_numeric_status() {
        let poll = |resp: Value| classify_poll(&json!({ "ErrCode": 0, "Resp": resp }));
        // A URL can appear before the video is ready.
        assert_eq!(
            poll(json!({ "status": 5, "url": "https://media.example/v.mp4" })),
            PollOutcome::Pending
        );
        assert!(
            matches!(poll(json!({ "status": 7 })), PollOutcome::Failed(m) if m.contains("moderation"))
        );
        assert!(matches!(
            poll(json!({ "status": 8 })),
            PollOutcome::Failed(_)
        ));
        let PollOutcome::Done(output) = poll(json!({
            "status": 1, "url": "https://media.example/v.mp4",
            "output_video_duration": 4, "input_video_duration": 0
        })) else {
            panic!("status 1 is done")
        };
        assert_eq!(
            output.usage,
            Some(json!({ "output_seconds": 4.0, "seconds": 4.0 }))
        );
    }
}
