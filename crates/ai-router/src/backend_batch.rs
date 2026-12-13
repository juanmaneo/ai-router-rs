//! Shared transport and result helpers for opt-in provider batch APIs.
use super::{
    BackendError, classify_http_error, from_json, from_reqwest, read_http_error, retry_after,
};
use serde_json::Value;
use std::time::Duration;
use tokio::time::Instant;

pub(crate) const POLL_INTERVAL: Duration = Duration::from_secs(5);
pub(crate) const MAX_WAIT: Duration = Duration::from_secs(24 * 60 * 60);

pub(crate) async fn json(
    request: reqwest::RequestBuilder,
    what: &str,
) -> Result<Value, BackendError> {
    let response = request
        .send()
        .await
        .map_err(|error| from_reqwest(error, what))?;
    if response.status().is_client_error() || response.status().is_server_error() {
        let delay = retry_after(response.headers());
        return Err(read_http_error(response, what, delay).await);
    }
    let body = response
        .text()
        .await
        .map_err(|error| from_reqwest(error, what))?;
    serde_json::from_str(&body).map_err(|error| from_json(error, what))
}

pub(crate) async fn text(
    request: reqwest::RequestBuilder,
    what: &str,
) -> Result<String, BackendError> {
    let response = request
        .send()
        .await
        .map_err(|error| from_reqwest(error, what))?;
    if response.status().is_client_error() || response.status().is_server_error() {
        let delay = retry_after(response.headers());
        return Err(read_http_error(response, what, delay).await);
    }
    response
        .text()
        .await
        .map_err(|error| from_reqwest(error, what))
}

pub(crate) fn failed_result(error: &Value) -> BackendError {
    classify_http_error(400, &serde_json::json!({"error": error}).to_string(), None)
}

pub(crate) fn jsonl(text: &str) -> Result<Vec<Value>, BackendError> {
    text.lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            serde_json::from_str(line)
                .map_err(|error| from_json(error, "invalid batch result JSONL"))
        })
        .collect()
}

pub(crate) fn row_for<'a>(rows: &'a [Value], custom_id: &str) -> Result<&'a Value, BackendError> {
    rows.iter()
        .find(|row| row["custom_id"].as_str() == Some(custom_id))
        .ok_or_else(|| {
            BackendError::Stream(format!("batch result `{custom_id}` was missing").into())
        })
}

pub(crate) fn check_deadline(started: Instant, provider: &str) -> Result<(), BackendError> {
    if started.elapsed() >= MAX_WAIT {
        Err(BackendError::Timeout(
            format!("{provider} batch did not complete within 24 hours").into(),
        ))
    } else {
        Ok(())
    }
}

pub(crate) fn result_events_error(row: &Value) -> Option<BackendError> {
    row.get("error")
        .filter(|error| !error.is_null())
        .map(failed_result)
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used)]
mod tests {
    use super::{check_deadline, failed_result, json, jsonl, result_events_error, row_for, text};
    use crate::backends::BackendError;
    use futures_util::TryStreamExt;
    use serde_json::{Value, json};
    use std::time::Duration;
    use tokio::time::Instant;

    #[test]
    fn reads_batch_jsonl_and_matches_custom_id() {
        let rows =
            jsonl("\n{\"custom_id\":\"one\",\"response\":{}}\n").expect("test data is valid");
        assert_eq!(
            row_for(&rows, "one").expect("row exists")["custom_id"],
            "one"
        );
        assert!(row_for(&rows, "missing").is_err());
        assert!(jsonl("not json").is_err());
        assert!(jsonl(" \n").expect("empty output is valid").is_empty());
    }

    #[test]
    fn classifies_batch_result_errors_and_deadlines() {
        let quota = failed_result(&json!({"message": "quota exceeded"}));
        assert!(matches!(quota, BackendError::Quota { .. }));
        assert!(result_events_error(&json!({"error": {"message": "rejected"}})).is_some());
        assert!(result_events_error(&json!({"error": null})).is_none());
        assert!(check_deadline(Instant::now(), "mock").is_ok());
        assert!(check_deadline(Instant::now() - Duration::from_secs(90_000), "mock").is_err());
        assert!(find_custom_id(&[0xff]).is_none());
        assert!(find_custom_id(b"no custom identifier").is_none());
        assert_eq!(
            find_custom_id(b"prefix ai-router-123\""),
            Some("ai-router-123".into())
        );
    }

    #[tokio::test]
    async fn batch_http_helpers_cover_status_json_and_transport_errors() {
        let mock = MockServer::start(Provider::OpenAi).await;
        let client = reqwest::Client::new();
        let status_url = format!("{}/batch-test/status-error", mock.url);
        assert!(json(client.get(&status_url), "mock batch").await.is_err());
        assert!(text(client.get(&status_url), "mock batch").await.is_err());

        let malformed_url = format!("{}/batch-test/malformed-json", mock.url);
        assert!(
            json(client.get(&malformed_url), "mock batch")
                .await
                .is_err()
        );
        assert_eq!(
            text(client.get(&malformed_url), "mock batch")
                .await
                .unwrap(),
            "not json"
        );

        let missing_route = client
            .get(format!("{}/missing-route", mock.url))
            .send()
            .await
            .unwrap();
        assert_eq!(missing_route.status(), reqwest::StatusCode::NOT_FOUND);
        mock.stop().await;

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let closed_url = format!("http://{}/", listener.local_addr().unwrap());
        drop(listener);
        assert!(json(client.get(&closed_url), "mock batch").await.is_err());
        assert!(text(client.get(&closed_url), "mock batch").await.is_err());

        assert!(
            json(client.get(truncated_response_url()), "mock batch")
                .await
                .is_err()
        );
        assert!(
            text(client.get(truncated_response_url()), "mock batch")
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn chat_header_opts_into_batch_for_one_request() {
        for (provider, name, backend, prefix, submit_index) in [
            (Provider::OpenAi, "openai", "openai", "/v1", 1),
            (
                Provider::OpenRouter,
                "openrouter",
                "openai_compat",
                "/api/v1",
                0,
            ),
        ] {
            let mock = MockServer::start(provider).await;
            let mut config = format!(
                "[router]\nlog_decisions = \"\"\n[[provider.definition]]\nname = \"{name}\"\nbackend = \"{backend}\"\nbase_url = \"{}{prefix}\"\napi_key = \"test-key\"\nmodels = [{{ id = \"model\", alias = \"batch-test\" }}]",
                mock.url,
            );
            for level in ["standard", "medium", "extra", "max"] {
                use std::fmt::Write as _;
                write!(
                    config,
                    "\n[[profiles]]\nname = \"{level}\"\nprovider = \"{name}\"\nmodel = \"model\"\n"
                )
                .unwrap();
            }
            config.push_str("\n[analytics]\nenabled = true\nmanagement_key_env = \"AI_ROUTER_TEST_MISSING_ANALYTICS_KEY\"\nkey_hash = \"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"\n");
            let cfg =
                crate::config::Config::from_toml_str(&config).expect("batch test config is valid");
            let app = tokio::task::spawn_blocking(move || crate::router::App::new(cfg))
                .await
                .expect("app setup task completes")
                .expect("app initializes");
            crate::analytics::run_background(&app).await;
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
                .await
                .expect("router binds");
            let address = listener.local_addr().expect("router address is available");
            let (stop, shutdown) = tokio::sync::oneshot::channel();
            let task = tokio::spawn(async move {
                axum::serve(
                    listener,
                    crate::server::build_router(std::sync::Arc::new(app)),
                )
                .with_graceful_shutdown(async {
                    drop(shutdown.await);
                })
                .await
                .expect("router runs");
            });
            let client = reqwest::Client::new();
            let send = |stream| {
                client
                    .post(format!("http://{address}/v1/chat/completions"))
                    .json(&json!({
                        "model": format!("{name}.batch-test"), "stream": stream,
                        "messages": [{"role": "user", "content": "hello"}]
                    }))
            };
            let invalid = send(true)
                .header("X-AI-Router-Batch", "true")
                .send()
                .await
                .unwrap();
            assert_eq!(invalid.status(), reqwest::StatusCode::BAD_REQUEST);
            assert!(mock.requests().is_empty());
            let result = send(false)
                .header("X-AI-Router-Batch", "true")
                .send()
                .await
                .unwrap();
            let status = result.status();
            let body = result.text().await.unwrap();
            assert!(status.is_success(), "{status}: {body}");
            assert!(body.contains("batch answer"), "{body}");
            assert_eq!(
                mock.requests()[submit_index].path,
                format!("{prefix}/batches")
            );
            mock.respond_with(&format!("{prefix}/chat/completions"), "data: [DONE]\n\n");
            let _unmarked = send(false).send().await.unwrap();
            assert_eq!(
                mock.requests().last().unwrap().path,
                format!("{prefix}/chat/completions")
            );
            stop.send(()).unwrap();
            task.await.unwrap();
            mock.stop().await;
        }
    }

    #[tokio::test]
    async fn openai_batch_uploads_polls_and_returns_chat_completion() {
        let mock = MockServer::start(Provider::OpenAi).await;
        let client = reqwest::Client::new();
        let backend = crate::backends::openai::Openai::new(
            client,
            &format!("{}/v1", mock.url),
            "test-key".into(),
        );
        let events = backend
            .batch_ref(&chat_body())
            .await
            .expect("OpenAI batch starts")
            .try_collect::<Vec<_>>()
            .await
            .expect("OpenAI batch completes");
        assert_text(&events);
        assert!(
            events
                .iter()
                .any(|event| matches!(event, crate::openai::Event::Done(_)))
        );
        let requests = mock.requests();
        assert_eq!(requests.len(), 4);
        assert!(
            requests[0]
                .body
                .windows(7)
                .any(|window| window == b"purpose")
        );
        assert!(requests[0].body.windows(5).any(|window| window == b"batch"));
        assert!(requests[0].header("authorization").is_some());
        let submitted = serde_json::from_slice::<Value>(&requests[1].body).expect("JSON submit");
        assert_eq!(submitted["endpoint"], "/v1/chat/completions");
        assert_eq!(submitted["completion_window"], "24h");
        assert_eq!(requests[2].path, "/v1/batches/batch-1");
        assert_eq!(requests[3].path, "/v1/files/output-1/content");
        mock.stop().await;
    }

    #[tokio::test]
    async fn openai_responses_batch_uses_responses_endpoint_and_parser() {
        let mock = MockServer::start(Provider::OpenAi).await;
        let backend = crate::backends::openai::Openai::new(
            reqwest::Client::new(),
            &format!("{}/v1", mock.url),
            "test-key".into(),
        );
        let body = json!({
            "model": "mock-model",
            "messages": [{"role": "user", "content": "hello"}],
            "tools": [{"type": "function", "function": {"name": "tool", "parameters": {"type": "object"}}}],
            "reasoning_effort": "high"
        });
        let events = backend
            .batch_ref(&body)
            .await
            .expect("OpenAI Responses batch starts")
            .try_collect::<Vec<_>>()
            .await
            .expect("OpenAI Responses batch completes");
        assert_text(&events);
        let requests = mock.requests();
        assert_eq!(requests.len(), 4);
        let submitted = serde_json::from_slice::<Value>(&requests[1].body).expect("JSON submit");
        assert_eq!(submitted["endpoint"], "/v1/responses");
        mock.stop().await;
    }

    #[tokio::test]
    async fn anthropic_batch_returns_message_events_and_preserves_auth() {
        let mock = MockServer::start(Provider::Anthropic).await;
        let backend = crate::backends::anthropic::Anthropic::new(
            reqwest::Client::new(),
            &format!("{}/v1", mock.url),
            "test-key".into(),
            crate::backends::NativeOpts::default(),
            std::sync::Arc::new(crate::artifacts::Artifacts::new(8)),
        );
        let conversation = conversation();
        let events = backend
            .batch(
                "claude-test",
                &conversation,
                &crate::openai::Params::default(),
            )
            .await
            .expect("Anthropic batch starts")
            .try_collect::<Vec<_>>()
            .await
            .expect("Anthropic batch completes");
        assert_text(&events);
        let requests = mock.requests();
        assert_eq!(requests.len(), 3);
        assert!(requests[0].header("x-api-key").is_some());
        assert_eq!(
            requests[0].header("anthropic-version").as_deref(),
            Some("2023-06-01")
        );
        let submitted = serde_json::from_slice::<Value>(&requests[0].body).expect("JSON submit");
        assert_eq!(submitted["requests"][0]["params"]["stream"], false);
        assert_eq!(requests[1].path, "/v1/messages/batches/batch-1");
        assert_eq!(requests[2].path, "/mock-results");
        mock.stop().await;
    }

    #[tokio::test]
    async fn gemini_batch_returns_inline_operation_result() {
        let mock = MockServer::start(Provider::Gemini).await;
        let backend = crate::backends::gemini::Gemini::new(
            reqwest::Client::new(),
            &format!("{}/v1beta", mock.url),
            "test-key".into(),
            crate::backends::NativeOpts::default(),
            std::sync::Arc::new(crate::artifacts::Artifacts::new(8)),
        );
        let events = backend
            .batch(
                "gemini-test",
                &conversation(),
                &crate::openai::Params::default(),
            )
            .await
            .expect("Gemini batch starts")
            .try_collect::<Vec<_>>()
            .await
            .expect("Gemini batch completes");
        assert_text(&events);
        let requests = mock.requests();
        assert_eq!(requests.len(), 2);
        assert!(requests[0].header("x-goog-api-key").is_some());
        let submitted = serde_json::from_slice::<Value>(&requests[0].body).expect("JSON submit");
        assert!(
            submitted
                .pointer("/batch/inputConfig/requests/requests/0/request")
                .is_some()
        );
        assert_eq!(requests[1].path, "/v1beta/batches/gemini-batch");
        mock.respond_with(
            "/v1beta/models/gemini-test:batchGenerateContent",
            r#"{"name":"gemini-batch"}"#,
        );
        let second_events = backend
            .batch(
                "gemini-test",
                &conversation(),
                &crate::openai::Params::default(),
            )
            .await
            .expect("batch submitted without a resource prefix")
            .try_collect::<Vec<_>>()
            .await
            .expect("batch completes without a resource prefix");
        assert_text(&second_events);
        mock.stop().await;
    }

    #[tokio::test]
    async fn mistral_batch_downloads_jsonl_result() {
        let mock = MockServer::start(Provider::Mistral).await;
        let backend = crate::backends::mistral::Mistral::new(
            reqwest::Client::new(),
            &format!("{}/v1", mock.url),
            "test-key".into(),
        );
        let events = backend
            .batch_ref(&chat_body())
            .await
            .expect("Mistral batch starts")
            .try_collect::<Vec<_>>()
            .await
            .expect("Mistral batch completes");
        assert_text(&events);
        let requests = mock.requests();
        assert_eq!(requests.len(), 3);
        assert!(requests[0].header("authorization").is_some());
        let submitted = serde_json::from_slice::<Value>(&requests[0].body).expect("JSON submit");
        assert_eq!(submitted["endpoint"], "/v1/chat/completions");
        assert_eq!(requests[1].path, "/v1/batch/jobs/batch-1");
        assert_eq!(requests[2].path, "/v1/files/output-1/content");
        mock.stop().await;
    }

    #[tokio::test]
    async fn openrouter_batch_sends_attribution_and_price_sort() {
        let mock = MockServer::start(Provider::OpenRouter).await;
        let backend = crate::backends::compat::Compat::new(
            reqwest::Client::new(),
            &format!("{}/api/v1", mock.url),
            Some("test-key".into()),
            crate::config::Dialect::Generic,
        )
        .with_openrouter_preferences(true, None);
        let events = backend
            .batch_ref(&chat_body())
            .await
            .expect("OpenRouter batch starts")
            .try_collect::<Vec<_>>()
            .await
            .expect("OpenRouter batch completes");
        assert_text(&events);
        let requests = mock.requests();
        assert_eq!(requests.len(), 2);
        assert_eq!(
            requests[0].header("http-referer").as_deref(),
            Some("https://github.com/juanmaneo/ai-router-rs")
        );
        assert_eq!(
            requests[0].header("x-openrouter-title").as_deref(),
            Some("ai-router-rs")
        );
        assert!(requests[0].header("authorization").is_some());
        let submitted = serde_json::from_slice::<Value>(&requests[0].body).expect("JSON submit");
        assert_eq!(
            submitted["requests"][0]["body"]["provider"]["sort"],
            "price"
        );
        assert_eq!(requests[1].path, "/api/v1/batches/batch-1");
        mock.stop().await;
    }

    #[tokio::test]
    async fn openrouter_anthropic_dialect_sends_native_auth_headers() {
        let mock = MockServer::start(Provider::OpenRouter).await;
        let backend = crate::backends::compat::Compat::new(
            reqwest::Client::new(),
            &format!("{}/api/v1", mock.url),
            Some("test-key".into()),
            crate::config::Dialect::Anthropic,
        )
        .with_openrouter_preferences(true, None);
        let events = backend
            .batch_ref(&chat_body())
            .await
            .expect("OpenRouter batch starts")
            .try_collect::<Vec<_>>()
            .await
            .expect("OpenRouter batch completes");
        assert_text(&events);
        let requests = mock.requests();
        assert_eq!(requests[0].header("x-api-key").as_deref(), Some("test-key"));
        assert_eq!(
            requests[0].header("anthropic-version").as_deref(),
            Some("2023-06-01")
        );
        mock.stop().await;
    }

    #[tokio::test]
    async fn batch_adapters_reject_missing_completion_metadata() {
        let openai_mock = MockServer::start(Provider::OpenAi).await;
        let openai = crate::backends::openai::Openai::new(
            reqwest::Client::new(),
            &format!("{}/v1", openai_mock.url),
            "key".into(),
        );
        let openai_events = openai
            .batch_ref(&chat_body())
            .await
            .expect("batch submitted");
        openai_mock.respond_with("/v1/batches/batch-1", r#"{"status":"completed"}"#);
        assert!(openai_events.try_collect::<Vec<_>>().await.is_err());
        openai_mock.stop().await;

        let anthropic_mock = MockServer::start(Provider::Anthropic).await;
        let anthropic = crate::backends::anthropic::Anthropic::new(
            reqwest::Client::new(),
            &format!("{}/v1", anthropic_mock.url),
            "key".into(),
            crate::backends::NativeOpts::default(),
            std::sync::Arc::new(crate::artifacts::Artifacts::new(8)),
        );
        let anthropic_events = anthropic
            .batch("model", &conversation(), &crate::openai::Params::default())
            .await
            .expect("batch submitted");
        anthropic_mock.respond_with(
            "/v1/messages/batches/batch-1",
            r#"{"processing_status":"ended"}"#,
        );
        assert!(anthropic_events.try_collect::<Vec<_>>().await.is_err());
        anthropic_mock.stop().await;

        let gemini_mock = MockServer::start(Provider::Gemini).await;
        let gemini = crate::backends::gemini::Gemini::new(
            reqwest::Client::new(),
            &format!("{}/v1beta", gemini_mock.url),
            "key".into(),
            crate::backends::NativeOpts::default(),
            std::sync::Arc::new(crate::artifacts::Artifacts::new(8)),
        );
        let gemini_events = gemini
            .batch(
                "gemini-test",
                &conversation(),
                &crate::openai::Params::default(),
            )
            .await
            .expect("batch submitted");
        gemini_mock.respond_with(
            "/v1beta/batches/gemini-batch",
            r#"{"done":true,"metadata":{"state":"BATCH_STATE_SUCCEEDED"}}"#,
        );
        assert!(gemini_events.try_collect::<Vec<_>>().await.is_err());

        let missing_result = gemini
            .batch(
                "gemini-test",
                &conversation(),
                &crate::openai::Params::default(),
            )
            .await
            .expect("batch submitted");
        gemini_mock.respond_with(
            "/v1beta/batches/gemini-batch",
            &json!({
                "done": true,
                "metadata": {"state": "BATCH_STATE_SUCCEEDED"},
                "response": {"output": {"inlinedResponses": {"inlinedResponses": [{
                    "metadata": {"key": "different-request"},
                    "response": gemini_result()
                }]}}}
            })
            .to_string(),
        );
        assert!(missing_result.try_collect::<Vec<_>>().await.is_err());

        let missing_finish = gemini
            .batch(
                "gemini-test",
                &conversation(),
                &crate::openai::Params::default(),
            )
            .await
            .expect("batch submitted");
        let result_id = gemini_mock
            .state
            .custom_id
            .lock()
            .expect("mock lock is not poisoned")
            .clone()
            .expect("Gemini request has a custom ID");
        let mut result = gemini_result();
        result["candidates"][0]
            .as_object_mut()
            .expect("candidate is an object")
            .remove("finishReason");
        gemini_mock.respond_with(
            "/v1beta/batches/gemini-batch",
            &json!({
                "done": true,
                "metadata": {"state": "BATCH_STATE_SUCCEEDED"},
                "response": {"output": {"inlinedResponses": {"inlinedResponses": [{
                    "metadata": {"key": result_id},
                    "response": result
                }]}}}
            })
            .to_string(),
        );
        assert!(missing_finish.try_collect::<Vec<_>>().await.is_err());
        gemini_mock.stop().await;

        let mistral_mock = MockServer::start(Provider::Mistral).await;
        let mistral = crate::backends::mistral::Mistral::new(
            reqwest::Client::new(),
            &format!("{}/v1", mistral_mock.url),
            "key".into(),
        );
        let mistral_events = mistral
            .batch_ref(&chat_body())
            .await
            .expect("batch submitted");
        mistral_mock.respond_with("/v1/batch/jobs/batch-1", r#"{"status":"SUCCESS"}"#);
        assert!(mistral_events.try_collect::<Vec<_>>().await.is_err());
        mistral_mock.stop().await;

        let openrouter_mock = MockServer::start(Provider::OpenRouter).await;
        let openrouter = crate::backends::compat::Compat::new(
            reqwest::Client::new(),
            &format!("{}/api/v1", openrouter_mock.url),
            Some("key".into()),
            crate::config::Dialect::Generic,
        )
        .with_openrouter_preferences(true, None);
        let openrouter_events = openrouter
            .batch_ref(&chat_body())
            .await
            .expect("batch submitted");
        openrouter_mock.respond_with("/api/v1/batches/batch-1", r#"{"status":"completed"}"#);
        assert!(openrouter_events.try_collect::<Vec<_>>().await.is_err());
        openrouter_mock.stop().await;
    }

    #[tokio::test]
    async fn batch_submissions_reject_missing_ids() {
        let openai_file_mock = MockServer::start(Provider::OpenAi).await;
        openai_file_mock.respond_with("/v1/files", r#"{"unexpected":"file"}"#);
        let openai = crate::backends::openai::Openai::new(
            reqwest::Client::new(),
            &format!("{}/v1", openai_file_mock.url),
            "key".into(),
        );
        assert!(openai.batch_ref(&chat_body()).await.is_err());
        openai_file_mock.stop().await;

        let openai_batch_mock = MockServer::start(Provider::OpenAi).await;
        openai_batch_mock.respond_with("/v1/batches", r#"{"unexpected":"batch"}"#);
        let openai_batch = crate::backends::openai::Openai::new(
            reqwest::Client::new(),
            &format!("{}/v1", openai_batch_mock.url),
            "key".into(),
        );
        assert!(openai_batch.batch_ref(&chat_body()).await.is_err());
        openai_batch_mock.stop().await;

        let openai_status_mock = MockServer::start(Provider::OpenAi).await;
        openai_status_mock.fail_batch_creation();
        let openai_status = crate::backends::openai::Openai::new(
            reqwest::Client::new(),
            &format!("{}/v1", openai_status_mock.url),
            "key".into(),
        );
        assert!(openai_status.batch_ref(&chat_body()).await.is_err());
        openai_status_mock.stop().await;

        let anthropic_mock = MockServer::start(Provider::Anthropic).await;
        anthropic_mock.respond_with("/v1/messages/batches", "{}");
        let anthropic = crate::backends::anthropic::Anthropic::new(
            reqwest::Client::new(),
            &format!("{}/v1", anthropic_mock.url),
            "key".into(),
            crate::backends::NativeOpts::default(),
            std::sync::Arc::new(crate::artifacts::Artifacts::new(8)),
        );
        assert!(
            anthropic
                .batch("model", &conversation(), &crate::openai::Params::default())
                .await
                .is_err()
        );
        anthropic_mock.stop().await;

        let gemini_mock = MockServer::start(Provider::Gemini).await;
        gemini_mock.respond_with("/v1beta/models/gemini-test:batchGenerateContent", "{}");
        let gemini = crate::backends::gemini::Gemini::new(
            reqwest::Client::new(),
            &format!("{}/v1beta", gemini_mock.url),
            "key".into(),
            crate::backends::NativeOpts::default(),
            std::sync::Arc::new(crate::artifacts::Artifacts::new(8)),
        );
        assert!(
            gemini
                .batch(
                    "gemini-test",
                    &conversation(),
                    &crate::openai::Params::default()
                )
                .await
                .is_err()
        );
        gemini_mock.stop().await;

        let mistral_mock = MockServer::start(Provider::Mistral).await;
        mistral_mock.respond_with("/v1/batch/jobs", "{}");
        let mistral = crate::backends::mistral::Mistral::new(
            reqwest::Client::new(),
            &format!("{}/v1", mistral_mock.url),
            "key".into(),
        );
        assert!(mistral.batch_ref(&chat_body()).await.is_err());
        mistral_mock.stop().await;

        let openrouter_mock = MockServer::start(Provider::OpenRouter).await;
        openrouter_mock.respond_with("/api/v1/batches", "{}");
        let openrouter = crate::backends::compat::Compat::new(
            reqwest::Client::new(),
            &format!("{}/api/v1", openrouter_mock.url),
            Some("key".into()),
            crate::config::Dialect::Generic,
        )
        .with_openrouter_preferences(true, None);
        assert!(openrouter.batch_ref(&chat_body()).await.is_err());
        openrouter_mock.stop().await;
    }

    fn chat_body() -> Value {
        json!({
            "model": "mock-model",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": true
        })
    }

    fn conversation() -> crate::ir::Conversation {
        crate::ir::Conversation {
            messages: vec![crate::ir::Message::text(crate::ir::Role::User, "hello")],
            tools: vec![],
        }
    }

    fn assert_text(events: &[crate::openai::Event]) {
        assert!(events.iter().any(
            |event| matches!(event, crate::openai::Event::Text(text) if text == "batch answer")
        ));
    }

    #[derive(Clone, Copy)]
    enum Provider {
        OpenAi,
        Anthropic,
        Gemini,
        Mistral,
        OpenRouter,
    }

    #[derive(Clone)]
    struct RecordedRequest {
        path: String,
        headers: axum::http::HeaderMap,
        body: Vec<u8>,
    }

    impl RecordedRequest {
        fn header(&self, name: &str) -> Option<String> {
            self.headers
                .get(name)
                .and_then(|value| value.to_str().ok())
                .map(str::to_owned)
        }
    }

    struct MockState {
        provider: Provider,
        requests: std::sync::Mutex<Vec<RecordedRequest>>,
        custom_id: std::sync::Mutex<Option<String>>,
        responses: std::sync::Mutex<bool>,
        overrides: std::sync::Mutex<std::collections::HashMap<String, String>>,
        fail_batch_creation: std::sync::Mutex<bool>,
    }

    struct MockServer {
        url: String,
        state: std::sync::Arc<MockState>,
        task: tokio::task::JoinHandle<()>,
        shutdown: tokio::sync::oneshot::Sender<()>,
    }

    impl MockServer {
        async fn start(provider: Provider) -> Self {
            use axum::routing::any;
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
                .await
                .expect("mock listener binds");
            let address = listener.local_addr().expect("mock address is available");
            let state = std::sync::Arc::new(MockState {
                provider,
                requests: std::sync::Mutex::new(Vec::new()),
                custom_id: std::sync::Mutex::new(None),
                responses: std::sync::Mutex::new(false),
                overrides: std::sync::Mutex::new(std::collections::HashMap::new()),
                fail_batch_creation: std::sync::Mutex::new(false),
            });
            let app = axum::Router::new()
                .fallback(any(mock_request))
                .with_state(std::sync::Arc::clone(&state));
            let (shutdown, shutdown_signal) = tokio::sync::oneshot::channel();
            let task = tokio::spawn(async move {
                axum::serve(listener, app)
                    .with_graceful_shutdown(async {
                        drop(shutdown_signal.await);
                    })
                    .await
                    .expect("mock server runs");
            });
            Self {
                url: format!("http://{address}"),
                state,
                task,
                shutdown,
            }
        }

        fn requests(&self) -> Vec<RecordedRequest> {
            self.state
                .requests
                .lock()
                .expect("mock lock is not poisoned")
                .clone()
        }

        fn respond_with(&self, path: &str, body: &str) {
            self.state
                .overrides
                .lock()
                .expect("mock lock is not poisoned")
                .insert(path.to_owned(), body.to_owned());
        }

        fn fail_batch_creation(&self) {
            *self
                .state
                .fail_batch_creation
                .lock()
                .expect("mock lock is not poisoned") = true;
        }

        async fn stop(self) {
            assert!(self.shutdown.send(()).is_ok());
            self.task.await.expect("mock server shuts down");
        }
    }

    async fn mock_request(
        axum::extract::State(state): axum::extract::State<std::sync::Arc<MockState>>,
        request: axum::http::Request<axum::body::Body>,
    ) -> axum::response::Response {
        use axum::body::{Body, to_bytes};
        use axum::http::StatusCode;
        use axum::response::IntoResponse;

        let (parts, request_body) = request.into_parts();
        let request_bytes = to_bytes(request_body, 1_000_000)
            .await
            .expect("mock reads request body")
            .to_vec();
        let path = parts.uri.path().to_owned();

        if path == "/batch-test/status-error" {
            return (
                StatusCode::TOO_MANY_REQUESTS,
                [(axum::http::header::RETRY_AFTER, "3")],
                r#"{"error":{"message":"rate limited"}}"#,
            )
                .into_response();
        }
        if let Some(id) = find_custom_id(&request_bytes) {
            *state.custom_id.lock().expect("mock lock is not poisoned") = Some(id);
        }
        if request_bytes
            .windows(b"/v1/responses".len())
            .any(|window| window == b"/v1/responses")
        {
            *state.responses.lock().expect("mock lock is not poisoned") = true;
        }
        state
            .requests
            .lock()
            .expect("mock lock is not poisoned")
            .push(RecordedRequest {
                path: path.clone(),
                headers: parts.headers.clone(),
                body: request_bytes,
            });
        if path == "/v1/batches"
            && *state
                .fail_batch_creation
                .lock()
                .expect("mock lock is not poisoned")
        {
            return (
                axum::http::StatusCode::TOO_MANY_REQUESTS,
                r#"{"error":{"message":"mock batch rate limit"}}"#,
            )
                .into_response();
        }
        let custom_id = state
            .custom_id
            .lock()
            .expect("mock lock is not poisoned")
            .clone()
            .unwrap_or_else(|| "missing-id".into());
        if let Some(body) = state
            .overrides
            .lock()
            .expect("mock lock is not poisoned")
            .get(&path)
            .cloned()
        {
            return (StatusCode::OK, Body::from(body)).into_response();
        }
        let response_body = match (state.provider, parts.method.as_str(), path.as_str()) {
            (Provider::OpenAi, "POST", "/v1/files") => json!({"id": "input-1"}).to_string(),
            (Provider::OpenAi, "POST", "/v1/batches") => json!({"id": "batch-1"}).to_string(),
            (Provider::OpenAi, "GET", "/v1/batches/batch-1") => {
                json!({"status": "completed", "output_file_id": "output-1"}).to_string()
            }
            (Provider::OpenAi, "GET", "/v1/files/output-1/content") => {
                if *state.responses.lock().expect("mock lock is not poisoned") {
                    responses_jsonl(&custom_id)
                } else {
                    chat_jsonl(&custom_id)
                }
            }
            (Provider::OpenAi, "GET", "/batch-test/malformed-json") => "not json".into(),
            (Provider::Anthropic, "POST", "/v1/messages/batches") => {
                json!({"id": "batch-1"}).to_string()
            }
            (Provider::Anthropic, "GET", "/v1/messages/batches/batch-1") => format!(
                "{{\"processing_status\":\"ended\",\"results_url\":\"http://{}/mock-results\"}}",
                parts
                    .headers
                    .get("host")
                    .and_then(|value| value.to_str().ok())
                    .unwrap_or("127.0.0.1")
            ),
            (Provider::Anthropic, "GET", "/mock-results") => anthropic_jsonl(&custom_id),
            (Provider::Gemini, "POST", "/v1beta/models/gemini-test:batchGenerateContent") => {
                json!({"name": "batches/gemini-batch"}).to_string()
            }
            (Provider::Gemini, "GET", "/v1beta/batches/gemini-batch") => json!({
                "done": true,
                "metadata": {"state": "BATCH_STATE_SUCCEEDED"},
                "response": {"output": {"inlinedResponses": {"inlinedResponses": [{
                    "metadata": {"key": custom_id},
                    "response": gemini_result()
                }]}}}
            })
            .to_string(),
            (Provider::Mistral, "POST", "/v1/batch/jobs") => json!({"id": "batch-1"}).to_string(),
            (Provider::Mistral, "GET", "/v1/batch/jobs/batch-1") => {
                json!({"status": "SUCCESS", "output_file": "output-1"}).to_string()
            }
            (Provider::Mistral, "GET", "/v1/files/output-1/content") => chat_jsonl(&custom_id),
            (Provider::OpenRouter, "POST", "/api/v1/batches") => {
                json!({"id": "batch-1"}).to_string()
            }
            (Provider::OpenRouter, "GET", "/api/v1/batches/batch-1") => json!({
                "status": "completed",
                "results": [{"custom_id": custom_id, "response": {"body": chat_response()}}]
            })
            .to_string(),
            _ => {
                return (
                    StatusCode::NOT_FOUND,
                    format!("unexpected mock route: {} {}", parts.method, path),
                )
                    .into_response();
            }
        };
        let content_type = if response_body.starts_with('{') {
            "application/json"
        } else {
            "application/jsonl"
        };
        (
            StatusCode::OK,
            [(axum::http::header::CONTENT_TYPE, content_type)],
            Body::from(response_body),
        )
            .into_response()
    }

    fn truncated_response_url() -> String {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            let mut request = [0u8; 1024];
            drop(socket.read(&mut request));
            socket
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\npartial")
                .unwrap();
        });
        format!("http://{address}/")
    }

    fn find_custom_id(bytes: &[u8]) -> Option<String> {
        let text = std::str::from_utf8(bytes).ok()?;
        let marker = "ai-router-";
        let start = text.find(marker)?;
        let suffix = &text[start..];
        let end = suffix.find(['"', '\\', '\r', '\n']).unwrap_or(suffix.len());
        Some(suffix[..end].to_owned())
    }

    fn chat_response() -> Value {
        json!({
            "choices": [{"message": {"role": "assistant", "content": "batch answer"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 2, "completion_tokens": 2}
        })
    }

    fn chat_jsonl(custom_id: &str) -> String {
        json!({
            "custom_id": custom_id,
            "response": {"status_code": 200, "body": chat_response()}
        })
        .to_string()
    }

    fn responses_jsonl(custom_id: &str) -> String {
        json!({
            "custom_id": custom_id,
            "response": {"status_code": 200, "body": {
                "status": "completed",
                "output": [{"type": "message", "content": [{"type": "output_text", "text": "batch answer"}]}],
                "usage": {"input_tokens": 2, "output_tokens": 2}
            }}
        }).to_string()
    }

    fn anthropic_jsonl(custom_id: &str) -> String {
        json!({
            "custom_id": custom_id,
            "result": {"type": "succeeded", "message": {
                "id": "msg-1", "type": "message", "role": "assistant",
                "content": [{"type": "text", "text": "batch answer"}],
                "stop_reason": "end_turn", "usage": {"input_tokens": 2, "output_tokens": 2}
            }}
        })
        .to_string()
    }

    fn gemini_result() -> Value {
        json!({
            "candidates": [{"content": {"role": "model", "parts": [{"text": "batch answer"}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 2, "candidatesTokenCount": 2}
        })
    }
}
