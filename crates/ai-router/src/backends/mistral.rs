//! Mistral's native chat-completions endpoint. The wire format is compatible
//! with Chat Completions, but this adapter owns Mistral authentication and
//! transport rather than routing through the generic OpenAI-compatible backend.

use super::{BackendError, EventStream, classify_http_error, from_reqwest, lines, retry_after};
use crate::backends::compat::{self, SseState};
use futures_util::StreamExt;
use serde_json::Value;

pub const PROVIDER: &str = "mistral";

pub struct Mistral {
    client: reqwest::Client,
    base_url: String,
    api_key: String,
}

impl Mistral {
    pub fn new(client: reqwest::Client, base_url: &str, api_key: String) -> Self {
        Self {
            client,
            base_url: base_url.trim_end_matches('/').to_owned(),
            api_key,
        }
    }

    /// Sends a streaming request to Mistral's `/chat/completions` endpoint.
    pub async fn chat(&self, body: Value) -> Result<EventStream, BackendError> {
        let model = body["model"].as_str().unwrap_or("?");
        let what = format!("{} {model}", self.base_url);
        let response = self
            .client
            .post(format!("{}/chat/completions", self.base_url))
            .bearer_auth(&self.api_key)
            .json(&body)
            .send()
            .await
            .map_err(|error| from_reqwest(error, &what))?;
        let status = response.status().as_u16();
        if status >= 400 {
            let retry_after = retry_after(response.headers());
            let text = response.text().await.unwrap_or_default();
            return Err(classify_http_error(status, &text, retry_after));
        }

        let mut stream = Box::pin(lines(response.bytes_stream()));
        Ok(Box::pin(async_stream::try_stream! {
            let mut state = SseState::default();
            let mut produced = false;
            while let Some(line) = stream.next().await {
                for event in compat::parse_sse_line(&line?, &mut state)? {
                    produced = true;
                    yield event;
                }
            }
            if !produced && !state.finished {
                Err(BackendError::Stream("empty response".into()))?;
            }
            for event in state.finish() {
                yield event;
            }
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::openai::Event;
    use futures_util::StreamExt;
    use serde_json::json;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;
    use std::thread;

    fn serve(response: String) -> (String, thread::JoinHandle<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(socket.try_clone().unwrap());
            let mut request = String::new();
            let mut content_length = 0;
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                if line.is_empty() {
                    break;
                }
                if line.to_ascii_lowercase().starts_with("content-length:") {
                    content_length = line
                        .split_once(':')
                        .and_then(|(_, value)| value.trim().parse().ok())
                        .unwrap_or(0);
                }
                request.push_str(&line);
                if line == "\r\n" {
                    break;
                }
            }
            let mut body = vec![0; content_length];
            reader.read_exact(&mut body).unwrap();
            socket.write_all(response.as_bytes()).unwrap();
            request
        });
        (format!("http://{address}/v1/"), server)
    }

    fn response(status: &str, headers: &str, body: &str) -> String {
        format!(
            "HTTP/1.1 {status}\r\n{headers}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
    }

    fn client() -> reqwest::Client {
        reqwest::Client::builder().no_proxy().build().unwrap()
    }

    #[tokio::test]
    async fn sends_authenticated_streaming_chat_to_mistral() {
        let body = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"hello\"},\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n\n"
        );
        let raw = response("200 OK", "Content-Type: text/event-stream\r\n", body);
        let (base_url, server) = serve(raw);
        let mistral = Mistral::new(client(), &base_url, "secret".into());
        let mut stream = mistral
            .chat(json!({"model": "mistral-test", "stream": true}))
            .await
            .unwrap();
        let mut events = Vec::new();
        while let Some(event) = stream.next().await {
            events.push(event.unwrap());
        }

        let request = server.join().unwrap().to_ascii_lowercase();
        assert!(request.starts_with("post /v1/chat/completions "));
        assert!(request.contains("authorization: bearer secret"));
        assert!(
            events
                .iter()
                .any(|e| matches!(e, Event::Text(t) if t == "hello"))
        );
        assert!(events.contains(&Event::Done(crate::openai::FinishReason::Stop)));
    }

    #[tokio::test]
    async fn maps_http_errors_and_retry_after() {
        let (base_url, server) = serve(response(
            "429 Too Many Requests",
            "Retry-After: 4\r\n",
            r#"{"error":{"message":"slow down"}}"#,
        ));
        let mistral = Mistral::new(client(), &base_url, "secret".into());
        let Err(error) = mistral.chat(json!({"model": "mistral-test"})).await else {
            panic!("the request should fail");
        };
        server.join().unwrap();
        assert_eq!(error.kind(), "quota");
        assert!(error.to_string().contains("slow down"));
    }

    #[tokio::test]
    async fn rejects_an_empty_successful_stream() {
        let (base_url, server) = serve(response("200 OK", "", ""));
        let mistral = Mistral::new(client(), &base_url, "secret".into());
        let mut stream = mistral
            .chat(json!({"model": "mistral-test"}))
            .await
            .unwrap();
        assert_eq!(
            stream.next().await.unwrap().unwrap_err(),
            BackendError::Stream("empty response".into())
        );
        server.join().unwrap();
    }

    #[tokio::test]
    async fn reports_a_failed_connection_as_unreachable() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        drop(listener);
        let mistral = Mistral::new(client(), &format!("http://{address}/v1"), "secret".into());

        let Err(error) = mistral.chat(json!({"model": "mistral-test"})).await else {
            panic!("the request should fail");
        };
        assert_eq!(error.kind(), "unreachable");
        assert!(error.to_string().contains("mistral-test"));
    }
}
