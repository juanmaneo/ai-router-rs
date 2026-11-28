//! OpenAI's first-party Chat Completions API adapter. Kept separate from
//! [`super::compat`] so provider auth, endpoint, and future OpenAI-specific
//! behavior do not leak into third-party compatibility hosts.

use super::{BackendError, EventStream, classify_http_error, from_reqwest, lines, retry_after};
use crate::backends::compat::{self, SseState};
use futures_util::StreamExt;
use serde_json::Value;

pub const PROVIDER: &str = "openai";

pub struct Openai {
    client: reqwest::Client,
    base_url: String,
    api_key: String,
}

impl Openai {
    pub fn new(client: reqwest::Client, base_url: &str, api_key: String) -> Self {
        Self {
            client,
            base_url: base_url.trim_end_matches('/').to_owned(),
            api_key,
        }
    }

    /// Streams a Chat Completions request to OpenAI's first-party API.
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
    use futures_util::StreamExt;
    use serde_json::json;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::thread;

    /// Reads one HTTP request (headers and body) as the mock server sees it.
    fn read_request(reader: &mut BufReader<TcpStream>) -> String {
        let mut request = String::new();
        let mut content_length = 0usize;
        loop {
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            if line.is_empty() {
                // the client hung up before finishing the request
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
        request
    }

    #[test]
    fn a_client_hanging_up_mid_request_ends_the_read() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let (socket, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(socket);
            read_request(&mut reader)
        });
        let mut client = TcpStream::connect(address).unwrap();
        client
            .write_all(b"POST /v1/chat/completions HTTP/1.1\r\n")
            .unwrap();
        client.shutdown(std::net::Shutdown::Write).unwrap();
        let request = server.join().unwrap();
        assert!(request.starts_with("POST /v1/chat/completions"));
    }

    #[tokio::test]
    async fn reports_http_errors_and_retry_after() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let (socket, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(socket.try_clone().unwrap());
            let request = read_request(&mut reader);
            let body = r#"{"error":{"message":"slow down"}}"#;
            let mut socket = socket;
            write!(
                socket,
                "HTTP/1.1 429 Too Many Requests\r\nRetry-After: 3\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            )
            .unwrap();
            request
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let openai = Openai::new(client, &format!("http://{address}/v1"), "secret".into());
        let Err(error) = openai.chat(json!({"model": "gpt-test"})).await else {
            panic!("the request should fail");
        };
        let request = server.join().unwrap();
        assert!(request.starts_with("POST /v1/chat/completions "));
        assert_eq!(
            error,
            BackendError::Quota {
                message: "slow down".into(),
                retry_after: Some(std::time::Duration::from_secs(3)),
            }
        );
    }

    #[tokio::test]
    async fn reports_a_failed_connection_as_unreachable() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        drop(listener);
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let openai = Openai::new(client, &format!("http://{address}/v1"), "secret".into());

        let Err(error) = openai.chat(json!({"model": "gpt-test"})).await else {
            panic!("the request should fail");
        };
        assert_eq!(error.kind(), "unreachable");
        assert!(error.to_string().contains("gpt-test"));
    }

    #[tokio::test]
    async fn uses_the_first_party_endpoint_and_streams_chat_events() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let (socket, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(socket.try_clone().unwrap());
            let request = read_request(&mut reader);
            let data = concat!(
                "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\n",
                "data: [DONE]\n\n"
            );
            let mut socket = socket;
            write!(
                socket,
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                data.len(),
                data
            )
            .unwrap();
            request
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let openai = Openai::new(client, &format!("http://{address}/v1"), "secret".into());
        let body = json!({"model": "gpt-test", "stream": true});
        let mut events = openai.chat(body).await.unwrap();
        let mut received = Vec::new();
        while let Some(event) = events.next().await {
            received.push(event.unwrap());
        }

        let request = server.join().unwrap().to_ascii_lowercase();
        assert!(request.starts_with("post /v1/chat/completions "));
        assert!(request.contains("authorization: bearer secret"));
        assert!(
            received
                .iter()
                .any(|event| matches!(event, crate::openai::Event::Text(text) if text == "ok"))
        );
        assert!(
            received
                .iter()
                .any(|event| matches!(event, crate::openai::Event::Done(_)))
        );
    }
}
