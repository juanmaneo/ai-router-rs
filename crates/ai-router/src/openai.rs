//! OpenAI Chat Completions wire types (what Zed and other clients send and
//! expect) plus ingest into the IR and rendering of responses.
//!
//! Ingest is lenient on purpose: anything that is not a neutral part is
//! dropped and logged, never rejected.

use crate::ir::{self, Conversation, Image, Message, Role, ToolCall, ToolDef};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::HashMap;

/// Request fields the router understands. Everything else (`prompt_cache_key`,
/// `reasoning_effort`, ...) lands in `extra`. It is deliberately *not*
/// forwarded: those fields are provider-specific and a strict backend may
/// reject them, which would break a model switch.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChatRequest {
    pub model: String,
    #[serde(default)]
    pub messages: Vec<Value>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_completion_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parallel_tool_calls: Option<bool>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// Sampling and limit parameters that survive routing, backend-agnostic.
#[derive(Debug, Clone, Default)]
pub struct Params {
    pub max_tokens: Option<u64>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub stop: Vec<String>,
    pub tool_choice: Option<Value>,
    pub parallel_tool_calls: Option<bool>,
}

impl ChatRequest {
    pub fn params(&self) -> Params {
        let stop = match &self.stop {
            Some(Value::String(s)) => vec![s.clone()],
            Some(Value::Array(a)) => a
                .iter()
                .filter_map(|v| v.as_str().map(str::to_owned))
                .collect(),
            _ => vec![],
        };
        Params {
            max_tokens: self.max_completion_tokens.or(self.max_tokens),
            temperature: self.temperature,
            top_p: self.top_p,
            stop,
            tool_choice: self.tool_choice.clone(),
            parallel_tool_calls: self.parallel_tool_calls,
        }
    }
}

/// What ingest threw away, for the log and for tests.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Dropped {
    pub fields: Vec<String>,
    pub empty_assistant_messages: usize,
    pub orphan_tool_results: usize,
    pub remapped_tool_ids: usize,
}

impl Dropped {
    pub fn is_empty(&self) -> bool {
        self.fields.is_empty()
            && self.empty_assistant_messages == 0
            && self.orphan_tool_results == 0
            && self.remapped_tool_ids == 0
    }
}

const DROPPED_ASSISTANT_FIELDS: &[&str] = &[
    "reasoning",
    "reasoning_content",
    "reasoning_details",
    "thinking",
    "signature",
    "thought_signature",
    "refusal",
    "audio",
    "annotations",
];

/// Sanitizes an OpenAI-format message list into the IR.
///
/// - Text parts are kept, images are kept, everything else is dropped.
/// - Tool call ids are remapped to router ids unless they already are ones;
///   the matching `tool` messages follow the mapping.
/// - Tool results whose call is unknown are kept as text, so no provider
///   sees a dangling `tool_call_id`.
/// - Empty assistant messages (common after a thinking-only turn) vanish.
pub fn ingest(messages: &[Value], tools: Option<&[Value]>) -> (Conversation, Dropped) {
    let mut dropped = Dropped::default();
    let mut id_map: HashMap<String, String> = HashMap::new();
    let mut known_calls: HashMap<String, String> = HashMap::new(); // id -> name
    let mut conv = Conversation::default();

    for raw in messages {
        let Some(obj) = raw.as_object() else { continue };
        let role = match obj.get("role").and_then(Value::as_str) {
            Some("system") | Some("developer") => Role::System,
            Some("user") => Role::User,
            Some("assistant") => Role::Assistant,
            Some("tool") => Role::Tool,
            _ => continue,
        };
        let (text, images) = content_to_parts(obj.get("content"));
        let mut msg = Message {
            role,
            text,
            images,
            tool_calls: vec![],
            tool_call_id: None,
            artifact: None,
        };

        match role {
            Role::Assistant => {
                for f in DROPPED_ASSISTANT_FIELDS {
                    if obj.get(*f).is_some_and(|v| !v.is_null()) {
                        dropped.fields.push((*f).to_owned());
                    }
                }
                if let Some(calls) = obj.get("tool_calls").and_then(Value::as_array) {
                    for c in calls {
                        let f = c.get("function");
                        let name = f
                            .and_then(|f| f.get("name"))
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_owned();
                        if name.is_empty() {
                            continue;
                        }
                        let arguments = match f.and_then(|f| f.get("arguments")) {
                            Some(Value::String(s)) => s.clone(),
                            Some(v) if !v.is_null() => v.to_string(),
                            _ => "{}".to_owned(),
                        };
                        if f.and_then(|f| f.get("thought_signature")).is_some() {
                            dropped
                                .fields
                                .push("tool_calls.function.thought_signature".into());
                        }
                        let foreign = c.get("id").and_then(Value::as_str).unwrap_or("").to_owned();
                        let id = if foreign.starts_with("rt_") {
                            foreign.clone()
                        } else {
                            dropped.remapped_tool_ids += 1;
                            let new = ir::new_tool_call_id();
                            if !foreign.is_empty() {
                                id_map.insert(foreign.clone(), new.clone());
                            }
                            new
                        };
                        known_calls.insert(id.clone(), name.clone());
                        msg.tool_calls.push(ToolCall {
                            id,
                            name,
                            arguments,
                        });
                    }
                }
                if msg.is_empty() {
                    dropped.empty_assistant_messages += 1;
                    continue;
                }
            }
            Role::Tool => {
                let foreign = obj
                    .get("tool_call_id")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let id = id_map
                    .get(foreign)
                    .cloned()
                    .unwrap_or_else(|| foreign.to_owned());
                if known_calls.contains_key(&id) {
                    msg.tool_call_id = Some(id);
                } else {
                    dropped.orphan_tool_results += 1;
                    msg.role = Role::User;
                    msg.text = format!("[Result of an earlier tool call]\n{}", msg.text);
                }
            }
            _ => {}
        }
        conv.messages.push(msg);
    }

    if let Some(tools) = tools {
        for t in tools {
            let f = t.get("function").unwrap_or(t);
            let Some(name) = f.get("name").and_then(Value::as_str) else {
                continue;
            };
            conv.tools.push(ToolDef {
                name: name.to_owned(),
                description: f
                    .get("description")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
                parameters: f.get("parameters").cloned(),
            });
        }
    }
    dropped.fields.sort();
    dropped.fields.dedup();
    (conv, dropped)
}

fn content_to_parts(content: Option<&Value>) -> (String, Vec<Image>) {
    match content {
        Some(Value::String(s)) => (s.clone(), vec![]),
        Some(Value::Array(parts)) => {
            let mut texts = Vec::new();
            let mut images = Vec::new();
            for p in parts {
                match p.get("type").and_then(Value::as_str) {
                    Some("text") => {
                        if let Some(t) = p.get("text").and_then(Value::as_str) {
                            texts.push(t.to_owned());
                        }
                    }
                    Some("image_url") => {
                        if let Some(u) = p
                            .get("image_url")
                            .and_then(|i| i.get("url"))
                            .and_then(Value::as_str)
                        {
                            images.push(Image { url: u.to_owned() });
                        }
                    }
                    _ => {}
                }
            }
            (texts.join("\n"), images)
        }
        _ => (String::new(), vec![]),
    }
}

/// Renders the IR back to OpenAI message JSON (for compat backends and for
/// the `render` layer's generic dialect).
pub fn render_messages(conv: &Conversation) -> Vec<Value> {
    conv.messages
        .iter()
        .map(|m| {
            let role = match m.role {
                Role::System => "system",
                Role::User => "user",
                Role::Assistant => "assistant",
                Role::Tool => "tool",
            };
            let mut o = Map::new();
            o.insert("role".into(), role.into());
            if m.images.is_empty() {
                o.insert("content".into(), m.text.clone().into());
            } else {
                let mut parts = Vec::new();
                if !m.text.is_empty() {
                    parts.push(serde_json::json!({"type": "text", "text": m.text}));
                }
                for i in &m.images {
                    parts.push(
                        serde_json::json!({"type": "image_url", "image_url": {"url": i.url}}),
                    );
                }
                o.insert("content".into(), Value::Array(parts));
            }
            if !m.tool_calls.is_empty() {
                let calls: Vec<Value> = m
                    .tool_calls
                    .iter()
                    .map(|c| {
                        serde_json::json!({
                            "id": c.id, "type": "function",
                            "function": {"name": c.name, "arguments": c.arguments}
                        })
                    })
                    .collect();
                o.insert("tool_calls".into(), Value::Array(calls));
                if m.text.is_empty() {
                    o.insert("content".into(), Value::Null);
                }
            }
            if let Some(id) = &m.tool_call_id {
                o.insert("tool_call_id".into(), id.clone().into());
            }
            Value::Object(o)
        })
        .collect()
}

pub fn render_tools(conv: &Conversation) -> Vec<Value> {
    conv.tools
        .iter()
        .map(|t| {
            let mut f = Map::new();
            f.insert("name".into(), t.name.clone().into());
            if let Some(d) = &t.description {
                f.insert("description".into(), d.clone().into());
            }
            if let Some(p) = &t.parameters {
                f.insert("parameters".into(), p.clone());
            }
            serde_json::json!({"type": "function", "function": f})
        })
        .collect()
}

// ------------------------------------------------------------- responses

/// One streamed event in the router's internal, backend-neutral form.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Event {
    Text(String),
    Reasoning(String),
    /// Router-generated status text, distinct from model-provided reasoning.
    Progress(String),
    /// A complete tool call (router id already assigned).
    ToolCall(ToolCall),
    Usage {
        prompt_tokens: u64,
        completion_tokens: u64,
    },
    Done(FinishReason),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    Stop,
    ToolCalls,
    Length,
    ContentFilter,
}

impl FinishReason {
    pub fn as_str(self) -> &'static str {
        match self {
            FinishReason::Stop => "stop",
            FinishReason::ToolCalls => "tool_calls",
            FinishReason::Length => "length",
            FinishReason::ContentFilter => "content_filter",
        }
    }
}

/// Serializes router events as OpenAI chat completion chunks.
pub struct ChunkWriter {
    id: String,
    model: String,
    created: u64,
    reasoning_field: crate::config::ReasoningField,
    citation_emitted: bool,
    tool_index: usize,
}

fn append_reasoning_content(delta: &mut Value, text: &str) {
    let previous = delta["reasoning_content"].as_str().unwrap_or_default();
    delta["reasoning_content"] = format!("{previous}{text}").into();
}

impl ChunkWriter {
    pub fn new(model: &str, reasoning_field: crate::config::ReasoningField) -> Self {
        let created = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        ChunkWriter {
            id: format!("chatcmpl-{}", uuid::Uuid::new_v4().simple()),
            model: model.to_owned(),
            created,
            reasoning_field,
            citation_emitted: false,
            tool_index: 0,
        }
    }

    fn envelope(&self, delta: Value, finish: Option<&str>, usage: Option<Value>) -> Value {
        let mut v = serde_json::json!({
            "id": self.id, "object": "chat.completion.chunk", "created": self.created,
            "model": self.model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]
        });
        if let Some(u) = usage {
            v["usage"] = u;
        }
        v
    }

    /// Returns `None` for events that produce no chunk (hidden reasoning).
    pub fn chunk(&mut self, ev: &Event) -> Option<Value> {
        use crate::config::ReasoningField as R;
        Some(match ev {
            Event::Text(t) => {
                let mut delta = serde_json::json!({"content": t});
                self.add_citation(&mut delta);
                self.envelope(delta, None, None)
            }
            Event::Reasoning(t) => {
                let delta = match self.reasoning_field {
                    R::Citation => {
                        let mut delta = serde_json::json!({});
                        self.add_citation(&mut delta);
                        if delta.as_object().is_some_and(serde_json::Map::is_empty) {
                            return None;
                        }
                        delta
                    }
                    R::Reasoning => serde_json::json!({"reasoning": t, "reasoning_content": t}),
                    R::None => return None,
                };
                self.envelope(delta, None, None)
            }
            Event::Progress(text) => {
                let mut delta = serde_json::json!({});
                match self.reasoning_field {
                    R::Citation => {
                        self.add_citation(&mut delta);
                        append_reasoning_content(&mut delta, text);
                    }
                    R::Reasoning => {
                        delta["reasoning"] = text.as_str().into();
                        delta["reasoning_content"] = text.as_str().into();
                    }
                    R::None => return None,
                }
                self.envelope(delta, None, None)
            }
            Event::ToolCall(c) => {
                let i = self.tool_index;
                self.tool_index += 1;
                let mut delta = serde_json::json!({"tool_calls": [{
                    "index": i, "id": c.id, "type": "function",
                    "function": {"name": c.name, "arguments": c.arguments}
                }]});
                self.add_citation(&mut delta);
                self.envelope(delta, None, None)
            }
            Event::Usage {
                prompt_tokens,
                completion_tokens,
            } => self.envelope(
                serde_json::json!({}),
                None,
                Some(serde_json::json!({
                    "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens
                })),
            ),
            Event::Done(r) => self.envelope(serde_json::json!({}), Some(r.as_str()), None),
        })
    }

    fn add_citation(&mut self, delta: &mut Value) {
        if self.reasoning_field == crate::config::ReasoningField::Citation && !self.citation_emitted
        {
            delta["reasoning_content"] =
                crate::prompts::citation_of_the_day_for(&self.model).into();
            self.citation_emitted = true;
        }
    }

    /// Builds a single non-streaming response from all events.
    pub fn complete(&self, events: &[Event]) -> Value {
        let mut text = String::new();
        let mut reasoning = String::new();
        let mut progress = String::new();
        let mut calls = Vec::new();
        let mut finish = FinishReason::Stop;
        let mut usage =
            serde_json::json!({"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0});
        for ev in events {
            match ev {
                Event::Text(t) => text.push_str(t),
                Event::Reasoning(t) => reasoning.push_str(t),
                Event::Progress(t) => progress.push_str(t),
                Event::ToolCall(c) => calls.push(serde_json::json!({
                    "id": c.id, "type": "function",
                    "function": {"name": c.name, "arguments": c.arguments}
                })),
                Event::Usage {
                    prompt_tokens,
                    completion_tokens,
                } => {
                    usage = serde_json::json!({
                        "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens
                    })
                }
                Event::Done(r) => finish = *r,
            }
        }
        let mut message = serde_json::json!({"role": "assistant", "content": text});
        if !calls.is_empty() {
            message["tool_calls"] = Value::Array(calls);
            if text.is_empty() {
                message["content"] = Value::Null;
            }
        }
        use crate::config::ReasoningField as R;
        if self.reasoning_field == R::Citation {
            let citation = crate::prompts::citation_of_the_day_for(&self.model);
            message["reasoning_content"] = if progress.is_empty() {
                citation
            } else {
                format!("{citation}\n{progress}")
            }
            .into();
        } else if !reasoning.is_empty() || !progress.is_empty() {
            reasoning.push_str(&progress);
            match self.reasoning_field {
                R::Citation => {}
                R::Reasoning => {
                    message["reasoning"] = reasoning.clone().into();
                    message["reasoning_content"] = reasoning.into();
                }
                R::None => {}
            }
        }
        serde_json::json!({
            "id": self.id, "object": "chat.completion", "created": self.created, "model": self.model,
            "choices": [{"index": 0, "message": message, "finish_reason": finish.as_str()}],
            "usage": usage
        })
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::config::ReasoningField;
    use serde_json::json;

    /// A history as a Zed thread might hold it after a cloud turn with
    /// thinking, a foreign tool id, an orphan tool result and an empty
    /// assistant turn. This fixture is shared with the render tests.
    pub fn messy_history() -> Vec<Value> {
        vec![
            json!({"role": "system", "content": "You are Zed."}),
            json!({"role": "user", "content": [{"type": "text", "text": "read a.rs"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}),
            json!({"role": "assistant", "content": null, "reasoning_content": "let me think",
                   "reasoning_details": [{"type": "reasoning.encrypted", "data": "xxx"}],
                   "tool_calls": [{"id": "toolu_01ABC", "type": "function",
                                   "function": {"name": "read_file", "arguments": "{\"path\":\"a.rs\"}", "thought_signature": "sig"}}]}),
            json!({"role": "tool", "tool_call_id": "toolu_01ABC", "content": "fn main() {}"}),
            json!({"role": "assistant", "content": "", "reasoning": "only thinking here"}),
            json!({"role": "tool", "tool_call_id": "call_unknown", "content": "stale result"}),
            json!({"role": "assistant", "content": "It is a main function."}),
            json!({"role": "user", "content": "thanks"}),
        ]
    }

    #[test]
    fn ingest_sanitizes_everything_model_bound() {
        let (conv, dropped) = ingest(
            &messy_history(),
            Some(&[
                json!({"type":"function","function":{"name":"read_file","parameters":{"type":"object"}}}),
            ]),
        );
        assert_eq!(conv.messages.len(), 7); // empty assistant removed
        assert_eq!(conv.tools.len(), 1);

        let call = &conv.messages[2];
        assert_eq!(call.role, Role::Assistant);
        assert_eq!(call.tool_calls.len(), 1);
        assert!(call.tool_calls[0].id.starts_with("rt_"));
        assert_eq!(call.tool_calls[0].name, "read_file");

        let result = &conv.messages[3];
        assert_eq!(result.role, Role::Tool);
        assert_eq!(
            result.tool_call_id.as_deref(),
            Some(call.tool_calls[0].id.as_str())
        );

        let orphan = &conv.messages[4];
        assert_eq!(orphan.role, Role::User);
        assert!(orphan.text.contains("stale result"));

        assert_eq!(conv.messages[1].images.len(), 1);
        assert_eq!(conv.messages[1].text, "read a.rs");

        assert_eq!(dropped.empty_assistant_messages, 1);
        assert_eq!(dropped.orphan_tool_results, 1);
        assert_eq!(dropped.remapped_tool_ids, 1);
        for f in [
            "reasoning",
            "reasoning_content",
            "reasoning_details",
            "tool_calls.function.thought_signature",
        ] {
            assert!(
                dropped.fields.contains(&f.to_string()),
                "{f} in {:?}",
                dropped.fields
            );
        }

        // nothing model-bound survives a round trip to the wire
        let wire = serde_json::to_string(&render_messages(&conv)).unwrap();
        for forbidden in [
            "reasoning",
            "signature",
            "thinking",
            "toolu_",
            "call_unknown",
        ] {
            assert!(!wire.contains(forbidden), "{forbidden} leaked: {wire}");
        }
    }

    #[test]
    fn router_ids_are_kept_so_the_mapping_is_stable_across_turns() {
        let msgs = vec![
            json!({"role": "user", "content": "x"}),
            json!({"role": "assistant", "tool_calls": [{"id": "rt_abc", "type": "function", "function": {"name": "f", "arguments": "{}"}}]}),
            json!({"role": "tool", "tool_call_id": "rt_abc", "content": "r"}),
        ];
        let (conv, dropped) = ingest(&msgs, None);
        assert_eq!(conv.messages[1].tool_calls[0].id, "rt_abc");
        assert_eq!(conv.messages[2].tool_call_id.as_deref(), Some("rt_abc"));
        assert_eq!(dropped.remapped_tool_ids, 0);
        assert!(dropped.is_empty());
    }

    #[test]
    fn non_string_arguments_are_serialized() {
        let msgs = vec![
            json!({"role": "assistant", "tool_calls": [{"id": "1", "function": {"name": "f", "arguments": {"a": 1}}}]}),
        ];
        let (conv, _) = ingest(&msgs, None);
        assert_eq!(conv.messages[0].tool_calls[0].arguments, r#"{"a":1}"#);
    }

    #[test]
    fn params_merge_max_tokens_variants_and_stop() {
        let r: ChatRequest = serde_json::from_value(json!({
            "model": "auto", "messages": [], "max_tokens": 10, "max_completion_tokens": 20,
            "stop": ["a", "b"], "prompt_cache_key": "zed-thread"
        }))
        .unwrap();
        let p = r.params();
        assert_eq!(p.max_tokens, Some(20));
        assert_eq!(p.stop, ["a", "b"]);
        assert!(r.extra.contains_key("prompt_cache_key"));
    }

    #[test]
    fn chunks_follow_openai_shape_and_hide_reasoning_when_asked() {
        let mut w = ChunkWriter::new("auto", ReasoningField::Reasoning);
        let c = w.chunk(&Event::Text("hi".into())).unwrap();
        assert_eq!(c["object"], "chat.completion.chunk");
        assert_eq!(c["choices"][0]["delta"]["content"], "hi");
        let c = w.chunk(&Event::Reasoning("hmm".into())).unwrap();
        assert_eq!(c["choices"][0]["delta"]["reasoning"], "hmm");
        assert_eq!(c["choices"][0]["delta"]["reasoning_content"], "hmm");
        let c = w
            .chunk(&Event::ToolCall(ToolCall {
                id: "rt_1".into(),
                name: "f".into(),
                arguments: "{}".into(),
            }))
            .unwrap();
        assert_eq!(c["choices"][0]["delta"]["tool_calls"][0]["index"], 0);
        let c = w.chunk(&Event::Done(FinishReason::ToolCalls)).unwrap();
        assert_eq!(c["choices"][0]["finish_reason"], "tool_calls");

        let mut hidden = ChunkWriter::new("auto", ReasoningField::None);
        assert!(hidden.chunk(&Event::Reasoning("x".into())).is_none());
    }

    #[test]
    fn complete_response_aggregates_events() {
        let w = ChunkWriter::new("auto", ReasoningField::Reasoning);
        let v = w.complete(&[
            Event::Reasoning("r".into()),
            Event::Text("a".into()),
            Event::Text("b".into()),
            Event::Usage {
                prompt_tokens: 3,
                completion_tokens: 2,
            },
            Event::Done(FinishReason::Stop),
        ]);
        assert_eq!(v["choices"][0]["message"]["content"], "ab");
        assert_eq!(v["choices"][0]["message"]["reasoning"], "r");
        assert_eq!(v["usage"]["total_tokens"], 5);
        assert_eq!(v["choices"][0]["finish_reason"], "stop");
    }

    #[test]
    fn citation_replaces_backend_reasoning_in_stream_and_response() {
        let events = [
            Event::Reasoning("private thought".into()),
            Event::Text("answer".into()),
            Event::Done(FinishReason::Stop),
        ];
        let response = ChunkWriter::new("auto", ReasoningField::Citation).complete(&events);
        let reasoning = response["choices"][0]["message"]["reasoning_content"]
            .as_str()
            .unwrap_or_default();
        assert!(reasoning.contains(crate::prompts::citation_of_the_day().as_str()));
        assert!(!reasoning.contains("private thought"));
        assert_eq!(response["choices"][0]["message"]["content"], "answer");

        let mut writer = ChunkWriter::new("auto", ReasoningField::Citation);
        let first = writer.chunk(&events[0]).unwrap();
        assert!(
            first["choices"][0]["delta"]["reasoning_content"]
                .as_str()
                .unwrap_or_default()
                .contains(crate::prompts::citation_of_the_day().as_str())
        );
        assert!(
            writer.chunk(&events[1]).unwrap()["choices"][0]["delta"]
                .get("reasoning_content")
                .is_none()
        );
    }

    #[test]
    fn every_finish_reason_has_its_wire_name() {
        for (reason, name) in [
            (FinishReason::Stop, "stop"),
            (FinishReason::ToolCalls, "tool_calls"),
            (FinishReason::Length, "length"),
            (FinishReason::ContentFilter, "content_filter"),
        ] {
            assert_eq!(reason.as_str(), name);
        }
    }

    #[test]
    fn reasoning_reaches_the_client_only_in_the_configured_fields() {
        let events = [
            Event::Reasoning("hmm".into()),
            Event::Text("ok".into()),
            Event::Done(FinishReason::Stop),
        ];
        let cases = [
            (
                ReasoningField::Reasoning,
                vec!["reasoning", "reasoning_content"],
            ),
            (ReasoningField::None, vec![]),
        ];
        for (field, keys) in cases {
            let whole = ChunkWriter::new("m", field).complete(&events);
            let message = &whole["choices"][0]["message"];
            assert_eq!(message["content"], "ok", "{field:?}");
            for key in ["reasoning", "reasoning_content"] {
                assert_eq!(
                    message.get(key).is_some(),
                    keys.contains(&key),
                    "{field:?} {key}"
                );
            }

            let mut streamer = ChunkWriter::new("m", field);
            let reasoning_delta = events
                .iter()
                .filter_map(|e| streamer.chunk(e))
                .map(|c| c["choices"][0]["delta"].clone())
                .find(|d| d.get("reasoning").is_some() || d.get("reasoning_content").is_some());
            let streamed: Vec<&str> = match &reasoning_delta {
                Some(d) => ["reasoning", "reasoning_content"]
                    .into_iter()
                    .filter(|key| d.get(*key).is_some())
                    .collect(),
                None => vec![],
            };
            assert_eq!(streamed, keys, "{field:?}");
        }
    }

    #[test]
    fn a_non_streamed_tool_call_has_null_content_and_no_text() {
        let call = ToolCall {
            id: "rt_1".into(),
            name: "ls".into(),
            arguments: "{}".into(),
        };
        let whole = ChunkWriter::new("m", ReasoningField::None)
            .complete(&[Event::ToolCall(call), Event::Done(FinishReason::ToolCalls)]);
        let message = &whole["choices"][0]["message"];
        assert!(message["content"].is_null());
        assert_eq!(message["tool_calls"][0]["function"]["name"], "ls");
        assert_eq!(whole["choices"][0]["finish_reason"], "tool_calls");
    }

    #[test]
    fn the_stop_sequence_may_be_one_string_or_a_list() {
        let one: ChatRequest =
            serde_json::from_value(json!({"model": "m", "stop": "END"})).unwrap();
        assert_eq!(one.params().stop, ["END"]);
        let many: ChatRequest =
            serde_json::from_value(json!({"model": "m", "stop": ["A", 3, "B"]})).unwrap();
        assert_eq!(many.params().stop, ["A", "B"]);
    }

    #[test]
    fn ingest_skips_what_it_cannot_read_and_keeps_the_rest() {
        let messages = vec![
            json!("just a string"),
            json!({"role": "function", "content": "not a role we know"}),
            json!({"role": "assistant", "content": null, "tool_calls": [
                {"id": "x", "type": "function", "function": {"name": "", "arguments": "{}"}},
                {"id": "y", "type": "function", "function": {"name": "ls"}}
            ]}),
            json!({"role": "user", "content": [
                {"type": "text"},
                {"type": "image_url", "image_url": {}},
                {"type": "input_audio", "data": "AAAA"}
            ]}),
            json!({"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}),
        ];
        let tools = [json!({"type": "function", "function": {"description": "no name"}})];
        let (conv, _) = ingest(&messages, Some(&tools));

        assert!(conv.tools.is_empty(), "a tool without a name is dropped");
        let roles: Vec<Role> = conv.messages.iter().map(|m| m.role).collect();
        assert_eq!(roles, [Role::Assistant, Role::User, Role::User]);
        let calls = &conv.messages[0].tool_calls;
        assert_eq!(calls.len(), 1, "the call without a name is dropped");
        assert_eq!(calls[0].name, "ls");
        assert_eq!(
            calls[0].arguments, "{}",
            "missing arguments default to {{}}"
        );
        assert_eq!(conv.messages[1].text, "");
        assert_eq!(conv.messages[2].images.len(), 1);
    }

    #[test]
    fn an_assistant_turn_with_text_and_calls_keeps_its_text() {
        let mut conv = Conversation::default();
        let mut turn = Message::text(Role::Assistant, "let me look");
        turn.tool_calls.push(ToolCall {
            id: "rt_1".into(),
            name: "ls".into(),
            arguments: "{}".into(),
        });
        conv.messages.push(turn);
        let rendered = render_messages(&conv);
        assert_eq!(rendered[0]["content"], "let me look");
        assert_eq!(rendered[0]["tool_calls"][0]["id"], "rt_1");
    }

    #[test]
    fn edge_shapes_of_tool_calls_and_images_render_as_expected() {
        // a call with no id from the client gets a fresh router id
        let messages = vec![
            json!({"role": "assistant", "content": "checking", "tool_calls": [
                {"type": "function", "function": {"name": "ls", "arguments": "{}"}}
            ]}),
        ];
        let (conv, _) = ingest(&messages, None);
        assert!(conv.messages[0].tool_calls[0].id.starts_with("rt_"));

        // an image without text renders as image parts only
        let mut images = Conversation::default();
        let mut picture = Message::text(Role::User, "");
        picture.images.push(Image {
            url: "data:image/png;base64,AAAA".into(),
        });
        images.messages.push(picture);
        let rendered = render_messages(&images);
        assert_eq!(rendered[0]["content"][0]["type"], "image_url");
        assert_eq!(rendered[0]["content"].as_array().unwrap().len(), 1);

        // a text answer that also made calls keeps its text
        let mut with_text = ChunkWriter::new("m", ReasoningField::None).complete(&[
            Event::Text("here".into()),
            Event::ToolCall(ToolCall {
                id: "rt_1".into(),
                name: "ls".into(),
                arguments: "{}".into(),
            }),
            Event::Done(FinishReason::ToolCalls),
        ]);
        assert_eq!(with_text["choices"][0]["message"]["content"], "here");
        with_text["choices"][0]["message"]["tool_calls"][0]["id"].take();
    }
}
