#![deny(clippy::unwrap_used, clippy::expect_used)]
//! OpenAI Chat Completions wire types (what Zed and other clients send and
//! expect) plus ingest into the IR and rendering of responses.
//!
//! Ingest is lenient on purpose: anything that is not a neutral part is
//! dropped and logged, never rejected. The router separately consumes supported
//! provider controls such as `reasoning_effort` when it selects a backend.

use crate::ir::{self, Conversation, Image, Message, Role, ToolCall, ToolDef};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::{HashMap, HashSet};

/// Request fields the router understands. Everything else (`prompt_cache_key`,
/// `reasoning_effort`, ...) lands in `extra`. Provider-specific fields are not
/// forwarded wholesale because a strict backend may reject them.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChatRequest {
    /// Model identifier requested by the client.
    pub model: String,
    /// OpenAI-format conversation messages.
    #[serde(default)]
    pub messages: Vec<Value>,
    /// Whether the client requests a streamed response.
    #[serde(default)]
    pub stream: bool,
    /// Optional streaming response controls.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<Value>,
    /// Legacy maximum output-token limit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u64>,
    /// Preferred maximum output-token limit when supplied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_completion_tokens: Option<u64>,
    /// Sampling temperature requested by the client.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    /// Nucleus-sampling probability requested by the client.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    /// Stop sequence or sequence list supplied by the client.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop: Option<Value>,
    /// Tool definitions in OpenAI wire format.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<Value>>,
    /// Tool-selection policy supplied by the client.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<Value>,
    /// Whether the client permits parallel tool calls.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parallel_tool_calls: Option<bool>,
    /// Unrecognized request fields retained for inspection.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// Sampling and limit parameters that survive routing, backend-agnostic.
#[derive(Debug, Clone, Default)]
pub struct Params {
    /// Whether this non-streaming chat opts into Batch on eligible routes.
    pub prefer_batch: bool,
    /// Maximum generated token count, if specified.
    pub max_tokens: Option<u64>,
    /// Sampling temperature, if specified.
    pub temperature: Option<f32>,
    /// Nucleus-sampling probability, if specified.
    pub top_p: Option<f32>,
    /// Stop sequences to apply during generation.
    pub stop: Vec<String>,
    /// Tool-selection policy, if specified.
    pub tool_choice: Option<Value>,
    /// Whether multiple tool calls may be emitted together.
    pub parallel_tool_calls: Option<bool>,
}

impl ChatRequest {
    /// Removes sampling and tool controls from this request into backend-neutral parameters.
    pub fn take_params(&mut self) -> Params {
        let stop = match self.stop.take() {
            Some(Value::String(stop)) => vec![stop],
            Some(Value::Array(values)) => values
                .into_iter()
                .filter_map(|value| match value {
                    Value::String(stop) => Some(stop),
                    _ => None,
                })
                .collect(),
            _ => vec![],
        };
        Params {
            prefer_batch: false,
            max_tokens: self.max_completion_tokens.or(self.max_tokens),
            temperature: self.temperature,
            top_p: self.top_p,
            stop,
            tool_choice: self.tool_choice.take(),
            parallel_tool_calls: self.parallel_tool_calls,
        }
    }
}

/// What ingest threw away, for the log and for tests.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Dropped {
    /// Unrecognized or provider-specific fields omitted during ingest.
    pub fields: Vec<String>,
    /// Count of empty assistant messages removed.
    pub empty_assistant_messages: usize,
    /// Count of tool results whose calls were absent.
    pub orphan_tool_results: usize,
    /// Count of tool-call ids replaced with router-issued ids.
    pub remapped_tool_ids: usize,
}

impl Dropped {
    /// Returns whether ingest discarded or adjusted nothing.
    #[must_use]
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
pub fn ingest(messages: Vec<Value>, tools: Option<Vec<Value>>) -> (Conversation, Dropped) {
    let mut dropped = Dropped::default();
    let mut id_map: HashMap<String, String> = HashMap::new();
    let mut known_calls: HashSet<String> = HashSet::new();
    let mut conv = Conversation::default();

    for mut raw in messages {
        let Some(obj) = raw.as_object_mut() else {
            continue;
        };
        let role = match obj.get("role").and_then(Value::as_str) {
            Some("system") | Some("developer") => Role::System,
            Some("user") => Role::User,
            Some("assistant") => Role::Assistant,
            Some("tool") => Role::Tool,
            _ => continue,
        };
        let (text, images) = content_to_parts(obj.remove("content"));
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
                if let Some(calls) = obj.get_mut("tool_calls").and_then(Value::as_array_mut) {
                    for slot in calls {
                        let Value::Object(mut call) = std::mem::take(slot) else {
                            continue;
                        };
                        let foreign = match call.remove("id") {
                            Some(Value::String(id)) => id,
                            _ => String::new(),
                        };
                        let mut function = match call.remove("function") {
                            Some(Value::Object(function)) => function,
                            Some(_) => continue,
                            None => call,
                        };
                        let name = match function.remove("name") {
                            Some(Value::String(name)) if !name.is_empty() => name,
                            _ => continue,
                        };
                        let arguments = match function.remove("arguments") {
                            Some(Value::String(arguments)) => arguments,
                            Some(value) if !value.is_null() => value.to_string(),
                            _ => "{}".to_owned(),
                        };
                        if function.contains_key("thought_signature") {
                            dropped
                                .fields
                                .push("tool_calls.function.thought_signature".into());
                        }
                        let id = if foreign.starts_with("rt_") {
                            foreign
                        } else {
                            dropped.remapped_tool_ids += 1;
                            let new = ir::new_tool_call_id();
                            if !foreign.is_empty() {
                                id_map.insert(foreign, new.clone());
                            }
                            new
                        };
                        known_calls.insert(id.clone());
                        msg.tool_calls.push(ToolCall {
                            id,
                            name,
                            arguments,
                        });
                    }
                }
                crate::pricing::strip_summary(&mut msg.text);
                if msg.is_empty() {
                    dropped.empty_assistant_messages += 1;
                    continue;
                }
            }
            Role::Tool => {
                let foreign = obj
                    .remove("tool_call_id")
                    .and_then(|value| match value {
                        Value::String(foreign_id) => Some(foreign_id),
                        _ => None,
                    })
                    .unwrap_or_default();
                let id = id_map.get(&foreign).cloned().unwrap_or(foreign);
                if known_calls.contains(&id) {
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

    if let Some(listed) = tools {
        for entry in listed {
            let Value::Object(mut tool) = entry else {
                continue;
            };
            let mut function = match tool.remove("function") {
                Some(Value::Object(function)) => function,
                Some(_) => continue,
                None => tool,
            };
            let Some(Value::String(name)) = function.remove("name") else {
                continue;
            };
            let description = match function.remove("description") {
                Some(Value::String(description)) => Some(description),
                _ => None,
            };
            let parameters = function.remove("parameters");
            conv.tools.push(ToolDef {
                name,
                description,
                parameters,
            });
        }
    }
    dropped.fields.sort();
    dropped.fields.dedup();
    (conv, dropped)
}

fn content_to_parts(content: Option<Value>) -> (String, Vec<Image>) {
    match content {
        Some(Value::String(text)) => (text, vec![]),
        Some(Value::Array(parts)) => {
            let mut texts = Vec::new();
            let mut images = Vec::new();
            for entry in parts {
                let Value::Object(mut part) = entry else {
                    continue;
                };
                let Some(Value::String(kind)) = part.remove("type") else {
                    continue;
                };
                match kind.as_str() {
                    "text" => {
                        if let Some(Value::String(text)) = part.remove("text") {
                            texts.push(text);
                        }
                    }
                    "image_url" => {
                        if let Some(Value::Object(mut image_url)) = part.remove("image_url")
                            && let Some(Value::String(url)) = image_url.remove("url")
                        {
                            images.push(Image { url });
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
#[must_use]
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

/// Converts the conversation's tool definitions to OpenAI function objects.
#[must_use]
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

/// One streamed event in the router's internal, backend-neutral form.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Event {
    /// User-visible text emitted by a model.
    Text(String),
    /// Model-provided reasoning content.
    Reasoning(String),
    /// Router-generated status text, distinct from model-provided reasoning.
    Progress(String),
    /// A complete tool call (router id already assigned).
    ToolCall(ToolCall),
    /// Token counts reported for the completed request.
    Usage {
        /// Tokens consumed by the prompt.
        prompt_tokens: u64,
        /// Tokens generated in the response.
        completion_tokens: u64,
    },
    /// Marks completion of the response and its stopping condition.
    Done(FinishReason),
}

/// Describes why a model stopped generating a response.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    /// Generation ended normally.
    Stop,
    /// Generation ended by producing tool calls.
    ToolCalls,
    /// Generation reached its output limit.
    Length,
    /// Generation was stopped by a content filter.
    ContentFilter,
}

impl FinishReason {
    /// Returns the OpenAI-compatible wire name for this finish condition.
    #[must_use]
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
    provider: Option<String>,
    attribution_emitted: bool,
    citation_emitted: bool,
    citation: Option<String>,
    tool_index: usize,
}

fn append_reasoning_content(delta: &mut Value, text: &str) {
    let previous = delta["reasoning_content"].as_str().unwrap_or_default();
    let separator = if !previous.is_empty() && !previous.ends_with('\n') && !text.is_empty() {
        "\n"
    } else {
        ""
    };
    delta["reasoning_content"] = format!("{previous}{separator}{text}").into();
}

impl ChunkWriter {
    /// Creates a chunk serializer for a response and its reasoning-field policy.
    #[must_use]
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
            provider: None,
            attribution_emitted: false,
            citation_emitted: false,
            citation: None,
            tool_index: 0,
        }
    }

    /// Uses a preselected citation so the footer can repeat the exact same text.
    pub fn set_citation(&mut self, citation: String) {
        self.citation = Some(citation);
    }

    /// Adds the selected provider to the model identifier shown by the response.
    pub fn set_provider(&mut self, provider: &str) {
        self.provider = Some(provider.to_owned());
    }

    fn attribution(&self) -> Option<String> {
        self.provider
            .as_ref()
            .map(|provider| format!("Provider: {provider}\nModel: {}\n\n", self.model))
    }

    fn take_attribution(&mut self) -> Option<String> {
        if self.attribution_emitted {
            return None;
        }
        let attribution = self.attribution()?;
        self.attribution_emitted = true;
        Some(attribution)
    }

    /// A reasoning delta in both reasoning fields, the first one led by the attribution.
    fn reasoning_delta(&mut self, text: &str) -> Value {
        let attributed = format!("{}{text}", self.take_attribution().unwrap_or_default());
        serde_json::json!({"reasoning": attributed, "reasoning_content": attributed})
    }

    fn envelope(&self, delta: &Value, finish: Option<&str>, usage: Option<Value>) -> Value {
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
                self.envelope(&delta, None, None)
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
                    R::Reasoning => self.reasoning_delta(t),
                    R::None => return None,
                };
                self.envelope(&delta, None, None)
            }
            Event::Progress(text) => {
                let mut delta = serde_json::json!({});
                match self.reasoning_field {
                    R::Citation => {
                        self.add_citation(&mut delta);
                        append_reasoning_content(&mut delta, text);
                    }
                    R::Reasoning => delta = self.reasoning_delta(text),
                    R::None => return None,
                }
                self.envelope(&delta, None, None)
            }
            Event::ToolCall(c) => {
                let i = self.tool_index;
                self.tool_index += 1;
                let mut delta = serde_json::json!({"tool_calls": [{
                    "index": i, "id": c.id, "type": "function",
                    "function": {"name": c.name, "arguments": c.arguments}
                }]});
                self.add_citation(&mut delta);
                self.envelope(&delta, None, None)
            }
            Event::Usage {
                prompt_tokens,
                completion_tokens,
            } => self.envelope(
                &serde_json::json!({}),
                None,
                Some(serde_json::json!({
                    "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens
                })),
            ),
            Event::Done(r) => self.envelope(&serde_json::json!({}), Some(r.as_str()), None),
        })
    }

    fn add_citation(&mut self, delta: &mut Value) {
        if self.reasoning_field == crate::config::ReasoningField::Citation && !self.citation_emitted
        {
            let attribution = self.take_attribution().unwrap_or_default();
            let citation = self
                .citation
                .clone()
                .unwrap_or_else(|| crate::prompts::random_citation_for(&self.model));
            delta["reasoning_content"] = format!("{attribution}{citation}").into();
            self.citation_emitted = true;
        }
    }

    /// Builds a single non-streaming response from all events.
    #[must_use]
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
            let citation = self
                .citation
                .clone()
                .unwrap_or_else(|| crate::prompts::random_citation_for(&self.model));
            let attribution = self.attribution().unwrap_or_default();
            message["reasoning_content"] = if progress.is_empty() {
                format!("{attribution}{citation}")
            } else {
                format!("{attribution}{citation}\n{progress}")
            }
            .into();
        } else if self.reasoning_field == R::Reasoning
            && (!reasoning.is_empty() || !progress.is_empty())
        {
            reasoning.push_str(&progress);
            let attribution = self.attribution().unwrap_or_default();
            let attributed = format!("{attribution}{reasoning}");
            message["reasoning"] = attributed.as_str().into();
            message["reasoning_content"] = attributed.into();
        }
        serde_json::json!({
            "id": self.id, "object": "chat.completion", "created": self.created, "model": self.model,
            "choices": [{"index": 0, "message": message, "finish_reason": finish.as_str()}],
            "usage": usage
        })
    }
}
