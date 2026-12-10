//! Unit tests for `ai_router::openai`, exercising the public API.

use ai_router::config::ReasoningField;
use ai_router::ir::{Conversation, Image, Message, Role, ToolCall};
use ai_router::openai::*;

use serde_json::{Value, json};

/// A history as a Zed thread might hold it after a cloud turn with
/// thinking, a foreign tool id, an orphan tool result and an empty
/// assistant turn.
fn messy_history() -> Vec<Value> {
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
        messy_history(),
        Some(vec![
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

    let wire = serde_json::to_string(&render_messages(&conv)).expect("test setup failed");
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
    let (conv, dropped) = ingest(msgs, None);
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
    let (conv, _) = ingest(msgs, None);
    assert_eq!(conv.messages[0].tool_calls[0].arguments, r#"{"a":1}"#);
}

#[test]
fn params_merge_max_tokens_variants_and_stop() {
    let mut r: ChatRequest = serde_json::from_value(json!({
        "model": "auto", "messages": [], "max_tokens": 10, "max_completion_tokens": 20,
        "stop": ["a", "b"], "prompt_cache_key": "zed-thread"
    }))
    .expect("test setup failed");
    let p = r.take_params();
    assert_eq!(p.max_tokens, Some(20));
    assert_eq!(p.stop, ["a", "b"]);
    assert!(r.extra.contains_key("prompt_cache_key"));
}

#[test]
fn chunks_follow_openai_shape_and_hide_reasoning_when_asked() {
    let mut w = ChunkWriter::new("auto", ReasoningField::Reasoning);
    let c = w
        .chunk(&Event::Text("hi".into()))
        .expect("test setup failed");
    assert_eq!(c["object"], "chat.completion.chunk");
    assert_eq!(c["choices"][0]["delta"]["content"], "hi");
    let reasoning_chunk = w
        .chunk(&Event::Reasoning("hmm".into()))
        .expect("test setup failed");
    assert_eq!(reasoning_chunk["choices"][0]["delta"]["reasoning"], "hmm");
    assert_eq!(
        reasoning_chunk["choices"][0]["delta"]["reasoning_content"],
        "hmm"
    );
    let call_chunk = w
        .chunk(&Event::ToolCall(ToolCall {
            id: "rt_1".into(),
            name: "f".into(),
            arguments: "{}".into(),
        }))
        .expect("test setup failed");
    assert_eq!(
        call_chunk["choices"][0]["delta"]["tool_calls"][0]["index"],
        0
    );
    let done_chunk = w
        .chunk(&Event::Done(FinishReason::ToolCalls))
        .expect("test setup failed");
    assert_eq!(done_chunk["choices"][0]["finish_reason"], "tool_calls");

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
    let is_pool_citation = |text: &str| {
        ai_router::prompts::citations()
            .iter()
            .any(|citation| text.ends_with(&format!("{} ({})", citation.text, citation.source)))
    };
    let events = [
        Event::Reasoning("private thought".into()),
        Event::Text("answer".into()),
        Event::Done(FinishReason::Stop),
    ];
    let mut response_writer = ChunkWriter::new("openai/gpt-6-luna", ReasoningField::Citation);
    response_writer.set_provider("openrouter");
    let response = response_writer.complete(&events);
    let reasoning = response["choices"][0]["message"]["reasoning_content"]
        .as_str()
        .unwrap_or_default();
    assert!(reasoning.contains("Provider: openrouter"));
    assert!(reasoning.contains("Model: openai/gpt-6-luna"));
    assert!(is_pool_citation(reasoning));
    assert!(!reasoning.contains("private thought"));
    assert_eq!(response["choices"][0]["message"]["content"], "answer");

    let mut writer = ChunkWriter::new("openai/gpt-6-luna", ReasoningField::Citation);
    writer.set_provider("openrouter");
    let first = writer.chunk(&events[0]).expect("test setup failed");
    let streamed_reasoning = first["choices"][0]["delta"]["reasoning_content"]
        .as_str()
        .unwrap_or_default();
    assert!(streamed_reasoning.contains("Provider: openrouter"));
    assert!(streamed_reasoning.contains("Model: openai/gpt-6-luna"));
    assert!(is_pool_citation(streamed_reasoning));
    assert!(
        writer.chunk(&events[1]).expect("test setup failed")["choices"][0]["delta"]
            .get("reasoning_content")
            .is_none()
    );
}

#[test]
fn chunk_writer_reuses_a_preselected_citation() {
    let citation = "Machines take me by surprise with great frequency. (Alan Turing)".to_owned();
    let mut response_writer = ChunkWriter::new("test-model", ReasoningField::Citation);
    response_writer.set_citation(citation.clone());
    let response = response_writer.complete(&[Event::Text("answer".into())]);
    let reasoning = response["choices"][0]["message"]["reasoning_content"]
        .as_str()
        .unwrap_or_default();
    assert!(reasoning.ends_with(&citation));

    let mut stream_writer = ChunkWriter::new("test-model", ReasoningField::Citation);
    stream_writer.set_citation(citation.clone());
    let chunk = stream_writer
        .chunk(&Event::Text("answer".into()))
        .expect("text should produce a chunk");
    let streamed_reasoning = chunk["choices"][0]["delta"]["reasoning_content"]
        .as_str()
        .unwrap_or_default();
    assert!(streamed_reasoning.ends_with(&citation));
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
        let mut whole_writer = ChunkWriter::new("m", field);
        whole_writer.set_provider("openai");
        let whole = whole_writer.complete(&events);
        let message = &whole["choices"][0]["message"];
        assert_eq!(message["content"], "ok", "{field:?}");
        for key in ["reasoning", "reasoning_content"] {
            assert_eq!(
                message.get(key).is_some(),
                keys.contains(&key),
                "{field:?} {key}"
            );
        }
        if field == ReasoningField::Reasoning {
            assert!(
                message["reasoning_content"]
                    .as_str()
                    .expect("test setup failed")
                    .contains("Provider: openai")
            );
            assert!(
                message["reasoning_content"]
                    .as_str()
                    .expect("test setup failed")
                    .contains("Model: m")
            );
        }

        let mut streamer = ChunkWriter::new("m", field);
        streamer.set_provider("openai");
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
    let mut one: ChatRequest =
        serde_json::from_value(json!({"model": "m", "stop": "END"})).expect("test setup failed");
    assert_eq!(one.take_params().stop, ["END"]);
    let mut many: ChatRequest =
        serde_json::from_value(json!({"model": "m", "stop": ["A", 3, "B"]}))
            .expect("test setup failed");
    assert_eq!(many.take_params().stop, ["A", "B"]);
}

#[test]
fn ingest_skips_malformed_calls_tools_and_content_parts() {
    let messages = vec![
        json!({"role": "assistant", "tool_calls": [
            "not an object",
            {"function": null},
            {"name": "flat_call", "arguments": "{}"}
        ]}),
        json!({"role": "tool", "tool_call_id": 42, "content": "orphan"}),
        json!({"role": "user", "content": [
            true,
            {},
            {"type": 42}
        ]}),
    ];
    let tools = [
        json!("not an object"),
        json!({"function": false}),
        json!({"name": "flat_tool", "parameters": {"type": "object"}}),
    ];
    let (conv, dropped) = ingest(messages, Some(tools.to_vec()));

    assert_eq!(conv.messages[0].tool_calls.len(), 1);
    assert_eq!(conv.messages[0].tool_calls[0].name, "flat_call");
    assert_eq!(conv.messages[1].role, Role::User);
    assert!(conv.messages[1].text.contains("orphan"));
    assert_eq!(conv.messages[2].text, "");
    assert_eq!(conv.tools.len(), 1);
    assert_eq!(conv.tools[0].name, "flat_tool");
    assert_eq!(dropped.orphan_tool_results, 1);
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
    let (conv, _) = ingest(messages, Some(tools.to_vec()));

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
    let messages = vec![
        json!({"role": "assistant", "content": "checking", "tool_calls": [
            {"type": "function", "function": {"name": "ls", "arguments": "{}"}},
            {"id": "flat-id", "name": "flat_ls", "arguments": "{}"}
        ]}),
    ];
    let (conv, _) = ingest(messages, None);
    assert!(conv.messages[0].tool_calls[0].id.starts_with("rt_"));
    assert_eq!(conv.messages[0].tool_calls[1].name, "flat_ls");

    let mut images = Conversation::default();
    let mut picture = Message::text(Role::User, "");
    picture.images.push(Image {
        url: "data:image/png;base64,AAAA".into(),
    });
    images.messages.push(picture);
    let rendered = render_messages(&images);
    assert_eq!(rendered[0]["content"][0]["type"], "image_url");
    assert_eq!(
        rendered[0]["content"]
            .as_array()
            .expect("test setup failed")
            .len(),
        1
    );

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

fn reasoning_of(chunk: Option<Value>) -> (Value, Value) {
    let delta = &chunk.expect("visible reasoning makes a chunk")["choices"][0]["delta"];
    (
        delta["reasoning"].clone(),
        delta["reasoning_content"].clone(),
    )
}

#[test]
fn attribution_keeps_the_provider_url_scheme() {
    let mut writer = ChunkWriter::new("model", ReasoningField::Reasoning);
    writer.set_provider("https://api.anthropic.com/v1");
    let attributed = json!("Provider: https://api.anthropic.com/v1\nModel: model\n\nhmm");
    assert_eq!(
        reasoning_of(writer.chunk(&Event::Reasoning("hmm".into()))),
        (attributed.clone(), attributed)
    );
}

#[test]
fn attribution_and_reasoning_edge_cases_are_handled_once() {
    let mut no_provider = ChunkWriter::new("m", ReasoningField::Reasoning);
    assert_eq!(
        reasoning_of(no_provider.chunk(&Event::Reasoning("bare".into()))),
        (json!("bare"), json!("bare")),
        "without a provider there is nothing to attribute"
    );

    let mut writer = ChunkWriter::new("m", ReasoningField::Reasoning);
    writer.set_provider("ollama");
    let attributed = json!("Provider: ollama\nModel: m\n\nfirst");
    assert_eq!(
        reasoning_of(writer.chunk(&Event::Reasoning("first".into()))),
        (attributed.clone(), attributed)
    );
    assert_eq!(
        reasoning_of(writer.chunk(&Event::Reasoning("second".into()))),
        (json!("second"), json!("second")),
        "the attribution leads only the first reasoning"
    );
    assert_eq!(
        reasoning_of(writer.chunk(&Event::Progress("thinking".into()))),
        (json!("thinking"), json!("thinking")),
        "progress after the attribution is shown as it is"
    );

    let mut progress_first = ChunkWriter::new("m", ReasoningField::Reasoning);
    progress_first.set_provider("ollama");
    let attributed_progress = json!("Provider: ollama\nModel: m\n\nloading");
    assert_eq!(
        reasoning_of(progress_first.chunk(&Event::Progress("loading".into()))),
        (attributed_progress.clone(), attributed_progress),
        "progress before any reasoning carries the attribution"
    );

    let mut cited = ChunkWriter::new("m", ReasoningField::Citation);
    let text = cited
        .chunk(&Event::Text("answer".into()))
        .expect("text is always sent");
    let citation = text["choices"][0]["delta"]["reasoning_content"]
        .as_str()
        .expect("the first chunk carries the citation");
    assert!(
        !citation.starts_with("Provider:"),
        "without a provider the citation stands alone: {citation}"
    );
    assert!(
        cited.chunk(&Event::Reasoning("hidden".into())).is_none(),
        "once cited, backend reasoning is hidden"
    );

    let mut hidden = ChunkWriter::new("m", ReasoningField::None);
    assert!(hidden.chunk(&Event::Reasoning("hidden".into())).is_none());
    assert!(hidden.chunk(&Event::Progress("hidden".into())).is_none());
}
