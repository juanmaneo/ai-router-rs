#![allow(clippy::expect_used)]
//! `ThinkSplitter`: inline `<think>` blocks split into reasoning and text.
use ai_router::backends::ThinkSplitter;
use ai_router::openai::Event;

fn run(chunks: &[&str]) -> (String, String) {
    let mut s = ThinkSplitter::default();
    let mut evs = Vec::new();
    for c in chunks {
        evs.extend(s.push(c));
    }
    evs.extend(s.finish());
    // The splitter only ever emits text and reasoning.
    let mut text = String::new();
    let mut reasoning = String::new();
    for e in evs {
        if let Event::Text(t) = &e {
            text.push_str(t);
        }
        if let Event::Reasoning(t) = &e {
            reasoning.push_str(t);
        }
    }
    (text, reasoning)
}

#[test]
fn plain_text_passes_through() {
    assert_eq!(
        run(&["hello ", "world"]),
        ("hello world".into(), String::new())
    );
}

#[test]
fn think_block_is_split_even_across_chunks() {
    let (t, r) = run(&["<thi", "nk>pla", "n</th", "ink>\nanswer"]);
    assert_eq!(t, "answer");
    assert_eq!(r, "plan");
}

#[test]
fn literal_tag_later_in_text_is_content() {
    let (t, r) = run(&["use the ", "<think> tag"]);
    assert_eq!(t, "use the <think> tag");
    assert_eq!(r, "");
}

#[test]
fn unterminated_think_is_reasoning() {
    let (t, r) = run(&["<think>still going"]);
    assert_eq!(t, "");
    assert_eq!(r, "still going");
}

#[test]
fn short_non_tag_start_is_flushed() {
    assert_eq!(run(&["<"]), ("<".into(), String::new()));
    assert_eq!(run(&["<a"]), ("<a".into(), String::new()));
}
