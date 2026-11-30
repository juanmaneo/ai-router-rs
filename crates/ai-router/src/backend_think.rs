#![deny(clippy::unwrap_used, clippy::expect_used)]
//! Splits inline `<think>...</think>` blocks out of streamed text.
//!
//! Ollama normally returns thinking in a separate `thinking` field, but models
//! without a parser (and some OpenAI-compatible servers) emit it inline. This
//! makes sure it is always shown as reasoning and never ends up in content.

use crate::openai::Event;

const OPEN: &str = "<think>";
const CLOSE: &str = "</think>";

/// Separates inline thinking tags from streamed model text.
#[derive(Debug, Default)]
pub struct ThinkSplitter {
    in_think: bool,
    /// Tail of the previous chunk that might be the start of a tag.
    carry: String,
    /// Only a `<think>` at the very start of the answer opens a block; a
    /// literal `<think>` later in normal text (e.g. in code) is left alone.
    seen_content: bool,
}

impl ThinkSplitter {
    /// Processes a text chunk, preserving incomplete tags for the next chunk.
    pub fn push(&mut self, chunk: &str) -> Vec<Event> {
        let mut text = std::mem::take(&mut self.carry);
        text.push_str(chunk);
        let mut out = Vec::new();
        loop {
            if self.in_think {
                match text.find(CLOSE) {
                    Some(i) => {
                        emit(&mut out, Event::Reasoning(text[..i].to_owned()));
                        text = text[i + CLOSE.len()..].trim_start_matches('\n').to_owned();
                        self.in_think = false;
                        self.seen_content = true;
                    }
                    None => {
                        let keep = partial_suffix(&text, CLOSE);
                        let split = text.len() - keep;
                        emit(&mut out, Event::Reasoning(text[..split].to_owned()));
                        self.carry = text[split..].to_owned();
                        return out;
                    }
                }
            } else if !self.seen_content {
                let trimmed = text.trim_start();
                if let Some(after) = trimmed.strip_prefix(OPEN) {
                    text = after.to_owned();
                    self.in_think = true;
                } else if trimmed.is_empty() || OPEN.starts_with(trimmed) {
                    // could still become `<think>`: wait for more
                    self.carry = text;
                    return out;
                } else {
                    self.seen_content = true;
                }
            } else {
                emit(&mut out, Event::Text(text));
                return out;
            }
        }
    }

    /// Flushes whatever is held back at the end of the stream.
    pub fn finish(&mut self) -> Vec<Event> {
        let rest = std::mem::take(&mut self.carry);
        let mut out = Vec::new();
        if self.in_think {
            emit(&mut out, Event::Reasoning(rest));
        } else {
            emit(&mut out, Event::Text(rest));
        }
        out
    }
}

fn emit(out: &mut Vec<Event>, ev: Event) {
    match &ev {
        Event::Text(t) | Event::Reasoning(t) if t.is_empty() => {}
        _ => out.push(ev),
    }
}

/// Length of the longest suffix of `text` that is a proper prefix of `tag`.
fn partial_suffix(text: &str, tag: &str) -> usize {
    (1..tag.len())
        .rev()
        .find(|&n| {
            text.len() >= n
                && text.is_char_boundary(text.len() - n)
                && tag.starts_with(&text[text.len() - n..])
        })
        .unwrap_or(0)
}

#[cfg(test)]
#[path = "../tests/unit_backend_think.rs"]
mod tests;
