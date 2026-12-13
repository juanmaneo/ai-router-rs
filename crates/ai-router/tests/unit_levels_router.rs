//! Auto effort and tool-loop routing through the HTTP server: advancing past a stuck LAN
//! model, keeping a sticky target while it is not stuck, level stages on providers without
//! an endpoint, and the endpoint labels of coverage-goal requests.

use crate::support;

use serde_json::{Value, json};
use support::*;

fn user(text: &str) -> Value {
    json!([{"role": "user", "content": text}])
}

/// A conversation whose user turn is followed by `count` identical tool-call batches.
fn tool_batches(count: usize) -> Value {
    let mut messages = vec![json!({"role": "user", "content": "fix the build"})];
    for n in 0..count {
        messages.push(json!({
            "role": "assistant",
            "content": null,
            "tool_calls": [{
                "id": format!("call-{n}"),
                "type": "function",
                "function": {"name": "run_build", "arguments": "{}"}
            }]
        }));
        messages.push(json!({
            "role": "tool",
            "tool_call_id": format!("call-{n}"),
            "content": "build failed"
        }));
    }
    Value::Array(messages)
}

fn reasoning_content(response: &Resp) -> String {
    response.json()["choices"][0]["message"]["reasoning_content"]
        .as_str()
        .expect("reasoning_content is a string")
        .to_owned()
}

fn quoted(items: &[&str]) -> String {
    let inner: Vec<String> = items.iter().map(|item| format!("\"{item}\"")).collect();
    format!("[{}]", inner.join(", "))
}

fn base(tiers: &str, extra: &str) -> String {
    format!(
        r#"
[router]
log_decisions = ""
breaker_failures = 1
first_event_timeout_seconds = 20

[router.timeout_estimator]
enabled = false
{tiers}
{extra}
"#
    )
}

fn ollama_tier(name: &str, url: &str, models: &[&str]) -> String {
    format!(
        "[[tiers]]\nname = \"{name}\"\nbackend = \"ollama\"\nhosts = [\"{url}\"]\nmodels = {}\nnum_ctx = 32768\n",
        quoted(models)
    )
}

fn compat_tier(name: &str, url: &str, models: &[&str]) -> String {
    format!(
        "[[tiers]]\nname = \"{name}\"\nbackend = \"openai_compat\"\nbase_url = \"{url}\"\napi_key = \"lan-key\"\nmodels = {}\n",
        quoted(models)
    )
}

fn level(name: &str, stages: &[(&str, &str)]) -> String {
    let body: String = stages
        .iter()
        .enumerate()
        .map(|(index, (provider, model))| {
            // Only the first stage may forward the request as it is.
            let input = if index == 0 {
                String::new()
            } else {
                "prompt = \"draft\"\ninput = \"request\"\n".to_owned()
            };
            format!(
                "[[profiles.stages]]\nname = \"{name}-{index}\"\nprovider = \"{provider}\"\nmodel = \"{model}\"\n{input}"
            )
        })
        .collect();
    format!("[[profiles]]\nname = \"{name}\"\n{body}")
}

#[tokio::test]
async fn advance_past_a_discovered_ollama_model_serves_the_next_installed_model() {
    // The remote tier may come before the LAN Ollama step, so both orders are tried.
    // The order is a weighted random shuffle; 20 attempts make a run that never takes
    // the remote-first order, which the coverage gate needs, vanishingly unlikely.
    for attempt in 0..20 {
        let local = spawn_ollama(&["alpha", "beta", "gamma"], &["alpha", "beta", "gamma"]).await;
        let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
        let provider = format!(
            "[[provider.definition]]\nname = \"ollama\"\nbackend = \"ollama\"\nhosts = [\"{}\"]\nmodels = [{{ id = \"beta\" }}, {{ id = \"gamma\" }}]\n",
            local.url
        );
        let extra = format!("{provider}\n{DISABLED_LEVEL_PROFILES}");
        let h = start(&base(&ollama_tier("remote", &remote.url, &[QWEN]), &extra)).await;

        let first = h.chat("local/beta", user("fix the build"), false).await;
        assert_eq!(first.status, 200, "{}", first.body);
        assert!(
            first.answer().contains("reply from beta"),
            "the explicit LAN model should serve the first request (attempt {attempt}): {}",
            first.answer()
        );

        let second = h.chat("auto:local", tool_batches(2), false).await;
        assert_eq!(second.status, 200, "{}", second.body);
        assert!(
            second
                .header("x-ai-router-reason")
                .contains("stuck after 2 identical tool-call batches"),
            "two identical batches should advance the LAN chain (attempt {attempt}): {}",
            second.header("x-ai-router-reason")
        );
        assert!(
            second.answer().contains("reply from gamma"),
            "the stuck beta should advance to the next installed model, gamma, not stay on beta (attempt {attempt}): {}",
            second.answer()
        );
    }
}

#[tokio::test]
async fn advance_past_a_lan_compat_model_serves_the_other_model() {
    let lan = spawn_compat().await;
    let h = start(&base(
        &compat_tier("local", &lan.url, &["alpha", "beta"]),
        DISABLED_LEVEL_PROFILES,
    ))
    .await;

    let first = h.chat("local/beta", user("fix the build"), false).await;
    assert_eq!(first.status, 200, "{}", first.body);
    assert_eq!(first.answer(), "reply from beta");

    let second = h.chat("auto:local", tool_batches(2), false).await;
    assert_eq!(second.status, 200, "{}", second.body);
    assert_eq!(
        second.answer(),
        "reply from alpha",
        "a stuck beta should hand the request to alpha, the other LAN model"
    );
}

#[tokio::test]
async fn a_sticky_lan_compat_model_is_pinned_while_not_stuck() {
    let lan = spawn_compat().await;
    let h = start(&base(
        &compat_tier("local", &lan.url, &["alpha", "beta"]),
        DISABLED_LEVEL_PROFILES,
    ))
    .await;

    let first = h.chat("local/alpha", user("fix the build"), false).await;
    assert_eq!(first.status, 200, "{}", first.body);

    let second = h.chat("auto:local", tool_batches(1), false).await;
    assert_eq!(second.status, 200, "{}", second.body);
    assert!(
        second
            .header("x-ai-router-reason")
            .contains("tool loop: sticky to"),
        "one tool batch is not stuck, so the LAN model of the tool loop should be pinned: {}",
        second.header("x-ai-router-reason")
    );
    assert_eq!(
        second.answer(),
        "reply from alpha",
        "the pinned model should keep serving the tool loop"
    );
}

#[tokio::test]
async fn a_pinned_gemini_target_does_not_match_lan_steps() {
    let lan = spawn_ollama(&[QWEN], &[QWEN]).await;
    let gemini = spawn_compat().await;
    let extra = format!(
        "[cloud.quota_fallback]\nbackend = \"openai_compat\"\ndialect = \"gemini\"\nbase_url = \"{}\"\napi_key = \"gemini-key\"\nmodels = [\"gemini-flash-latest\"]\nimage_models = [\"gemini-flash-latest\"]\n\n{DISABLED_LEVEL_PROFILES}",
        gemini.url
    );
    let h = start(&base(&ollama_tier("local", &lan.url, &[QWEN]), &extra)).await;

    let first = h
        .chat("gemini/gemini-flash-latest", user("fix the build"), false)
        .await;
    assert_eq!(first.status, 200, "{}", first.body);
    assert_eq!(gemini.count("/v1/chat/completions"), 1);

    let second = h.chat("auto:local", tool_batches(1), false).await;
    assert_eq!(second.status, 200, "{}", second.body);
    assert_eq!(
        gemini.count("/v1/chat/completions"),
        1,
        "a LAN tool loop must not be pinned to the gemini quota fallback"
    );
    assert_eq!(
        lan.count("/api/chat"),
        1,
        "the LAN chain should serve the tool loop once the gemini pin is refused"
    );
    assert!(
        !second
            .header("x-ai-router-reason")
            .contains("tool loop: sticky"),
        "a gemini target must not be reported as a sticky LAN target: {}",
        second.header("x-ai-router-reason")
    );
}

#[tokio::test]
async fn a_stuck_lan_model_without_a_later_candidate_is_refused() {
    let lan = spawn_compat().await;
    let h = start(&base(
        &compat_tier("local", &lan.url, &["alpha"]),
        DISABLED_LEVEL_PROFILES,
    ))
    .await;

    let first = h.chat("local/alpha", user("fix the build"), false).await;
    assert_eq!(first.status, 200, "{}", first.body);

    let second = h.chat("auto:local", tool_batches(2), false).await;
    assert_eq!(second.status, 503, "{}", second.body);
    assert!(
        second
            .body
            .contains("no later configured model is available"),
        "a stuck LAN model with no other candidate should be refused: {}",
        second.body
    );
    assert_eq!(
        lan.count("/v1/chat/completions"),
        1,
        "the stuck request must not be sent to the LAN model again"
    );
}

#[tokio::test]
async fn a_pinned_openai_profile_stage_is_kept_across_tool_calls() {
    let openai = spawn_compat().await;
    // The config needs an enabled definition. It sits on another host, because a definition
    // on the fallback's host would supply that host's model allowlist.
    let extra = format!(
        "[[provider.definition]]\nname = \"idle\"\nbackend = \"openai_compat\"\nbase_url = \"http://idle.invalid:9/v1\"\napi_key = \"idle-key\"\nmodels = [{{ id = \"idle-model\" }}]\n\n[cloud.openai_fallback]\nbase_url = \"{}\"\napi_key = \"test-key\"\nmodels = [\"gpt-standard\", \"gpt-spare\", \"gpt-extra\", \"gpt-max\"]\n\n{}{}{}{}",
        openai.url,
        level(
            "standard",
            &[("openai", "gpt-standard"), ("openai", "gpt-spare")]
        ),
        level("medium", &[("openai", "gpt-extra")]),
        level("extra", &[("openai", "gpt-extra")]),
        level("max", &[("openai", "gpt-max")]),
    );
    let h = start(&base("", &extra)).await;

    let first = h.chat("auto", user("fix the build"), false).await;
    assert_eq!(first.status, 200, "{}", first.body);
    assert!(
        ["reply from gpt-standard", "reply from gpt-spare"].contains(&first.answer().as_str()),
        "a fresh request should be served by a standard stage: {}",
        first.answer()
    );

    let second = h.chat("auto", tool_batches(1), false).await;
    assert_eq!(second.status, 200, "{}", second.body);
    assert!(
        second
            .header("x-ai-router-reason")
            .contains("tool loop: sticky"),
        "the standard stage that served the thread should stay pinned: {}",
        second.header("x-ai-router-reason")
    );
    assert_eq!(
        second.answer(),
        first.answer(),
        "one tool batch is not stuck, so the same standard stage should answer"
    );
}

#[tokio::test]
async fn a_level_stage_on_anthropic_without_an_endpoint_is_dropped() {
    let gateway = spawn_compat().await;
    let extra = format!(
        "[[provider.definition]]\nname = \"gateway\"\nbackend = \"openai_compat\"\nbase_url = \"{}\"\napi_key = \"gateway-key\"\nmodels = [{{ id = \"standard-model\" }}, {{ id = \"extra-model\" }}, {{ id = \"max-model\" }}]\n\n{}{}{}{}",
        gateway.url,
        level(
            "standard",
            &[
                ("anthropic", "claude-haiku-5-5"),
                ("gateway", "standard-model")
            ]
        ),
        level("medium", &[("gateway", "extra-model")]),
        level("extra", &[("gateway", "extra-model")]),
        level("max", &[("gateway", "max-model")]),
    );
    let h = start(&base("", &extra)).await;

    let response = h.chat("auto", user("hello"), false).await;
    assert_eq!(response.status, 200, "{}", response.body);
    assert_eq!(
        response.answer(),
        "reply from standard-model",
        "an anthropic stage without a configured endpoint cannot run, so the next standard stage should"
    );
}

#[tokio::test]
async fn auto_local_serves_a_compat_lan_tier() {
    let lan = spawn_compat().await;
    let h = start(&base(
        &compat_tier("local", &lan.url, &["alpha"]),
        DISABLED_LEVEL_PROFILES,
    ))
    .await;

    let response = h.chat("auto:local", user("hello"), false).await;
    assert_eq!(response.status, 200, "{}", response.body);
    assert_eq!(
        response.answer(),
        "reply from alpha",
        "auto:local should use the LAN compat tier it is configured with"
    );
}

#[tokio::test]
async fn coverage_goal_labels_the_openai_fallback_by_its_endpoint() {
    let openai = spawn_compat().await;
    // The config needs an enabled provider definition; the coverage ladder never reaches it.
    // It sits on another host, because a definition on the fallback's host would supply that
    // host's model allowlist.
    let extra = format!(
        "[[provider.definition]]\nname = \"idle\"\nbackend = \"openai_compat\"\nbase_url = \"http://idle.invalid:9/v1\"\napi_key = \"idle-key\"\nmodels = [{{ id = \"idle-model\" }}]\n\n[cloud.openai_fallback]\nbase_url = \"{}\"\napi_key = \"test-key\"\nmodels = [\"gpt-6-luna\"]\n\n{DISABLED_LEVEL_PROFILES}",
        openai.url
    );
    let h = start(&base("", &extra)).await;

    let response = h
        .chat("auto", user("Get this crate to 100% test coverage"), false)
        .await;
    assert_eq!(response.status, 200, "{}", response.body);
    let attribution = reasoning_content(&response);
    let expected = format!("Provider: {}\n", openai.url);
    assert!(
        attribution.starts_with(&expected),
        "the coverage ladder's openai step should be attributed to its configured endpoint, http scheme included: {attribution}"
    );
}

#[tokio::test]
async fn a_coverage_ladder_rung_routes_through_its_provider_definition() {
    let openrouter = spawn_compat().await;
    let extra = format!(
        "[[provider.definition]]\nname = \"openrouter\"\nbackend = \"openai_compat\"\nbase_url = \"{}\"\napi_key = \"test-key\"\nmodels = [{{ id = \"openrouter/free\" }}]\n\n[coverage]\nattempts_per_rung = 5\n\n[[coverage.ladder]]\nprovider = \"openrouter\"\nmodel = \"openrouter/free\"\n\n{DISABLED_LEVEL_PROFILES}",
        openrouter.url
    );
    let h = start(&base("", &extra)).await;

    let response = h
        .chat("auto", user("Get this crate to 100% test coverage"), false)
        .await;
    assert_eq!(response.status, 200, "{}", response.body);
    assert_eq!(
        response.answer(),
        "reply from openrouter/free",
        "the ladder's openrouter rung should call the provider definition"
    );
    assert!(
        response
            .header("x-ai-router-reason")
            .contains("coverage goal, escalation rung 1 of 1 (openrouter/free)"),
        "the reason should name the definition rung's model: {}",
        response.header("x-ai-router-reason")
    );
}

#[tokio::test]
async fn an_ambiguous_provider_endpoint_is_labelled_https() {
    let gateway = spawn_compat().await;
    let definition = |name: &str| {
        format!(
            "[[provider.definition]]\nname = \"{name}\"\nbackend = \"openai_compat\"\nbase_url = \"{}\"\napi_key = \"gateway-key\"\nmodels = [{{ id = \"alpha\" }}]\n",
            gateway.url
        )
    };
    let extra = format!(
        "{}\n{}\n{DISABLED_LEVEL_PROFILES}",
        definition("gateway"),
        definition("gateway_twin")
    );
    let h = start(&base("", &extra)).await;

    let response = h.chat("gateway.alpha", user("hello"), false).await;
    assert_eq!(response.status, 200, "{}", response.body);
    let expected = format!(
        "Provider: https://{}\n",
        gateway.url.trim_start_matches("http://")
    );
    let attribution = reasoning_content(&response);
    assert!(
        attribution.starts_with(&expected),
        "two definitions share one endpoint, so no single endpoint names the backend and the attribution falls back to https: {attribution}"
    );
}

#[tokio::test]
async fn a_level_stage_serves_an_ollama_tag_that_its_whitelist_implies() {
    // Ollama reads `qwen3.6` and `qwen3.6:latest` as one model, so the whitelist admits the
    // tagged stage even though the exact-match alias lookup does not resolve it.
    let lan = spawn_ollama(&["qwen3.6:latest"], &["qwen3.6:latest"]).await;
    let extra = format!(
        "[[provider.definition]]\nname = \"lan\"\nbackend = \"ollama\"\nhosts = [\"{}\"]\nmodels = [{{ id = \"qwen3.6\" }}]\n\n{}{}{}{}",
        lan.url,
        level("standard", &[("lan", "qwen3.6:latest")]),
        level("medium", &[("lan", "qwen3.6:latest")]),
        level("extra", &[("lan", "qwen3.6:latest")]),
        level("max", &[("lan", "qwen3.6:latest")]),
    );
    let h = start(&base("", &extra)).await;

    let response = h.chat("auto", user("hello"), false).await;
    assert_eq!(response.status, 200, "{}", response.body);
    assert_eq!(
        response.answer(),
        "reply from qwen3.6:latest",
        "a standard stage naming the tagged model should be served, not dropped"
    );
    assert_eq!(
        lan.count("/api/chat"),
        1,
        "the LAN Ollama should serve the request once"
    );
}

#[tokio::test]
async fn a_stuck_lan_model_outside_the_tier_list_is_not_served_again() {
    let lan = spawn_ollama(&["alpha", "beta"], &["alpha", "beta"]).await;
    let h = start(&base(
        &ollama_tier("local", &lan.url, &["alpha"]),
        DISABLED_LEVEL_PROFILES,
    ))
    .await;

    let first = h.chat("local/beta", user("fix the build"), false).await;
    assert_eq!(first.status, 200, "{}", first.body);
    assert!(
        first.answer().contains("reply from beta"),
        "{}",
        first.answer()
    );

    let second = h.chat("auto:local", tool_batches(2), false).await;
    assert_eq!(second.status, 503, "{}", second.body);
    assert_eq!(
        lan.count("/api/chat"),
        1,
        "a stuck beta outside the tier's list must not be served again"
    );
}
