//! Profiles and pipelines, where the chain's shape decides what happens after the answer.

use crate::support as common;

use ai_router::ir::{Conversation, ToolDef};
use common::*;
use serde_json::{Value, json};
use std::time::Duration;

fn user(text: &str) -> Value {
    json!([{"role": "user", "content": text}])
}

const ASK: &str = "Write a function in Rust that adds two numbers";

const RUST_ONE_STAGE: &str = r#"
[[profiles]]
name = "rust"
languages = ["rust"]
tasks = ["codegen"]

  [[profiles.stages]]
  name = "draft"
  tier = "local"
  model = "draft-m"
  prompt = "draft"
"#;

/// The `standard`, `extra` and `max` profiles that auto effort needs. Each has one stage
/// that calls `model` on `provider`, so every level draws from that same model.
fn level_profiles(provider: &str, model: &str) -> String {
    ["standard", "medium", "extra", "max"]
        .iter()
        .map(|level| {
            format!(
                r#"
[[profiles]]
name = "{level}"

  [[profiles.stages]]
  name = "{level}-model"
  provider = "{provider}"
  model = "{model}"
  prompt = "passthrough"
"#
            )
        })
        .collect()
}

/// An `ollama` provider serving `model` at `hosts` (a TOML line, or empty to use the
/// local tier's hosts), followed by the auto effort level profiles that draw from it.
fn ollama_pool(hosts: &str, model: &str) -> String {
    format!(
        r#"
[[provider.definition]]
name = "ollama"
backend = "ollama"
{hosts}
models = [{{ id = "{model}" }}]
{}"#,
        level_profiles("ollama", model)
    )
}

#[tokio::test]
async fn a_profile_is_retried_when_auto_recovers_on_its_stage_model() {
    let local = spawn_ollama(&["draft-m"], &["draft-m"]).await;
    let mut toml = format!(
        r#"
[router]
log_decisions = ""
breaker_failures = 5
first_event_timeout_seconds = 20

[router.timeout_estimator]
enabled = false

[[tiers]]
name = "local"
backend = "ollama"
hosts = ["{}"]
models = ["draft-m"]
num_ctx = 32768

[[profiles]]
name = "rust"
languages = ["rust"]
tasks = ["codegen"]

  [[profiles.stages]]
  name = "draft"
  tier = "local"
  model = "draft-m"
  prompt = "draft"
"#,
        local.url
    );
    toml.push_str(&ollama_pool("", "draft-m"));
    let h = start(&toml).await;
    local.set(|behavior| {
        behavior.model_error_sequences.insert(
            "draft-m:latest".into(),
            vec![(500, "temporary model error".into())],
        );
    });

    let response = h.chat("auto", user(ASK), false).await;
    assert_eq!(response.status, 200, "{}", response.body);
    assert_eq!(
        response.header("x-ai-router-profile"),
        "rust",
        "{}; reason={}",
        response.body,
        response.header("x-ai-router-reason")
    );
    assert!(
        response.body.contains("reply from draft-m"),
        "{}",
        response.body
    );
    assert_eq!(
        local.count("/api/chat"),
        3,
        "initial profile attempt, auto response, and profile retry"
    );
}

#[tokio::test]
async fn a_failed_intermediate_stage_is_skipped_and_the_pipeline_continues() {
    let draft = spawn_compat().await;
    let final_stage = spawn_compat().await;
    let mut toml = format!(
        r#"
[router]
log_decisions = ""
first_event_timeout_seconds = 20

[router.timeout_estimator]
enabled = false

[[provider.definition]]
name = "draft-cloud"
backend = "openai_compat"
base_url = "{}"
api_key = "test-key"
models = [{{ id = "draft-model" }}]

[[provider.definition]]
name = "final-cloud"
backend = "openai_compat"
base_url = "{}"
api_key = "test-key"
models = [{{ id = "final-model" }}]

[[profiles]]
name = "rust"
tasks = ["codegen"]

  [[profiles.stages]]
  name = "draft"
  provider = "draft-cloud"
  model = "draft-model"
  prompt = "draft"

  [[profiles.stages]]
  name = "final"
  provider = "final-cloud"
  model = "final-model"
  prompt = "refine"
  input = "request+previous"
"#,
        draft.url, final_stage.url
    );
    toml.push_str(DISABLED_LEVEL_PROFILES);
    let harness = start(&toml).await;
    draft.set(|behavior| {
        behavior.model_errors.insert(
            "draft-model".into(),
            (500, "draft stage unavailable".into()),
        );
    });

    let response = harness.chat("auto", user(ASK), false).await;

    assert_eq!(response.status, 200, "{}", response.body);
    assert_eq!(response.header("x-ai-router-profile"), "rust");
    assert_eq!(
        response.answer(),
        "reply from final-model",
        "the final stage should answer after the intermediate stage fails: {}",
        response.body
    );
    assert!(
        response.body.contains("stage 1/2 draft")
            && response.body.contains("done in ")
            && response.body.contains("skipping to the next stage")
            && response.body.contains("stage 2/2 final"),
        "the failed stage should be timed and skipped before the next stage: {}",
        response.body
    );
    assert!(
        !response.body.contains("switching to auto"),
        "an intermediate stage failure must not trigger mode fallback: {}",
        response.body
    );
    assert!(draft.count("/v1/chat/completions") >= 1);
    assert_eq!(final_stage.count("/v1/chat/completions"), 1);
}

#[tokio::test]
async fn auto_stream_failure_falls_back_to_cycle() {
    let stage_cloud = spawn_compat().await;
    let auto_local = spawn_ollama(&["auto-model:latest"], &["auto-model:latest"]).await;
    let stage_url = stage_cloud.url.clone();
    let auto_url = auto_local.url.clone();
    let mut toml = format!(
        r#"
[router]
log_decisions = ""
breaker_failures = 5
first_event_timeout_seconds = 20

[router.timeout_estimator]
enabled = false

[[provider.definition]]
name = "stage-cloud"
enabled = true
backend = "openai_compat"
base_url = "{}"
api_key = "test-key"
models = [{{ id = "stage-model" }}]
priority = 2

[[provider.definition]]
name = "ollama"
enabled = true
backend = "ollama"
hosts = ["{}"]
models = [{{ id = "auto-model:latest" }}]
priority = 3

[[profiles]]
name = "rust"
languages = ["rust"]
tasks = ["codegen"]

  [[profiles.stages]]
  name = "draft"
  provider = "stage-cloud"
  model = "stage-model"
  prompt = "draft"
"#,
        stage_url, auto_url
    );
    toml.push_str(&level_profiles("ollama", "auto-model:latest"));
    let harness = start(&toml).await;
    stage_cloud.set(|behavior| {
        behavior
            .model_errors
            .insert("stage-model".into(), (500, "stage failed".into()));
    });
    auto_local.set(|behavior| {
        behavior.model_stream_sequences.insert(
            "auto-model:latest".into(),
            vec![Some("auto stream broke".into()), None],
        );
    });

    let response = harness.chat("auto", user(ASK), false).await;
    assert_eq!(response.status, 200, "{}", response.body);
    assert_eq!(
        response.answer(),
        "reply from auto-model:latest",
        "cycle should retry the candidate whose auto stream failed: {}",
        response.body
    );
    assert!(
        response.body.contains("auto could not start")
            && response.body.contains("auto stream broke"),
        "the auto stream failure should be reported before the cycle answer: {}",
        response.body
    );
    assert!(
        response
            .header("x-ai-router-reason")
            .contains("cycle found ollama@")
            && response
                .header("x-ai-router-reason")
                .contains("auto-model:latest; restarted auto"),
        "cycle should find the candidate and restart auto: {}",
        response.header("x-ai-router-reason")
    );
    assert_eq!(
        auto_local.count("/api/chat"),
        3,
        "auto stream, cycle retry, and auto restart: {:?}",
        auto_local.seen("/api/chat")
    );
}

#[tokio::test]
async fn auto_failure_falls_back_to_cycle_and_retries_the_matching_profile() {
    let local = spawn_ollama(&["draft-m:latest"], &["draft-m:latest"]).await;
    let mut toml = format!(
        r#"
[router]
log_decisions = ""
breaker_failures = 5
first_event_timeout_seconds = 20

[router.timeout_estimator]
enabled = false

[[tiers]]
name = "local"
backend = "ollama"
hosts = ["{}"]
models = ["draft-m:latest"]
num_ctx = 32768

[[provider.definition]]
name = "ollama"
backend = "ollama"
hosts = ["{}"]
models = [{{ id = "draft-m:latest" }}]

[[profiles]]
name = "rust"
languages = ["rust"]
tasks = ["codegen"]

  [[profiles.stages]]
  name = "draft"
  tier = "local"
  model = "draft-m:latest"
  prompt = "draft"
"#,
        local.url, local.url
    );
    toml.push_str(&level_profiles("ollama", "draft-m:latest"));
    let h = start(&toml).await;
    local.set(|behavior| {
        behavior.model_error_sequences.insert(
            "draft-m:latest".into(),
            vec![
                (500, "profile attempt failed".into()),
                (500, "auto attempt failed".into()),
            ],
        );
    });

    let response = h.chat("auto", user(ASK), false).await;
    assert_eq!(response.status, 200, "{}", response.body);
    assert_eq!(response.header("x-ai-router-profile"), "rust");
    assert!(
        local.count("/api/chat") >= 4,
        "profile failure should reach auto, cycle, and the matching profile retry"
    );
    let body = response.json();
    let reasoning = body["choices"][0]["message"]["reasoning_content"]
        .as_str()
        .unwrap_or_default();
    assert!(reasoning.contains("switching to auto"), "{reasoning}");
    assert!(reasoning.contains("switching to cycle"), "{reasoning}");
}

/// One local model serving the profile, auto and cycle, so the outcome sequence of that model
/// scripts the whole fallback chain: profile, auto, cycle, restarted auto, profile retry.
fn single_model_fallback_config(url: &str) -> String {
    let levels = level_profiles("ollama", "draft-m:latest");
    format!(
        r#"
[router]
log_decisions = ""
breaker_failures = 20
first_event_timeout_seconds = 20

[router.timeout_estimator]
enabled = false

[[tiers]]
name = "local"
backend = "ollama"
hosts = ["{url}"]
models = ["draft-m:latest"]
num_ctx = 32768

[[provider.definition]]
name = "ollama"
backend = "ollama"
hosts = ["{url}"]
models = [{{ id = "draft-m:latest" }}]
{RUST_ONE_STAGE}{levels}"#
    )
}

fn scripted_outcomes(local: &Mock, outcomes: &[Option<u16>]) {
    local.set(|behavior| {
        behavior.model_outcome_sequences.insert(
            "draft-m:latest".into(),
            outcomes
                .iter()
                .map(|outcome| outcome.map(|status| (status, "scripted failure".into())))
                .collect(),
        );
    });
}

#[tokio::test]
async fn a_failed_profile_retry_retains_the_successful_auto_response() {
    let local = spawn_ollama(&["draft-m"], &["draft-m"]).await;
    let h = start(&single_model_fallback_config(&local.url)).await;
    // profile fails, auto answers, the profile retry fails again
    scripted_outcomes(&local, &[Some(500), None, Some(500)]);

    let response = h.chat("auto", user(ASK), false).await;

    assert_eq!(response.status, 200, "{}", response.body);
    assert!(
        response.body.contains("retaining the auto response"),
        "the failed profile retry should keep the auto answer: {}",
        response.body
    );
    assert!(
        response
            .header("x-ai-router-reason")
            .contains("fallback to auto"),
        "the auto answer should be the selected one: {}",
        response.header("x-ai-router-reason")
    );
}

#[tokio::test]
async fn a_failed_profile_retry_retains_the_restarted_auto_response() {
    let local = spawn_ollama(&["draft-m"], &["draft-m"]).await;
    let h = start(&single_model_fallback_config(&local.url)).await;
    // profile and auto fail, cycle answers, auto restarts, the profile retry fails
    scripted_outcomes(&local, &[Some(500), Some(500), None, None, Some(500)]);

    let response = h.chat("auto", user(ASK), false).await;

    assert_eq!(response.status, 200, "{}", response.body);
    assert!(
        response
            .body
            .contains("retaining the restarted auto response"),
        "the failed profile retry should keep the restarted auto answer: {}",
        response.body
    );
    assert!(
        response
            .header("x-ai-router-reason")
            .contains("restarted auto"),
        "the restarted auto answer should be the selected one: {}",
        response.header("x-ai-router-reason")
    );
}

#[tokio::test]
async fn a_failed_profile_retry_retains_the_cycle_response() {
    let local = spawn_ollama(&["draft-m"], &["draft-m"]).await;
    let h = start(&single_model_fallback_config(&local.url)).await;
    // profile and auto fail, cycle answers, auto restart fails, the profile retry fails
    scripted_outcomes(&local, &[Some(500), Some(500), None, Some(500), Some(500)]);

    let response = h.chat("auto", user(ASK), false).await;

    assert_eq!(response.status, 200, "{}", response.body);
    assert!(
        response.body.contains("retaining the cycle response"),
        "the failed profile retry should keep the cycle answer: {}",
        response.body
    );
    assert!(
        response
            .header("x-ai-router-reason")
            .contains("fallback to cycle"),
        "the cycle answer should be the selected one: {}",
        response.header("x-ai-router-reason")
    );
}

#[tokio::test]
async fn the_estimated_deadline_covers_the_final_stage_model_call() {
    let local = spawn_ollama(&[QWEN, "draft-m:latest"], &[QWEN]).await;
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let (cloud, gem) = (spawn_compat().await, spawn_compat().await);
    cloud.set(|behavior| behavior.reply = Reply::Text("1".into()));
    let profile = RUST_ONE_STAGE.replace("draft-m", QWEN).replace(
        "prompt = \"draft\"",
        "prompt = \"draft\"\ntimeout_seconds = 5",
    );
    let pool = ollama_pool(&format!("hosts = [\"{}\"]", remote.url), QWEN);
    let mut toml = config_with_levels(
        &local.url,
        &remote.url,
        &cloud.url,
        &gem.url,
        &pool,
        &profile,
    );
    toml = toml.replace(
        "[router.timeout_estimator]\nenabled = false",
        "[router.timeout_estimator]\nenabled = true\nmodel = \"claude-haiku-5-5\"\ntimeout_seconds = 1\nmin_stage_timeout_seconds = 1\nmax_stage_timeout_seconds = 5",
    );
    let h = start(&toml).await;
    local.set(|behavior| behavior.delay = Some(Duration::from_millis(1500)));

    let begun = std::time::Instant::now();
    let response = h.chat("auto", user(ASK), false).await;
    assert_eq!(response.status, 200, "{}", response.body);
    assert!(response.body.contains("timed out"), "{}", response.body);
    assert!(
        response.body.contains("switching to auto"),
        "{}",
        response.body
    );
    assert!(begun.elapsed() < Duration::from_secs(3));
    assert!(
        cloud.count("/v1/chat/completions") >= 1,
        "the timeout estimator should run before the stage call"
    );
}

#[tokio::test]
async fn a_slow_timeout_estimator_is_stopped_by_its_fixed_deadline() {
    let local = spawn_ollama(&[QWEN, "draft-m:latest"], &[QWEN]).await;
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let (cloud, gem) = (spawn_compat().await, spawn_compat().await);
    cloud.set(|behavior| behavior.delay = Some(Duration::from_millis(1500)));
    let profile = RUST_ONE_STAGE.replace(
        "prompt = \"draft\"",
        "prompt = \"draft\"\ntimeout_seconds = 5",
    );
    let mut toml = config(&local.url, &remote.url, &cloud.url, &gem.url, &profile);
    toml = toml.replace(
        "[router.timeout_estimator]\nenabled = false",
        "[router.timeout_estimator]\nenabled = true\nmodel = \"claude-haiku-5-5\"\ntimeout_seconds = 1\nmin_stage_timeout_seconds = 1\nmax_stage_timeout_seconds = 5",
    );
    let h = start(&toml).await;

    let begun = std::time::Instant::now();
    let response = h.chat("auto", user(ASK), false).await;
    assert_eq!(response.status, 200, "{}", response.body);
    assert!(begun.elapsed() < Duration::from_millis(1400));
    assert_eq!(cloud.count("/v1/chat/completions"), 1);
}

#[tokio::test]
async fn an_unparseable_timeout_estimate_uses_the_hard_cap() {
    let local = spawn_ollama(&[QWEN, "draft-m:latest"], &[QWEN]).await;
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let (cloud, gem) = (spawn_compat().await, spawn_compat().await);
    cloud.set(|behavior| behavior.reply = Reply::Text("about 30 seconds".into()));
    let profile = RUST_ONE_STAGE.replace(
        "prompt = \"draft\"",
        "prompt = \"draft\"\ntimeout_seconds = 5",
    );
    let mut toml = config(&local.url, &remote.url, &cloud.url, &gem.url, &profile);
    toml = toml.replace(
        "[router.timeout_estimator]\nenabled = false",
        "[router.timeout_estimator]\nenabled = true\nmodel = \"claude-haiku-5-5\"\ntimeout_seconds = 1\nmin_stage_timeout_seconds = 1\nmax_stage_timeout_seconds = 5",
    );
    let h = start(&toml).await;

    let response = h.chat("auto", user(ASK), false).await;
    assert_eq!(response.status, 200, "{}", response.body);
    assert_eq!(cloud.count("/v1/chat/completions"), 1);
    let prompt = cloud.seen("/v1/chat/completions")[0]["messages"][0]["content"].to_string();
    assert!(prompt.contains("Hard maximum: 5 seconds"), "{prompt}");
}

#[tokio::test]
async fn a_failing_timeout_estimator_falls_back_to_the_hard_cap() {
    let local = spawn_ollama(&[QWEN, "draft-m:latest"], &[QWEN]).await;
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let (cloud, gem) = (spawn_compat().await, spawn_compat().await);
    cloud.set(|behavior| behavior.status = Some(500));
    let mut toml = config(
        &local.url,
        &remote.url,
        &cloud.url,
        &gem.url,
        RUST_ONE_STAGE,
    );
    toml = toml.replace(
        "[router.timeout_estimator]\nenabled = false",
        "[router.timeout_estimator]\nenabled = true\nmodel = \"claude-haiku-5-5\"\ntimeout_seconds = 1",
    );
    let h = start(&toml).await;

    let response = h.chat("auto", user(ASK), false).await;
    assert_eq!(response.status, 200, "{}", response.body);
    assert!(
        response.body.contains("reply from draft-m"),
        "{}",
        response.body
    );
    assert_eq!(
        cloud.count("/v1/chat/completions"),
        2,
        "the estimator was asked, and retried once after the 5xx"
    );
}

/// A Rust profile whose only stage calls OpenAI directly (`provider = "openai"`),
/// pointed through `[cloud.openai_fallback]` at `{openai}`, with a memory-only cache.
fn openai_stage_profile(openai: &str) -> String {
    format!(
        r#"
[cloud.openai_fallback]
base_url = "{openai}"
api_key = "openai-key"
models = ["gpt-6-luna"]

[cache]
path = ""

[[profiles]]
name = "rust"
languages = ["rust"]
tasks = ["codegen"]

  [[profiles.stages]]
  name = "luna"
  tier = "cloud"
  provider = "openai"
  model = "gpt-6-luna"
  prompt = "draft"
"#
    )
}

#[tokio::test]
async fn an_openai_provider_stage_uses_the_openai_fallback_connection_and_the_cache() {
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let (cloud, gem, openai) = (
        spawn_compat().await,
        spawn_compat().await,
        spawn_compat().await,
    );
    let extra = openai_stage_profile(&openai.url);
    let h = start(&config(
        &local.url,
        &remote.url,
        &cloud.url,
        &gem.url,
        &extra,
    ))
    .await;

    for _ in 0..2 {
        let r = h.chat("auto", user(ASK), false).await;
        assert_eq!(r.status, 200, "{}", r.body);
        assert_eq!(r.header("x-ai-router-profile"), "rust");
        assert!(r.body.contains("reply from gpt-6-luna"), "{}", r.body);
    }
    assert_eq!(
        openai.count("/v1/chat/completions"),
        1,
        "the repeat is answered from the cache"
    );
    assert_eq!(
        cloud.count("/v1/chat/completions"),
        0,
        "Anthropic is not involved"
    );
}

#[tokio::test]
async fn the_gpt6_luna_timeout_estimator_uses_the_openai_fallback_connection() {
    let local = spawn_ollama(&[QWEN, "draft-m:latest"], &[QWEN]).await;
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let (cloud, gem, openai) = (
        spawn_compat().await,
        spawn_compat().await,
        spawn_compat().await,
    );
    openai.set(|behavior| behavior.reply = Reply::Text("30".into()));
    let extra = format!(
        "{RUST_ONE_STAGE}\n[cloud.openai_fallback]\nbase_url = \"{}\"\napi_key = \"openai-key\"\nmodels = [\"gpt-6-luna\"]\n",
        openai.url
    );
    let mut toml = config(&local.url, &remote.url, &cloud.url, &gem.url, &extra);
    toml = toml.replace(
        "[router.timeout_estimator]\nenabled = false",
        "[router.timeout_estimator]\nenabled = true\nmodel = \"gpt-6-luna\"\ntimeout_seconds = 1",
    );
    let h = start(&toml).await;

    let response = h.chat("auto", user(ASK), false).await;
    assert_eq!(response.status, 200, "{}", response.body);
    assert_eq!(openai.count("/v1/chat/completions"), 1);
    assert_eq!(
        openai.seen("/v1/chat/completions")[0]["model"],
        "gpt-6-luna"
    );
    assert_eq!(cloud.count("/v1/chat/completions"), 0);
}

#[tokio::test]
async fn a_pipeline_that_already_uses_the_autocomplete_model_does_not_reload_it() {
    let local = spawn_ollama(&[QWEN, "draft-m:latest"], &[QWEN]).await;
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let (cloud, gem) = (spawn_compat().await, spawn_compat().await);
    let extra = format!("{RUST_ONE_STAGE}\n[completion]\ntier = \"local\"\nmodel = \"draft-m\"\n");
    let h = start(&config(
        &local.url,
        &remote.url,
        &cloud.url,
        &gem.url,
        &extra,
    ))
    .await;
    let r = h.chat("auto", user(ASK), false).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.header("x-ai-router-profile"), "rust");
    assert_eq!(local.count("/api/generate"), 0, "nothing to load again");
}

#[tokio::test]
async fn a_pipeline_is_not_followed_by_a_reload_when_the_autocomplete_tier_has_no_host() {
    let local = spawn_ollama(&[QWEN, "draft-m:latest"], &[QWEN]).await;
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let (cloud, gem) = (spawn_compat().await, spawn_compat().await);
    let extra = format!("{RUST_ONE_STAGE}\n[completion]\ntier = \"cloud\"\nmodel = \"mellum\"\n");
    let h = start(&config(
        &local.url,
        &remote.url,
        &cloud.url,
        &gem.url,
        &extra,
    ))
    .await;
    let r = h.chat("auto", user(ASK), false).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.header("x-ai-router-profile"), "rust");
    assert_eq!(local.count("/api/generate"), 0);
}

#[tokio::test]
async fn the_autocomplete_model_is_reloaded_on_the_cpu_after_a_pipeline() {
    let local = spawn_ollama(&[QWEN, "draft-m:latest", "mellum:latest"], &[QWEN]).await;
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let (cloud, gem) = (spawn_compat().await, spawn_compat().await);
    let extra = format!("{RUST_ONE_STAGE}\n[completion]\ntier = \"local\"\nmodel = \"mellum\"\n");
    let h = start(&config(
        &local.url,
        &remote.url,
        &cloud.url,
        &gem.url,
        &extra,
    ))
    .await;
    let r = h.chat("auto", user(ASK), false).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.header("x-ai-router-profile"), "rust");
    // the re-warm runs in the background
    for _ in 0..100 {
        if local.count("/api/generate") > 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let warm = &local.seen("/api/generate")[0];
    assert_eq!(warm["model"], "mellum:latest");
    assert_eq!(warm["keep_alive"], -1);
    assert_eq!(warm["options"]["num_gpu"], 0);
    assert_eq!(warm["prompt"], "", "a warm-up uses an empty prompt");
    assert_eq!(warm["stream"], false);
}

#[tokio::test]
async fn a_named_ollama_stage_uses_its_provider_model_alias_for_tool_requests() {
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    let extra = format!(
        r#"
[[provider.definition]]
name = "private-ollama"
backend = "ollama"
models = [{{ id = "{QWEN}", alias = "draft" }}]
keep_alive = "45m"

[[profiles]]
name = "rust"
languages = ["rust"]
tasks = ["codegen"]

  [[profiles.stages]]
  name = "local-draft"
  provider = "private-ollama"
  model = "draft"
  prompt = "passthrough"
"#
    );
    let h = start(&config(
        &local.url,
        &local.url,
        "http://127.0.0.1:1",
        "http://127.0.0.1:1",
        &extra,
    ))
    .await;
    let response = h
        .post(
            "/v1/chat/completions",
            json!({
                "model": "auto",
                "stream": false,
                "tools": tools(),
                "messages": [{"role": "user", "content": ASK}]
            }),
        )
        .await;

    assert_eq!(response.status, 200, "{}", response.body);
    assert_eq!(response.header("x-ai-router-profile"), "rust");
    let requests = local.seen("/api/chat");
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0]["model"], QWEN);
    assert_eq!(requests[0]["keep_alive"], "45m");
    assert_eq!(requests[0]["tools"].as_array().map(Vec::len), Some(1));
}

#[tokio::test]
async fn named_ollama_profile_tool_support_uses_configured_hosts_without_aliases() {
    let capable = spawn_ollama(&[QWEN], &[QWEN]).await;
    let incapable = spawn_ollama(&[QWEN], &[]).await;
    let extra = |host: &str| {
        format!(
            r#"
[[provider.definition]]
name = "private-ollama"
backend = "ollama"
hosts = ["{host}"]
models = [{{ id = "{QWEN}" }}]

[[profiles]]
name = "rust"
languages = ["rust"]
tasks = ["codegen"]

  [[profiles.stages]]
  name = "local-draft"
  provider = "private-ollama"
  model = "{QWEN}"
  prompt = "passthrough"
"#
        )
    };
    let capable_harness = start(&config(
        &capable.url,
        &capable.url,
        "http://127.0.0.1:1",
        "http://127.0.0.1:1",
        &extra(&capable.url),
    ))
    .await;
    let incapable_harness = start(&config(
        &incapable.url,
        &incapable.url,
        "http://127.0.0.1:1",
        "http://127.0.0.1:1",
        &extra(&incapable.url),
    ))
    .await;
    let capable_profile = capable_harness
        .app
        .cfg
        .profiles
        .iter()
        .find(|profile| profile.name == "rust")
        .expect("configured profile should be present");
    let incapable_profile = incapable_harness
        .app
        .cfg
        .profiles
        .iter()
        .find(|profile| profile.name == "rust")
        .expect("configured profile should be present");
    let mut conversation = Conversation::default();
    conversation.tools.push(ToolDef {
        name: "list_files".into(),
        description: None,
        parameters: None,
    });

    assert!(
        ai_router::profiles::tools_ok(&capable_harness.app, capable_profile, &conversation).await,
        "a configured Ollama host with tool support should allow the profile"
    );
    assert!(
        !ai_router::profiles::tools_ok(&incapable_harness.app, incapable_profile, &conversation)
            .await,
        "a configured Ollama host without tool support should reject the profile"
    );
}

#[tokio::test]
async fn a_named_ollama_profile_is_retried_when_auto_recovers_on_its_stage_model() {
    let local = spawn_ollama(&["draft-m"], &["draft-m"]).await;
    let mut extra = format!(
        r#"
[router]
log_decisions = ""
breaker_failures = 5
first_event_timeout_seconds = 20

[router.timeout_estimator]
enabled = false

[[tiers]]
name = "local"
backend = "ollama"
hosts = ["{}"]
models = ["draft-m"]

[[provider.definition]]
name = "private-ollama"
backend = "ollama"
hosts = ["{}"]
models = [{{ id = "draft-m" }}]

[[profiles]]
name = "rust"
languages = ["rust"]
tasks = ["codegen"]

  [[profiles.stages]]
  name = "draft"
  provider = "private-ollama"
  model = "draft-m"
  prompt = "passthrough"
"#,
        local.url, local.url
    );
    extra.push_str(&level_profiles("private-ollama", "draft-m"));
    let harness = start(&extra).await;
    local.set(|behavior| {
        behavior.model_error_sequences.insert(
            "draft-m:latest".into(),
            vec![(500, "temporary model error".into())],
        );
    });

    let response = harness.chat("auto", user(ASK), false).await;
    assert_eq!(response.status, 200, "{}", response.body);
    assert_eq!(response.header("x-ai-router-profile"), "rust");
    assert_eq!(
        local.count("/api/chat"),
        3,
        "the named provider profile should fail, auto should recover, then the profile should retry"
    );
}

#[tokio::test]
async fn a_named_ollama_profile_uses_local_tier_hosts_when_retried() {
    let local = spawn_ollama(&["draft-m"], &["draft-m"]).await;
    let mut extra = format!(
        r#"
[router]
log_decisions = ""
breaker_failures = 5
first_event_timeout_seconds = 20

[router.timeout_estimator]
enabled = false

[[tiers]]
name = "local"
backend = "ollama"
hosts = ["{}"]
models = ["draft-m"]

[[provider.definition]]
name = "private-ollama"
backend = "ollama"
models = [{{ id = "draft-m", alias = "draft" }}]

[[profiles]]
name = "rust"
languages = ["rust"]
tasks = ["codegen"]

  [[profiles.stages]]
  name = "draft"
  provider = "private-ollama"
  model = "draft"
  prompt = "passthrough"
"#,
        local.url
    );
    extra.push_str(&level_profiles("private-ollama", "draft"));
    let harness = start(&extra).await;
    local.set(|behavior| {
        behavior.model_error_sequences.insert(
            "draft-m:latest".into(),
            vec![(500, "temporary model error".into())],
        );
    });

    let response = harness.chat("auto", user(ASK), false).await;
    assert_eq!(response.status, 200, "{}", response.body);
    assert_eq!(response.header("x-ai-router-profile"), "rust");
    assert_eq!(
        local.count("/api/chat"),
        3,
        "the aliased provider profile should fail, auto should recover, then the profile should retry"
    );
}

#[tokio::test]
async fn a_profile_that_ends_on_the_cloud_takes_requests_with_tools() {
    let local = spawn_ollama(&[QWEN], &[QWEN]).await;
    let remote = spawn_ollama(&[QWEN], &[QWEN]).await;
    let (cloud, gem) = (spawn_compat().await, spawn_compat().await);
    let extra = r#"
[[profiles]]
name = "javascript"
languages = ["javascript"]

  [[profiles.stages]]
  name = "main"
  tier = "cloud"
  model = "claude-haiku-5-5"
  prompt = "passthrough"
"#;
    let h = start(&config(
        &local.url,
        &remote.url,
        &cloud.url,
        &gem.url,
        extra,
    ))
    .await;
    let tools =
        json!([{"type": "function", "function": {"name": "ls", "parameters": {"type": "object"}}}]);
    let r = h
        .post(
            "/v1/chat/completions",
            json!({"model": "auto", "stream": false, "tools": tools,
                   "messages": [{"role": "user", "content": "rename this javascript variable"}]}),
        )
        .await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.header("x-ai-router-profile"), "javascript");
    assert_eq!(r.header("x-ai-router-backend"), "pipeline:javascript");
    assert_eq!(cloud.count("/v1/chat/completions"), 1, "the cloud answered");
}

const REFUSAL: &str = "REFUSAL_MARKER I cannot help with that";
const QUOTA_MARKER: &str = "QUOTA_MARKER exceeded your quota";

/// Two providers: `draft-cloud` (plus `draft-alternate` when `alternate` is set) feeding
/// a `final-cloud` stage that receives the request and the previous stage's output.
fn two_stage_config(draft: &Mock, alternate: Option<&Mock>, final_stage: &Mock) -> String {
    let alternate_provider = alternate.map_or_else(String::new, |mock| {
        format!(
            r#"
[[provider.definition]]
name = "draft-alternate"
backend = "openai_compat"
base_url = "{}"
api_key = "test-key"
models = [{{ id = "draft-model" }}]
"#,
            mock.url
        )
    });
    let alternates = if alternate.is_some() {
        "alternate_providers = [\"draft-alternate\"]"
    } else {
        ""
    };
    format!(
        r#"
[router]
log_decisions = ""
first_event_timeout_seconds = 20

[router.timeout_estimator]
enabled = false

[[provider.definition]]
name = "draft-cloud"
backend = "openai_compat"
base_url = "{}"
api_key = "test-key"
models = [{{ id = "draft-model" }}]
{alternate_provider}
[[provider.definition]]
name = "final-cloud"
backend = "openai_compat"
base_url = "{}"
api_key = "test-key"
models = [{{ id = "final-model" }}]

[[profiles]]
name = "rust"
tasks = ["codegen"]

  [[profiles.stages]]
  name = "draft"
  provider = "draft-cloud"
  {alternates}
  model = "draft-model"
  prompt = "draft"

  [[profiles.stages]]
  name = "final"
  provider = "final-cloud"
  model = "final-model"
  prompt = "refine"
  input = "request+previous"
{DISABLED_LEVEL_PROFILES}"#,
        draft.url, final_stage.url
    )
}

#[tokio::test]
async fn an_intermediate_content_filter_refusal_is_not_forwarded_to_the_next_stage() {
    let draft = spawn_compat().await;
    let final_stage = spawn_compat().await;
    let harness = start(&two_stage_config(&draft, None, &final_stage)).await;
    let refusal_stream = [
        json!({"choices": [{"index": 0, "delta": {"content": REFUSAL}}]}),
        json!({"choices": [{"index": 0, "delta": {}, "finish_reason": "content_filter"}]}),
    ]
    .iter()
    .map(|event| format!("data: {event}\n\n"))
    .chain(["data: [DONE]\n\n".to_owned()])
    .collect::<String>();
    draft.set(|behavior| behavior.raw = Some(refusal_stream));

    let response = harness.chat("auto", user(ASK), false).await;

    assert_eq!(response.status, 200, "{}", response.body);
    assert_eq!(response.header("x-ai-router-profile"), "rust");
    assert_eq!(
        final_stage.count("/v1/chat/completions"),
        1,
        "the final stage should still run: {}",
        response.body
    );
    let final_request = final_stage.seen("/v1/chat/completions")[0].to_string();
    assert!(
        !final_request.contains("REFUSAL_MARKER"),
        "a content-filter refusal from an intermediate stage must not reach the next stage: {final_request}"
    );
    assert!(
        !response.body.contains("REFUSAL_MARKER"),
        "the refusal must not be forwarded to the client: {}",
        response.body
    );
    assert_eq!(
        response.answer(),
        "reply from final-model",
        "{}",
        response.body
    );
}

#[tokio::test]
async fn a_quota_failure_followed_by_success_does_not_contaminate_the_next_stage() {
    let draft = spawn_compat().await;
    let alternate = spawn_compat().await;
    let final_stage = spawn_compat().await;
    let harness = start(&two_stage_config(&draft, Some(&alternate), &final_stage)).await;
    draft.set(|behavior| {
        behavior.model_errors.insert(
            "draft-model".into(),
            (
                429,
                format!(r#"{{"error":{{"message":"{QUOTA_MARKER}"}}}}"#),
            ),
        );
    });

    let response = harness.chat("auto", user(ASK), false).await;

    assert_eq!(response.status, 200, "{}", response.body);
    assert_eq!(
        response.answer(),
        "reply from final-model",
        "{}",
        response.body
    );
    assert_eq!(
        draft.count("/v1/chat/completions"),
        1,
        "the quota-limited provider is tried once"
    );
    assert_eq!(
        alternate.count("/v1/chat/completions"),
        1,
        "the alternate provider answers the draft stage"
    );
    assert_eq!(final_stage.count("/v1/chat/completions"), 1);
    let final_request = final_stage.seen("/v1/chat/completions")[0].to_string();
    assert!(
        final_request.contains("reply from draft-model"),
        "the next stage should receive the successful draft output: {final_request}"
    );
    assert!(
        !final_request.contains("QUOTA_MARKER"),
        "the earlier quota failure must not leak into the next stage: {final_request}"
    );
}
