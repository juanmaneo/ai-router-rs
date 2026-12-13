//! Config accessors for the `openrouter` definition and the priority of OpenAI-compatible
//! hosts, as seen through `Config::from_toml_str`.
use ai_router::config::Config;

/// The three auto effort levels, each with one stage on the built-in `openai` provider.
const LEVELS: &str = r#"
[[profiles]]
name = "standard"

  [[profiles.stages]]
  name = "standard-luna"
  provider = "openai"
  model = "gpt-6-luna"

[[profiles]]
name = "medium"

  [[profiles.stages]]
  name = "medium-luna"
  provider = "openai"
  model = "gpt-6-luna"

[[profiles]]
name = "extra"

  [[profiles.stages]]
  name = "extra-luna"
  provider = "openai"
  model = "gpt-6-luna"

[[profiles]]
name = "max"

  [[profiles.stages]]
  name = "max-luna"
  provider = "openai"
  model = "gpt-6-luna"
"#;

fn load(extra: &str) -> Config {
    Config::from_toml_str(&format!("{LEVELS}\n{extra}")).expect("the test config should be valid")
}

#[test]
fn without_an_openrouter_definition_its_accessors_report_nothing_and_the_default_priority() {
    let config = load(
        "[[provider.definition]]\nname = \"zenmux\"\nbackend = \"openai_compat\"\nbase_url = \"https://zenmux.ai/api/v1\"\nmodels = [{ id = \"test-model\" }]\n",
    );
    assert!(
        config.openrouter_definition().is_none(),
        "no openrouter definition should be reported when none is declared"
    );
    assert!(
        config.openrouter().is_none(),
        "no enabled openrouter definition should be reported when none is declared"
    );
    assert_eq!(
        config.provider_priority("openrouter"),
        100,
        "an undeclared openrouter should take the default priority of 100"
    );
}

#[test]
fn an_enabled_openrouter_definition_supplies_its_priority_and_is_the_automatic_route() {
    let config = load(
        "[[provider.definition]]\nname = \"openrouter\"\nbackend = \"openai_compat\"\npriority = 7\nmodels = [{ id = \"openrouter/free\" }]\n",
    );
    let definition = config
        .openrouter_definition()
        .expect("a declared openrouter definition should be reported");
    assert_eq!(definition.name, "openrouter");
    assert!(
        config.openrouter().is_some(),
        "an enabled openrouter definition should be the automatic route"
    );
    assert_eq!(
        config.provider_priority("openrouter"),
        7,
        "openrouter should use the priority its definition declares"
    );
}

#[test]
fn a_disabled_openrouter_definition_is_kept_for_explicit_attempts_but_not_automatic_routing() {
    let config = load(
        "[[provider.definition]]\nname = \"openrouter\"\nbackend = \"openai_compat\"\nenabled = false\npriority = 9\nmodels = [{ id = \"openrouter/free\" }]\n[[provider.definition]]\nname = \"zenmux\"\nbackend = \"openai_compat\"\nbase_url = \"https://zenmux.ai/api/v1\"\nmodels = [{ id = \"test-model\" }]\n",
    );
    assert!(
        config.openrouter_definition().is_some(),
        "a disabled openrouter definition should still be reported for explicit skipped attempts"
    );
    assert!(
        config.openrouter().is_none(),
        "a disabled openrouter definition should not be an automatic route"
    );
    assert_eq!(
        config.provider_priority("openrouter"),
        9,
        "a disabled openrouter should still report the priority it declares"
    );
}

#[test]
fn an_openai_compat_host_takes_the_priority_of_the_definition_serving_its_endpoint() {
    let config = load(
        "[[provider.definition]]\nname = \"zenmux\"\nbackend = \"openai_compat\"\nbase_url = \"https://zenmux.ai/api/v1\"\npriority = 5\nmodels = [{ id = \"test-model\" }]\n",
    );
    assert_eq!(
        config.compat_host_priority("https://zenmux.ai/api/v1"),
        5,
        "a URL matching the zenmux endpoint should use zenmux's priority"
    );
    assert_eq!(
        config.compat_host_priority("https://zenmux.ai:8443/api/v1"),
        100,
        "the same host on another port is another endpoint and takes the default priority"
    );
}

#[test]
fn a_disabled_compat_endpoint_does_not_disable_a_sibling_on_the_same_host_and_another_port() {
    let config = load(
        "[[provider.definition]]\nname = \"off\"\nbackend = \"openai_compat\"\nbase_url = \"http://127.0.0.1:9001/v1\"\nenabled = false\nmodels = [{ id = \"off-model\" }]\n[[provider.definition]]\nname = \"on\"\nbackend = \"openai_compat\"\nbase_url = \"http://127.0.0.1:9002/v1\"\nenabled = true\nmodels = [{ id = \"on-model\" }]",
    );
    assert!(
        !config.compat_host_enabled("http://127.0.0.1:9001/v1"),
        "the disabled endpoint should stay disabled"
    );
    assert!(
        config.compat_host_enabled("http://127.0.0.1:9002/v1"),
        "an enabled endpoint must not inherit the disabled state of a sibling on the same host"
    );
}

#[test]
fn hostless_urls_do_not_match_an_openai_compat_endpoint_policy() {
    let config = load(
        "[[provider.definition]]\nname = \"restricted\"\nbackend = \"openai_compat\"\nbase_url = \"https://restricted.example/v1\"\nenabled = false\npriority = 7\nmodels = [{ id = \"allowed\" }]\n[[provider.definition]]\nname = \"zenmux\"\nbackend = \"openai_compat\"\nbase_url = \"https://zenmux.ai/api/v1\"\nmodels = [{ id = \"test-model\" }]\n",
    );
    assert_eq!(
        config.compat_host_priority("https://restricted.example/v1"),
        7
    );
    assert!(!config.compat_host_enabled("https://restricted.example/v1"));
    assert!(!config.compat_model_allowed("https://restricted.example/v1", "unlisted"));
    for endpoint in [
        "mailto:admin@restricted.example",
        "file:///restricted.example/v1",
        "data:text/plain,restricted.example",
    ] {
        let parsed = reqwest::Url::parse(endpoint).expect("the endpoint should be a valid URL");
        assert!(parsed.host_str().is_none(), "this URL should have no host");
        assert_eq!(config.compat_host_priority(endpoint), 100, "{endpoint}");
        assert!(config.compat_host_enabled(endpoint), "{endpoint}");
        assert!(
            config.compat_model_allowed(endpoint, "unlisted"),
            "{endpoint}"
        );
    }
}

#[test]
fn level_effort_is_allowed_with_an_ollama_or_gemini_alternate() {
    for (backend, hosts) in [
        ("ollama", "hosts = [\"http://127.0.0.1:11434\"]"),
        ("gemini", ""),
    ] {
        let stages = LEVELS
            .replace("model = \"gpt-6-luna\"", "model = \"shared\"")
            .replace(
                "provider = \"openai\"",
                &format!(
                    "provider = \"openai\"\nalternate_providers = [\"{backend}\"]\neffort = \"high\""
                ),
            );
        let text = format!(
            r#"{stages}
[[provider.definition]]
name = "openai"
backend = "openai"
enabled = false
models = [{{ id = "gpt-6-luna", alias = "shared" }}]

[[provider.definition]]
name = "{backend}"
backend = "{backend}"
{hosts}
models = [{{ id = "alternate-model", alias = "shared" }}]
"#
        );
        let config = Config::from_toml_str(&text)
            .expect("an alternate that does not infer effort must not reject the primary's effort");
        assert!(!config.provider_enabled("openai"));
        assert!(config.provider_enabled(backend));
        for profile in &config.profiles {
            let stage = &profile.stages[0];
            assert_eq!(stage.effort.as_deref(), Some("high"));
            assert_eq!(stage.alternate_providers, [backend]);
            assert_eq!(
                config
                    .provider(backend)
                    .expect("the alternate should be defined")
                    .resolve_model(&stage.model)
                    .as_deref(),
                Some("alternate-model")
            );
        }
    }
}

#[test]
fn an_openai_compat_host_without_a_definition_takes_the_default_priority() {
    let config = load(
        "[[provider.definition]]\nname = \"zenmux\"\nbackend = \"openai_compat\"\nbase_url = \"https://zenmux.ai/api/v1\"\npriority = 5\nmodels = [{ id = \"test-model\" }]\n",
    );
    assert_eq!(
        config.compat_host_priority("https://unknown.example/v1"),
        100,
        "an endpoint no definition serves should take the default priority of 100"
    );
}
