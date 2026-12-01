#![allow(clippy::expect_used)]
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
        "[[provider.definition]]\nname = \"zenmux\"\nbackend = \"openai_compat\"\nbase_url = \"https://zenmux.ai/api/v1\"\n",
    );
    assert!(
        config.openrouter_definition().is_none(),
        "no openrouter definition should be reported when none is declared"
    );
    assert!(
        config.openrouter().is_none(),
        "no enabled openrouter definition should be reported when none is declared"
    );
    assert!(
        !config.openrouter_enabled(),
        "openrouter should not be enabled when it is not declared"
    );
    assert_eq!(
        config.openrouter_priority(),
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
    assert!(config.openrouter_enabled());
    assert_eq!(
        config.openrouter_priority(),
        7,
        "openrouter should use the priority its definition declares"
    );
}

#[test]
fn a_disabled_openrouter_definition_is_kept_for_explicit_attempts_but_not_automatic_routing() {
    let config = load(
        "[[provider.definition]]\nname = \"openrouter\"\nbackend = \"openai_compat\"\nenabled = false\npriority = 9\nmodels = [{ id = \"openrouter/free\" }]\n[[provider.definition]]\nname = \"zenmux\"\nbackend = \"openai_compat\"\nbase_url = \"https://zenmux.ai/api/v1\"\n",
    );
    assert!(
        config.openrouter_definition().is_some(),
        "a disabled openrouter definition should still be reported for explicit skipped attempts"
    );
    assert!(
        config.openrouter().is_none(),
        "a disabled openrouter definition should not be an automatic route"
    );
    assert!(!config.openrouter_enabled());
    assert_eq!(
        config.openrouter_priority(),
        9,
        "a disabled openrouter should still report the priority it declares"
    );
}

#[test]
fn an_openai_compat_host_takes_the_priority_of_the_definition_serving_its_endpoint() {
    let config = load(
        "[[provider.definition]]\nname = \"zenmux\"\nbackend = \"openai_compat\"\nbase_url = \"https://zenmux.ai/api/v1\"\npriority = 5\n",
    );
    assert_eq!(
        config.compat_host_priority("https://zenmux.ai/api/v1"),
        5,
        "a URL matching the zenmux endpoint should use zenmux's priority"
    );
    assert_eq!(
        config.compat_host_priority("zenmux.ai"),
        5,
        "a bare host name matching the zenmux endpoint should use zenmux's priority"
    );
}

#[test]
fn an_openai_compat_host_without_a_definition_takes_the_default_priority() {
    let config = load(
        "[[provider.definition]]\nname = \"zenmux\"\nbackend = \"openai_compat\"\nbase_url = \"https://zenmux.ai/api/v1\"\npriority = 5\n",
    );
    assert_eq!(
        config.compat_host_priority("unknown.example"),
        100,
        "a host no definition serves should take the default priority of 100"
    );
}
