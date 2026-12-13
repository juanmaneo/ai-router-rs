//! Price pages parsed into per-token prices, the cost estimate, and the closing
//! Time / Cost summary of every answer.

use crate::support as common;

use ai_router::config::{BackendKind, Config, Dialect, PricingConfig};
use ai_router::health::{month_index, now_unix};
use ai_router::ir::{Conversation, Message, Role};
use ai_router::openai::Event;
use ai_router::pricing::{
    Bill, Cost, PriceBook, PricingError, Rate, Source, TokenPrice, sources, strip_summary,
    summary_text, summary_text_with_citation, summary_text_with_models,
};
use ai_router::router::{CallOpts, Started, Step};
use ai_router::spend::{LedgerError, SpendLedger};
use ai_router_shared::Tier;
use axum::Router;
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::routing::get;
use common::*;
use futures_util::StreamExt;
use serde_json::{Value, json};
use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

const HAIKU_PAGE: &str =
    "| Model | Input | Output |\n|---|---|---|\n| Claude Haiku 5.5 | $1 / MTok | $5 / MTok |\n";

/// Pages served by path; any other path is a 404. Counts every request.
#[derive(Clone, Default)]
struct Pages {
    bodies: Arc<HashMap<String, (u16, String)>>,
    hits: Arc<AtomicUsize>,
}

async fn page(State(pages): State<Pages>, Path(path): Path<String>) -> (StatusCode, String) {
    pages.hits.fetch_add(1, Ordering::SeqCst);
    let (status, body) = pages
        .bodies
        .get(&path)
        .cloned()
        .unwrap_or((404, "not found".into()));
    (
        StatusCode::from_u16(status).expect("scripted status must be valid"),
        body,
    )
}

async fn serve_pages(bodies: &[(&str, &str)]) -> (String, Pages) {
    let pages = Pages {
        bodies: Arc::new(
            bodies
                .iter()
                .map(|(path, body)| ((*path).to_owned(), (200, (*body).to_owned())))
                .collect(),
        ),
        hits: Arc::default(),
    };
    let app = Router::new()
        .route("/{*path}", get(page))
        .with_state(pages.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("loopback must be available");
    let addr = listener
        .local_addr()
        .expect("listener must have an address");
    tokio::spawn(async move {
        if let Err(error) = axum::serve(listener, app).await {
            eprintln!("page server stopped: {error}");
        }
    });
    (format!("http://{addr}"), pages)
}

fn client() -> reqwest::Client {
    reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("test client must build")
}

/// Refreshes `source` from a page holding `body` and returns the outcome.
async fn refresh(source: Source, body: &str) -> (PriceBook, Result<usize, PricingError>) {
    let (base, _) = serve_pages(&[("page", body)]).await;
    let book = PriceBook::default();
    let outcome = book
        .refresh_source(&client(), source, &format!("{base}/page"))
        .await;
    (book, outcome)
}

fn price(input_pico: u128, output_pico: u128) -> TokenPrice {
    TokenPrice {
        input_pico,
        output_pico,
    }
}

#[tokio::test]
async fn markdown_tables_give_per_token_prices_keyed_like_configured_ids() {
    let page = "# Pricing\n\n| Model | Base Input Tokens | Cache Hits | Output Tokens |\n|:--|--:|--:|--:|\n| Claude Haiku 5.5 (notes) | $2 / MTok | $0.2 / MTok | $10 / MTok |\n| `gpt-6.1-terra` | $0.25 | $0.03 | $2.5 |\n";
    let (book, outcome) = refresh(Source::Anthropic, page).await;
    assert_eq!(outcome.expect("the table must parse"), 2, "two priced rows");
    assert_eq!(
        book.lookup(Source::Anthropic, "claude-haiku-5-5"),
        Some(price(2_000_000, 10_000_000)),
        "a display name with notes must match the configured id"
    );
    assert_eq!(
        book.lookup(Source::Anthropic, "gpt-6-1-terra"),
        Some(price(250_000, 2_500_000)),
        "backticks are dropped and dots become dashes"
    );
    assert_eq!(
        book.lookup(Source::Openai, "claude-haiku-5-5"),
        None,
        "a table belongs to its source only"
    );
}

#[tokio::test]
async fn the_first_markdown_row_of_a_model_wins() {
    let page = "| Model | Input | Output |\n|---|---|---|\n| m | $1 | $2 |\n\n| Model | Input | Output |\n|---|---|---|\n| m | $5 | $6 |\n";
    let (book, _) = refresh(Source::Openai, page).await;
    assert_eq!(
        book.lookup(Source::Openai, "m"),
        Some(price(1_000_000, 2_000_000)),
        "the standard-tier row comes first and must win over batch tables"
    );
}

#[tokio::test]
async fn markdown_rows_and_tables_that_are_not_prices_are_skipped() {
    let page = [
        "| Model | Input | Output |",
        "|---|---|---|",
        "| no-price | Not available | $1 |",
        "| short |",
        "| dot-only | $.5 | $1 |",
        "| no-dollar | 1 | $1 |",
        "| two-dots | $1.2.3 | $1 |",
        "| huge | $999999999999999999999999999999999999 | $1 |",
        "| ok | $1.5 | $2 |",
        "between tables",
        "| after-reset | $1 | $1 |",
        "| Name | Input | Output |",
        "|---|---|---|",
        "| no-model-column | $1 | $1 |",
        "",
        "| Model | Cached input | Output |",
        "|---|---|---|",
        "| no-input-column | $1 | $1 |",
        "",
        "| Model | Input | Notes |",
        "|---|---|---|",
        "| no-output-column | $1 | $1 |",
        "",
        "|---|---|---|",
        "| no-header | $1 | $1 |",
    ]
    .join("\n");
    let (book, outcome) = refresh(Source::Openai, &page).await;
    assert_eq!(outcome.expect("one row is valid"), 1, "only `ok` is priced");
    assert_eq!(
        book.lookup(Source::Openai, "ok"),
        Some(price(1_500_000, 2_000_000)),
        "a decimal dollar price must parse"
    );
}

#[tokio::test]
async fn a_page_without_prices_is_empty_and_keeps_the_previous_table() {
    let (base, _) = serve_pages(&[("good", HAIKU_PAGE), ("bad", "# moved\n")]).await;
    let book = PriceBook::default();
    let http = client();
    book.refresh_source(&http, Source::Anthropic, &format!("{base}/good"))
        .await
        .expect("the first refresh must succeed");
    let url = format!("{base}/bad");
    let error = book
        .refresh_source(&http, Source::Anthropic, &url)
        .await
        .expect_err("a page without a table must fail");
    assert!(
        matches!(&error, PricingError::Empty { url: u } if *u == url),
        "expected Empty for {url}, got {error}"
    );
    assert!(
        book.lookup(Source::Anthropic, "claude-haiku-5-5").is_some(),
        "a failed refresh must keep the previous prices"
    );
}

#[tokio::test]
async fn gemini_sections_give_the_first_input_and_output_bullets() {
    let page = [
        "## Gemini 4 Hydrogen {% id=\"gemini-4-hydrogen\" %}",
        "* Input price",
        "* Free of charge",
        "* $0.10, prompts <= 200k tokens",
        "* $0.20, prompts > 200k tokens",
        "* Output price",
        "* $0.40",
        "* Input price (batch)",
        "* $5",
        "## Batch {% no id %}",
        "* Input price",
        "* $9",
        "## One Price {% id=\"one-price\" %}",
        "* Input price",
        "* $1",
    ]
    .join("\n");
    let (book, outcome) = refresh(Source::Gemini, &page).await;
    assert_eq!(outcome.expect("one model is priced"), 1, "only hydrogen");
    assert_eq!(
        book.lookup(Source::Gemini, "gemini-4-hydrogen"),
        Some(price(100_000, 400_000)),
        "the first dollar bullet after each label must be used"
    );
    assert_eq!(
        book.lookup(Source::Gemini, "one-price"),
        None,
        "a model needs both prices"
    );
}

#[tokio::test]
async fn openrouter_prices_are_usd_per_token_and_variable_prices_are_skipped() {
    let body = json!({"data": [
        {"id": "openai/gpt-6-luna", "pricing": {"prompt": "0.0000005", "completion": "0.000002"}},
        {"id": "openrouter/auto", "pricing": {"prompt": "-1", "completion": "-1"}},
        {"id": "no/pricing"},
        {"id": "half/pricing", "pricing": {"prompt": "0.1"}},
    ]});
    let (book, outcome) = refresh(Source::Openrouter, &body.to_string()).await;
    assert_eq!(outcome.expect("one model is priced"), 1, "only luna");
    assert_eq!(
        book.lookup(Source::Openrouter, "openai/gpt-6-luna"),
        Some(price(500_000, 2_000_000)),
        "USD per token must scale to pico-USD"
    );
}

#[tokio::test]
async fn openrouter_bodies_that_are_not_a_model_list_fail() {
    let (_, invalid) = refresh(Source::Openrouter, "<html>").await;
    assert!(
        matches!(invalid, Err(PricingError::Json { .. })),
        "HTML must be a JSON error: {invalid:?}"
    );
    let (_, empty) = refresh(Source::Openrouter, "{\"data\":[]}").await;
    assert!(
        matches!(empty, Err(PricingError::Empty { .. })),
        "an empty list must be Empty: {empty:?}"
    );
}

#[tokio::test]
async fn unreachable_missing_and_truncated_pages_are_fetch_errors() {
    let book = PriceBook::default();
    let http = client();
    let refused = book
        .refresh_source(&http, Source::Openai, &dead_url().await)
        .await;
    assert!(
        matches!(refused, Err(PricingError::Fetch { .. })),
        "a refused connection must be a fetch error: {refused:?}"
    );

    let (base, _) = serve_pages(&[]).await;
    let missing = book
        .refresh_source(&http, Source::Openai, &format!("{base}/nope"))
        .await;
    assert!(
        matches!(&missing, Err(PricingError::Fetch { source, .. }) if source.status() == Some(reqwest::StatusCode::NOT_FOUND)),
        "a 404 must be a fetch error: {missing:?}"
    );

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("loopback must be available");
    let addr = listener
        .local_addr()
        .expect("listener must have an address");
    let server = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.expect("the client must connect");
        let mut request = [0_u8; 1024];
        let read = socket
            .read(&mut request)
            .await
            .expect("the request must be readable");
        assert!(read > 0, "the client must send a request before the reply");
        socket
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\nshort")
            .await
            .expect("the truncated reply must be written");
    });
    let truncated = book
        .refresh_source(&http, Source::Openai, &format!("http://{addr}/"))
        .await;
    server.await.expect("the raw server must finish");
    assert!(
        matches!(truncated, Err(PricingError::Fetch { .. })),
        "a body shorter than its length must be a fetch error: {truncated:?}"
    );
}

#[test]
fn cost_lines_show_every_case() {
    let unknown = |names: &[&str]| names.iter().map(|n| (*n).to_owned()).collect();
    let cases = [
        (
            Cost {
                priced_pico: Some(0),
                ..Cost::default()
            },
            "$0",
        ),
        (
            Cost {
                priced_pico: Some(1),
                ..Cost::default()
            },
            "<$0.0001",
        ),
        (
            Cost {
                priced_pico: Some(370_000_000),
                ..Cost::default()
            },
            "~$0.0004",
        ),
        (
            Cost {
                priced_pico: Some(12_345_678_900_000_000),
                ..Cost::default()
            },
            "~$12345.6789",
        ),
        (
            Cost {
                priced_pico: Some(370_000_000),
                unknown: unknown(&["b", "a"]),
                ..Cost::default()
            },
            "~$0.0004 + unknown (a, b)",
        ),
        (
            Cost {
                unknown: unknown(&["a"]),
                ..Cost::default()
            },
            "unknown (a)",
        ),
        (
            Cost {
                local: true,
                cache_hit: true,
                ..Cost::default()
            },
            "$0 (local, cache hit)",
        ),
        (
            Cost {
                local: true,
                ..Cost::default()
            },
            "$0 (local)",
        ),
        (
            Cost {
                cache_hit: true,
                ..Cost::default()
            },
            "$0 (cache hit)",
        ),
        (Cost::default(), "$0 (no model call)"),
    ];
    for (cost, shown) in cases {
        assert_eq!(cost.to_string(), shown, "for {cost:?}");
    }
    assert_eq!(
        Cost::default().unknown,
        BTreeSet::new(),
        "a fresh cost lists no unknown model"
    );
}

#[test]
fn a_call_cost_saturates_instead_of_overflowing() {
    assert_eq!(price(3, 5).cost(2, 1), 11, "2*3 + 1*5");
    assert_eq!(
        price(u128::MAX, 1).cost(2, 1),
        u128::MAX,
        "an overflowing cost must saturate"
    );
}

#[tokio::test]
async fn backends_are_rated_by_their_vendor_price_list() {
    let (base, _) = serve_pages(&[
        (
            "anthropic",
            "| Model | Input | Output |\n|---|---|---|\n| a | $1 | $1 |\n",
        ),
        (
            "gemini",
            "## G {% id=\"g\" %}\n* Input price\n* $2\n* Output price\n* $2\n",
        ),
        (
            "openai",
            "| Model | Input | Output |\n|---|---|---|\n| o | $3 | $3 |\n",
        ),
        (
            "openrouter",
            r#"{"data":[{"id":"r","pricing":{"prompt":"0.000004","completion":"0.000004"}}]}"#,
        ),
    ])
    .await;
    let book = PriceBook::default();
    let http = client();
    for (source, path) in [
        (Source::Anthropic, "anthropic"),
        (Source::Gemini, "gemini"),
        (Source::Openai, "openai"),
        (Source::Openrouter, "openrouter"),
    ] {
        book.refresh_source(&http, source, &format!("{base}/{path}"))
            .await
            .expect("every source page must parse");
    }
    let per = |dollars: u128| Rate::PerToken(price(dollars * 1_000_000, dollars * 1_000_000));
    let cases = [
        (BackendKind::Ollama, Dialect::Generic, "a", Rate::Local),
        (BackendKind::Mistral, Dialect::Generic, "a", Rate::Unpriced),
        (BackendKind::Anthropic, Dialect::Generic, "a", per(1)),
        (BackendKind::OpenaiCompat, Dialect::Anthropic, "a", per(1)),
        (BackendKind::Gemini, Dialect::Generic, "g", per(2)),
        (BackendKind::OpenaiCompat, Dialect::Gemini, "g", per(2)),
        (BackendKind::Openai, Dialect::Generic, "o", per(3)),
        (BackendKind::OpenaiCompat, Dialect::Openai, "o", per(3)),
        (BackendKind::OpenaiCompat, Dialect::Generic, "r", per(4)),
        (
            BackendKind::Openai,
            Dialect::Openai,
            "missing",
            Rate::Unpriced,
        ),
    ];
    for (kind, dialect, model, rate) in cases {
        assert_eq!(
            book.rate(kind, dialect, model),
            rate,
            "{kind:?}/{dialect:?} {model}"
        );
    }
}

#[test]
fn only_the_router_summary_is_stripped_from_returned_messages() {
    let cases = [
        ("answer\n\nTime: 1.0s  \nCost: $0\n", "answer"),
        ("Time: 1.0s  \nCost: $0\n", ""),
        (
            "answer\n\nTime: 1.0s  \nRequest cost estimation: $0\n",
            "answer",
        ),
        ("x Time: 1s\nCost: $0", "x Time: 1s\nCost: $0"),
        ("a\nTime: 1s\nNot cost", "a\nTime: 1s\nNot cost"),
        ("a\nTime: 1s\nCost: $0\nmore", "a\nTime: 1s\nCost: $0\nmore"),
        ("a\nTime: 1s", "a\nTime: 1s"),
        (
            "answer\n\nTime: 1.0s  \nRequest cost estimation: ~$0.0071  \nMonthly cost estimation: ~$1.0088  \nUsage stats: 66% (openai) 34% (anthropic)\n",
            "answer",
        ),
        (
            "a\nTime: 1s\nRequest cost estimation: $0\nMonthly cost estimation: $0\nNot usage",
            "a\nTime: 1s\nRequest cost estimation: $0\nMonthly cost estimation: $0\nNot usage",
        ),
        (
            "a\nTime: 1s\nRequest cost estimation: $0\nMonthly cost estimation: $0\n",
            "a\nTime: 1s\nRequest cost estimation: $0\nMonthly cost estimation: $0\n",
        ),
        (
            "a\nTime: 1s\nCost: $0\nUsage stats: 100% (openai)",
            "a\nTime: 1s\nCost: $0\nUsage stats: 100% (openai)",
        ),
        (
            "answer\n\nTime: 1.0s  \nRequest cost estimation: $0  \nMonthly cost estimation: $1  \nUsage stats for openrouter: 100% (haiku)\n",
            "answer",
        ),
    ];
    for (text, kept) in cases {
        let mut message = text.to_owned();
        strip_summary(&mut message);
        assert_eq!(message, kept, "for {text:?}");
    }
}

fn priced(pico: u128) -> Cost {
    Cost {
        priced_pico: Some(pico),
        ..Cost::default()
    }
}

#[test]
fn the_summary_puts_time_one_line_above_the_request_cost() {
    assert_eq!(
        summary_text(Duration::from_millis(1500), &Cost::default(), &[]),
        "\n\nTime: 1.5s  \nRequest cost estimation: $0 (no model call)\n",
        "without enabled providers the summary closes with Time then the request cost"
    );
}

#[test]
fn an_optional_citation_precedes_time_and_is_removed_with_the_summary() {
    let citation = ai_router::prompts::random_citation_for("test-model");
    let footer = summary_text_with_citation(
        Duration::from_millis(1500),
        &Cost::default(),
        &[],
        Some(&citation),
    );
    assert_eq!(
        footer,
        format!("\n\n{citation}  \nTime: 1.5s  \nRequest cost estimation: $0 (no model call)\n")
    );

    let mut answer = format!("answer{footer}");
    strip_summary(&mut answer);
    assert_eq!(answer, "answer");
}

#[test]
fn the_summary_adds_the_monthly_total_and_each_providers_share() {
    assert_eq!(
        summary_text(
            Duration::from_millis(3600),
            &priced(7_100_000_000),
            &[
                ("openai".into(), priced(2_000_000_000_000)),
                ("anthropic".into(), priced(1_000_000_000_000)),
            ],
        ),
        "\n\nTime: 3.6s  \nRequest cost estimation: ~$0.0071  \nMonthly cost estimation: ~$3.0000  \nUsage stats: 67% (openai) 33% (anthropic)\n",
        "the monthly total sums every enabled provider and the shares split it"
    );
}

#[test]
fn a_single_provider_has_the_whole_usage() {
    assert_eq!(
        summary_text(
            Duration::from_secs(1),
            &priced(7_100_000_000),
            &[("openai".into(), priced(7_100_000_000))],
        ),
        "\n\nTime: 1.0s  \nRequest cost estimation: ~$0.0071  \nMonthly cost estimation: ~$0.0071  \nUsage stats: 100% (openai)\n",
    );
}

#[test]
fn a_single_enabled_provider_shows_monthly_usage_per_model_by_alias() {
    assert_eq!(
        summary_text_with_models(
            Duration::from_secs(1),
            &Cost::default(),
            &[("anthropic".into(), priced(1_000_000_000_000))],
            &[
                (
                    "anthropic".into(),
                    "claude-haiku-5-5".into(),
                    priced(250_000_000_000),
                ),
                (
                    "anthropic".into(),
                    "claude-sonnet-4-5".into(),
                    priced(750_000_000_000),
                ),
            ],
            &[
                (
                    "anthropic".into(),
                    "claude-haiku-5-5".into(),
                    "haiku".into(),
                ),
                (
                    "anthropic".into(),
                    "claude-sonnet-4-5".into(),
                    "claude-sonnet-4-5".into(),
                ),
            ],
            None,
        ),
        "\n\nTime: 1.0s  \nRequest cost estimation: $0 (no model call)  \nMonthly cost estimation: ~$1.0000  \nUsage stats for anthropic: 25% (haiku) 75% (claude-sonnet-4-5)\n",
    );
}

#[test]
fn a_model_with_priced_and_unpriced_calls_shows_only_its_priced_share() {
    let mixed = Cost {
        priced_pico: Some(1_000_000_000_000),
        unknown: BTreeSet::from(["claude-haiku-5-5".to_owned()]),
        ..Cost::default()
    };
    assert_eq!(
        summary_text_with_models(
            Duration::from_secs(1),
            &Cost::default(),
            &[("anthropic".into(), mixed.clone())],
            &[("anthropic".into(), "claude-haiku-5-5".into(), mixed)],
            &[(
                "anthropic".into(),
                "claude-haiku-5-5".into(),
                "claude-haiku-5-5".into(),
            )],
            None,
        ),
        "\n\nTime: 1.0s  \nRequest cost estimation: $0 (no model call)  \nMonthly cost estimation: ~$1.0000  \nUsage stats for anthropic: 100% (claude-haiku-5-5)\n",
        "a model with priced spend is listed once, without repeating its unpriced calls"
    );
}

#[test]
fn unattributed_spend_is_not_listed_for_a_single_provider() {
    assert_eq!(
        summary_text_with_models(
            Duration::from_secs(1),
            &Cost::default(),
            &[("anthropic".into(), priced(1_000_000_000_000))],
            &[(
                "anthropic".into(),
                "claude-haiku-5-5".into(),
                priced(250_000_000_000),
            )],
            &[(
                "anthropic".into(),
                "claude-haiku-5-5".into(),
                "haiku".into(),
            )],
            None,
        ),
        "\n\nTime: 1.0s  \nRequest cost estimation: $0 (no model call)  \nMonthly cost estimation: ~$1.0000  \nUsage stats for anthropic: 100% (haiku)\n",
        "spend without a configured model is excluded, so the shares total 100%"
    );
}

#[test]
fn removed_models_are_excluded_from_the_single_provider_usage() {
    assert_eq!(
        summary_text_with_models(
            Duration::from_secs(1),
            &Cost::default(),
            &[("anthropic".into(), priced(1_000_000_000_000))],
            &[
                (
                    "anthropic".into(),
                    "claude-haiku-5-5".into(),
                    priced(250_000_000_000),
                ),
                (
                    "anthropic".into(),
                    "claude-retired".into(),
                    priced(750_000_000_000),
                ),
            ],
            &[(
                "anthropic".into(),
                "claude-haiku-5-5".into(),
                "haiku".into(),
            )],
            None,
        ),
        "\n\nTime: 1.0s  \nRequest cost estimation: $0 (no model call)  \nMonthly cost estimation: ~$1.0000  \nUsage stats for anthropic: 100% (haiku)\n",
        "a model no longer configured does not appear in the usage line"
    );
}

#[test]
fn model_usage_is_not_listed_when_several_providers_are_enabled() {
    assert_eq!(
        summary_text_with_models(
            Duration::from_secs(1),
            &Cost::default(),
            &[
                ("ollama".into(), priced(0)),
                ("openrouter".into(), priced(500_000_000_000)),
                ("mistral".into(), priced(0)),
            ],
            &[(
                "openrouter".into(),
                "anthropic/claude-haiku-5-5".into(),
                priced(500_000_000_000),
            )],
            &[(
                "openrouter".into(),
                "anthropic/claude-haiku-5-5".into(),
                "anthropic/claude-haiku-5-5".into(),
            )],
            None,
        ),
        "\n\nTime: 1.0s  \nRequest cost estimation: $0 (no model call)  \nMonthly cost estimation: ~$0.5000  \nUsage stats: 0% (ollama) 100% (openrouter) 0% (mistral)\n",
        "with several enabled providers only provider shares are shown"
    );
}

#[test]
fn openrouter_usage_is_named_by_alias_and_sums_to_one_hundred_percent() {
    let glm = Cost {
        priced_pico: Some(1_778_910_756_400),
        unknown: BTreeSet::from(["~z-ai/glm-flash-latest".to_owned()]),
        ..Cost::default()
    };
    let models = [
        ("amazon/ergo-1.0", 27_698_000_000),
        ("anthropic/claude-haiku-5-5", 123_403_100_000),
        ("mistralai/mistral-large-4-0", 349_164_900_000),
        ("mistralai/mistral-nemo", 2_721_300_000),
        ("openai/gpt-6-luna", 72_583_100_000),
        ("openai/gpt-6.1-terra", 26_201_000_000),
        ("openrouter/free", 0),
        ("upstage/solar-mini-4-5", 14_735_160_000),
    ];
    let mut model_totals: Vec<(String, String, Cost)> = models
        .iter()
        .map(|(model, pico)| ("openrouter".into(), (*model).into(), priced(*pico)))
        .collect();
    model_totals.push(("openrouter".into(), "~z-ai/glm-flash-latest".into(), glm));
    let aliases = [
        ("openrouter", "amazon/ergo-1.0", "ergo"),
        ("openrouter", "anthropic/claude-haiku-5-5", "haiku"),
        ("openrouter", "mistralai/mistral-large-4-0", "le-chonk"),
        ("openrouter", "mistralai/mistral-nemo", "nemo"),
        ("openrouter", "openai/gpt-6-luna", "luna"),
        ("openrouter", "openai/gpt-6.1-terra", "terra"),
        ("openrouter", "upstage/solar-mini-4-5", "solar-mini"),
        ("openrouter", "~z-ai/glm-flash-latest", "glm"),
    ]
    .map(|(provider, model, alias)| (provider.into(), model.into(), alias.into()));
    let provider_glm = Cost {
        priced_pico: Some(3_957_958_968_200),
        unknown: BTreeSet::from(["~z-ai/glm-flash-latest".to_owned()]),
        ..Cost::default()
    };
    assert_eq!(
        summary_text_with_models(
            Duration::from_secs(1),
            &Cost::default(),
            &[("openrouter".into(), provider_glm)],
            &model_totals,
            &aliases,
            None,
        ),
        "\n\nTime: 1.0s  \nRequest cost estimation: $0 (no model call)  \nMonthly cost estimation: ~$3.9580  \nUsage stats for openrouter: 1% (ergo) 5% (haiku) 15% (le-chonk) 0% (nemo) 3% (luna) 1% (terra) 1% (solar-mini) 74% (glm)\n",
        "aliases name configured models, the glm spend is not repeated as unknown, and shares total 100%"
    );
}

#[test]
fn an_idle_provider_shows_zero_usage_next_to_a_busy_one() {
    assert_eq!(
        summary_text(
            Duration::from_secs(1),
            &Cost::default(),
            &[
                ("ollama".into(), priced(0)),
                ("openai".into(), priced(500_000_000_000)),
            ],
        ),
        "\n\nTime: 1.0s  \nRequest cost estimation: $0 (no model call)  \nMonthly cost estimation: ~$0.5000  \nUsage stats: 0% (ollama) 100% (openai)\n",
    );
}

#[test]
fn a_month_without_priced_spend_shows_zero_instead_of_dividing_by_zero() {
    assert_eq!(
        summary_text(
            Duration::from_secs(1),
            &Cost::default(),
            &[
                ("openai".into(), priced(0)),
                ("anthropic".into(), priced(0))
            ],
        ),
        "\n\nTime: 1.0s  \nRequest cost estimation: $0 (no model call)  \nMonthly cost estimation: $0  \nUsage stats: 0% (openai) 0% (anthropic)\n",
    );
}

#[test]
fn unknown_monthly_spend_is_never_shown_as_zero() {
    let unknown_only = Cost {
        unknown: BTreeSet::from(["claude-haiku-5-5".to_owned()]),
        ..Cost::default()
    };
    assert_eq!(
        summary_text(
            Duration::from_secs(1),
            &Cost::default(),
            &[
                ("anthropic".into(), unknown_only),
                ("gemini".into(), priced(0)),
            ],
        ),
        "\n\nTime: 1.0s  \nRequest cost estimation: $0 (no model call)  \nMonthly cost estimation: unknown (claude-haiku-5-5)  \nUsage stats: unknown (anthropic) 0% (gemini)\n",
        "a provider with only unpriced calls is unknown, not 0%, and the month total says so"
    );
    let mixed = Cost {
        priced_pico: Some(1_000_000_000_000),
        unknown: BTreeSet::from(["claude-haiku-5-5".to_owned()]),
        ..Cost::default()
    };
    assert_eq!(
        summary_text(
            Duration::from_secs(1),
            &Cost::default(),
            &[
                ("openai".into(), priced(3_000_000_000_000)),
                ("anthropic".into(), mixed),
            ],
        ),
        "\n\nTime: 1.0s  \nRequest cost estimation: $0 (no model call)  \nMonthly cost estimation: ~$4.0000  \nUsage stats: 75% (openai) 25% (anthropic)\n",
        "the monthly line shows priced spend only, and shares count priced spend only"
    );
}

#[test]
fn spend_ledger_accumulates_per_provider_across_reopens() {
    let directory = tempfile::tempdir().expect("ledger test directory should be created");
    let path = directory.path().join("monthly-spend.json");
    let first = SpendLedger::new(path.clone());
    first
        .record(
            "openai",
            &Cost {
                priced_pico: Some(500),
                ..Cost::default()
            },
            1_735_689_600,
        )
        .expect("spend should be persisted");
    first
        .record(
            "anthropic",
            &Cost {
                priced_pico: Some(900),
                ..Cost::default()
            },
            1_735_689_600,
        )
        .expect("spend should be persisted");
    drop(first);

    let reopened = SpendLedger::new(path);
    assert_eq!(
        reopened
            .totals(
                1_735_689_600,
                &["anthropic".to_owned(), "openai".to_owned()]
            )
            .expect("totals should load"),
        vec![
            (
                "anthropic".to_owned(),
                Cost {
                    priced_pico: Some(900),
                    ..Cost::default()
                }
            ),
            (
                "openai".to_owned(),
                Cost {
                    priced_pico: Some(500),
                    ..Cost::default()
                }
            ),
        ],
        "reopening during the same UTC month must retain every provider total"
    );
}

#[test]
fn spend_ledger_keeps_model_totals_for_a_provider() {
    let directory = tempfile::tempdir().expect("ledger test directory should be created");
    let ledger = SpendLedger::new(directory.path().join("monthly-spend.json"));
    ledger
        .record_model("anthropic", "claude-haiku-5-5", &priced(250), 1_735_689_600)
        .expect("first model spend should be persisted");
    ledger
        .record_model(
            "anthropic",
            "claude-sonnet-4-5",
            &priced(750),
            1_735_689_600,
        )
        .expect("second model spend should be persisted");

    let enabled = ["anthropic".to_owned()];
    let expected_models = vec![
        (
            "anthropic".to_owned(),
            "claude-haiku-5-5".to_owned(),
            priced(250),
        ),
        (
            "anthropic".to_owned(),
            "claude-sonnet-4-5".to_owned(),
            priced(750),
        ),
    ];
    let expected_providers = vec![("anthropic".to_owned(), priced(1_000))];
    let snapshot = ledger
        .totals_with_models(1_735_689_600, &enabled)
        .expect("combined totals should load");
    assert_eq!(
        snapshot.providers, expected_providers,
        "provider totals should be included in the snapshot"
    );
    assert_eq!(
        snapshot.models, expected_models,
        "model totals should be included in the same snapshot"
    );
    assert_eq!(
        ledger
            .model_totals(1_735_689_600, &enabled)
            .expect("model totals should load"),
        expected_models,
    );
    assert_eq!(
        ledger
            .totals(1_735_689_600, &enabled)
            .expect("provider totals should load"),
        expected_providers,
    );
}

#[test]
fn spend_ledger_resets_all_providers_when_utc_month_changes() {
    let directory = tempfile::tempdir().expect("ledger test directory should be created");
    let path = directory.path().join("monthly-spend.json");
    let ledger = SpendLedger::new(path);
    ledger
        .record(
            "openai",
            &Cost {
                priced_pico: Some(500),
                ..Cost::default()
            },
            1_735_689_600,
        )
        .expect("spend should be persisted");

    assert_eq!(
        ledger
            .totals(1_738_368_000, &["openai".to_owned()])
            .expect("totals should load"),
        vec![(
            "openai".to_owned(),
            Cost {
                priced_pico: Some(0),
                ..Cost::default()
            }
        )],
        "the first read in a new UTC month must clear the prior month's totals"
    );
    ledger
        .record(
            "gemini",
            &Cost {
                priced_pico: Some(700),
                ..Cost::default()
            },
            1_738_368_000,
        )
        .expect("new month spend should persist");
    assert_eq!(
        ledger
            .totals(1_738_368_000, &["gemini".to_owned()])
            .expect("totals should load"),
        vec![(
            "gemini".to_owned(),
            Cost {
                priced_pico: Some(700),
                ..Cost::default()
            }
        )],
        "only current-month provider spend may remain after rollover"
    );
}

#[test]
fn spend_ledger_serializes_concurrent_provider_updates() {
    let directory = tempfile::tempdir().expect("ledger test directory should be created");
    let path = directory.path().join("monthly-spend.json");
    let ledger = SpendLedger::new(path);
    let workers = (0..8)
        .map(|_| {
            let shared = ledger.clone();
            std::thread::spawn(move || {
                for _ in 0..20 {
                    shared
                        .record(
                            "openai",
                            &Cost {
                                priced_pico: Some(1),
                                ..Cost::default()
                            },
                            1_735_689_600,
                        )
                        .expect("concurrent spend should persist");
                }
            })
        })
        .collect::<Vec<_>>();
    for worker in workers {
        worker.join().expect("spend update worker should finish");
    }
    assert_eq!(
        ledger
            .totals(1_735_689_600, &["openai".to_owned()])
            .expect("totals should load"),
        vec![(
            "openai".to_owned(),
            Cost {
                priced_pico: Some(160),
                ..Cost::default()
            }
        )],
        "concurrent requests must not lose provider spend"
    );
}

#[test]
fn spend_ledger_keeps_priced_spend_next_to_unknown_models() {
    let directory = tempfile::tempdir().expect("ledger test directory should be created");
    let path = directory.path().join("monthly-spend.json");
    let ledger = SpendLedger::new(path);
    ledger
        .record(
            "anthropic",
            &Cost {
                priced_pico: Some(900),
                unknown: BTreeSet::from(["claude-haiku-5-5".to_owned()]),
                ..Cost::default()
            },
            1_735_689_600,
        )
        .expect("spend should be persisted");
    ledger
        .record(
            "gemini",
            &Cost {
                unknown: BTreeSet::from(["gemini-4-neon".to_owned()]),
                ..Cost::default()
            },
            1_735_689_600,
        )
        .expect("spend should be persisted");
    assert_eq!(
        ledger
            .totals(
                1_735_689_600,
                &["anthropic".to_owned(), "gemini".to_owned()]
            )
            .expect("totals should load"),
        vec![
            (
                "anthropic".to_owned(),
                Cost {
                    priced_pico: Some(900),
                    unknown: BTreeSet::from(["claude-haiku-5-5".to_owned()]),
                    ..Cost::default()
                }
            ),
            (
                "gemini".to_owned(),
                Cost {
                    priced_pico: None,
                    unknown: BTreeSet::from(["gemini-4-neon".to_owned()]),
                    ..Cost::default()
                }
            ),
        ],
        "a provider with unknown calls must keep its priced spend and never show a false zero"
    );
}

#[test]
fn spend_ledger_reports_a_corrupt_file_with_its_path_and_cause() {
    let directory = tempfile::tempdir().expect("ledger test directory should be created");
    let path = directory.path().join("monthly-spend.json");
    std::fs::write(&path, b"{not json").expect("corrupt ledger should be written");
    let error = SpendLedger::new(path.clone())
        .totals(1_735_689_600, &["openai".to_owned()])
        .expect_err("a corrupt ledger must not be silently reset");
    assert!(
        matches!(&error, LedgerError::Decode { path: failed, .. } if *failed == path),
        "corrupt JSON must surface as a decode error naming the file, got {error:?}"
    );
    assert!(
        std::error::Error::source(&error).is_some(),
        "the JSON cause must stay attached"
    );
}

#[test]
fn spend_ledger_reports_an_unreadable_path_as_a_read_error() {
    let directory = tempfile::tempdir().expect("ledger test directory should be created");
    let path = directory.path().join("monthly-spend.json");
    std::fs::create_dir(&path).expect("directory should block the ledger file");
    let ledger = SpendLedger::new(path);
    let enabled = ["openai".to_owned()];
    let error = ledger
        .totals(1_735_689_600, &enabled)
        .expect_err("a directory at the ledger path must fail to read");
    assert!(
        matches!(error, LedgerError::Read { .. }),
        "an unreadable ledger path must surface as a read error, got {error:?}"
    );
    let combined_error = ledger
        .totals_with_models(1_735_689_600, &enabled)
        .expect_err("combined totals must fail when the ledger cannot be read");
    assert!(
        matches!(combined_error, LedgerError::Read { .. }),
        "combined totals must preserve the read error, got {combined_error:?}"
    );
    let models_error = ledger
        .model_totals(1_735_689_600, &enabled)
        .expect_err("model totals must fail when the ledger cannot be read");
    assert!(
        matches!(models_error, LedgerError::Read { .. }),
        "model totals must preserve the read error, got {models_error:?}"
    );
}

#[test]
fn spend_ledger_reports_a_parent_that_is_not_a_directory_as_a_read_error() {
    let directory = tempfile::tempdir().expect("ledger test directory should be created");
    let parent = directory.path().join("ledger-dir");
    std::fs::write(&parent, b"a file, not a directory").expect("blocking file should be written");
    let path = parent.join("monthly-spend.json");
    let error = SpendLedger::new(path.clone())
        .record("openai", &priced(1), 1_735_689_600)
        .expect_err("a ledger under a regular file must fail");
    assert!(
        matches!(&error, LedgerError::Read { path: failed, .. } if *failed == path),
        "an unreadable ledger must surface as a read error naming the file, got {error:?}"
    );
    assert!(
        std::error::Error::source(&error).is_some(),
        "the filesystem cause must stay attached"
    );
}

#[test]
fn spend_ledger_reports_an_unpersistable_ledger_as_a_write_error() {
    let directory = tempfile::tempdir().expect("ledger test directory should be created");
    // The dangling link reads as "not found", yet its directory can be neither created nor used,
    // whoever runs the test.
    let parent = directory.path().join("ledger-dir");
    std::os::unix::fs::symlink(directory.path().join("missing"), &parent)
        .expect("dangling link should be created");
    let path = parent.join("monthly-spend.json");
    let error = SpendLedger::new(path.clone())
        .record("openai", &priced(1), 1_735_689_600)
        .expect_err("a ledger that cannot be persisted must fail");
    assert!(
        matches!(&error, LedgerError::Write { path: failed, .. } if *failed == path),
        "an unpersistable ledger must surface as a write error naming the file, got {error:?}"
    );
    assert!(
        std::error::Error::source(&error).is_some(),
        "the filesystem cause must stay attached"
    );
}

#[test]
fn a_failed_ledger_write_keeps_the_last_good_totals() {
    let directory = tempfile::tempdir().expect("ledger test directory should be created");
    let seeded = directory.path().join("monthly-spend.json");
    SpendLedger::new(seeded.clone())
        .record("openai", &priced(5), 1_735_689_600)
        .expect("first call should persist");
    // A name at the 255-byte filesystem limit leaves no room for the temp file's suffix, so the
    // write fails while the ledger itself still reads.
    let path = directory.path().join(format!("{}.json", "m".repeat(250)));
    std::fs::rename(&seeded, &path).expect("ledger should move to the long name");
    let ledger = SpendLedger::new(path.clone());
    let error = ledger
        .record("openai", &priced(7), 1_735_689_600)
        .expect_err("a temp file name past the limit must fail the write");
    assert!(
        matches!(&error, LedgerError::Write { path: failed, .. } if *failed == path),
        "a failed temp write must surface as a write error naming the ledger, got {error:?}"
    );
    let totals = ledger
        .totals(1_735_689_600, &["openai".to_owned()])
        .expect("the last good ledger should still load");
    assert_eq!(
        totals[0].1.priced_pico,
        Some(5),
        "a failed write must leave the previous totals untouched"
    );
}

#[test]
fn a_cache_hit_adds_nothing_to_the_monthly_total() {
    let directory = tempfile::tempdir().expect("ledger test directory should be created");
    let path = directory.path().join("monthly-spend.json");
    let ledger = SpendLedger::new(path);
    ledger
        .record(
            "openai",
            &Cost {
                priced_pico: Some(5),
                ..Cost::default()
            },
            1_735_689_600,
        )
        .expect("priced call should persist");
    ledger
        .record(
            "openai",
            &Cost {
                cache_hit: true,
                ..Cost::default()
            },
            1_735_689_600,
        )
        .expect("cache hit should persist");
    let totals = ledger
        .totals(1_735_689_600, &["openai".to_owned()])
        .expect("totals should load");
    assert_eq!(
        totals[0].1.priced_pico,
        Some(5),
        "a cache hit must not change the provider's monthly total"
    );
}

#[test]
fn utc_month_index_changes_on_the_first_day_at_midnight() {
    let before = month_index(1_735_689_599);
    let after = month_index(1_735_689_600);
    assert_eq!(
        after,
        before + 1,
        "UTC monthly accounting changes at midnight on January 1"
    );
    assert!(
        now_unix() > 0,
        "system clock should be after the Unix epoch"
    );
}

#[test]
fn sources_without_a_url_are_disabled() {
    let cfg = PricingConfig {
        openai_url: String::new(),
        gemini_url: String::new(),
        ..PricingConfig::default()
    };
    let enabled: Vec<Source> = sources(&cfg).into_iter().map(|(s, _)| s).collect();
    assert_eq!(
        enabled,
        [Source::Anthropic, Source::Openrouter],
        "empty URLs must be skipped in refresh order"
    );
}

#[test]
fn a_pricing_url_must_be_http() {
    let error = Config::from_toml_str(&priced_config(
        "http://127.0.0.1:9",
        "[pricing]\nopenai_url = \"ftp://x\"\n",
    ))
    .expect_err("an ftp price URL must be refused");
    assert!(
        error
            .to_string()
            .contains("pricing.openai_url must start with http:// or https://"),
        "{error}"
    );
}

fn priced_config(cloud: &str, pricing: &str) -> String {
    format!(
        r#"
[router]
log_decisions = ""
breaker_failures = 1
first_event_timeout_seconds = 20

{pricing}

[[tiers]]
name = "cloud"
backend = "anthropic"
base_url = "{cloud}/v1"
api_key = "anthropic-key"
models = ["claude-haiku-5-5"]
{DISABLED_LEVEL_PROFILES}
[[provider.definition]]
name = "anthropic"
enabled = true
backend = "anthropic"
base_url = "{cloud}/v1"
api_key = "anthropic-key"
models = [
    {{ id = "claude-haiku-5-5", alias = "haiku" }},
    {{ id = "gpt-6-luna", alias = "luna" }},
]

[[provider.definition]]
name = "openai"
enabled = false
backend = "openai"
models = [{{ id = "gpt-6-luna" }}]
"#
    )
}

fn user(t: &str) -> Value {
    json!([{"role": "user", "content": t}])
}

fn claude_text(text: &str) -> String {
    sse(&[
        json!({"type": "message_start", "message": {"usage": {"input_tokens": 5, "cache_read_input_tokens": 300, "cache_creation_input_tokens": 20}}}),
        json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}}),
        json!({"type": "content_block_stop", "index": 0}),
        json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 9}}),
        json!({"type": "message_stop"}),
    ])
}

async fn priced_world() -> (NativeMock, Harness) {
    let cloud = spawn_native().await;
    let h = start(&priced_config(&cloud.url, NO_PRICING)).await;
    load_haiku_prices(&h).await;
    (cloud, h)
}

async fn load_haiku_prices(h: &Harness) {
    let (base, _) = serve_pages(&[("anthropic", HAIKU_PAGE)]).await;
    h.app
        .prices
        .refresh_source(&h.client, Source::Anthropic, &format!("{base}/anthropic"))
        .await
        .expect("the price page must parse");
}

fn anthropic_provider_config(base_url: &str) -> String {
    let levels: String = ["standard", "medium", "extra", "max"]
        .iter()
        .map(|level| {
            format!(
                "\n[[profiles]]\nname = {level:?}\n\n  [[profiles.stages]]\n  name = \"{level}-stage\"\n  provider = \"anthropic\"\n  model = \"haiku\"\n  prompt = \"draft\"\n"
            )
        })
        .collect();
    format!(
        r#"
[router]
log_decisions = ""
breaker_failures = 1
first_event_timeout_seconds = 20

[router.auto]
strategy = "estimator"

[router.timeout_estimator]
enabled = true
model = "claude-haiku-5-5"
timeout_seconds = 5

{NO_PRICING}
[[provider.definition]]
name = "anthropic"
enabled = true
backend = "anthropic"
base_url = {base_url:?}
api_key = "anthropic-key"
models = [{{ id = "claude-haiku-5-5", alias = "haiku" }}]
{levels}"#
    )
}

#[tokio::test]
async fn a_priced_call_ends_with_its_estimated_cost() {
    let (cloud, h) = priced_world().await;
    cloud.reply(200, claude_text("Hello."));
    let r = h.chat("cloud/claude-haiku-5-5", user("hi"), false).await;
    assert_eq!(r.status, 200, "{}", r.body);
    let content = r.json()["choices"][0]["message"]["content"]
        .as_str()
        .expect("message content is a string")
        .to_owned();
    assert!(
        content.starts_with("Hello.")
            && content.ends_with("Request cost estimation: ~$0.0004  \nMonthly cost estimation: ~$0.0004  \nUsage stats for anthropic: 100% (haiku) 0% (luna)\n"),
        "325 prompt and 9 output tokens at $1/$5 per MTok must add ~$0.0004 to anthropic: {content:?}"
    );
}

#[tokio::test]
async fn a_priced_auto_answer_is_recorded_as_routing_history() {
    let cloud = spawn_native().await;
    let h = start(&priced_config(&cloud.url, NO_PRICING)).await;
    // The level pools answer with the anthropic `gpt-6-luna` model, so price it.
    let (base, _) = serve_pages(&[(
        "anthropic",
        "| Model | Input | Output |\n|---|---|---|\n| GPT-6 Luna | $1 / MTok | $5 / MTok |\n",
    )])
    .await;
    h.app
        .prices
        .refresh_source(&h.client, Source::Anthropic, &format!("{base}/anthropic"))
        .await
        .expect("the price page must parse");
    cloud.reply(200, claude_text("Hello."));
    let r = h.chat("auto", user("hi"), false).await;
    assert_eq!(r.status, 200, "{}", r.body);
    let key = ("anthropic".to_owned(), "gpt-6-luna".to_owned());
    let estimates = h.app.stats.estimates(now_unix());
    assert_eq!(
        estimates.get(&key).copied(),
        Some(325.0 * 1_000_000.0 + 9.0 * 5_000_000.0),
        "the answered model's billed spend should become its learned cost: {estimates:?}"
    );
    assert_eq!(
        estimates.len(),
        1,
        "only the answering model should carry history: {estimates:?}"
    );
}

#[tokio::test]
async fn an_unpriced_auto_answer_is_not_recorded_as_history() {
    let cloud = spawn_native().await;
    let h = start(&priced_config(&cloud.url, NO_PRICING)).await;
    cloud.reply(200, claude_text("Hello."));
    let r = h.chat("auto", user("hi"), false).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert!(
        h.app.stats.estimates(now_unix()).is_empty(),
        "an answer without a known price carries no cost signal"
    );
}

#[tokio::test]
async fn the_monthly_cost_grows_with_each_request_while_the_request_cost_does_not() {
    let (cloud, h) = priced_world().await;
    cloud.reply(200, claude_text("One."));
    cloud.reply(200, claude_text("Two."));
    for (answer, monthly) in [("One.", "~$0.0004"), ("Two.", "~$0.0007")] {
        let r = h.chat("cloud/claude-haiku-5-5", user("hi"), false).await;
        assert_eq!(r.status, 200, "{}", r.body);
        let content = r.json()["choices"][0]["message"]["content"]
            .as_str()
            .expect("message content is a string")
            .to_owned();
        assert!(
            content.starts_with(answer)
                && content.contains("Request cost estimation: ~$0.0004  \n")
                && content.ends_with(&format!(
                    "Monthly cost estimation: {monthly}  \nUsage stats for anthropic: 100% (haiku) 0% (luna)\n"
                )),
            "each request costs ~$0.0004 and the month adds up to {monthly}: {content:?}"
        );
    }
}

#[tokio::test]
async fn an_unreadable_ledger_keeps_the_answer_and_reports_the_error_in_the_footer() {
    let (cloud, h) = priced_world().await;
    let ledger =
        std::path::Path::new(&h.app.cfg.router.ollama_catalog_path).with_extension("spend.json");
    std::fs::create_dir(&ledger).expect("directory should block the ledger file");
    cloud.reply(200, claude_text("Blocking."));
    cloud.reply(200, claude_text("Streamed."));
    let blocking = h.chat("cloud/claude-haiku-5-5", user("hi"), false).await;
    let streamed = h.chat("cloud/claude-haiku-5-5", user("hi"), true).await;
    std::fs::remove_dir(&ledger).expect("blocking directory should be removed");
    assert_eq!(blocking.status, 200, "{}", blocking.body);
    let blocking_text = blocking.json()["choices"][0]["message"]["content"]
        .as_str()
        .expect("message content is a string")
        .to_owned();
    for (text, answer) in [
        (blocking_text, "Blocking."),
        (streamed.sse_text("content"), "Streamed."),
    ] {
        assert!(
            text.starts_with(answer)
                && text.contains(
                    "\n\n[ai-router error: monthly spend ledger: reading monthly spend ledger "
                )
                && text.contains("]\n\nTime: ")
                && text.ends_with("Request cost estimation: ~$0.0004\n")
                && !text.contains("Monthly cost estimation"),
            "the answer must arrive with its time, request cost and the ledger error: {text:?}"
        );
    }
}

#[tokio::test]
async fn the_effort_estimator_call_is_part_of_the_cost() {
    let cloud = spawn_native().await;
    let h = start(&anthropic_provider_config(&format!("{}/v1", cloud.url))).await;
    load_haiku_prices(&h).await;
    cloud.reply(200, claude_text("standard"));
    cloud.reply(200, claude_text("Hello."));
    let r = h.chat("auto", user("hi"), false).await;
    assert_eq!(r.status, 200, "{}", r.body);
    let content = r.json()["choices"][0]["message"]["content"]
        .as_str()
        .expect("message content is a string")
        .to_owned();
    assert!(
        content.starts_with("Hello.")
            && content.ends_with("Request cost estimation: ~$0.0007  \nMonthly cost estimation: ~$0.0007  \nUsage stats for anthropic: 100% (haiku)\n"),
        "the estimator and answer cost ~$0.0007 total, attributed to anthropic: {content:?}"
    );
}

#[tokio::test]
async fn a_call_failing_mid_stream_has_an_unknown_cost() {
    let (cloud, h) = priced_world().await;
    cloud.reply(
        200,
        sse(&[
            json!({"type": "message_start", "message": {"usage": {"input_tokens": 5}}}),
            json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
            json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "partial"}}),
            json!({"type": "error", "error": {"type": "api_error", "message": "x"}}),
        ]),
    );
    let r = h.chat("cloud/claude-haiku-5-5", user("hi"), true).await;
    let text = r.sse_text("content");
    assert!(
        text.starts_with("partial")
                    && text.ends_with(
                        "Request cost estimation: unknown (claude-haiku-5-5)  \nMonthly cost estimation: unknown (claude-haiku-5-5)  \nUsage stats for anthropic: unknown (haiku) 0% (luna)\n",
                    ),
        "a call without a usage report must list its model as unknown: {text:?}"
    );
}

async fn walk_cloud(h: &Harness, bill: &Bill) -> Started {
    let conv = Conversation {
        messages: vec![Message::text(Role::User, "hi")],
        tools: vec![],
    };
    let steps = vec![Step::Tier {
        tier: Tier::Cloud,
        models: None,
    }];
    let opts = CallOpts {
        bill: bill.clone(),
        ..CallOpts::default()
    };
    h.app
        .walk(steps, &conv, &opts)
        .await
        .expect("the cloud tier must start a response")
}

#[tokio::test]
async fn a_stream_dropped_after_its_usage_report_is_still_priced() {
    let (cloud, h) = priced_world().await;
    cloud.reply(200, claude_text("Hello."));
    let bill = Bill::default();
    let mut started = walk_cloud(&h, &bill).await;
    let mut reported = matches!(started.first, Event::Usage { .. });
    while !reported {
        let event = started
            .rest
            .next()
            .await
            .expect("the stream must reach its usage report")
            .expect("the usage report must arrive");
        reported = matches!(event, Event::Usage { .. });
    }
    drop(started.rest);
    assert_eq!(
        bill.total().to_string(),
        "~$0.0004",
        "a call abandoned after its usage report must still be charged"
    );
    let provider_totals = bill.provider_totals();
    assert_eq!(
        provider_totals.len(),
        1,
        "the bill should retain its provider"
    );
    assert_eq!(
        provider_totals[0].1.to_string(),
        "~$0.0004",
        "provider totals should expose the settled call cost"
    );
}

#[tokio::test]
async fn a_stream_dropped_before_its_usage_report_is_unknown() {
    let (cloud, h) = priced_world().await;
    cloud.reply(
        200,
        sse(&[
            json!({"type": "message_start", "message": {"usage": {"input_tokens": 5}}}),
            json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
            json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "partial"}}),
        ]),
    );
    let bill = Bill::default();
    let started = walk_cloud(&h, &bill).await;
    drop(started.rest);
    assert_eq!(
        bill.total().to_string(),
        "unknown (claude-haiku-5-5)",
        "a call abandoned before its usage report must list its model as unknown"
    );
}

async fn background(pricing: &str) -> Harness {
    let cloud = spawn_native().await;
    start(&priced_config(&cloud.url, pricing)).await
}

#[tokio::test]
async fn startup_refresh_loads_good_sources_and_survives_failing_ones() {
    let (base, pages) = serve_pages(&[("anthropic", HAIKU_PAGE)]).await;
    let dead = dead_url().await;
    let h = background(&format!(
        "[pricing]\nrefresh_seconds = 0\nopenai_url = \"{dead}\"\nanthropic_url = \"{base}/anthropic\"\ngemini_url = \"\"\nopenrouter_url = \"\"\n"
    ))
    .await;
    tokio::time::timeout(
        Duration::from_secs(10),
        tokio::spawn(h.app.clone().run_pricing_background()),
    )
    .await
    .expect("a startup-only refresh must return")
    .expect("the refresh task must not panic");
    assert_eq!(pages.hits.load(Ordering::SeqCst), 1, "one startup fetch");
    assert!(
        h.app
            .prices
            .lookup(Source::Anthropic, "claude-haiku-5-5")
            .is_some(),
        "the good source must be loaded despite the failing one"
    );
}

#[tokio::test]
async fn prices_are_refreshed_periodically() {
    let (base, pages) = serve_pages(&[("anthropic", HAIKU_PAGE)]).await;
    let h = background(&format!(
        "[pricing]\nrefresh_seconds = 1\nopenai_url = \"\"\nanthropic_url = \"{base}/anthropic\"\ngemini_url = \"\"\nopenrouter_url = \"\"\n"
    ))
    .await;
    let task = tokio::spawn(h.app.clone().run_pricing_background());
    tokio::time::timeout(Duration::from_secs(10), async {
        while pages.hits.load(Ordering::SeqCst) < 2 {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .expect("the page must be fetched again after one period");
    task.abort();
    assert!(
        task.await
            .expect_err("the loop only ends when aborted")
            .is_cancelled(),
        "the refresh loop must have been cancelled"
    );
}

#[tokio::test]
async fn no_price_source_means_no_refresh() {
    let h = background(NO_PRICING).await;
    tokio::time::timeout(
        Duration::from_secs(5),
        h.app.clone().run_pricing_background(),
    )
    .await
    .expect("without sources the refresh must return at once");
}

fn gateway_config(url: &str) -> String {
    let levels: String = ["standard", "medium", "extra", "max"]
        .iter()
        .map(|level| {
            format!(
                "\n[[profiles]]\nname = {level:?}\n\n  [[profiles.stages]]\n  name = \"{level}-stage\"\n  provider = \"gateway\"\n  model = \"one\"\n  prompt = \"draft\"\n"
            )
        })
        .collect();
    format!(
        r#"
[router]
log_decisions = ""
breaker_failures = 1
first_event_timeout_seconds = 20

[router.timeout_estimator]
enabled = false

[server]
reasoning_field = "citation"

{NO_PRICING}
[global]
cycling_models_order = ["gateway.one", "gateway.two"]

[[provider.definition]]
name = "gateway"
enabled = true
backend = "openai_compat"
base_url = {url:?}
api_key = "mock-only"
models = [{{ id = "first", alias = "one" }}, {{ id = "second", alias = "two" }}]
{levels}"#
    )
}

fn assert_closing_summary(content: &str, mode: &str) {
    let (_, summary) = content
        .rsplit_once("\n\nTime: ")
        .unwrap_or_else(|| panic!("{mode} must end with a Time line: {content:?}"));
    let lines: Vec<&str> = summary.split('\n').collect();
    assert!(
        matches!(
            lines.as_slice(),
            [time, request, monthly, usage, ""]
                if time.ends_with("s  ")
                    && request.starts_with("Request cost estimation: ")
                    && monthly.starts_with("Monthly cost estimation: ")
                    && (usage.starts_with("Usage stats: ") || usage.starts_with("Usage stats for "))
        ),
        "{mode} must close with Time, request cost, monthly cost and usage lines: {summary:?}"
    );
}

#[tokio::test]
async fn every_mode_closes_with_the_cost_summary_after_the_citation() {
    let mock = spawn_compat().await;
    let h = start(&gateway_config(&mock.url)).await;
    for mode in ["auto", "cycle", "gateway.two", "profile/standard"] {
        let blocking = h.chat(mode, user("hi"), false).await;
        assert_eq!(blocking.status, 200, "{mode}: {}", blocking.body);
        let message = &blocking.json()["choices"][0]["message"];
        let content = message["content"]
            .as_str()
            .expect("message content is a string");
        assert_closing_summary(content, mode);
        assert!(
            message["reasoning_content"]
                .as_str()
                .is_some_and(|citation| !citation.is_empty()),
            "{mode} must carry a citation next to the summary: {message}"
        );

        let streamed = h.chat(mode, user("hi"), true).await;
        assert_eq!(streamed.status, 200, "{mode}: {}", streamed.body);
        assert_closing_summary(&streamed.sse_text("content"), mode);
        let chunks = streamed.sse();
        let citation_at = chunks
            .iter()
            .position(|chunk| chunk["choices"][0]["delta"]["reasoning_content"].is_string())
            .unwrap_or_else(|| panic!("{mode} must stream a citation: {}", streamed.body));
        let time_at = chunks
            .iter()
            .position(|chunk| {
                chunk["choices"][0]["delta"]["content"]
                    .as_str()
                    .is_some_and(|text| text.contains("Time: "))
            })
            .unwrap_or_else(|| panic!("{mode} must stream a Time line: {}", streamed.body));
        assert!(
            citation_at < time_at,
            "{mode} must stream the citation before the Time line"
        );
    }
}

#[tokio::test]
async fn the_cost_summary_closes_every_mode_whatever_the_reasoning_field() {
    let mock = spawn_compat().await;
    for field in ["reasoning", "none"] {
        let config = gateway_config(&mock.url).replace(
            "reasoning_field = \"citation\"",
            &format!("reasoning_field = \"{field}\""),
        );
        let h = start(&config).await;
        for mode in ["auto", "cycle", "gateway.two", "profile/standard"] {
            let label = format!("{field}/{mode}");
            let blocking = h.chat(mode, user("hi"), false).await;
            assert_eq!(blocking.status, 200, "{label}: {}", blocking.body);
            let content = blocking.json()["choices"][0]["message"]["content"]
                .as_str()
                .expect("message content is a string")
                .to_owned();
            assert_closing_summary(&content, &label);

            let streamed = h.chat(mode, user("hi"), true).await;
            assert_eq!(streamed.status, 200, "{label}: {}", streamed.body);
            assert_closing_summary(&streamed.sse_text("content"), &label);
        }
    }
}
