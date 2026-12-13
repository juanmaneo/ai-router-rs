#![deny(clippy::unwrap_used, clippy::expect_used)]
//! Per-request cost estimate. Vendors publish no price API, so the official
//! pricing pages (OpenAI, Anthropic, Gemini) and the OpenRouter model list are
//! fetched and parsed into per-token prices. Each response ends with a summary:
//! the elapsed time, then the estimated cost of every model call it made.

use crate::backends::EventStream;
use crate::config::{BackendKind, Dialect, PricingConfig};
use crate::openai::Event;
use crate::sync::lock;
use futures_util::StreamExt;
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Why a price source could not be refreshed. The previous prices stay in use.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum PricingError {
    /// The page could not be downloaded or returned an HTTP error.
    #[error("fetching {url}: {source}")]
    Fetch {
        /// Source URL.
        url: String,
        /// Transport or HTTP status failure.
        #[source]
        source: reqwest::Error,
    },
    /// The OpenRouter model list is not the expected JSON.
    #[error("parsing {url}: {source}")]
    Json {
        /// Source URL.
        url: String,
        /// JSON decoding failure.
        #[source]
        source: serde_json::Error,
    },
    /// The page parsed but held no price; its format probably changed.
    #[error("no price found in {url}")]
    Empty {
        /// Source URL.
        url: String,
    },
}

/// A vendor price list.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Source {
    /// OpenAI API pricing page.
    Openai,
    /// Anthropic API pricing page.
    Anthropic,
    /// Gemini API pricing page.
    Gemini,
    /// OpenRouter model list.
    Openrouter,
}

/// Price of one token, in pico-USD (1e-12 USD), so that sub-cent prices stay integers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenPrice {
    /// Price of one prompt token.
    pub input_pico: u128,
    /// Price of one generated token.
    pub output_pico: u128,
}

impl TokenPrice {
    /// Cost in pico-USD of a call with these token counts.
    #[must_use]
    pub fn cost(self, prompt: u64, completion: u64) -> u128 {
        u128::from(prompt)
            .saturating_mul(self.input_pico)
            .saturating_add(u128::from(completion).saturating_mul(self.output_pico))
    }
}

/// How a model call is charged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Rate {
    /// Runs on local hardware: free.
    Local,
    /// Charged per token at this price.
    PerToken(TokenPrice),
    /// No known price for this model.
    Unpriced,
}

/// Per-token prices by source and model, replaced source by source on refresh.
#[derive(Debug, Default)]
pub struct PriceBook {
    tables: Mutex<HashMap<Source, HashMap<String, TokenPrice>>>,
}

impl PriceBook {
    /// Downloads and parses one source, then replaces its table. Returns the number of
    /// priced models.
    ///
    /// # Errors
    /// Returns [`PricingError`] when the download fails, the body cannot be parsed, or it
    /// holds no price. The source's previous table is kept in every error case.
    pub async fn refresh_source(
        &self,
        client: &reqwest::Client,
        source: Source,
        url: &str,
    ) -> Result<usize, PricingError> {
        let fetch_error = |e| PricingError::Fetch {
            url: url.to_owned(),
            source: e,
        };
        let body = client
            .get(url)
            .send()
            .await
            .and_then(reqwest::Response::error_for_status)
            .map_err(fetch_error)?
            .text()
            .await
            .map_err(fetch_error)?;
        let table = match source {
            Source::Openai | Source::Anthropic => parse_markdown_tables(&body),
            Source::Gemini => parse_gemini(&body),
            Source::Openrouter => parse_openrouter(&body).map_err(|e| PricingError::Json {
                url: url.to_owned(),
                source: e,
            })?,
        };
        if table.is_empty() {
            return Err(PricingError::Empty {
                url: url.to_owned(),
            });
        }
        let count = table.len();
        lock(&self.tables).insert(source, table);
        Ok(count)
    }

    /// The known price of `model` in `source`.
    #[must_use]
    pub fn lookup(&self, source: Source, model: &str) -> Option<TokenPrice> {
        lock(&self.tables)
            .get(&source)
            .and_then(|table| table.get(&model_key(model)))
            .copied()
    }

    /// How a call to `model` on a backend of this kind and dialect is charged.
    #[must_use]
    pub fn rate(&self, kind: BackendKind, dialect: Dialect, model: &str) -> Rate {
        let source = match (kind, dialect) {
            (BackendKind::Ollama, _) => return Rate::Local,
            (BackendKind::Mistral, _) => return Rate::Unpriced,
            (BackendKind::Anthropic, _) | (_, Dialect::Anthropic) => Source::Anthropic,
            (BackendKind::Gemini, _) | (_, Dialect::Gemini) => Source::Gemini,
            (BackendKind::Openai, _) | (_, Dialect::Openai) => Source::Openai,
            (BackendKind::OpenaiCompat, Dialect::Generic) => Source::Openrouter,
        };
        self.lookup(source, model)
            .map_or(Rate::Unpriced, Rate::PerToken)
    }
}

/// The configured sources that have a URL, in refresh order.
#[must_use]
pub fn sources(cfg: &PricingConfig) -> Vec<(Source, &str)> {
    [
        (Source::Openai, cfg.openai_url.as_str()),
        (Source::Anthropic, cfg.anthropic_url.as_str()),
        (Source::Gemini, cfg.gemini_url.as_str()),
        (Source::Openrouter, cfg.openrouter_url.as_str()),
    ]
    .into_iter()
    .filter(|(_, url)| !url.is_empty())
    .collect()
}

/// What the model calls of one request cost so far.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Cost {
    /// Sum of the priced calls, in pico-USD; `None` when no call was priced.
    pub priced_pico: Option<u128>,
    /// A local (free) model answered at least once.
    pub local: bool,
    /// At least one answer was replayed from the response cache.
    pub cache_hit: bool,
    /// Models whose price or token usage is unknown.
    pub unknown: BTreeSet<String>,
}

impl fmt::Display for Cost {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let unknown = self
            .unknown
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>()
            .join(", ");
        match self.priced_pico {
            Some(pico) => {
                let rounded = pico.saturating_add(50_000_000) / 100_000_000;
                let amount = if pico == 0 {
                    "$0".to_owned()
                } else if rounded == 0 {
                    "<$0.0001".to_owned()
                } else {
                    format!("~${}.{:04}", rounded / 10_000, rounded % 10_000)
                };
                if unknown.is_empty() {
                    f.write_str(&amount)
                } else {
                    write!(f, "{amount} + unknown ({unknown})")
                }
            }
            None if !unknown.is_empty() => write!(f, "unknown ({unknown})"),
            None => match (self.local, self.cache_hit) {
                (true, true) => f.write_str("$0 (local, cache hit)"),
                (true, false) => f.write_str("$0 (local)"),
                (false, true) => f.write_str("$0 (cache hit)"),
                (false, false) => f.write_str("$0 (no model call)"),
            },
        }
    }
}

/// Running cost of one request, shared by every model call it makes.
#[derive(Debug, Clone, Default)]
pub struct Bill(Arc<Mutex<BillTotals>>);

#[derive(Debug, Default)]
struct BillTotals {
    providers: BTreeMap<String, Cost>,
    models: BTreeMap<(String, String), Cost>,
}

impl Bill {
    /// The cost accumulated so far.
    #[must_use]
    pub fn total(&self) -> Cost {
        let totals = lock(&self.0);
        totals
            .providers
            .values()
            .fold(Cost::default(), |mut total, cost| {
                if let Some(pico) = cost.priced_pico {
                    total.priced_pico = Some(total.priced_pico.unwrap_or(0).saturating_add(pico));
                }
                total.local |= cost.local;
                total.cache_hit |= cost.cache_hit;
                total.unknown.extend(cost.unknown.iter().cloned());
                total
            })
    }

    /// Per-provider cost breakdown for settled calls in this request.
    #[must_use]
    pub fn provider_totals(&self) -> Vec<(String, Cost)> {
        lock(&self.0)
            .providers
            .iter()
            .map(|(provider, cost)| (provider.clone(), cost.clone()))
            .collect()
    }

    /// Per-model costs, paired with their provider, for this request.
    #[must_use]
    pub fn model_totals(&self) -> Vec<(String, String, Cost)> {
        lock(&self.0)
            .models
            .iter()
            .map(|((provider, model), cost)| (provider.clone(), model.clone(), cost.clone()))
            .collect()
    }

    pub(crate) fn add_local(&self, provider: &str, model: &str) {
        let mut totals = lock(&self.0);
        totals
            .providers
            .entry(provider.to_owned())
            .or_default()
            .local = true;
        totals
            .models
            .entry((provider.to_owned(), model.to_owned()))
            .or_default()
            .local = true;
    }

    pub(crate) fn add_cache_hit(&self, provider: &str, model: &str) {
        let mut totals = lock(&self.0);
        totals
            .providers
            .entry(provider.to_owned())
            .or_default()
            .cache_hit = true;
        totals
            .models
            .entry((provider.to_owned(), model.to_owned()))
            .or_default()
            .cache_hit = true;
    }

    pub(crate) fn add_unknown(&self, provider: &str, model: &str) {
        let mut totals = lock(&self.0);
        totals
            .providers
            .entry(provider.to_owned())
            .or_default()
            .unknown
            .insert(model.to_owned());
        totals
            .models
            .entry((provider.to_owned(), model.to_owned()))
            .or_default()
            .unknown
            .insert(model.to_owned());
    }

    pub(crate) fn add_priced(&self, provider: &str, model: &str, pico: u128) {
        let mut totals = lock(&self.0);
        let add = |cost: &mut Cost| {
            cost.priced_pico = Some(cost.priced_pico.unwrap_or(0).saturating_add(pico));
        };
        add(totals.providers.entry(provider.to_owned()).or_default());
        add(totals
            .models
            .entry((provider.to_owned(), model.to_owned()))
            .or_default());
    }
}

/// Charges a started call to `bill`. A priced call is settled from its last usage report
/// once the stream ends or fails; without a usage report its model is listed as unknown.
pub(crate) fn meter(
    rate: Rate,
    provider: &str,
    model: &str,
    bill: &Bill,
    first: &Event,
    mut rest: EventStream,
) -> EventStream {
    let price = match rate {
        Rate::Local => {
            bill.add_local(provider, model);
            return rest;
        }
        Rate::Unpriced => {
            bill.add_unknown(provider, model);
            return rest;
        }
        Rate::PerToken(price) => price,
    };
    let mut meter = Meter {
        bill: bill.clone(),
        price,
        provider: provider.to_owned(),
        model: model.to_owned(),
        usage: usage_of(first),
        settled: false,
    };
    Box::pin(async_stream::stream! {
        while let Some(item) = rest.next().await {
            match &item {
                Ok(event) => meter.observe(event),
                // A consumer stops at the first error, so the call is settled before it.
                Err(_) => {
                    meter.settle();
                    yield item;
                    return;
                }
            }
            yield item;
        }
        meter.settle();
    })
}

/// Settles one call exactly once. `Drop` charges a call whose stream is abandoned early,
/// such as a stage timeout or a client that disconnects, before the answer is summarized.
struct Meter {
    bill: Bill,
    price: TokenPrice,
    provider: String,
    model: String,
    usage: Option<(u64, u64)>,
    settled: bool,
}

impl Meter {
    fn observe(&mut self, event: &Event) {
        if let Some(usage) = usage_of(event) {
            self.usage = Some(usage);
        }
    }

    fn settle(&mut self) {
        if std::mem::replace(&mut self.settled, true) {
            return;
        }
        match self.usage {
            Some((prompt, completion)) => self.bill.add_priced(
                &self.provider,
                &self.model,
                self.price.cost(prompt, completion),
            ),
            None => self.bill.add_unknown(&self.provider, &self.model),
        }
    }
}

impl Drop for Meter {
    fn drop(&mut self) {
        self.settle();
    }
}

fn usage_of(event: &Event) -> Option<(u64, u64)> {
    match event {
        Event::Usage {
            prompt_tokens,
            completion_tokens,
        } => Some((*prompt_tokens, *completion_tokens)),
        _ => None,
    }
}

pub(crate) fn fmt_secs(elapsed: Duration) -> String {
    format!("{:.1}s", elapsed.as_secs_f64())
}

const TIME_LABEL: &str = "Time: ";
const REQUEST_LABEL: &str = "Request cost estimation: ";
const MONTHLY_LABEL: &str = "Monthly cost estimation: ";
const USAGE_LABEL: &str = "Usage stats: ";
const USAGE_FOR_LABEL: &str = "Usage stats for ";
/// The request cost label of footers written before the monthly lines existed.
const LEGACY_COST_LABEL: &str = "Cost: ";

/// The closing lines of an answer: elapsed time, request cost and, when `totals` lists the
/// enabled providers' spend this month, the monthly cost and each provider's share of it.
#[must_use]
pub fn summary_text(elapsed: Duration, cost: &Cost, totals: &[(String, Cost)]) -> String {
    summary_text_with_citation(elapsed, cost, totals, None)
}

/// Builds the standard summary, optionally placing the response citation immediately before
/// the time line.
#[must_use]
pub fn summary_text_with_citation(
    elapsed: Duration,
    cost: &Cost,
    totals: &[(String, Cost)],
    footer_citation: Option<&str>,
) -> String {
    summary_text_with_models(elapsed, cost, totals, &[], &[], footer_citation)
}

/// Builds the standard summary with optional configured model labels. With exactly one
/// enabled provider, its configured models are listed by alias (or ID); with multiple providers,
/// only provider shares are shown.
#[must_use]
pub fn summary_text_with_models(
    elapsed: Duration,
    cost: &Cost,
    totals: &[(String, Cost)],
    model_totals: &[(String, String, Cost)],
    model_labels: &[(String, String, String)],
    footer_citation: Option<&str>,
) -> String {
    let time = fmt_secs(elapsed);
    let opening = footer_citation.map_or_else(
        || format!("\n\n{TIME_LABEL}{time}  "),
        |citation_text| format!("\n\n{citation_text}  \n{TIME_LABEL}{time}  "),
    );
    if totals.is_empty() {
        return format!("{opening}\n{REQUEST_LABEL}{cost}\n");
    }
    let monthly = monthly_total(totals);
    let usage = usage_line(totals, model_totals, model_labels);
    format!("{opening}\n{REQUEST_LABEL}{cost}  \n{MONTHLY_LABEL}{monthly}  \n{usage}\n")
}

/// The month's priced spend over every listed provider. Unpriced models are named only when
/// they are all there is: the total is then unknown, never `$0`.
fn monthly_total(totals: &[(String, Cost)]) -> Cost {
    let priced = totals
        .iter()
        .filter_map(|(_, cost)| cost.priced_pico)
        .fold(0, u128::saturating_add);
    let unknown = totals
        .iter()
        .flat_map(|(_, cost)| cost.unknown.iter().cloned())
        .filter(|_| priced == 0)
        .collect::<BTreeSet<_>>();
    Cost {
        priced_pico: (priced > 0 || unknown.is_empty()).then_some(priced),
        unknown,
        ..Cost::default()
    }
}

/// One entry of the usage line: a model's or provider's priced spend, or spend that is only
/// unknown.
struct Share {
    pico: u128,
    unknown: bool,
    label: String,
}

/// Lists the configured models of the sole enabled provider by alias. With several enabled
/// providers only provider shares are shown. Spend for models not configured is excluded.
fn usage_line(
    totals: &[(String, Cost)],
    model_totals: &[(String, String, Cost)],
    model_labels: &[(String, String, String)],
) -> String {
    if let [(provider, _)] = totals
        && !model_labels.is_empty()
    {
        let shares = model_shares(provider, model_totals, model_labels);
        let all = shares
            .iter()
            .filter(|share| !share.unknown)
            .map(|share| share.pico)
            .fold(0, u128::saturating_add);
        return format!(
            "{USAGE_FOR_LABEL}{provider}: {}",
            render_shares(&shares, all)
        );
    }

    let all = totals
        .iter()
        .filter_map(|(_, cost)| cost.priced_pico)
        .fold(0, u128::saturating_add);
    let shares = provider_shares(totals);
    format!("{USAGE_LABEL}{}", render_shares(&shares, all))
}

fn provider_shares(totals: &[(String, Cost)]) -> Vec<Share> {
    totals
        .iter()
        .map(|(provider, cost)| {
            let pico = cost.priced_pico.unwrap_or(0);
            Share {
                pico,
                unknown: pico == 0 && !cost.unknown.is_empty(),
                label: provider.clone(),
            }
        })
        .collect()
}

/// Returns only current, configured models for the sole enabled provider. Any provider-only
/// remainder and spend for models removed from the configuration are intentionally omitted.
fn model_shares(
    provider: &str,
    model_totals: &[(String, String, Cost)],
    model_labels: &[(String, String, String)],
) -> Vec<Share> {
    model_labels
        .iter()
        .filter(|(configured_provider, _, _)| configured_provider == provider)
        .map(|(_, configured_model, label)| {
            let cost = model_totals
                .iter()
                .find(|(model_provider, model, _)| {
                    model_provider == provider && model == configured_model
                })
                .map(|(_, _, cost)| cost.clone())
                .unwrap_or_default();
            let pico = cost.priced_pico.unwrap_or(0);
            Share {
                pico,
                unknown: pico == 0 && !cost.unknown.is_empty(),
                label: label.clone(),
            }
        })
        .collect()
}

/// Renders shares as `pct% (label)` entries whose percentages sum to exactly 100 when any
/// priced spend exists.
fn render_shares(shares: &[Share], all: u128) -> String {
    let picos = shares
        .iter()
        .filter(|share| !share.unknown)
        .map(|share| share.pico)
        .collect::<Vec<_>>();
    let mut percents = largest_remainder(&picos, all).into_iter();
    shares
        .iter()
        .map(|share| {
            if share.unknown {
                format!("unknown ({})", share.label)
            } else {
                format!("{}% ({})", percents.next().unwrap_or(0), share.label)
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Whole percentages of `all` for each amount, rounded so they sum to exactly 100: the
/// remainders decide which amounts round up.
fn largest_remainder(picos: &[u128], all: u128) -> Vec<u128> {
    if all == 0 {
        return vec![0; picos.len()];
    }
    // Spend beyond 3e36 pico-USD saturates and only blurs the percentage.
    let scaled = picos
        .iter()
        .map(|pico| pico.saturating_mul(100))
        .collect::<Vec<_>>();
    let mut percents = scaled.iter().map(|value| value / all).collect::<Vec<_>>();
    let mut by_remainder = (0..picos.len()).collect::<Vec<_>>();
    by_remainder.sort_by_key(|&index| std::cmp::Reverse(scaled[index] % all));
    let missing = 100_u128.saturating_sub(percents.iter().sum::<u128>());
    for index in by_remainder
        .into_iter()
        .take(usize::try_from(missing).unwrap_or(usize::MAX))
    {
        percents[index] += 1;
    }
    percents
}

/// Removes a trailing [`summary_text`] from an assistant message sent back by a client,
/// so the model never sees (and imitates) the router's own footer.
pub fn strip_summary(text: &mut String) {
    let Some(start) = text
        .rmatch_indices(TIME_LABEL)
        .map(|(at, _)| at)
        .find(|&at| at == 0 || text[..at].ends_with('\n'))
    else {
        return;
    };
    let lines = text[start..].trim_end().lines().collect::<Vec<_>>();
    let is_summary = match lines.as_slice() {
        [time, cost] => {
            time.starts_with(TIME_LABEL)
                && (cost.starts_with(REQUEST_LABEL) || cost.starts_with(LEGACY_COST_LABEL))
        }
        [time, request, monthly, usage] => {
            time.starts_with(TIME_LABEL)
                && request.starts_with(REQUEST_LABEL)
                && monthly.starts_with(MONTHLY_LABEL)
                && (usage.starts_with(USAGE_LABEL) || usage.starts_with(USAGE_FOR_LABEL))
        }
        _ => false,
    };
    if is_summary {
        let prefix = &text[..start];
        let citation_start = prefix.rfind("\n\n").and_then(|separator| {
            let line = prefix[separator + 2..].strip_suffix('\n')?.trim_end();
            let is_citation = crate::prompts::citations()
                .iter()
                .chain(crate::prompts::haiku())
                .any(|citation| line == format!("{} ({})", citation.text, citation.source));
            is_citation.then_some(separator)
        });
        let footer_start = citation_start.unwrap_or(start);
        let kept_length = text[..footer_start].trim_end_matches('\n').len();
        text.truncate(kept_length);
    }
}

/// Lookup key shared by page names and configured ids: "Claude Haiku 5.5 (notes)" and
/// "claude-haiku-5-5" both become `claude-haiku-5-5`.
fn model_key(name: &str) -> String {
    let base = name.split_once(" (").map_or(name, |(head, _)| head);
    base.trim()
        .chars()
        .filter(|c| !matches!(c, '`' | '*'))
        .map(|c| match c {
            ' ' | '.' => '-',
            other => other.to_ascii_lowercase(),
        })
        .collect()
}

/// A decimal number scaled by 10^`exp`, digits past that precision dropped.
pub(crate) fn to_pico(text: &str, exp: usize) -> Option<u128> {
    let (whole, fraction) = text.split_once('.').unwrap_or((text, ""));
    let digits = |s: &str| s.bytes().all(|b| b.is_ascii_digit());
    if whole.is_empty() || !digits(whole) || !digits(fraction) {
        return None;
    }
    let padded = fraction.bytes().chain(std::iter::repeat(b'0')).take(exp);
    whole.bytes().chain(padded).try_fold(0_u128, |acc, digit| {
        acc.checked_mul(10)?.checked_add(u128::from(digit - b'0'))
    })
}

/// A "$1.25 / MTok" cell as pico-USD per token.
fn dollars(cell: &str) -> Option<u128> {
    let amount = cell.trim().strip_prefix('$')?;
    let end = amount
        .find(|c: char| !(c.is_ascii_digit() || c == '.'))
        .unwrap_or(amount.len());
    to_pico(&amount[..end], 6)
}

#[derive(Clone, Copy)]
struct Columns {
    model: usize,
    input: usize,
    output: usize,
}

fn columns(header: &[&str]) -> Option<Columns> {
    let find = |wanted: &dyn Fn(&str) -> bool| {
        header
            .iter()
            .position(|cell| wanted(&cell.to_ascii_lowercase()))
    };
    Some(Columns {
        model: find(&|c| c == "model")?,
        input: find(&|c| c.contains("input") && !c.contains("cache"))?,
        output: find(&|c| c.contains("output"))?,
    })
}

fn is_separator(cells: &[&str]) -> bool {
    cells
        .iter()
        .all(|c| !c.is_empty() && c.chars().all(|ch| matches!(ch, '-' | ':')))
}

/// Price tables of a Markdown page: a table with model, input and output columns, in
/// $/MTok. The first row of a model wins over later (batch, long-context) tables.
fn parse_markdown_tables(page: &str) -> HashMap<String, TokenPrice> {
    let mut prices = HashMap::new();
    let mut header: Option<Option<Columns>> = None;
    let mut body: Option<Columns> = None;
    for line in page.lines() {
        let row = line.trim();
        if !row.starts_with('|') {
            header = None;
            body = None;
            continue;
        }
        let cells: Vec<&str> = row.trim_matches('|').split('|').map(str::trim).collect();
        if let Some(cols) = body {
            let cell = |at: usize| cells.get(at).copied();
            if let (Some(model), Some(input), Some(output)) = (
                cell(cols.model),
                cell(cols.input).and_then(dollars),
                cell(cols.output).and_then(dollars),
            ) {
                prices.entry(model_key(model)).or_insert(TokenPrice {
                    input_pico: input,
                    output_pico: output,
                });
            }
        } else if is_separator(&cells) {
            body = header.take().flatten();
        } else {
            header = Some(columns(&cells));
        }
    }
    prices
}

#[derive(Clone, Copy)]
enum Slot {
    Input,
    Output,
}

/// The Gemini page: a `## Name {% id="model-id" %}` section per model, with the price
/// on the first `* $X` bullet after "Input price" / "Output price" (standard tier first).
fn parse_gemini(page: &str) -> HashMap<String, TokenPrice> {
    let mut found: HashMap<String, (Option<u128>, Option<u128>)> = HashMap::new();
    let mut model: Option<String> = None;
    let mut want: Option<Slot> = None;
    for raw in page.lines() {
        let line = raw.trim_start();
        if let Some(heading) = line.strip_prefix("## ") {
            model = heading
                .split_once("id=\"")
                .and_then(|(_, tail)| tail.split_once('"'))
                .map(|(id, _)| model_key(id));
            want = None;
        } else if line.contains("Input price") {
            want = Some(Slot::Input);
        } else if line.contains("Output price") {
            want = Some(Slot::Output);
        } else if let (Some(name), Some(slot), Some(price)) = (
            model.as_ref(),
            want,
            line.strip_prefix("* ").and_then(dollars),
        ) {
            let entry = found.entry(name.clone()).or_default();
            match slot {
                Slot::Input => entry.0.get_or_insert(price),
                Slot::Output => entry.1.get_or_insert(price),
            };
            want = None;
        }
    }
    found
        .into_iter()
        .filter_map(|(name, prices)| match prices {
            (Some(input_pico), Some(output_pico)) => Some((
                name,
                TokenPrice {
                    input_pico,
                    output_pico,
                },
            )),
            _ => None,
        })
        .collect()
}

#[derive(Deserialize)]
struct OpenrouterList {
    data: Vec<OpenrouterModel>,
}

#[derive(Deserialize)]
struct OpenrouterModel {
    id: String,
    #[serde(default)]
    pricing: Option<OpenrouterPricing>,
}

#[derive(Deserialize)]
struct OpenrouterPricing {
    #[serde(default)]
    prompt: String,
    #[serde(default)]
    completion: String,
}

/// The OpenRouter model list: USD per token as decimal strings; "-1" marks a variable price.
fn parse_openrouter(body: &str) -> Result<HashMap<String, TokenPrice>, serde_json::Error> {
    let list: OpenrouterList = serde_json::from_str(body)?;
    Ok(list
        .data
        .into_iter()
        .filter_map(|m| {
            let pricing = m.pricing?;
            Some((
                model_key(&m.id),
                TokenPrice {
                    input_pico: to_pico(&pricing.prompt, 12)?,
                    output_pico: to_pico(&pricing.completion, 12)?,
                },
            ))
        })
        .collect())
}
