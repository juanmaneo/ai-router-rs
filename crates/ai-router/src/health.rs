#![deny(clippy::unwrap_used, clippy::expect_used)]
//! Health state: circuit breakers, cached Ollama probes, the network-up probe
//! and the Anthropic quota state. All in memory, behind one short-lived lock
//! (never held across an `.await`).

use crate::backends::BackendError;
use crate::backends::ollama::ModelDetails;
use serde::Serialize;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const MAX_COOLDOWN: Duration = Duration::from_secs(600);

type TagsResult = Result<Arc<[String]>, BackendError>;

#[derive(Debug)]
struct Breaker {
    failures: u32,
    open_until: Option<Instant>,
    cooldown: Duration,
    last_error: Option<String>,
}

/// Snapshot of one backend's circuit-breaker state.
#[derive(Debug, Clone, Serialize)]
pub struct BreakerView {
    /// Backend identifier used by the router.
    pub key: String,
    /// Consecutive failures currently recorded.
    pub failures: u32,
    /// Remaining open time, when the breaker is open.
    pub open_for_seconds: Option<u64>,
    /// Most recently recorded backend error.
    pub last_error: Option<String>,
}

#[derive(Default)]
struct Inner {
    breakers: HashMap<String, Breaker>,
    tags: HashMap<String, (Instant, TagsResult)>,
    caps: HashMap<String, HashMap<String, Vec<String>>>,
    model_details: HashMap<String, HashMap<String, (Instant, ModelDetails)>>,
    net: HashMap<String, (Instant, bool)>,
    quota_until: Option<Instant>,
    quota_reason: Option<String>,
    /// (month index, tokens used) for the optional Anthropic budget.
    anthropic_tokens: (u64, u64),
    quota_errors: HashMap<String, DailyQuotaErrors>,
}

#[derive(Debug, Clone, Copy)]
struct DailyQuotaErrors {
    day: u64,
    count: u32,
}

/// Quota-classified errors one provider/model has returned today.
#[derive(Debug, Clone, Serialize)]
pub struct QuotaErrorView {
    /// Provider and resolved model, as `<provider>/<model>`.
    pub key: String,
    /// Quota-classified errors recorded on the current UTC day.
    pub errors_today: u32,
    /// Whether the model is skipped until the next UTC day.
    pub marked: bool,
}

fn errors_on(entry: DailyQuotaErrors, day: u64) -> u32 {
    if entry.day == day { entry.count } else { 0 }
}

fn reached(count: u32, threshold: u32) -> bool {
    threshold > 0 && count >= threshold
}

/// In-memory health, probe-cache, breaker, and provider-quota state.
pub struct Health {
    inner: Mutex<Inner>,
    /// Initial breaker cooldown, also used when a breaker is reset.
    pub base_cooldown: Duration,
    /// Lifetime of cached model-tag and capability probes.
    pub ttl: Duration,
    /// Lifetime of cached network-up results.
    pub net_ttl: Duration,
}

impl Health {
    /// Creates empty health state with the supplied cooldowns and cache lifetimes.
    #[must_use]
    pub fn new(base_cooldown: Duration, ttl: Duration, net_ttl: Duration) -> Self {
        Health {
            inner: Mutex::new(Inner::default()),
            base_cooldown,
            ttl,
            net_ttl,
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        crate::sync::lock(&self.inner)
    }

    /// Remaining time the breaker for `key` stays open, if it is open.
    pub fn open_for(&self, key: &str) -> Option<Duration> {
        let g = self.lock();
        let until = g.breakers.get(key)?.open_until?;
        until.checked_duration_since(Instant::now())
    }

    /// Clears the failure count and open state for `key`.
    pub fn success(&self, key: &str) {
        let mut g = self.lock();
        if let Some(b) = g.breakers.get_mut(key) {
            b.failures = 0;
            b.open_until = None;
            b.cooldown = self.base_cooldown;
        }
    }

    /// Records a failure; opens the breaker once `threshold` consecutive
    /// failures are reached. The cooldown doubles each time it re-opens.
    pub fn failure(&self, key: &str, err: &BackendError, threshold: u32) {
        let mut g = self.lock();
        let base = self.base_cooldown;
        let b = g.breakers.entry(key.to_owned()).or_insert(Breaker {
            failures: 0,
            open_until: None,
            cooldown: base,
            last_error: None,
        });
        b.last_error = Some(err.to_string());
        let provider_auth_failure = matches!(
            err,
            BackendError::Auth { status: 401, .. } | BackendError::NotConfigured(_)
        );
        if !err.trips_breaker() && !provider_auth_failure {
            return;
        }
        b.failures += 1;
        if b.failures >= threshold.max(1) {
            b.open_until = Some(Instant::now() + b.cooldown);
            b.cooldown = (b.cooldown * 2).min(MAX_COOLDOWN);
        }
    }

    /// Returns breaker snapshots sorted by backend key.
    pub fn breakers(&self) -> Vec<BreakerView> {
        let g = self.lock();
        let now = Instant::now();
        let mut v: Vec<_> = g
            .breakers
            .iter()
            .map(|(k, b)| BreakerView {
                key: k.clone(),
                failures: b.failures,
                open_for_seconds: b
                    .open_until
                    .and_then(|u| u.checked_duration_since(now))
                    .map(|d| d.as_secs()),
                last_error: b.last_error.clone(),
            })
            .collect();
        v.sort_by(|a, b| a.key.cmp(&b.key));
        v
    }

    /// Returns a host's cached tag probe while it remains within `ttl`.
    pub fn cached_tags(&self, host: &str) -> Option<TagsResult> {
        let g = self.lock();
        let (at, r) = g.tags.get(host)?;
        (at.elapsed() < self.ttl).then(|| r.clone())
    }

    /// Stores a host's tag-probe result with the current instant.
    pub fn store_tags(&self, host: &str, r: TagsResult) {
        self.lock()
            .tags
            .insert(host.to_owned(), (Instant::now(), r));
    }

    /// Returns model details cached for `host` and `model` while within the health TTL.
    pub fn cached_model_details(&self, host: &str, model: &str) -> Option<ModelDetails> {
        let g = self.lock();
        let (at, details) = g.model_details.get(host)?.get(model)?;
        (at.elapsed() < self.ttl).then(|| details.clone())
    }

    /// Replaces the cached model details for a host and model.
    pub fn store_model_details(&self, host: &str, model: &str, details: ModelDetails) {
        self.lock()
            .model_details
            .entry(host.to_owned())
            .or_default()
            .insert(model.to_owned(), (Instant::now(), details));
    }

    /// Returns whether a cached capability probe for `model` contains `cap`.
    pub fn cached_cap(&self, host: &str, model: &str, cap: &str) -> Option<bool> {
        self.lock()
            .caps
            .get(host)?
            .get(model)
            .map(|caps| caps.iter().any(|cached| cached == cap))
    }

    /// Replaces the cached capabilities for a host and model.
    pub fn store_caps(&self, host: &str, model: &str, caps: Vec<String>) {
        self.lock()
            .caps
            .entry(host.to_owned())
            .or_default()
            .insert(model.to_owned(), caps);
    }

    /// Removes all cached capability probes for `host`.
    pub fn clear_caps_for_host(&self, host: &str) {
        let mut g = self.lock();
        g.caps.remove(host);
        g.model_details.remove(host);
    }

    /// Returns a host's cached network state while it remains within `net_ttl`.
    pub fn cached_net(&self, host: &str) -> Option<bool> {
        let g = self.lock();
        let (at, up) = g.net.get(host)?;
        (at.elapsed() < self.net_ttl).then_some(*up)
    }

    /// Stores a host's network state with the current instant.
    pub fn store_net(&self, host: &str, up: bool) {
        self.lock()
            .net
            .insert(host.to_owned(), (Instant::now(), up));
    }

    /// Returns the remaining quota cooldown and its reason, when active.
    pub fn quota_exhausted_for(&self) -> Option<(Duration, String)> {
        let g = self.lock();
        let left = g.quota_until?.checked_duration_since(Instant::now())?;
        Some((left, g.quota_reason.clone().unwrap_or_default()))
    }

    /// Marks the provider quota as exhausted for `cooldown` with a diagnostic reason.
    pub fn mark_quota(&self, cooldown: Duration, reason: &str) {
        let mut g = self.lock();
        g.quota_until = Some(Instant::now() + cooldown);
        g.quota_reason = Some(reason.to_owned());
    }

    /// Adds one quota-classified error for `key` on UTC day `day`; returns that day's total.
    pub fn record_quota_error(&self, key: &str, day: u64) -> u32 {
        let mut g = self.lock();
        let entry = g
            .quota_errors
            .entry(key.to_owned())
            .or_insert(DailyQuotaErrors { day, count: 0 });
        if entry.day != day {
            *entry = DailyQuotaErrors { day, count: 0 };
        }
        entry.count = entry.count.saturating_add(1);
        entry.count
    }

    /// Whether `key` has reached `threshold` quota errors on UTC day `day`. A zero threshold never marks.
    pub fn quota_error_marked(&self, key: &str, day: u64, threshold: u32) -> bool {
        let g = self.lock();
        g.quota_errors
            .get(key)
            .is_some_and(|entry| reached(errors_on(*entry, day), threshold))
    }

    /// Returns today's quota-error counts, sorted by key, for keys with at least one error.
    pub fn quota_error_views(&self, day: u64, threshold: u32) -> Vec<QuotaErrorView> {
        let g = self.lock();
        let mut v: Vec<_> = g
            .quota_errors
            .iter()
            .filter_map(|(key, entry)| {
                let errors_today = errors_on(*entry, day);
                (errors_today > 0).then(|| QuotaErrorView {
                    key: key.clone(),
                    errors_today,
                    marked: reached(errors_today, threshold),
                })
            })
            .collect();
        v.sort_by(|a, b| a.key.cmp(&b.key));
        v
    }

    /// Adds tokens to this month's Anthropic counter; returns the new total.
    pub fn add_anthropic_tokens(&self, month: u64, tokens: u64) -> u64 {
        let mut g = self.lock();
        if g.anthropic_tokens.0 != month {
            g.anthropic_tokens = (month, 0);
        }
        g.anthropic_tokens.1 += tokens;
        g.anthropic_tokens.1
    }

    /// Returns this month's Anthropic token count, or zero for another month.
    pub fn anthropic_tokens(&self, month: u64) -> u64 {
        let g = self.lock();
        if g.anthropic_tokens.0 == month {
            g.anthropic_tokens.1
        } else {
            0
        }
    }
}

/// UTC day index (days since the Unix epoch) of a Unix timestamp.
#[must_use]
pub fn utc_day(unix_secs: u64) -> u64 {
    unix_secs / 86_400
}

/// Month index (years * 12 + month) of a Unix timestamp, UTC.
#[must_use]
pub fn month_index(unix_secs: u64) -> u64 {
    // Howard Hinnant's civil_from_days
    // Unix seconds are u64, so the day count is at most u64::MAX / 86_400,
    // which is less than i64::MAX; the offset also remains within i64.
    let z = (unix_secs / 86_400).cast_signed() + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    // The timestamp is nonnegative and its greatest month index is below 8e12.
    (y * 12 + (m - 1)).cast_unsigned()
}

/// Current whole seconds since the Unix epoch, or zero if the clock predates it.
#[must_use]
pub fn now_unix() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        // A clock before 1970 is a misconfigured host; month 0 only resets the budget.
        .unwrap_or(0)
}
