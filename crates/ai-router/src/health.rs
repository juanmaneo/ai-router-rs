#![deny(clippy::unwrap_used, clippy::expect_used)]
//! Health state: circuit breakers, cached Ollama probes, the network-up probe
//! and the Anthropic quota state. All in memory, behind one short-lived lock
//! (never held across an `.await`).

use crate::backends::BackendError;
use serde::Serialize;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const MAX_COOLDOWN: Duration = Duration::from_secs(600);

type TagsResult = Result<Arc<[String]>, String>;

#[derive(Debug)]
struct Breaker {
    failures: u32,
    open_until: Option<Instant>,
    cooldown: Duration,
    last_error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct BreakerView {
    pub key: String,
    pub failures: u32,
    pub open_for_seconds: Option<u64>,
    pub last_error: Option<String>,
}

#[derive(Default)]
struct Inner {
    breakers: HashMap<String, Breaker>,
    tags: HashMap<String, (Instant, TagsResult)>,
    caps: HashMap<String, HashMap<String, Vec<String>>>,
    net: HashMap<String, (Instant, bool)>,
    quota_until: Option<Instant>,
    quota_reason: Option<String>,
    /// (month index, tokens used) for the optional Anthropic budget.
    anthropic_tokens: (u64, u64),
}

pub struct Health {
    inner: Mutex<Inner>,
    pub base_cooldown: Duration,
    pub ttl: Duration,
    pub net_ttl: Duration,
}

impl Health {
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

    // ------------------------------------------------------------ Ollama cache

    pub fn cached_tags(&self, host: &str) -> Option<TagsResult> {
        let g = self.lock();
        let (at, r) = g.tags.get(host)?;
        (at.elapsed() < self.ttl).then(|| r.clone())
    }

    pub fn store_tags(&self, host: &str, r: TagsResult) {
        self.lock()
            .tags
            .insert(host.to_owned(), (Instant::now(), r));
    }

    pub fn cached_cap(&self, host: &str, model: &str, cap: &str) -> Option<bool> {
        self.lock()
            .caps
            .get(host)?
            .get(model)
            .map(|caps| caps.iter().any(|cached| cached == cap))
    }

    pub fn store_caps(&self, host: &str, model: &str, caps: Vec<String>) {
        self.lock()
            .caps
            .entry(host.to_owned())
            .or_default()
            .insert(model.to_owned(), caps);
    }

    pub fn clear_caps_for_host(&self, host: &str) {
        self.lock().caps.remove(host);
    }

    // ------------------------------------------------------------ network probe

    pub fn cached_net(&self, host: &str) -> Option<bool> {
        let g = self.lock();
        let (at, up) = g.net.get(host)?;
        (at.elapsed() < self.net_ttl).then_some(*up)
    }

    pub fn store_net(&self, host: &str, up: bool) {
        self.lock()
            .net
            .insert(host.to_owned(), (Instant::now(), up));
    }

    // ------------------------------------------------------------ Anthropic quota

    pub fn quota_exhausted_for(&self) -> Option<(Duration, String)> {
        let g = self.lock();
        let left = g.quota_until?.checked_duration_since(Instant::now())?;
        Some((left, g.quota_reason.clone().unwrap_or_default()))
    }

    pub fn mark_quota(&self, cooldown: Duration, reason: &str) {
        let mut g = self.lock();
        g.quota_until = Some(Instant::now() + cooldown);
        g.quota_reason = Some(reason.to_owned());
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

    pub fn anthropic_tokens(&self, month: u64) -> u64 {
        let g = self.lock();
        if g.anthropic_tokens.0 == month {
            g.anthropic_tokens.1
        } else {
            0
        }
    }
}

/// Month index (years * 12 + month) of a Unix timestamp, UTC.
pub fn month_index(unix_secs: u64) -> u64 {
    // Howard Hinnant's civil_from_days
    let z = (unix_secs / 86_400) as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    (y * 12 + (m - 1)) as u64
}

pub fn now_unix() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
#[path = "../tests/unit_health.rs"]
mod tests;
