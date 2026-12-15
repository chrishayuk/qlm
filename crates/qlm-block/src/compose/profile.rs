//! Performance instrumentation of a composed session (measured, never read back): the wall-clock time and
//! the number of calls of each phase of prediction and of a push, and the size of the document's graph.
//! Nothing the session computes depends on it, so a profiled and an unprofiled run give the same
//! distributions; it is reported on request (`ComposedSession::profile`, `qlm run --profile`).

use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::time::Duration;

/// The phases a composed session times.
pub const PHASES: [&str; 7] = [
    "base",
    "below",
    "spell",
    "numeric_read",
    "numeric_mix",
    "end",
    "push",
];

/// Calls and total wall-clock time per phase.
#[derive(Clone, Debug, Default)]
pub struct Profile {
    phases: BTreeMap<&'static str, (u64, Duration)>,
}

impl Profile {
    pub(crate) fn add(&mut self, phase: &'static str, d: Duration) {
        debug_assert!(PHASES.contains(&phase), "{phase}");
        let e = self.phases.entry(phase).or_default();
        e.0 += 1;
        e.1 += d;
    }

    /// Calls and seconds of `phase` (zero when it never ran).
    pub fn phase(&self, phase: &str) -> (u64, f64) {
        (self.phases.iter())
            .find(|(p, _)| **p == phase)
            .map_or((0, 0.0), |(_, (n, d))| (*n, d.as_secs_f64()))
    }

    /// `{phase: {"calls", "s", "mean_us"}}` for the phases that ran.
    pub fn to_json(&self) -> Value {
        let m: serde_json::Map<String, Value> = (self.phases.iter())
            .map(|(p, (n, d))| {
                let s = d.as_secs_f64();
                (
                    p.to_string(),
                    json!({"calls": n, "s": s, "mean_us": 1e6 * s / (*n).max(1) as f64}),
                )
            })
            .collect();
        Value::Object(m)
    }
}
