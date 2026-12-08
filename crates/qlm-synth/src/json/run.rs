//! Running a request: the one path from a parsed JSON request to its JSON result, shared by the
//! `qlm-synth` binary and the Python package (`qlm.capabilities.acquire`).
//!
//! A request runs in stages (`budget`), as a term search (`terms`) or as the graph search with
//! counterexample refinement, exactly as [`crate::json`] describes; a request with an `effect` field is an
//! effect acquisition ([`crate::effect::json`]); one with a `promote` field a promotion of a cycle
//! template ([`crate::compose::json`]: compile, verify on the caller's cases, admit). Its budgets are its own
//! (`plan`, `terms`, `budget`); `time_limit_secs`, when given, sets `cancel` once that much wall-clock
//! time has passed. A caller may also set `cancel` itself. Either way the acquisition stops at its
//! next check and reports itself cancelled: a cancellation is a result, not an error.

use super::{parse_request, report_json, result_json, term_result_json};
use crate::effect::json as effect_json;
use crate::enumerate;
use crate::refine::acquire;
use crate::space::Space;
use crate::stages;
use serde_json::Value;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, RecvTimeoutError, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Runs the acquisition a request describes and returns its result as JSON (the binary's output).
/// `Err` for a request that is refused (malformed, out of the engine's limits) or an acquisition
/// that fails (the error named); a spent budget or a cancellation is an `Ok` result that says so.
pub fn run_request(v: &Value, cancel: Arc<AtomicBool>) -> Result<Value, String> {
    if v.get("promote").is_some() {
        return crate::compose::json::run(v);
    }
    if v.get("effect").is_some() {
        let mut req = effect_json::parse_effect_request(v)?;
        let _timer = Timer::start(time_limit(v)?, &cancel);
        let start = Instant::now();
        let a = effect_json::run(&mut req, Some(&cancel))?;
        return effect_json::effect_result_json(&a, &req.meter, start.elapsed().as_secs_f64());
    }
    let req = parse_request(v)?;
    if let Some((plan, mut meter)) = req.stages {
        let _timer = Timer::start(req.time_limit, &cancel);
        let start = Instant::now();
        let r = stages::acquire(
            &req.task,
            &req.operations,
            &req.initial,
            &req.pool,
            plan,
            &mut meter,
            Some(&cancel),
        )
        .map_err(|e| format!("{e:?}"))?;
        return report_json(&r, &meter, start.elapsed().as_secs_f64());
    }
    if let Some((plan, mut meter)) = req.terms {
        let _timer = Timer::start(req.time_limit, &cancel);
        let start = Instant::now();
        let a = enumerate::acquire(
            &req.task,
            &req.operations,
            &req.initial,
            &req.pool,
            plan,
            &mut meter,
            Some(&cancel),
        )
        .map_err(|e| format!("{e:?}"))?;
        return term_result_json(&a, &meter, start.elapsed().as_secs_f64());
    }
    let (library, operations) = (&req.library, &req.operations);
    let space = Space::build_within(&req.task, library, operations, req.offer, &req.windows)
        .map_err(|e| format!("{e:?}"))?;
    let _timer = Timer::start(req.time_limit, &cancel);
    let start = Instant::now();
    let a = acquire(
        &req.task,
        &space,
        &req.initial,
        &req.pool,
        req.plan,
        Some(&cancel),
    )
    .map_err(|e| format!("{e:?}"))?;
    result_json(&req.task, &space, &a, start.elapsed().as_secs_f64())
}

/// `time_limit_secs`, if given.
fn time_limit(v: &Value) -> Result<Option<Duration>, String> {
    v.get("time_limit_secs")
        .map(|t| {
            t.as_f64()
                .and_then(|s| Duration::try_from_secs_f64(s).ok())
                .ok_or_else(|| {
                    "`time_limit_secs` must be a finite, non-negative number".to_string()
                })
        })
        .transpose()
}

/// Sets a flag once `limit` has passed, unless dropped first (then its thread ends at once, and
/// the flag is left as it is).
struct Timer {
    _stop: Option<Sender<()>>,
}

impl Timer {
    fn start(limit: Option<Duration>, cancel: &Arc<AtomicBool>) -> Timer {
        let Some(limit) = limit else {
            return Timer { _stop: None };
        };
        let (stop, stopped) = channel::<()>();
        let flag = Arc::clone(cancel);
        std::thread::spawn(move || {
            if let Err(RecvTimeoutError::Timeout) = stopped.recv_timeout(limit) {
                flag.store(true, Ordering::Relaxed);
            }
        });
        Timer { _stop: Some(stop) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_timer_sets_the_flag_after_its_limit() {
        let flag = Arc::new(AtomicBool::new(false));
        let _t = Timer::start(Some(Duration::from_millis(1)), &flag);
        let t0 = Instant::now();
        while !flag.load(Ordering::Relaxed) {
            assert!(t0.elapsed() < Duration::from_secs(10), "never set");
            std::thread::yield_now();
        }
    }

    #[test]
    fn a_timer_dropped_first_leaves_the_flag_alone() {
        let flag = Arc::new(AtomicBool::new(false));
        drop(Timer::start(Some(Duration::from_millis(50)), &flag));
        std::thread::sleep(Duration::from_millis(150));
        assert!(!flag.load(Ordering::Relaxed));
        drop(Timer::start(None, &flag));
        assert!(!flag.load(Ordering::Relaxed));
    }
}
