//! Reproducible, watchable runs: run information, corpus hashes, JSONL records and the run
//! directory (events, status, heartbeat, single writer, cancellation).

use serde_json::{json, Map, Value};
use std::io::Write;

/// What a run must record to be reproducible and comparable.
pub fn run_info(fields: &[(&str, String)]) -> Value {
    let mut m = Map::new();
    for (k, v) in fields {
        m.insert((*k).to_string(), json!(v));
    }
    Value::Object(m)
}

/// SHA-256 of a file, hex (corpus and split identities).
pub fn file_sha256(path: &str) -> std::io::Result<String> {
    use sha2::{Digest, Sha256};
    let mut f = std::fs::File::open(path)?;
    let mut h = Sha256::new();
    std::io::copy(&mut f, &mut h)?;
    Ok(format!("{:x}", h.finalize()))
}

/// Append one JSON record (a line) to a JSONL file.
pub fn append_jsonl(path: &str, record: &Value) -> std::io::Result<()> {
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;
    writeln!(
        f,
        "{}",
        serde_json::to_string(record).expect("serialisable")
    )
}

/// A run directory that can be watched from outside while the run is going (the format the
/// research repo's `v2/runlog.py` also writes):
/// - `events.jsonl`: one timestamped record per event (with the run id), flushed immediately;
/// - `status.json`: the latest snapshot, replaced atomically, with `state` (running,
///   completed, failed, cancelled), `heartbeat` (Unix seconds) and `heartbeat_every`;
/// - `writer.lock`: the single writer (run id, pid, host); a second writer is refused while the
///   lock exists (a lock left by a crashed writer must be removed by hand: the engine does
///   not guess);
/// - `cancel`: if this file appears, `cancelled()` is true; the run stops at its next check.
///
/// The heartbeat is the caller's: call `heartbeat()` at least every `heartbeat_every` seconds
/// (a watcher flags a running run whose heartbeat is older than three intervals as stale).
pub struct RunDir {
    dir: std::path::PathBuf,
    events: std::fs::File,
    started: std::time::Instant,
    pub run_id: String,
    pub heartbeat_every: f64,
    state: &'static str,
    last: Value,
    start_unix: f64,
}

impl RunDir {
    pub fn create(dir: &str, info: &Value) -> std::io::Result<Self> {
        std::fs::create_dir_all(dir)?;
        let p = std::path::Path::new(dir);
        let now = Self::now();
        let run_id = format!("{:.0}-{}", now * 1000.0, std::process::id());
        let host = std::env::var("HOSTNAME").unwrap_or_default();
        let lock = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(p.join("writer.lock"));
        match lock {
            Ok(mut f) => writeln!(
                f,
                "{}",
                json!({"run_id": run_id, "pid": std::process::id(), "host": host})
            )?,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                return Err(std::io::Error::new(
                    e.kind(),
                    format!(
                        "{dir} already has a writer (writer.lock); remove it if that run is dead"
                    ),
                ))
            }
            Err(e) => return Err(e),
        }
        // the start as the filesystem records it: `cancelled` compares a cancel file's mtime with
        // it, and file times can be coarser than (and lag) the system clock (Linux)
        let start_unix = std::fs::metadata(p.join("writer.lock"))
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(now, |d| d.as_secs_f64().min(now));
        let events = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(p.join("events.jsonl"))?;
        let mut r = RunDir {
            dir: dir.into(),
            events,
            started: std::time::Instant::now(),
            run_id,
            heartbeat_every: 10.0,
            state: "running",
            last: json!({}),
            start_unix,
        };
        r.event("start", info.clone())?;
        r.status(&json!({}))?;
        Ok(r)
    }

    fn now() -> f64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0)
    }

    /// Append an event (`kind` plus fields) and flush it.
    pub fn event(&mut self, kind: &str, fields: Value) -> std::io::Result<()> {
        let mut m = match fields {
            Value::Object(m) => m,
            v => {
                let mut m = Map::new();
                m.insert("value".into(), v);
                m
            }
        };
        m.insert("t".into(), json!(Self::now()));
        m.insert(
            "elapsed".into(),
            json!(self.started.elapsed().as_secs_f64()),
        );
        m.insert("run_id".into(), json!(self.run_id));
        m.insert("kind".into(), json!(kind));
        writeln!(
            self.events,
            "{}",
            serde_json::to_string(&Value::Object(m)).expect("serialisable")
        )?;
        self.events.flush()
    }

    /// Replace status.json atomically with the given snapshot (plus state and heartbeat).
    pub fn status(&mut self, snapshot: &Value) -> std::io::Result<()> {
        self.last = snapshot.clone();
        self.write_status()
    }

    /// Refresh the heartbeat (and the last snapshot).
    pub fn heartbeat(&mut self) -> std::io::Result<()> {
        self.write_status()
    }

    fn write_status(&self) -> std::io::Result<()> {
        let mut m = match &self.last {
            Value::Object(m) => m.clone(),
            _ => Map::new(),
        };
        m.insert("run_id".into(), json!(self.run_id));
        m.insert("state".into(), json!(self.state));
        m.insert("heartbeat".into(), json!(Self::now()));
        m.insert("heartbeat_every".into(), json!(self.heartbeat_every));
        m.insert(
            "elapsed".into(),
            json!(self.started.elapsed().as_secs_f64()),
        );
        let tmp = self.dir.join(format!(".status.{}.tmp", std::process::id()));
        std::fs::write(
            &tmp,
            serde_json::to_string_pretty(&Value::Object(m)).expect("serialisable"),
        )?;
        std::fs::rename(tmp, self.dir.join("status.json"))
    }

    /// True once a `cancel` file created after this run started exists (an older one, left by
    /// an earlier run in the same directory, is ignored).
    pub fn cancelled(&self) -> bool {
        std::fs::metadata(self.dir.join("cancel"))
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .is_some_and(|d| d.as_secs_f64() >= self.start_unix)
    }

    /// End the run: `state` is completed, failed or cancelled. Releases the writer lock.
    pub fn finish(&mut self, state: &'static str, fields: Value) -> std::io::Result<()> {
        if self.state != "running" {
            return Ok(());
        }
        self.state = state;
        let mut f = match fields {
            Value::Object(m) => m,
            _ => Map::new(),
        };
        f.insert("state".into(), json!(state));
        self.event("end", Value::Object(f))?;
        self.write_status()?;
        let _ = std::fs::remove_file(self.dir.join("writer.lock"));
        Ok(())
    }
}

impl Drop for RunDir {
    /// A run dropped while still running did not finish cleanly: it is recorded as failed.
    fn drop(&mut self) {
        let _ = self.finish("failed", json!({"error": "dropped without finish"}));
    }
}

#[cfg(test)]
mod run_tests {
    use super::*;
    use crate::{Metrics, RoleStats, TokenObs};

    #[test]
    fn single_writer_lifecycle_and_cancel() {
        let d = std::env::temp_dir().join(format!("qlm-run-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let ds = d.to_str().unwrap();
        let mut r = RunDir::create(ds, &json!({"model": "test"})).unwrap();
        assert!(
            RunDir::create(ds, &json!({})).is_err(),
            "a second writer must be refused"
        );
        assert!(!r.cancelled());
        std::fs::write(d.join("cancel"), "").unwrap();
        assert!(r.cancelled());
        r.status(&json!({"stage": "x"})).unwrap();
        r.finish("cancelled", json!({})).unwrap();
        let st: Value =
            serde_json::from_str(&std::fs::read_to_string(d.join("status.json")).unwrap()).unwrap();
        assert_eq!(st["state"], "cancelled");
        assert_eq!(st["stage"], "x");
        assert!(!d.join("writer.lock").exists());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn gap_uses_matching_tokens_only() {
        let mut m = Metrics::new();
        m.add_token(&TokenObs {
            bits: 10.0,
            ref_bits: None,
            position: 0,
            rank: Some(1),
            is_end: false,
            seen_before: false,
        });
        m.add_token(&TokenObs {
            bits: 2.0,
            ref_bits: Some(1.0),
            position: 0,
            rank: Some(1),
            is_end: false,
            seen_before: false,
        });
        let s = m.groups[&("all".to_string(), "all".to_string())];
        assert_eq!(s.gap(), Some(1.0));
        assert_eq!(s.mean(), Some(6.0));
    }

    #[test]
    fn refused_merge_changes_nothing() {
        let mut a = Metrics::new();
        a.roles = Some(RoleStats::for_model(4, "hmm-a"));
        let mut b = Metrics::new();
        b.add_token(&TokenObs {
            bits: 1.0,
            ref_bits: None,
            position: 0,
            rank: None,
            is_end: false,
            seen_before: false,
        });
        b.roles = Some(RoleStats::for_model(4, "hmm-b"));
        assert!(a.merge(&b).is_err());
        assert!(a.groups.is_empty(), "a refused merge must not add groups");
    }

    #[test]
    fn stale_cancel_file_is_ignored() {
        let d = std::env::temp_dir().join(format!("qlm-run-stale-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("cancel"), "").unwrap();
        std::thread::sleep(std::time::Duration::from_millis(1100));
        let mut r = RunDir::create(d.to_str().unwrap(), &json!({})).unwrap();
        assert!(
            !r.cancelled(),
            "a cancel file older than the run must be ignored"
        );
        r.finish("completed", json!({})).unwrap();
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn roles_of_different_models_refuse_to_merge() {
        let mut a = RoleStats::for_model(4, "hmm-a");
        let b = RoleStats::for_model(4, "hmm-b");
        assert!(a.merge(&b).is_err());
        assert!(a.merge(&RoleStats::for_model(4, "hmm-a")).is_ok());
    }
}
