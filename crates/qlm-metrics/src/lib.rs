//! Q-LM observability.
//!
//! Every metric is kept as **sufficient statistics** (counts and sums), never as averages,
//! so accumulators from different workers, shards or runs merge exactly by addition; averages
//! are computed only when reported. Measurement is separate from computation: the engine's
//! crates call into an accumulator; nothing here changes what they compute.
//!
//! Levels: `Off` (nothing recorded), `Basic` (loss and throughput), `Detailed` (the standard
//! capability breakdown and operation counters), `Trace` (reserved: per-token computation
//! traces, not yet implemented).
//!
//! Activity is not contribution: an operation that fires often is not thereby useful. Causal
//! contribution needs controlled experiments (ablations), which these counters do not replace.

use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::io::Write;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    Off,
    Basic,
    Detailed,
    Trace,
}

/// Sums for one group: tokens, the model's bits, and (where given) a reference model's bits on
/// the same tokens.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sums {
    pub n: u64,
    pub bits: f64,
    /// Tokens that also have a reference model's bits, the model's bits on exactly those
    /// tokens, and the reference's: gaps are computed on matching tokens only.
    pub n_ref: u64,
    pub bits_on_ref: f64,
    pub ref_bits: f64,
}

impl Sums {
    pub fn add(&mut self, o: &Sums) {
        self.n += o.n;
        self.bits += o.bits;
        self.n_ref += o.n_ref;
        self.bits_on_ref += o.bits_on_ref;
        self.ref_bits += o.ref_bits;
    }
    /// Mean gap (model minus reference) over the tokens both scored.
    pub fn gap(&self) -> Option<f64> {
        (self.n_ref > 0).then(|| (self.bits_on_ref - self.ref_bits) / self.n_ref as f64)
    }
    pub fn mean(&self) -> Option<f64> {
        (self.n > 0).then(|| self.bits / self.n as f64)
    }
    pub fn ref_mean(&self) -> Option<f64> {
        (self.n_ref > 0).then(|| self.ref_bits / self.n_ref as f64)
    }
}

/// One scored token and what is known about it.
#[derive(Clone, Copy, Debug)]
pub struct TokenObs {
    /// The model's bits for the token (-log2 p).
    pub bits: f64,
    /// A reference model's bits for the same token, if compared.
    pub ref_bits: Option<f64>,
    /// Position in its sentence (0 = first token).
    pub position: usize,
    /// Frequency rank of the target in the training data (0 = most frequent); None if unseen.
    pub rank: Option<usize>,
    /// The target is the sentence end.
    pub is_end: bool,
    /// The target occurred earlier in the context (story or sentence so far).
    pub seen_before: bool,
}

/// The standard capability breakdown: (group, value) -> sums.
pub fn position_bucket(p: usize) -> &'static str {
    match p {
        0 => "0",
        1 => "1",
        2 => "2",
        3 => "3",
        4 => "4",
        5..=9 => "5-9",
        _ => "10+",
    }
}

pub fn frequency_band(rank: Option<usize>, is_end: bool) -> &'static str {
    if is_end {
        return "END";
    }
    match rank {
        Some(r) if r < 50 => "top 50",
        Some(r) if r < 500 => "51-500",
        Some(_) => "501+",
        None => "unseen",
    }
}

/// A mergeable accumulator of token-level metrics with the standard breakdown, plus named
/// operation counters and role statistics.
#[derive(Clone, Debug, Default)]
pub struct Metrics {
    pub groups: BTreeMap<(String, String), Sums>,
    pub ops: BTreeMap<String, OpStats>,
    pub roles: Option<RoleStats>,
}

impl Metrics {
    pub fn new() -> Self {
        Self::default()
    }

    fn bump(&mut self, g: &str, v: &str, s: &Sums) {
        self.groups
            .entry((g.to_string(), v.to_string()))
            .or_default()
            .add(s);
    }

    pub fn add_token(&mut self, o: &TokenObs) {
        let s = Sums {
            n: 1,
            bits: o.bits,
            n_ref: o.ref_bits.is_some() as u64,
            bits_on_ref: if o.ref_bits.is_some() { o.bits } else { 0.0 },
            ref_bits: o.ref_bits.unwrap_or(0.0),
        };
        self.bump("all", "all", &s);
        self.bump("position", position_bucket(o.position), &s);
        self.bump("target frequency", frequency_band(o.rank, o.is_end), &s);
        self.bump(
            "target earlier in context",
            if o.seen_before { "yes" } else { "no" },
            &s,
        );
    }

    /// Merge another accumulator (all fields are sums). Floating-point addition is not
    /// associative: merging the same shards in a different order may differ in the last bits,
    /// so merge in a fixed shard order (e.g. by shard id) for reproducible totals. Counts merge
    /// exactly. Refuses role statistics of a different model.
    pub fn merge(&mut self, o: &Metrics) -> Result<(), String> {
        // Check everything that can refuse before changing anything: a refused merge leaves
        // this accumulator unchanged.
        if let (Some(m), Some(r)) = (&self.roles, &o.roles) {
            if m.model != r.model || m.mass.len() != r.mass.len() {
                return Err(format!(
                    "role statistics of different models cannot merge ({:?} with {} states, {:?} with {})",
                    m.model,
                    m.mass.len(),
                    r.model,
                    r.mass.len()
                ));
            }
        }
        for (k, s) in &o.groups {
            self.groups.entry(k.clone()).or_default().add(s);
        }
        for (k, s) in &o.ops {
            self.ops.entry(k.clone()).or_default().add(s);
        }
        if let Some(r) = &o.roles {
            match &mut self.roles {
                Some(m) => m.merge(r)?, // cannot fail: checked above
                None => self.roles = Some(r.clone()),
            }
        }
        Ok(())
    }

    pub fn op(&mut self, name: &str, calls: u64, nanos: u64, items: u64) {
        self.ops.entry(name.to_string()).or_default().add(&OpStats {
            calls,
            nanos,
            items,
        });
    }

    pub fn to_json(&self) -> Value {
        let total = self
            .groups
            .get(&("all".into(), "all".into()))
            .copied()
            .unwrap_or_default();
        let gap_total = total.bits_on_ref - total.ref_bits;
        let mut groups = Vec::new();
        for ((g, v), s) in &self.groups {
            let mut m = Map::new();
            m.insert("group".into(), json!(g));
            m.insert("value".into(), json!(v));
            m.insert("tokens".into(), json!(s.n));
            m.insert("share".into(), json!(s.n as f64 / total.n.max(1) as f64));
            m.insert("bits_sum".into(), json!(s.bits));
            m.insert("bits".into(), json!(s.mean()));
            if s.n_ref == s.n && s.n > 0 {
                m.insert("ref_bits_sum".into(), json!(s.ref_bits));
                m.insert("ref_bits".into(), json!(s.ref_mean()));
                m.insert("gap".into(), json!((s.bits - s.ref_bits) / s.n as f64));
                if gap_total != 0.0 {
                    m.insert(
                        "share_of_gap".into(),
                        json!((s.bits - s.ref_bits) / gap_total),
                    );
                }
            }
            groups.push(Value::Object(m));
        }
        let ops: Vec<Value> = self
            .ops
            .iter()
            .map(|(k, s)| json!({"op": k, "calls": s.calls, "seconds": s.nanos as f64 / 1e9, "items": s.items}))
            .collect();
        json!({"groups": groups, "ops": ops, "roles": self.roles.as_ref().map(|r| r.to_json())})
    }

    /// A terminal report (the standard dashboard as text).
    pub fn report(&self, title: &str) -> String {
        let mut out = format!("{title}\n");
        let total = self
            .groups
            .get(&("all".into(), "all".into()))
            .copied()
            .unwrap_or_default();
        let has_ref = total.n_ref > 0;
        out += &format!(
            "{:<28} {:>8} {:>7} {:>9}{}\n",
            "group | value",
            "tokens",
            "share",
            "bits",
            if has_ref {
                "   ref bits        gap  share of gap"
            } else {
                ""
            }
        );
        let gap_total = total.bits_on_ref - total.ref_bits;
        let order = [
            "all",
            "position",
            "target frequency",
            "target earlier in context",
        ];
        for g in order {
            let mut rows: Vec<(&(String, String), &Sums)> =
                self.groups.iter().filter(|((gg, _), _)| gg == g).collect();
            rows.sort_by_key(|((_, v), _)| sort_key(v));
            for ((gg, v), s) in rows {
                let mut line = format!(
                    "{:<28} {:>8} {:>6.1}% {:>9.3}",
                    format!("{gg} | {v}"),
                    s.n,
                    100.0 * s.n as f64 / total.n.max(1) as f64,
                    s.mean().unwrap_or(f64::NAN)
                );
                if has_ref && s.n_ref == s.n {
                    let gap = s.bits - s.ref_bits;
                    line += &format!(
                        " {:>10.3} {:>+10.3} {:>12.1}%",
                        s.ref_mean().unwrap_or(f64::NAN),
                        gap / s.n.max(1) as f64,
                        100.0 * gap
                            / if gap_total != 0.0 {
                                gap_total
                            } else {
                                f64::NAN
                            }
                    );
                }
                out += &line;
                out.push('\n');
            }
        }
        if let Some(r) = &self.roles {
            out += &format!(
                "roles: {} tokens; mean posterior entropy {:.3} bits; states used (mean posterior > 1e-3) {} of {}\n",
                r.n,
                r.entropy_sum / r.n.max(1) as f64,
                r.mass.iter().filter(|&&m| m / r.n.max(1) as f64 > 1e-3).count(),
                r.mass.len()
            );
        }
        for (k, s) in &self.ops {
            out += &format!(
                "op {k}: {} calls, {:.3}s, {} items\n",
                s.calls,
                s.nanos as f64 / 1e9,
                s.items
            );
        }
        out
    }
}

fn sort_key(v: &str) -> (u8, u32, String) {
    // numeric positions first in order, then bands in a fixed order, then the rest
    if let Ok(p) = v.parse::<u32>() {
        return (0, p, String::new());
    }
    let fixed = [
        "5-9", "10+", "top 50", "51-500", "501+", "unseen", "END", "yes", "no", "all",
    ];
    match fixed.iter().position(|f| *f == v) {
        Some(i) => (1, i as u32, String::new()),
        None => (2, 0, v.to_string()),
    }
}

/// Calls, time and items processed by a named operation (all sums).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct OpStats {
    pub calls: u64,
    pub nanos: u64,
    pub items: u64,
}

impl OpStats {
    pub fn add(&mut self, o: &OpStats) {
        self.calls += o.calls;
        self.nanos += o.nanos;
        self.items += o.items;
    }
}

/// Contextual-role statistics (QLM-BLOCK-001 S1): summed posterior mass per state and summed
/// posterior entropy, over tokens.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RoleStats {
    /// The model snapshot whose states these are (e.g. a file hash); only identical
    /// snapshots, with the same number of states, may merge.
    pub model: String,
    pub n: u64,
    pub mass: Vec<f64>,
    pub entropy_sum: f64,
}

impl RoleStats {
    pub fn new(k: usize) -> Self {
        RoleStats {
            model: String::new(),
            n: 0,
            mass: vec![0.0; k],
            entropy_sum: 0.0,
        }
    }
    pub fn for_model(k: usize, model: &str) -> Self {
        RoleStats {
            model: model.to_string(),
            ..Self::new(k)
        }
    }
    pub fn add_posterior(&mut self, p: &[f64]) {
        if self.mass.len() < p.len() {
            self.mass.resize(p.len(), 0.0);
        }
        let mut h = 0.0;
        for (m, &x) in self.mass.iter_mut().zip(p) {
            *m += x;
            if x > 0.0 {
                h -= x * x.log2();
            }
        }
        self.entropy_sum += h;
        self.n += 1;
    }
    /// Merge statistics of the same model snapshot; refuses different snapshots or state counts.
    pub fn merge(&mut self, o: &RoleStats) -> Result<(), String> {
        if self.model != o.model || self.mass.len() != o.mass.len() {
            return Err(format!(
                "role statistics of different models cannot merge ({:?} with {} states, {:?} with {})",
                self.model,
                self.mass.len(),
                o.model,
                o.mass.len()
            ));
        }
        for (m, x) in self.mass.iter_mut().zip(&o.mass) {
            *m += x;
        }
        self.entropy_sum += o.entropy_sum;
        self.n += o.n;
        Ok(())
    }
    pub fn to_json(&self) -> Value {
        json!({"model": self.model, "tokens": self.n, "mean_entropy_bits": self.entropy_sum / self.n.max(1) as f64,
               "states_used": self.mass.iter().filter(|&&m| m / self.n.max(1) as f64 > 1e-3).count(),
               "states": self.mass.len()})
    }
}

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

#[cfg(test)]
mod tests {
    use super::*;

    fn obs(bits: f64, r: f64, pos: usize) -> TokenObs {
        TokenObs {
            bits,
            ref_bits: Some(r),
            position: pos,
            rank: Some(3),
            is_end: false,
            seen_before: pos % 2 == 0,
        }
    }

    #[test]
    fn merging_shards_equals_one_accumulator() {
        let toks: Vec<TokenObs> = (0..100).map(|i| obs(i as f64 * 0.1, 1.0, i % 13)).collect();
        let mut one = Metrics::new();
        toks.iter().for_each(|t| one.add_token(t));
        let (mut a, mut b) = (Metrics::new(), Metrics::new());
        toks[..37].iter().for_each(|t| a.add_token(t));
        toks[37..].iter().for_each(|t| b.add_token(t));
        a.merge(&b).unwrap();
        for (k, s) in &one.groups {
            let m = a.groups[k];
            assert_eq!(s.n, m.n);
            assert!((s.bits - m.bits).abs() < 1e-9);
        }
    }

    #[test]
    fn role_entropy() {
        let mut r = RoleStats::new(4);
        r.add_posterior(&[0.25; 4]);
        r.add_posterior(&[1.0, 0.0, 0.0, 0.0]);
        assert!((r.entropy_sum - 2.0).abs() < 1e-12);
    }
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
            start_unix: now,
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
