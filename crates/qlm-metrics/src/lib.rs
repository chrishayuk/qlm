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

//! Layout: [`metrics`] (accumulators and the capability breakdown), [`roles`] (contextual-role
//! statistics), [`run`] (run information and watchable run directories).

pub mod metrics;
pub mod roles;
pub mod run;

pub use metrics::*;
pub use roles::*;
pub use run::*;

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
            seen_before: pos.is_multiple_of(2),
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
