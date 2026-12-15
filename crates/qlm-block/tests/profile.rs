//! Performance instrumentation (owner, 15 Dec): a composed session reports wall-clock time and calls per phase and its
//! graph's size; measured only, so it changes nothing computed.

use qlm_block::bench_data;
use qlm_block::compose::*;
use qlm_block::*;
use std::sync::Arc;

#[test]
fn a_profile_counts_the_phases_and_changes_nothing() {
    let m = Arc::new(bench_data::model(bench_data::Sizes::SMALL, false, 21));
    let c = Composition::new(
        ComposeConfig {
            end: m.end() as u32,
            unk: 3,
            stages: vec![],
            spell: None,
            top: vec![],
        },
        ComposeData::default(),
        m.v1(),
    )
    .unwrap();
    let mut a = c.session(m.clone(), Policy::Threshold, 64).unwrap();
    let mut b = c.session(m.clone(), Policy::Threshold, 64).unwrap();
    let ids = [5u32, 9, 2, m.end() as u32, 7];
    for &t in &ids {
        let (p, q) = (a.next_log_probs().unwrap(), b.next_log_probs().unwrap());
        assert_eq!(p, q);
        let _ = a.profile();
        assert_eq!(a.push(t).unwrap().to_bits(), b.push(t).unwrap().to_bits());
    }
    let p = a.profile_phases();
    assert_eq!(p.phase("push").0, ids.len() as u64);
    // the base model ran once per position (the distribution is cached until the next push)
    assert_eq!(p.phase("base").0, ids.len() as u64);
    assert_eq!(p.phase("numeric_read").0, 0);
    let j = a.profile();
    assert_eq!(j["graph"]["tokens"], ids.len());
    assert!(j["phases"]["push"]["s"].as_f64().unwrap() >= 0.0);
    assert!(
        j["phases"].get("spell").is_none(),
        "only the phases that ran"
    );
}
