//! Proposed alternative operations may influence queries, never a known-skill vote.
use super::*;
use crate::index::{Index, N};
pub(super) fn run(d: &Path, seed: u64, additional: usize, limit: u64) -> R<()> {
    if seed == 0 || additional > 5000 || limit > 500000 {
        return Err("limits".into());
    }
    let (lib, mut ops) = worlds::load(d)?;
    let n = ops.len();
    let mut rng = Rng(seed);
    let (order, policy) = index::popularity(&lib, &mut rng)?;
    let mut probes: Vec<_> = (0..N).collect();
    rng.permute(&mut probes);
    let now = Instant::now();
    let mut active_meter = Meter::new(limit, 20_000_000);
    let basic = Index::build(&ops, &mut active_meter)?;
    let (fixed, _) = basic.fixed(&probes, 8);
    let base_us = now.elapsed().as_micros();
    let start = Instant::now();
    let mut seen = BTreeSet::new();
    let mut proposals = Library::new();
    let t = task();
    let mut derivations = vec![];
    for _ in 0..additional * 2 {
        if ops.len() == n + additional {
            break;
        }
        let op = worlds::chain(&t, &ops[..n], &mut rng, 2)?;
        let id = proposals.insert(&op).map_err(|e| format!("{e:?}"))?;
        if seen.insert(id) {
            ops.push(op);
            derivations.push(id.to_string());
        }
    }
    if ops.len() != n + additional {
        return Err("not enough alternatives".into());
    }
    let mut joint_meter = Meter::new(limit, 20_000_000);
    let joint = Index::build(&ops, &mut joint_meter)?;
    let joint_us = start.elapsed().as_micros();
    let path = d.join("feedback.json");
    if fs::metadata(&path)?.len() > 1 << 20 {
        return Err("feedback".into());
    }
    let rows: Vec<Vec<i64>> = serde_json::from_slice(&fs::read(path)?)?;
    if rows.len() > 175 || rows.iter().any(|f| f.len() != N) {
        return Err("bad rows".into());
    }
    let mut logs = vec![];
    let mut cache = index::Memo::new();
    let mut more = index::Memo::new();
    let mut late = index::Memo::new();
    for feedback in rows {
        let mut arms = serde_json::Map::new();
        let mut trace = serde_json::Map::new();
        for (name, idx, memo) in [
            ("plain", &basic, &mut cache),
            ("joint", &joint, &mut more),
            ("late", &joint, &mut late),
        ] {
            let start = Instant::now();
            let (questions, _, scanned) = idx.policy(
                |q| feedback[q],
                &probes,
                8,
                Some(memo),
                if name == "late" { n } else { 0 },
            );
            trace.insert(
                name.into(),
                json!({"questions":questions,"scanned":scanned,"ns":start.elapsed().as_nanos()}),
            );
        }
        for (name, qs) in [("passive", &probes), ("shared", &fixed)] {
            trace.insert(name.into(), json!({"questions":qs[..8].to_vec()}));
        }
        for (name, info) in &trace {
            let qs: Vec<usize> = serde_json::from_value(info["questions"].clone())?;
            for k in [4usize, 8] {
                let viable = basic.consistent(&feedback, &qs[..k], &mut 0);
                let winner = order.iter().find(|i| viable.binary_search(i).is_ok());
                arms.insert(format!("{name}{k}"), json!(winner));
            }
        }
        logs.push(json!({"answers":arms,"trace":trace}));
    }
    write(&d.join("grown.json"), &json!({}))?;
    write(
        &d.join("challengers.json"),
        &codec::capabilities_json(&proposals)?,
    )?;
    write(
        &d.join("selection.json"),
        &json!({"seed":seed,"policy":policy,"order":order,"challengers":derivations,"logs":logs,"base_us":base_us,"joint_us":joint_us,"base_work":active_meter.work.used,"joint_work":joint_meter.work.used,"cache_keys":[cache.len(),more.len(),late.len()]}),
    )?;
    Ok(())
}
