//! The learner gets only the frozen anonymous library and scalar feedback.
use super::*;
use crate::index::{Index, N};
use qlm_synth::address::{select, Rule, Select};
fn answer(viable: &[usize], priority: &[usize]) -> Option<usize> {
    viable.iter().min_by_key(|&&i| priority[i]).copied()
}
fn direct(ops: &[Operation], feedback: &[i64], probes: &[usize]) -> R<(Vec<usize>, u64, u64)> {
    let examples = probes
        .iter()
        .map(|&j| example(j as i64 - 16, feedback[j]))
        .collect::<Vec<_>>();
    let mut meter = Meter::new(1000, 2_000_000);
    let a = select(
        &task(),
        ops,
        &examples,
        Select {
            rule: Rule::Direct,
            keep: ops.len(),
            probes: probes.len(),
            max_steps: 2_000_000,
            call_slots: 0,
        },
        &mut meter,
    )
    .map_err(|e| format!("{e:?}"))?;
    if a.cut.is_some() {
        return Err("incomplete native selection".into());
    }
    let set = a
        .scores
        .iter()
        .enumerate()
        .filter_map(|(i, &s)| (s as usize == probes.len()).then_some(i))
        .collect();
    Ok((set, a.expansions, a.steps))
}
fn score(
    index: &Index,
    ops: &[Operation],
    feedback: &[i64],
    order: &[usize],
    probes: &[usize],
    fixed: &[usize],
    opaque_index: &Index,
) -> R<Value> {
    let mut priority = vec![0; ops.len()];
    for (j, &i) in order.iter().enumerate() {
        priority[i] = j;
    }
    let mut checks = 0;
    let active_start = Instant::now();
    let (active, stages, cells) = index.interview(|q| feedback[q], probes, 4, None);
    let active_us = active_start.elapsed().as_micros();
    let (remapped, renamed_stages, _) =
        opaque_index.interview(|q| index::rename(feedback[q]), probes, 4, None);
    if (remapped, renamed_stages) != (active.clone(), stages.clone()) {
        return Err("rename failure".into());
    }
    let now = Instant::now();
    let passive = index.consistent(feedback, &probes[..4], &mut checks);
    let index_ns = now.elapsed().as_nanos();
    let now = Instant::now();
    let (direct_set, exp, work) = direct(ops, feedback, &probes[..4])?;
    let direct_ns = now.elapsed().as_nanos();
    if passive != direct_set {
        return Err("address parity".into());
    }
    let full = index.consistent(feedback, probes, &mut checks);
    let mut methods = serde_json::Map::new();
    methods.insert("history".into(), json!(order[0]));
    let prefix = |ids: &[usize]| answer(ids, &priority);
    for k in [1, 2, 4] {
        let shared = index.consistent(feedback, &fixed[..k], &mut checks);
        methods.insert(format!("shared{k}"), json!(prefix(&shared)));
        let regular = index.consistent(feedback, &probes[..k], &mut checks);
        methods.insert(format!("passive{k}"), json!(prefix(&regular)));
        let ids = &stages[k - 1];
        if *ids != index.consistent(feedback, &active[..k], &mut checks) {
            return Err("active mismatch".into());
        }
        methods.insert(format!("active{k}"), json!(prefix(ids)));
    }
    let mut shifted = feedback.to_vec();
    shifted.rotate_left(1);
    methods.insert(
        "mispaired".into(),
        json!(prefix(&index.consistent(
            &shifted,
            &probes[..4],
            &mut checks
        ))),
    );
    let local = [16, 17, 15, 18];
    methods.insert(
        "central4".into(),
        json!(prefix(&index.consistent(feedback, &local, &mut checks))),
    );
    methods.insert(
        "gate16".into(),
        json!(prefix(&passive).filter(|i| priority[*i] < 16)),
    );
    methods.insert(
        "reverse4".into(),
        json!(passive.iter().max_by_key(|&&i| priority[i])),
    );
    methods.insert("full".into(), json!(prefix(&full)));
    let opaque = index.opaque(feedback, &probes[..4]);
    methods.insert("opaque4".into(), json!(prefix(&opaque)));
    let mut corrupt = feedback.to_vec();
    let q = probes[0];
    corrupt[q] = feedback[q].checked_add(1).ok_or("overflow")?;
    let broken = index.consistent(&corrupt, &probes[..4], &mut checks);
    methods.insert("corrupt4".into(), json!(prefix(&broken)));
    let mut matches = vec![0; ops.len()];
    for &q in &probes[..4] {
        for (i, line) in index.values.iter().enumerate() {
            matches[i] += usize::from(line[q] == Some(corrupt[q]));
        }
    }
    let best = *matches.iter().max().ok_or("empty bank")?;
    let bests = (0..ops.len())
        .filter(|&i| matches[i] == best)
        .collect::<Vec<_>>();
    methods.insert(
        "tolerant4".into(),
        json!(prefix(&bests).filter(|_| best >= 3)),
    );
    Ok(
        json!({"answers":methods,"passive":probes[..4].to_vec(),"active":active,"active_sizes":stages.iter().map(Vec::len).collect::<Vec<_>>(),"rows_scanned":cells,"checks":checks,"active_us":active_us,"index_ns":index_ns,"direct_ns":direct_ns,"direct_exp":exp,"direct_steps":work,"ties":passive.len(),"full_set":full,"opaque":opaque.len()}),
    )
}
pub(super) fn run(d: &Path, seed: u64, rows: u64, pairs: u64) -> R<()> {
    if seed == 0 || rows > 1_000_000 || pairs > 1_100_000 {
        return Err("limits".into());
    }
    let (lib, ops) = worlds::load(d)?;
    let mut rng = Rng(seed);
    let (order, policy) = index::popularity(&lib, &mut rng)?;
    let mut probes = (0..N).collect::<Vec<_>>();
    rng.permute(&mut probes);
    let mut m = Meter::new(rows, 2_000_000);
    let now = Instant::now();
    let index = Index::build(&ops, &mut m)?;
    let us = now.elapsed().as_micros();
    let reversed = ops.iter().map(index::reverse_frame).collect::<Vec<_>>();
    let revised = Index::build(&reversed, &mut Meter::new(rows, 2_000_000))?;
    if index.values != revised.values {
        return Err("layout dependence".into());
    }
    let path = d.join("feedback.json");
    if fs::metadata(&path)?.len() > 1 << 20 {
        return Err("oversize".into());
    }
    let cases: Vec<Vec<i64>> = serde_json::from_slice(&fs::read(path)?)?;
    if cases.len() > 175 || cases.iter().any(|f| f.len() != N) {
        return Err("feedback shape".into());
    }
    let now = Instant::now();
    let (fixed, scans) = index.fixed(&probes, 4);
    let fixed_us = now.elapsed().as_micros();
    let renamed = index.remapped();
    let mut cache = index::Memo::new();
    let mut logs = vec![];
    let mut grown = Library::new();
    for feedback in cases {
        let mut log = score(&index, &ops, &feedback, &order, &probes, &fixed, &renamed)?;
        let cache_start = Instant::now();
        let (questions, _, scans) = index.interview(|q| feedback[q], &probes, 4, Some(&mut cache));
        let duration = cache_start.elapsed().as_nanos();
        if json!(questions) != log["active"] {
            return Err("memo divergence".into());
        }
        log["cached_ns"] = json!(duration);
        log["cached_scans"] = json!(scans);
        if log["full_set"].as_array().ok_or("missing set")?.is_empty() {
            let examples = probes
                .iter()
                .map(|&q| example(q as i64 - 16, feedback[q]))
                .collect::<Vec<_>>();
            for mode in ["fresh", "compose"] {
                let mut t = task();
                let use_ops = if mode == "compose" {
                    t.frame.constants.clear();
                    t.vocabulary.ops.clear();
                    ops.as_slice()
                } else {
                    &[]
                };
                let bound = if mode == "compose" { pairs } else { 200_000 };
                let mut m = Meter::new(bound, 20_000_000);
                let start = Instant::now();
                let (program, status) = learn(&t, use_ops, &examples, &mut m)?;
                let id = if let Some(op) = program {
                    Some(grown.insert(&op).map_err(|e| format!("{e:?}"))?.to_string())
                } else {
                    None
                };
                log[mode] = json!({"status":status,"id":id,"exp":m.expansions,"steps":m.work.used,"us":start.elapsed().as_micros()});
            }
        }
        logs.push(log);
    }
    write(&d.join("grown.json"), &codec::capabilities_json(&grown)?)?;
    write(
        &d.join("selection.json"),
        &json!({"seed":seed,"order":order,"policy":policy,"probe_order":probes,"fixed":fixed,"fixed_us":fixed_us,"fixed_scans":scans,"cache_keys":cache.len(),"rename_equal":true,"index":index.stats(),"build_steps":m.work.used,"build_exp":m.expansions,"build_us":us,"register_permutation_equal":true,"logs":logs}),
    )?;
    println!(
        "{}",
        json!({"build_us":us,"meter":m.work.used,"results":logs.len()})
    );
    Ok(())
}
