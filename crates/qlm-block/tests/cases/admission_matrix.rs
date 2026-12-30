//! Caller bounds are part of the compatibility contract. The ample run
//! is a same-build numerical control only. Every small run must succeed.
use super::*;
use sha2::{Digest, Sha256};

// Independently captured on Apple Silicon from 79df591e6453c23b23e5414789581b5065767b32.
// Other platforms still require all admissions and bitwise equality at every limit.
fn frozen(rows: Sha256, expected: &str) {
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        assert_eq!(format!("{:x}", rows.finalize()), expected);
    }
}

fn fixture() -> (Arc<Model>, Composition) {
    let m = model();
    let mut cfg = config(&m);
    cfg.numeric = None;
    cfg.spell = None;
    cfg.unk = None;
    cfg.stages.drain(..2);
    let mut inputs = data(&m);
    inputs.numeric = None;
    inputs.words = None;
    inputs.char_ngram = None;
    inputs.exact = None;
    inputs.evidence_mask = None;
    let c = Composition::new(cfg, inputs, m.v1()).unwrap();
    (m, c)
}

fn run(
    c: &Composition,
    m: &Arc<Model>,
    text: &[u32],
    limit: usize,
    scored: bool,
    observe: bool,
) -> Result<Vec<u64>, String> {
    let mut s = c.session(m.clone(), Policy::Threshold, limit)?;
    let mut rows = Vec::new();
    for (i, &word) in text.iter().enumerate() {
        if observe {
            let cost = s.step_costs();
            let raw = s.next_log_probs();
            if let Ok(row) = &raw {
                rows.extend(row.iter().map(|x| x.to_bits()));
            } else {
                assert!(raw.unwrap_err().contains("eligibility dependency budget"));
                assert_eq!(s.step_costs(), cost);
                assert!(s.replay_difference().unwrap().is_none());
                return Err(format!("read{i}"));
            }
        }
        let before = s.step_costs();
        let pushed = s.pushed();
        let log = s.transitions().count();
        let graph = s.document().graph().clone();
        let result = if scored {
            s.push(word).map(|x| rows.push(x.to_bits()))
        } else {
            s.push_unscored(word)
        };
        if let Err(e) = result {
            assert!(e.contains("eligibility dependency budget"), "{e}");
            assert!(!s.broken());
            assert_eq!(s.pushed(), pushed);
            assert_eq!(s.transitions().count(), log);
            assert_eq!(s.step_costs(), before);
            assert_eq!(
                s.document().graph().first_difference(&graph, &|_| false),
                None
            );
            assert!(s.replay_difference().unwrap().is_none());
            return Err(format!("push{i}"));
        }
    }
    let before = s.step_costs();
    let log = s.transitions().count();
    match s.next_log_probs() {
        Err(e) => {
            assert!(e.contains("eligibility dependency budget"), "{e}");
            assert_eq!(s.transitions().count(), log);
            assert_eq!(s.step_costs(), before);
            assert!(s.replay_difference().unwrap().is_none());
            return Err("final".into());
        }
        Ok(row) => rows.extend(row.iter().map(|x| x.to_bits())),
    }
    assert!(s.replay_difference().unwrap().is_none());
    let g = s.document().graph();
    for &token in g.token_nodes() {
        let set = candidates(&g, token).unwrap();
        rows.extend([token as u64, set.len() as u64]);
        for mention in set {
            rows.push(mention.node as u64);
            rows.push(mention.weight.to_bits());
        }
    }
    Ok(rows)
}

#[test]
fn slot_admission_matrix() {
    let (m, c) = fixture();
    let end = m.end() as u32;
    let words = (0..4)
        .flat_map(|i| [20, 7 + 10 * i, 9, end])
        .collect::<Vec<_>>();
    let mut passed = 0;
    let mut rows = Sha256::new();
    for n in 1..=4 {
        let text = &words[..n * 4];
        for scored in [true, false] {
            let reference = run(&c, &m, text, 200, scored, false).unwrap();
            // The original prefix archive contains scores and the final distribution.
            let count = m.v1() + if scored { text.len() } else { 0 };
            rows.update(format!("DIST {n} {scored} {:?}\n", &reference[..count]));
            let mut failures = std::collections::BTreeMap::<_, Vec<_>>::new();
            for limit in (text.len() + 2)..=48 {
                match run(&c, &m, text, limit, scored, false) {
                    Ok(r) => {
                        assert_eq!(r, reference);
                        passed += 1;
                    }
                    Err(e) => failures.entry(e).or_default().push(limit),
                }
            }
            if !failures.is_empty() {
                eprintln!("{n} {scored} {failures:?}");
            }
        }
    }
    assert_eq!(passed, 296);
    frozen(
        rows,
        "e9cfabf28727d3cb5c6f36d544e9536f2d7c336ec8fa15f0e5235a80b0019856",
    );
}

#[test]
fn slot_order_and_repeated_occurrences() {
    let (m, c) = fixture();
    let end = m.end() as u32;
    let mut passed = 0;
    let mut rows = Sha256::new();
    for code in 0u32..256 {
        let words = (0..4)
            .flat_map(|i| [20, 7 + 10 * ((code >> (2 * i)) & 3), 9, end])
            .collect::<Vec<_>>();
        for scored in [true, false] {
            let reference = run(&c, &m, &words, 200, scored, true).unwrap();
            let mut digest = Sha256::new();
            for x in &reference {
                digest.update(x.to_le_bytes());
            }
            rows.update(format!("LAYOUT {code} {scored} {:x}\n", digest.finalize()));
            for limit in [18, 28, 48] {
                match run(&c, &m, &words, limit, scored, true) {
                    Ok(r) => {
                        assert_eq!(r, reference);
                        passed += usize::from(limit == 18);
                    }
                    Err(e) => panic!("layout {code}, scored {scored}, limit {limit}, {e}"),
                }
            }
        }
    }
    assert_eq!(passed, 512);
    frozen(
        rows,
        "489883cfdedbc0ec0397b075342e552c52e76fef2e2be99bc4fad1e3f4bd8f01",
    );
}

// The additional two panels were measured independently against main
// 0a69a436 on Apple Silicon. Compare the ordinary session at each
// minimum and near-minimum limit with ample capacity, including
// intervening read calls, paid scoring, occurrence IDs and cold replay.
fn tight(
    c: &Composition,
    m: &Arc<Model>,
    words: &[u32],
    key: &str,
    spare: &[usize],
    archive: &mut Sha256,
) -> usize {
    let mut count = 0;
    for scored in [true, false] {
        for observe in [true, false] {
            let reference = run(c, m, words, 200, scored, observe).unwrap();
            let mut digest = Sha256::new();
            for x in &reference {
                digest.update(x.to_le_bytes());
            }
            let digest = format!("{:x}", digest.finalize());
            for &extra in spare {
                let limit = words.len() + extra;
                let label = format!("{key} {scored} {observe} {limit}");
                let actual = run(c, m, words, limit, scored, observe)
                    .unwrap_or_else(|why| panic!("{label} refused at {why}"));
                assert_eq!(actual, reference, "{label}");
                archive.update(format!("{label} {digest}\n"));
                count += 1;
            }
        }
    }
    count
}

#[test]
fn exact_and_one_spare_token() {
    let (m, c) = fixture();
    let mut rows = Sha256::new();
    let mut count = 0;
    for n in 1..=4 {
        for code in 0u32..(1 << (n * 2)) {
            let words = (0..n)
                .flat_map(|i| [20, 7 + 10 * ((code >> (2 * i)) & 3), 9, m.end() as u32])
                .collect::<Vec<_>>();
            count += tight(
                &c,
                &m,
                &words,
                &format!("layout {n} {code}"),
                &[0, 1],
                &mut rows,
            );
        }
    }
    assert_eq!(count, 2720);
    frozen(
        rows,
        "400f8c0eda4369003f4d914baaf6d0c823ff582920d7c10b568a5ffa21dd3638",
    );
}

#[test]
fn mixed_slot_shapes() {
    let (m, c) = fixture();
    let end = m.end() as u32;
    let mut rows = Sha256::new();
    let mut count = 0;
    let options: &[&[u32]] = &[
        &[20, 5],
        &[20, 7],
        &[20, 5, 9],
        &[20, 7, 17],
        &[20, 7, 37],
        &[20, 5, 7, 9],
        &[20, 5, 7, 22, 9],
        &[22, 7, 9],
    ];
    for (first, prefix) in options.iter().enumerate() {
        for second in 0..=options.len() {
            let mut words = prefix.to_vec();
            words.push(end);
            if let Some(suffix) = options.get(second) {
                words.extend_from_slice(suffix);
                words.push(end);
            }
            count += tight(
                &c,
                &m,
                &words,
                &format!("shape {first} {second}"),
                &[0, 1, 2, 4],
                &mut rows,
            );
        }
    }
    assert_eq!(count, 1152);
    frozen(
        rows,
        "f4e2c3cc8d014d440af3e8c7d216a451044903174bb33e92b7fea63271e03129",
    );
}
