//! Story memory's contract: the corrections against an independent transcription of the
//! reference (`q-lm/v6/refit_h1k4.py`'s `table` and `bits`, probability domain), state
//! transitions, and the checkpoint section (round trip and refusals).

use qlm_block::bench_data::{self, lcg};
use qlm_block::story::{SparseRows, StoryError};
use qlm_block::*;
use qlm_format::{write, Array, Checkpoint};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};

/// A random sparse V1 x V1 table: each row holds a few entries, `signed` allows negatives.
fn random_table(v1: usize, seed: u64, signed: bool) -> SparseRows {
    let mut s = seed;
    let (mut indptr, mut indices, mut data) = (vec![0], Vec::new(), Vec::new());
    for u in 0..v1 {
        if u % 7 != 3 {
            // some rows stay empty
            for _ in 0..(1 + u % 4) {
                indices.push((((lcg(&mut s) + 0.5) * v1 as f64) as usize % v1) as u32);
                let x = 2.0 * lcg(&mut s);
                data.push(if signed { x } else { x.abs() });
            }
        }
        indptr.push(indices.len());
    }
    SparseRows::new(v1, v1, indptr, indices, data).unwrap()
}

fn memory(v1: usize, params: StoryParams, seed: u64) -> StoryMemory {
    let stop: Vec<bool> = (0..v1).map(|w| w % 3 == 0 || w == v1 - 1).collect();
    let classes = Classes::new((0..v1).map(|w| ((w * 5) % 4) as u32).collect(), 4).unwrap();
    StoryMemory::new(
        params,
        stop,
        classes,
        random_table(v1, seed, false),
        random_table(v1, seed + 1, true),
        "test".into(),
    )
    .unwrap()
}

const PARAMS: StoryParams = StoryParams {
    cache_content: 0.9,
    cache_stop: 0.3,
    trigger: 1.4,
    signed: 1.7,
    in_sentence: 0.6,
};

/// The reference's per-token probability, written as refit_h1k4.py writes it: history dicts in
/// insertion order, the trigger and signed means over rows, z0 + bt gt, the cache, the
/// in-sentence term, softmax, then the class-preserving reallocation of p[y].
fn reference_bits(
    mem: &StoryMemory,
    story: &[Vec<usize>],
    z: &dyn Fn(usize, usize) -> Vec<f64>,
) -> Vec<f64> {
    let p = mem.params;
    let v1 = mem.v1();
    let end = v1 - 1;
    let dense = |t: &SparseRows, us: &[usize]| -> Vec<f64> {
        let mut acc = vec![0.0; v1];
        for &u in us {
            let (ix, v) = t.row(u);
            for (&c, &x) in ix.iter().zip(v) {
                acc[c as usize] += x;
            }
        }
        acc.iter().map(|a| a / us.len() as f64).collect()
    };
    let mut out = Vec::new();
    let mut hist: Vec<(usize, u32)> = Vec::new(); // insertion order
    let mut hsent: BTreeMap<usize, usize> = BTreeMap::new();
    for (k, s) in story.iter().enumerate() {
        let trig: Vec<usize> = hist.iter().map(|h| h.0).filter(|&w| !mem.stop[w]).collect();
        let gt = if trig.is_empty() {
            vec![0.0; v1]
        } else {
            dense(&mem.trigger, &trig)
        };
        let sl: Vec<usize> = hist
            .iter()
            .map(|h| h.0)
            .filter(|&w| mem.stop[w] && w != end && k > 0 && hsent.get(&w) == Some(&(k - 1)))
            .collect();
        let gs = (!sl.is_empty()).then(|| dense(&mem.signed, &sl));
        let mut m: Vec<(usize, u32)> = Vec::new();
        for (t, &y) in s.iter().enumerate() {
            let mut zz: Vec<f64> = z(k, t)
                .iter()
                .zip(&gt)
                .map(|(a, g)| a + p.trigger * g)
                .collect();
            for &(w, n) in &hist {
                zz[w] += if mem.stop[w] {
                    p.cache_stop
                } else {
                    p.cache_content
                } * (n as f64).ln_1p();
            }
            for &(w, n) in &m {
                zz[w] -= p.in_sentence * (n as f64).ln_1p();
            }
            let mx = zz.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let e: Vec<f64> = zz.iter().map(|x| (x - mx).exp()).collect();
            let sum: f64 = e.iter().sum();
            let pr: Vec<f64> = e.iter().map(|x| x / sum).collect();
            let mut py = pr[y];
            if let (Some(g), true) = (&gs, p.signed != 0.0) {
                let c = mem.classes.of(y);
                let (pc, qc) = (0..v1)
                    .filter(|&u| mem.classes.of(u) == c)
                    .fold((0.0, 0.0), |a, u| {
                        (a.0 + pr[u], a.1 + pr[u] * (p.signed * g[u]).exp())
                    });
                py = py * (p.signed * g[y]).exp() * pc / qc;
            }
            out.push(-py.log2());
            if y != end {
                match m.iter_mut().find(|e| e.0 == y) {
                    Some(e) => e.1 += 1,
                    None => m.push((y, 1)),
                }
            }
        }
        for &w in s {
            if w != end {
                match hist.iter_mut().find(|e| e.0 == w) {
                    Some(e) => e.1 += 1,
                    None => hist.push((w, 1)),
                }
                hsent.insert(w, k);
            }
        }
    }
    out
}

/// The engine's per-token bits over a story, sentence terms computed at each sentence start.
fn engine_bits(
    mem: &StoryMemory,
    story: &[Vec<usize>],
    z: &dyn Fn(usize, usize) -> Vec<f64>,
) -> Vec<f64> {
    let mut st = StoryState::new(mem.v1() - 1, StoryLimits { max_tokens: 10_000 });
    let mut out = Vec::new();
    for (k, s) in story.iter().enumerate() {
        let terms = mem.sentence_terms(&st);
        for (t, &y) in s.iter().enumerate() {
            let lp = mem.log_probs(z(k, t), &terms, &st);
            out.push(-lp[y] / std::f64::consts::LN_2);
            st.push(y).unwrap();
        }
    }
    out
}

fn random_story(v: usize, sentences: usize, seed: u64) -> Vec<Vec<usize>> {
    (0..sentences)
        .map(|k| {
            let mut s = bench_data::sentence(3 + (k * 5) % 9, v, seed + k as u64);
            // repeats within a sentence and across sentences
            if s.len() > 3 {
                s[2] = s[0];
            }
            s
        })
        .collect()
}

#[test]
fn corrections_match_the_reference_formula() {
    let v = 40;
    let mem = memory(v + 1, PARAMS, 3);
    let story = random_story(v, 6, 11);
    let zf = |k: usize, t: usize| -> Vec<f64> {
        let mut s = (k * 100 + t) as u64 + 1;
        (0..v + 1).map(|_| 3.0 * lcg(&mut s)).collect()
    };
    let (a, b) = (
        engine_bits(&mem, &story, &zf),
        reference_bits(&mem, &story, &zf),
    );
    assert_eq!(a.len(), b.len());
    for (i, (x, y)) in a.iter().zip(&b).enumerate() {
        assert!(
            (x - y).abs() <= 1e-12 * y.abs().max(1.0),
            "token {i}: {x} vs {y}"
        );
    }
    // each coefficient alone, and none
    for i in 0..6 {
        let mut x = [0.0; 5];
        if i < 5 {
            x[i] = PARAMS.as_array()[i];
        }
        let p = StoryParams {
            cache_content: x[0],
            cache_stop: x[1],
            trigger: x[2],
            signed: x[3],
            in_sentence: x[4],
        };
        let m = memory(v + 1, p, 3);
        let (a, b) = (
            engine_bits(&m, &story, &zf),
            reference_bits(&m, &story, &zf),
        );
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() <= 1e-12 * y.abs().max(1.0), "coefficient {i}");
        }
    }
}

#[test]
fn an_empty_history_leaves_the_block_distribution() {
    let v = 30;
    let mem = memory(v + 1, PARAMS, 5);
    let st = StoryState::new(v, StoryLimits { max_tokens: 100 });
    let terms = mem.sentence_terms(&st);
    assert!(terms.trigger.is_none() && terms.signed.is_none());
    let mut s = 9;
    let z: Vec<f64> = (0..v + 1).map(|_| lcg(&mut s)).collect();
    let lp = mem.log_probs(z.clone(), &terms, &st);
    let lse = z.iter().map(|x| x.exp()).sum::<f64>().ln();
    for (a, b) in lp.iter().zip(&z) {
        assert!((a - (b - lse)).abs() < 1e-15);
    }
}

#[test]
fn the_signed_sources_are_the_previous_sentence_stopwords() {
    let v = 12; // stop: multiples of 3 and END
    let mem = memory(v + 1, PARAMS, 7);
    let mut st = StoryState::new(v, StoryLimits { max_tokens: 100 });
    for t in [3, 4, v, 6, 5, v] {
        st.push(t).unwrap();
    }
    // sentence 0 had stopword 3; sentence 1 (the previous one) has stopword 6
    let terms = mem.sentence_terms(&st);
    assert_eq!(terms.signed.as_deref(), Some(&mem.signed.mean_of(&[6])[..]));
    // content words 4 and 5 in first-occurrence order trigger
    assert_eq!(
        terms.trigger,
        Some(Evidence::Dense(mem.trigger.mean_of(&[4, 5])))
    );
    // a sentence with no stopwords leaves no signed sources for the next
    for t in [4, v] {
        st.push(t).unwrap();
    }
    assert!(mem.sentence_terms(&st).signed.is_none());
    assert_eq!(
        st.push(v + 1),
        Err(StoryError::Token { tok: v + 1, end: v })
    );
}

// ---- checkpoint section ------------------------------------------------------------------------

fn tmp(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("qlm-story-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Write a sentence model with `mem` as its story section, after `edit`.
fn checkpoint(
    dir: &std::path::Path,
    m: &Model,
    mem: &StoryMemory,
    edit: impl FnOnce(&mut Value, &mut BTreeMap<String, Array>),
) -> std::path::PathBuf {
    static N: AtomicUsize = AtomicUsize::new(0);
    let Embeddings::Dense { data, .. } = &m.embed else {
        unreachable!()
    };
    let d = m.d();
    let mut ar = BTreeMap::new();
    ar.insert("ein".into(), Array::new(vec![m.v + 2, d], data.clone()));
    ar.insert(
        "eq1".into(),
        Array::new(vec![m.v + 2, m.address.q1], m.address.eq1.clone()),
    );
    ar.insert(
        "m".into(),
        Array::new(vec![m.address.q1, m.address.q1], m.relevance.m.clone()),
    );
    ar.insert("bb".into(), Array::new(vec![4], m.relevance.bb.to_vec()));
    ar.insert(
        "w".into(),
        Array::new(vec![m.width() + 1, m.v1()], m.readout.w.clone()),
    );
    let mut cfg = json!({"arm": "F1", "d": d, "dq": m.address.q1 - 1, "top": 4, "bands": [1, 3, 7], "use_att": true, "use_memory": false, "requires": ["story/1"]});
    let (sec, arrays) = mem.to_checkpoint();
    cfg["story"] = sec;
    ar.extend(arrays);
    edit(&mut cfg, &mut ar);
    let vocab: Vec<String> = (0..m.v).map(|i| format!("w{i}")).collect();
    let out = dir.join(format!("ck-{}", N.fetch_add(1, Ordering::SeqCst)));
    write(&out, &ar, &vocab, cfg, json!({}), json!({}), "test").unwrap();
    out
}

fn load(p: std::path::PathBuf) -> qlm_format::Result<Model> {
    Model::from_checkpoint(&Checkpoint::open(p).unwrap())
}

#[test]
fn the_story_section_round_trips() {
    let dir = tmp("rt");
    let base = bench_data::model(bench_data::Sizes::SMALL, false, 21);
    let mem = memory(base.v1(), PARAMS, 13);
    let got = load(checkpoint(&dir, &base, &mem, |_, _| {})).unwrap();
    let s = got.story.as_ref().expect("the story section loads");
    assert_eq!(s.params, mem.params);
    assert_eq!(
        (&s.stop, &s.classes, &s.trigger, &s.signed),
        (&mem.stop, &mem.classes, &mem.trigger, &mem.signed)
    );
    assert_eq!(s.status, "test");
    // the sentence model is unchanged by the section
    let seq = bench_data::sentence(12, base.v, 4);
    assert_eq!(
        got.run(&seq, &Policy::Threshold).logp,
        base.run(&seq, &Policy::Threshold).logp
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn malformed_story_sections_are_refused() {
    let dir = tmp("bad");
    let base = bench_data::model(bench_data::Sizes::SMALL, false, 21);
    let mem = memory(base.v1(), PARAMS, 13);
    let err = |edit: &dyn Fn(&mut Value, &mut BTreeMap<String, Array>)| {
        load(checkpoint(&dir, &base, &mem, |c, a| edit(c, a)))
            .unwrap_err()
            .to_string()
    };
    let has = |e: String, s: &str| assert!(e.contains(s), "{e:?} lacks {s:?}");
    has(err(&|c, _| c["requires"] = json!([])), "without story/1");
    has(
        err(&|c, _| c["story"]["version"] = json!(2)),
        "version must be 1",
    );
    has(
        err(&|c, _| c["story"]["params"]["trigger"] = json!(1)),
        "decimal string",
    );
    has(
        err(&|c, _| c["story"]["params"]["trigger"] = json!("x")),
        "is not a number",
    );
    has(
        err(&|c, _| c["story"]["params"]["trigger"] = json!("inf")),
        "not finite",
    );
    has(
        err(&|c, _| c["story"]["params"]["extra"] = json!("1.0")),
        "unknown coefficient",
    );
    has(
        err(&|c, _| {
            c["story"].as_object_mut().unwrap().remove("status");
        }),
        "status",
    );
    has(
        err(&|c, _| c["story"]["classes"] = json!(2)),
        "story_classes",
    );
    has(
        err(&|_, a| {
            a.get_mut("story_stop").unwrap().data[0] = 2.0;
        }),
        "0 or 1",
    );
    has(
        err(&|_, a| {
            a.get_mut("story_classes").unwrap().data[1] = 0.5;
        }),
        "not an index",
    );
    has(
        err(&|_, a| {
            a.remove("story_signed_data");
        }),
        "story_signed_data",
    );
    has(
        err(&|_, a| {
            let ip = a.get_mut("story_trigger_indptr").unwrap();
            ip.data.pop();
            ip.shape = vec![ip.data.len()];
        }),
        "story_trigger_indptr",
    );
    has(
        err(&|_, a| {
            a.get_mut("story_trigger_indices").unwrap().data[0] = 1e9;
        }),
        "not an index",
    );
    has(
        err(&|_, a| {
            a.get_mut("story_signed_data").unwrap().data[0] = f64::NAN;
        }),
        "finite",
    );
    has(
        err(&|_, a| {
            let x = a.get_mut("story_stop").unwrap();
            x.data.push(0.0);
            x.shape = vec![x.data.len()];
        }),
        "story_stop",
    );
    // no section and no requirement: a sentence model, as before
    let plain = load(checkpoint(&dir, &base, &mem, |c, a| {
        c.as_object_mut().unwrap().remove("story");
        c["requires"] = json!([]);
        a.retain(|k, _| !k.starts_with("story_"));
    }))
    .unwrap();
    assert!(plain.story.is_none());
    let _ = std::fs::remove_dir_all(&dir);
}
