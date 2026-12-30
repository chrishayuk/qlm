//! Score only. Independent, role-aware test oracle for a stated extension.
use crate::{chain_data::*, data::Rng, invent::ResultSet, micro::*, program::*};
use serde::Serialize;
use serde_json::json;
use std::collections::BTreeMap;
fn directions(scene: &Scene) -> Vec<isize> {
    let place = |v| scene.order.iter().position(|&j| j == v).unwrap();
    (0..scene.offsets.len())
        .map(|i| if place(i + 1) > place(i) { 1 } else { -1 })
        .collect()
}
fn oracle(x: &Example, d: &[isize], offsets: &[i8], bound: usize) -> (Option<usize>, Vec<usize>) {
    let mut p = x.start;
    let mut trace = vec![];
    let text = &x.seq.text;
    for (&dir, &step) in d.iter().zip(offsets) {
        let Some(j) = (1..=bound).find_map(|n| {
            let j = p.checked_add_signed(dir * n as isize)?;
            (text.get(j) == Some(&text[p])).then_some(j)
        }) else {
            return (None, trace);
        };
        trace.push(j);
        let Some(k) = j
            .checked_add_signed(step as isize)
            .filter(|&v| v < text.len())
        else {
            return (None, trace);
        };
        p = k
    }
    (Some(p), trace)
}
fn canonical(word: &[usize], ops: &[Code], d: &[isize], offsets: &[i8]) -> bool {
    let mut iter = word.iter().map(|&i| &ops[i]);
    for (&dir, &delta) in d.iter().zip(offsets) {
        let Some(op) = iter.next() else { return false };
        if op.jump != offset(dir as i8)
            || op.before != op.jump
            || !op.after.is_empty()
            || op.guard
                != Decision::If(
                    Atom { a: 0, b: 0 },
                    Box::new(Decision::Stop),
                    Box::new(Decision::More),
                )
        {
            return false;
        }
        let shift = Code::straight(&offset(delta.signum()));
        if !(0..delta.unsigned_abs()).all(|_| iter.next() == Some(&shift)) {
            return false;
        }
    }
    iter.next().is_none()
}
#[derive(Default, Serialize)]
struct Verdict {
    n: usize,
    fitted: usize,
    canonical: usize,
    reference: usize,
    payload: usize,
    reachable: usize,
    positive: usize,
    trace: usize,
    null: usize,
    changed: usize,
    expected_change: usize,
    us: u128,
}
pub fn score(r: ResultSet) -> serde_json::Value {
    let s = &r.spec;
    let mut output = vec![];
    let data = r.targets.iter().find(|v| v.scene.order.len() == 5).unwrap();
    let offsets = &data.scene.offsets;
    let d = directions(&data.scene);
    let seed = data.stream ^ (910 << 40);
    let base = scenes(&data.scene, s.examples, seed, "long");
    let mut rng = Rng(seed ^ (5055 << 40));
    let mut initial = BTreeMap::new();
    for kind in [
        "original", "sham", "adjacent", "earlier", "unify", "six", "break",
    ] {
        let mut cases = scenes(&data.scene, s.examples, seed, "long");
        let mut answers = vec![];
        for (i, x) in cases.iter_mut().enumerate() {
            let last = x.seq.trail.len() - 1;
            match kind {
                "original" => (),
                "sham" => x.seq.text[x.seq.referent] = u32::MAX,
                "adjacent" | "earlier" => {
                    let k = if kind == "adjacent" { last } else { i % last };
                    let j = if k == 0 {
                        x.start
                    } else {
                        x.seq.trail[k - 1]
                            .checked_add_signed(offsets[k - 1] as isize)
                            .unwrap()
                    };
                    let near = j.checked_add_signed(d[k]).unwrap();
                    x.seq.text[near] = x.seq.text[j];
                }
                "unify" => {
                    let key = x.seq.text[x.seq.trail[last]];
                    let dst = x.seq.text[x.start];
                    for t in &mut x.seq.text {
                        if *t == key {
                            *t = dst
                        }
                    }
                }
                "six" => {
                    for t in &mut x.seq.text {
                        *t = rng.pick(6) as u32 + 1
                    }
                }
                "break" => x.seq.text[x.start] = u32::MAX,
                _ => unreachable!(),
            }
            let (truth, trace) = oracle(x, &d, offsets, s.bound);
            if kind == "original" || kind == "sham" {
                assert_eq!(truth, Some(x.seq.referent));
                assert_eq!(trace, x.seq.trail)
            }
            answers.push(truth.map_or(0, |v| v + 1));
            x.seq.goal = truth.map_or(0, |v| x.seq.text[v]);
            x.seq.referent = truth.unwrap_or(x.seq.text.len());
            x.seq.trail = trace;
        }
        let mut cache = BTreeMap::new();
        let mut rows = BTreeMap::new();
        for (name, items) in &data.fits {
            let word = &items.last().unwrap().program;
            let mut v = Verdict {
                n: base.len(),
                reachable: answers.iter().filter(|&&j| j != 0).count(),
                ..Default::default()
            };
            v.expected_change = base
                .iter()
                .zip(&answers)
                .filter(|(x, j)| x.seq.referent + 1 != **j)
                .count();
            if let Some(ids) = word {
                v.fitted = 1;
                v.canonical = usize::from(canonical(ids, &r.ops, &d, offsets));
                let z = cache
                    .entry(ids.clone())
                    .or_insert_with(|| execute(&cases, &r.ops, Some(ids), s.bound, false));
                if kind == "original" {
                    initial.insert(name, z.selected.clone());
                }
                for (j, (&y, &t)) in z.selected.iter().zip(&answers).enumerate() {
                    if y != 0 && t != 0 {
                        v.payload +=
                            usize::from(cases[j].seq.text[y - 1] == cases[j].seq.text[t - 1])
                    } else {
                        v.payload += usize::from(y == t)
                    }
                    v.reference += usize::from(y == t);
                    v.positive += usize::from(y != 0 && y == t);
                    v.null += usize::from(y == 0);
                    v.changed += usize::from(initial[name][j] != y)
                }
                if v.canonical == 1 {
                    assert_eq!(v.reference, base.len())
                }
                v.trace = z.trace;
                v.us = z.us
            }
            rows.insert(name, v);
        }
        output.push(json!({"kind":kind,"rows":rows}))
    }
    json!({"seed":s.seed,"conditions":output})
}

// A presentation-only trace of the same hashed example population. The prefix
// executions all use micro::execute and the corresponding frozen instruction ids.
pub fn example(m: ResultSet) -> serde_json::Value {
    let set = m.targets.iter().find(|v| v.scene.order.len() == 5).unwrap();
    let first = scenes(&set.scene, 1, set.stream ^ (910 << 40), "long")
        .pop()
        .unwrap();
    let d = directions(&set.scene);
    let offsets = &set.scene.offsets;
    let last = d.len() - 1;
    let pivot = first.seq.trail[last - 1]
        .checked_add_signed(offsets[last - 1] as isize)
        .unwrap();
    let at = pivot.checked_add_signed(d[last]).unwrap();
    let mut receipts = vec![];
    for changed in [false, true] {
        let mut input = scenes(&set.scene, 1, set.stream ^ (910 << 40), "long");
        if changed {
            input[0].seq.text[at] = input[0].seq.text[pivot]
        }
        let (truth, trace) = oracle(&input[0], &d, offsets, m.spec.bound);
        let mut rows = BTreeMap::new();
        for name in ["library", "union"] {
            let code = set.fits[name].last().unwrap().program.as_ref().unwrap();
            let mut result = vec![];
            for step in 0..code.len() {
                let score = execute(&input, &m.ops, Some(&code[..=step]), m.spec.bound, false);
                let pos = score.selected[0];
                result.push(json!({"op":code[step],"result":pos}))
            }
            if name == "library" {
                assert_eq!(result.last().unwrap()["result"], truth.map_or(0, |j| j + 1))
            }
            rows.insert(name, result);
        }
        receipts.push(
            json!({"changed":changed,"text":input[0].seq.text,"truth":truth.map_or(0,|j|j+1),
            "origins":trace.iter().map(|i|i+1).collect::<Vec<_>>(),"rows":rows}),
        )
    }
    json!({"seed":m.spec.seed,"ops":m.ops,"start":first.start+1,"pivot":pivot+1,"edit":at+1,"views":receipts})
}
