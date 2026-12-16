//! Computation over contextual state (qlm_block::quantity, counted_gate, compare):
//! - parity with the research code (fixtures/quantity.json, q-lm-arch v6/numop.py, numread.py
//!   and boolread.py run unchanged): quantity records, frames, every derivation in order with
//!   P(value) and the said values (the frozen selector's scores, looked up by structure), the
//!   counted gate, the comparison status, and the value read's full distributions with the
//!   answer read beside it;
//!
//! Contracts, errors and limits: tests/quantity_contracts.rs.

mod common;

use common::quantity::*;
use qlm_alu::AluOp;
use qlm_block::quantity::frame;
use qlm_block::{
    derive, AnswerRead, Comparison, CountedGate, Derivation, DerivationPolicy, Derivations,
    GateParams, Operand, QuantityState, QuestionStatus, ValueRead, ValueReadSession,
};
use serde_json::Value as J;
use std::collections::HashMap;
use std::ops::Range;

#[test]
fn records_and_frames_match_the_reference() {
    let f = fixture();
    let lex = lexicon(&f);
    for c in f["parse"].as_array().unwrap() {
        let st = QuantityState::read(&strs(&c["tokens"]), &lex, &alu()).unwrap();
        let lens: Vec<u64> = st.sentences.iter().map(|r| r.len() as u64).collect();
        let want: Vec<u64> = c["sentences"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap())
            .collect();
        assert_eq!(lens, want, "{}", c["text"]);
        assert_eq!(
            st.question.map(|q| q as i64).unwrap_or(-1),
            c["question"].as_i64().unwrap()
        );
        let recs = c["records"].as_array().unwrap();
        assert_eq!(st.records.len(), recs.len(), "{}", c["text"]);
        for (r, w) in st.records.iter().zip(recs) {
            assert!(
                (f64_of(&r.value) - w[0].as_f64().unwrap()).abs() < 1e-12,
                "{}",
                c["text"]
            );
            assert_eq!(r.sentence as u64, w[1].as_u64().unwrap());
            assert_eq!(r.position as u64, w[2].as_u64().unwrap());
            assert_eq!(r.word, w[3].as_bool().unwrap());
        }
    }
    for c in f["frame"].as_array().unwrap() {
        let w = strs(&c["words"]);
        assert_eq!(w[frame(&w, &lex)].to_vec(), strs(&c["frame"]));
    }
}

fn op_symbol(op: AluOp) -> &'static str {
    match op {
        AluOp::Add => "+",
        AluOp::Sub => "-",
        AluOp::Mul => "*",
        AluOp::Div => "/",
        _ => unreachable!(),
    }
}

fn label(items: &[Derivation], i: usize) -> String {
    let d = &items[i];
    let part = |o: &Operand| match *o {
        Operand::Record(r) => format!("r{r}"),
        Operand::Derived(j) => label(items, j),
    };
    match &d.op {
        None => part(&d.operands[0]),
        Some(op) => format!(
            "({} {} {})",
            op_symbol(op.alu().expect("ALU derivations")),
            part(&d.operands[0]),
            part(&d.operands[1])
        ),
    }
}

/// The reference's scores, looked up by structure.
struct Lookup(HashMap<String, f64>);

impl DerivationPolicy for Lookup {
    fn score(
        &mut self,
        _: &QuantityState,
        items: &[Derivation],
        new: Range<usize>,
    ) -> Result<Vec<f64>, String> {
        new.map(|i| self.0.get(&label(items, i)).copied().ok_or(label(items, i)))
            .collect()
    }
}

#[test]
fn derivations_match_the_reference() {
    let f = fixture();
    let lex = lexicon(&f);
    for c in f["derive"].as_array().unwrap() {
        let st = QuantityState::read(&strs(&c["tokens"]), &lex, &alu()).unwrap();
        let items = c["items"].as_array().unwrap();
        let mut pol = Lookup(
            items
                .iter()
                .map(|x| (x[0].as_str().unwrap().to_string(), x[2].as_f64().unwrap()))
                .collect(),
        );
        let (beam, depth) = (
            c["beam"].as_u64().unwrap() as usize,
            c["depth"].as_u64().unwrap() as usize,
        );
        let d = derive(&st, &mut pol, &config(beam, depth), &alu()).unwrap();
        let labels: Vec<String> = (0..d.items.len()).map(|i| label(&d.items, i)).collect();
        let want: Vec<String> = items
            .iter()
            .map(|x| x[0].as_str().unwrap().to_string())
            .collect();
        assert_eq!(labels, want, "{}", c["text"]);
        for (it, x) in d.items.iter().zip(items) {
            let v = x[1].as_f64().unwrap();
            assert!((f64_of(&it.value) - v).abs() <= 1e-9 * v.abs().max(1.0));
        }
        let got: HashMap<String, f64> = (d.values().iter())
            .map(|(v, p)| (format!("{:.6}", f64_of(v)), *p))
            .collect();
        let dist = c["dist"].as_array().unwrap();
        assert_eq!(got.len(), dist.len(), "{}", c["text"]);
        for x in dist {
            let k = format!("{:.6}", x[0].as_f64().unwrap());
            assert!(
                (got[&k] - x[1].as_f64().unwrap()).abs() < 1e-12,
                "{} {k}",
                c["text"]
            );
        }
        let s = said().distribution(&d.values());
        let want = c["said"].as_array().unwrap();
        assert_eq!(s.len(), want.len());
        for ((t, p), x) in s.iter().zip(want) {
            assert_eq!(t, x[0].as_str().unwrap());
            assert!((p - x[1].as_f64().unwrap()).abs() < 1e-12);
        }
    }
}

fn words(v: &J) -> Vec<Option<String>> {
    (v.as_array().unwrap().iter())
        .map(|x| x.as_str().map(|s| s.to_string()))
        .collect()
}

fn refs(k: &[Option<String>]) -> Vec<Option<&str>> {
    k.iter().map(|x| x.as_deref()).collect()
}

#[test]
fn gate_matches_the_reference() {
    let f = fixture();
    let g = &f["gate"];
    let counts: Vec<(Vec<Option<String>>, u64, u64)> = (g["counts"].as_array().unwrap().iter())
        .map(|x| (words(&x[0]), x[1].as_u64().unwrap(), x[2].as_u64().unwrap()))
        .collect();
    let params = GateParams {
        a: g["a"].as_f64().unwrap(),
        b: g["b"].as_f64().unwrap(),
        s: g["s"].as_f64().unwrap(),
        width: g["width"].as_u64().unwrap() as usize,
        coarse_len: 2,
        min_lam: 0.1,
    };
    // with and without a base vocabulary in the pool: the same λ
    for vocab in [strs(&g["vocab"]), Vec::new()] {
        let gate = CountedGate::from_counts(
            &vocab,
            counts.iter().map(|(k, n, h)| (refs(k), *n, *h)),
            params,
        )
        .unwrap();
        for q in g["queries"].as_array().unwrap() {
            let k = words(&q[0]);
            let l = gate.lam(&refs(&k)).unwrap();
            assert!((l - q[1].as_f64().unwrap()).abs() < 1e-15, "{k:?}");
            assert_eq!(gate.open(&refs(&k)).unwrap().is_some(), l >= 0.1);
        }
    }
}

#[test]
fn status_matches_the_reference() {
    let f = fixture();
    let s = &f["status"];
    let emb: Vec<f64> = (s["emb"].as_array().unwrap().iter())
        .flat_map(|r| r.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
        .collect();
    let content: Vec<bool> = s["content"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_bool().unwrap())
        .collect();
    let cmp = Comparison::new(emb, 8, true, content, s["tau"].as_f64().unwrap()).unwrap();
    let state: HashMap<u32, Vec<(u32, u64)>> = (s["state"].as_object().unwrap().iter())
        .map(|(e, v)| {
            let vals = v
                .as_array()
                .unwrap()
                .iter()
                .map(|x| (x[0].as_u64().unwrap() as u32, x[1].as_u64().unwrap()))
                .collect();
            (e.parse().unwrap(), vals)
        })
        .collect();
    for c in s["cases"].as_array().unwrap() {
        let q: Vec<u32> = c[0]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect();
        let got = cmp.status(&q, |t| state.contains_key(&t), |e| state[&e].clone());
        assert_eq!(got.map(|x| x.name()), c[1].as_str(), "{q:?}");
    }
}

#[test]
fn value_read_matches_the_reference() {
    let f = fixture();
    let (cfg, table) = session_fixture(&f);
    let n = cfg.vocab.len();
    let (spell, eow) = (cfg.vocab.spell_id(), cfg.vocab.eow_id());
    let mut checked = 0;
    for run in f["session"]["runs"].as_array().unwrap() {
        let mut s = ValueReadSession::new(cfg.clone()).unwrap();
        let mut words = 0usize;
        let mut spelling = false;
        for (pos, (t, want)) in (run["tokens"].as_array().unwrap().iter())
            .zip(run["out"].as_array().unwrap())
            .enumerate()
        {
            let t = t.as_u64().unwrap() as u32;
            let lp = lp_at(pos, n);
            let read = match run["reads"].get(words.to_string()) {
                Some(r) => ValueRead {
                    lam: r[0].as_f64().unwrap(),
                    values: (r[1].as_array().unwrap().iter())
                        .map(|x| (x[0].as_str().unwrap().to_string(), x[1].as_f64().unwrap()))
                        .collect(),
                },
                None => ValueRead::default(),
            };
            let answer = (run["answers"].get(words.to_string())).and_then(|a| {
                let st = QuestionStatus::parse(a[1].as_str()?)?;
                Some(AnswerRead {
                    lam: a[0].as_f64().unwrap(),
                    answers: table.distribution(st)?,
                })
            });
            let got = s.next_log_probs(&lp, answer.as_ref(), &read).unwrap();
            let want: HashMap<usize, f64> = (want.as_array().unwrap().iter())
                .map(|x| (x[0].as_u64().unwrap() as usize, x[1].as_f64().unwrap()))
                .collect();
            for (j, &g) in got.iter().enumerate() {
                match want.get(&j) {
                    Some(&w) => assert!((g - w).abs() < 1e-12, "pos {pos} id {j}: {g} vs {w}"),
                    None => assert_eq!(g, f64::NEG_INFINITY),
                }
            }
            checked += 1;
            s.push(t, &lp, &read).unwrap();
            if t == spell && !spelling {
                spelling = true;
            } else if spelling {
                if t == eow {
                    spelling = false;
                    words += 1;
                }
            } else {
                words += 1;
            }
            assert_eq!(s.spelling(), spelling);
        }
    }
    assert!(checked > 40);
}

/// Scores every derivation 0.
struct Flat;

impl DerivationPolicy for Flat {
    fn score(
        &mut self,
        _: &QuantityState,
        _: &[Derivation],
        new: Range<usize>,
    ) -> Result<Vec<f64>, String> {
        Ok(vec![0.0; new.len()])
    }
}

/// One derivation per distinct fact (`DeriveConfig::distinct`): at level 1 the derivations are v1's without the
/// swapped commutative ones (ADD and MUL with the higher record first), in v1's order; deeper, a commutative
/// operation is applied item first only; non-commutative operations are unchanged. Off, the derivations are v1's.
#[test]
fn distinct_derivations_drop_only_swapped_commutative_facts() {
    let f = fixture();
    let lex = lexicon(&f);
    let commutative = |d: &Derivation| {
        matches!(
            d.op.as_ref().and_then(|o| o.alu()),
            Some(AluOp::Add | AluOp::Mul)
        )
    };
    let mut dropped = 0;
    for c in f["derive"].as_array().unwrap() {
        let st = QuantityState::read(&strs(&c["tokens"]), &lex, &alu()).unwrap();
        let (beam, depth) = (
            c["beam"].as_u64().unwrap() as usize,
            c["depth"].as_u64().unwrap() as usize,
        );
        let v1 = derive(&st, &mut Flat, &config(beam, depth), &alu()).unwrap();
        let mut cfg = config(beam, depth);
        assert!(!cfg.distinct, "off by default");
        cfg.distinct = true;
        let d = derive(&st, &mut Flat, &cfg, &alu()).unwrap();
        let lv = |x: &Derivations, l: usize| -> Vec<String> {
            (0..x.items.len())
                .filter(|&i| x.items[i].level <= l)
                .map(|i| label(&x.items, i))
                .collect()
        };
        let swapped = |x: &Derivation| {
            commutative(x)
                && matches!(x.operands[..], [Operand::Record(a), Operand::Record(b)] if a > b)
        };
        let want: Vec<String> = (0..v1.items.len())
            .filter(|&i| v1.items[i].level <= 1 && !swapped(&v1.items[i]))
            .map(|i| label(&v1.items, i))
            .collect();
        assert_eq!(lv(&d, 1), want, "{}", c["text"]);
        dropped += lv(&v1, 1).len() - want.len();
        for x in d.items.iter().filter(|x| x.level >= 2 && commutative(x)) {
            assert!(
                matches!(x.operands[0], Operand::Derived(_)),
                "item first: {}",
                c["text"]
            );
        }
        assert!((d.probs.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }
    assert!(dropped > 0, "the fixture has commutative pairs");
}
