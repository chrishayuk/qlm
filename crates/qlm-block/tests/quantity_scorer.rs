//! The template scorer against the frozen Python scorer it replaces: the same features and dense
//! terms for every derivation, in order (`fixtures/read_scorer/README.md`).

use qlm_alu::{Alu, AluOp, Limits, Value};
use qlm_block::quantity::scorer::*;
use qlm_block::quantity::{derive, Derivation, DeriveConfig, Operand};
use qlm_block::quantity::{QuantityLexicon, QuantityState};
use qlm_block::sections::{Parameter, ReadPolicySection, ReadTemplates};
use qlm_block::DerivationPolicy;
use serde_json::Value as Json;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

const DIM: usize = 2;

fn json(text: &str) -> Json {
    serde_json::from_str(text).unwrap()
}

fn templates() -> Templates {
    serde_json::from_str(include_str!("fixtures/read_scorer/templates.json")).unwrap()
}

fn strings<T: FromIterator<String>>(v: &Json) -> T {
    (v.as_array().unwrap().iter())
        .map(|x| x.as_str().unwrap().to_string())
        .collect()
}

fn lexicon() -> QuantityLexicon {
    let l = json(include_str!("fixtures/read_scorer/lexicon.json"));
    let values = |k: &str| {
        (l[k].as_object().unwrap().iter())
            .map(|(k, v)| {
                let v = Value::parse_bounded(v.as_str().unwrap(), 64).unwrap();
                (k.clone(), v)
            })
            .collect()
    };
    QuantityLexicon {
        number_words: values("number_words"),
        max_chars: 400,
        prefixes: strings(&l["prefixes"]),
        scale_after: values("scale_after"),
        sentence_end: strings(&l["sentence_end"]),
        question_end: strings(&l["question_end"]),
        not_in_question: strings(&l["not_in_question"]),
        ..Default::default()
    }
}

fn params(t: &Templates, words: usize) -> ScorerParams {
    let some = |n: usize| {
        (0..n)
            .map(|i| ((i * 37 + 11) % 101) as f64 / 101.0 - 0.5)
            .collect()
    };
    ScorerParams {
        theta: some(t.buckets as usize),
        dense: some(t.dense.len() * DIM),
        dim: DIM,
        word_classes: vec![3; words],
        word_vectors: some(words * DIM),
    }
}

fn scorer(t: Templates, vocab: &[&str]) -> Result<TemplateScorer, String> {
    let vocab: Vec<String> = vocab.iter().map(|w| w.to_string()).collect();
    let p = params(&t, vocab.len());
    let data = ScorerData::new(
        qlm_block::PolicyIdentity::Caller,
        t,
        p,
        &vocab,
        lexicon().number_words.keys(),
    )?;
    Ok(TemplateScorer::new(Arc::new(data)))
}

fn alu() -> Alu {
    Alu::new(Limits::bounded(4096, 65536))
}

fn config() -> DeriveConfig {
    DeriveConfig {
        ops: vec![AluOp::Add, AluOp::Sub, AluOp::Mul, AluOp::Div],
        depth: 2,
        beam: 20,
        max_abs: Some(Value::parse_bounded("1000000000", 64).unwrap()),
        bound_from: 2,
        capabilities: Vec::new(),
        max_expansions: 100_000,
        max_work: 1 << 40,
    }
}

/// Every term of an item, the earlier result's first.
fn all_terms(s: &mut TemplateScorer, q: &QuantityState, items: &[Derivation], i: usize) -> Terms {
    let mut t = match (items[i].operands.iter()).find_map(|o| match o {
        Operand::Derived(j) => Some(*j),
        _ => None,
    }) {
        Some(j) => all_terms(s, q, items, j),
        None => Terms::default(),
    };
    let own = s.terms(q, items, i).unwrap();
    t.features.extend(own.features);
    t.dense.extend(own.dense);
    t
}

/// Compares each item's terms with the expected ones, and returns the expected scores.
struct Expected<'a> {
    scorer: TemplateScorer,
    items: &'a [Json],
}

impl DerivationPolicy for Expected<'_> {
    fn identity(&self) -> qlm_block::PolicyIdentity {
        qlm_block::PolicyIdentity::Caller
    }
    fn score(
        &mut self,
        state: &QuantityState,
        items: &[Derivation],
        new: Range<usize>,
    ) -> Result<Vec<f64>, qlm_block::PolicyError> {
        if new.start == 0 {
            self.scorer.begin(state);
        }
        for i in new.clone() {
            let (t, e) = (all_terms(&mut self.scorer, state, items, i), &self.items[i]);
            let (ids, what) = (&t.features, format!("{:?} {:?}", state.tokens, items[i]));
            let square = |f: &u32| *f as u128 * *f as u128;
            assert_eq!(ids.len() as u64, e[1].as_u64().unwrap(), "{what}");
            assert_eq!(
                ids.iter().map(|f| *f as u64).sum::<u64>(),
                e[0].as_u64().unwrap(),
                "{what}"
            );
            assert_eq!(
                ids.iter().map(square).sum::<u128>().to_string(),
                e[2],
                "{what}"
            );
            assert_eq!(serde_json::to_value(&t.dense).unwrap(), e[3], "{what}");
        }
        Ok(new.map(|i| self.items[i][4].as_f64().unwrap()).collect())
    }
}

#[test]
fn features_equal_the_frozen_scorers() {
    let cases = json(include_str!("fixtures/read_scorer/expected.json"));
    // the classes of the words are data of the checkpoint; here every word has the class the
    // expected ids were made with
    let words = json(include_str!("fixtures/read_scorer/classes.json"));
    let words = words.as_object().unwrap();
    let vocab: Vec<String> = words.keys().cloned().collect();
    let t = templates();
    let mut p = params(&t, vocab.len());
    p.word_classes = words.values().map(|c| c.as_i64().unwrap()).collect();
    let lex = lexicon();
    let data = Arc::new(
        ScorerData::new(
            qlm_block::PolicyIdentity::Caller,
            t,
            p,
            &vocab,
            lex.number_words.keys(),
        )
        .unwrap(),
    );
    let mut chains = 0;
    for c in cases.as_array().unwrap() {
        let state =
            qlm_block::quantity::quantity_state(&strings::<Vec<_>>(&c["tokens"]), &lex, &alu())
                .unwrap();
        let mut e = Expected {
            scorer: TemplateScorer::new(data.clone()),
            items: c["items"].as_array().unwrap(),
        };
        let d = derive(&state, &mut e, &config(), &alu()).unwrap();
        assert_eq!(d.items.len(), e.items.len(), "{:?}", state.tokens);
        chains += d.items.iter().filter(|i| i.level == 2).count();
    }
    assert!(chains > 1000, "{chains} derivations of two steps");
}

/// The evidence of every item (S2.2e-2) makes its score bit for bit, on the fixture's states.
fn evidence_reproduces_scores(
    state: &QuantityState,
    cfg: &DeriveConfig,
    s: &mut TemplateScorer,
) -> usize {
    let d = derive(state, s, cfg, &alu()).unwrap();
    let ev = s.evidence(state, &d.items).unwrap();
    assert_eq!(ev.len(), d.items.len());
    for (i, (e, &score)) in ev.iter().zip(&d.scores).enumerate() {
        assert_eq!(e.check(score), Ok(()), "item {i}: {:?}", d.items[i]);
        // the earlier term is the item's derived operand, with that item's score
        let derived = d.items[i].operands.iter().find_map(|o| match o {
            Operand::Derived(j) => Some(*j),
            _ => None,
        });
        let earlier = e.terms.iter().find_map(|t| match t {
            Term::Earlier { item, score } => Some((*item, *score)),
            _ => None,
        });
        assert_eq!(earlier, derived.map(|j| (j, d.scores[j])), "item {i}");
    }
    // asking for evidence changes no score: the scorer scores again from the first item, the same bits
    let again = derive(state, s, cfg, &alu()).unwrap();
    assert_eq!(
        again.scores.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        d.scores.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
    d.items.len()
}

#[test]
fn every_items_evidence_makes_its_score_bit_for_bit() {
    let cases = json(include_str!("fixtures/read_scorer/expected.json"));
    let lex = lexicon();
    let vocab = ["pens", "books", "bought", "lost", "tom"];
    let mut s = scorer(templates(), &vocab).unwrap();
    let mut n = 0;
    for c in cases.as_array().unwrap() {
        let state =
            qlm_block::quantity::quantity_state(&strings::<Vec<_>>(&c["tokens"]), &lex, &alu())
                .unwrap();
        n += evidence_reproduces_scores(&state, &config(), &mut s);
    }
    assert!(n > 1000, "{n} items");
}

#[test]
fn a_capability_derivations_evidence_makes_its_score() {
    // the ALU's subtraction, then an acquired add (a program graph from a library) offered as a capability; it is
    // named by the symbol the templates know it by
    let add = qlm_program::capability::json::operation_from_json(&serde_json::json!({
        "frame": {"data": 4, "constants": [0, 1]},
        "nodes": [["ADD", 0, 1, 2, 4, 4, [1, 1, 1]]], "operations": [],
        "interface": {"inputs": [1, 2], "output": 0, "memory": "none",
                      "steps": {"base": 6, "per_unit": 4, "max": 16384}}}))
    .unwrap();
    let mut lib = qlm_program::capability::Library::new();
    let id = lib.insert(&add).unwrap();
    let lib = qlm_block::ModelLibrary::new(lib).unwrap();
    let cap = (lib.invocable(
        id,
        "ADD",
        qlm_block::quantity::Domain::NonNegativeIntegers,
        100_000,
        1 << 16,
    ))
    .unwrap();
    let mut cfg = config();
    cfg.ops = vec![AluOp::Sub];
    cfg.capabilities = vec![cap];
    let text = "tom had 6 pens . tom bought 3 pens . tom lost 2 . how many pens ?";
    let tokens: Vec<&str> = text.split(' ').collect();
    let state = qlm_block::quantity::quantity_state(&tokens, &lexicon(), &alu()).unwrap();
    let mut s = scorer(templates(), &["pens", "bought", "lost", "tom"]).unwrap();
    let d = derive(&state, &mut s, &cfg, &alu()).unwrap();
    assert!(
        d.items.iter().any(|i| matches!(
            &i.op,
            Some(qlm_block::quantity::Transform::Capability { .. })
        )),
        "a capability derivation is among the items"
    );
    evidence_reproduces_scores(&state, &cfg, &mut s);
}

#[test]
fn evidence_out_of_the_scorers_order_or_off_by_a_bit_is_refused() {
    let text = "tom had 6 pens . tom lost 2 . how many pens ?";
    let tokens: Vec<&str> = text.split(' ').collect();
    let state = qlm_block::quantity::quantity_state(&tokens, &lexicon(), &alu()).unwrap();
    let mut s = scorer(templates(), &["pens", "lost", "tom"]).unwrap();
    let d = derive(&state, &mut s, &config(), &alu()).unwrap();
    let ev = s.evidence(&state, &d.items).unwrap();
    // an item whose terms span two phases (a bucket and a dense term, or an earlier result and a bucket)
    let phase = |t: &Term| match t {
        Term::Earlier { .. } => 0,
        Term::Bucket { .. } => 1,
        Term::Dense { .. } => 2,
    };
    let (i, e) = (ev.iter().enumerate())
        .find(|(_, e)| e.terms.first().map(phase) != e.terms.last().map(phase))
        .expect("an item whose terms span two phases");
    let mut swapped = e.clone();
    swapped.terms.reverse();
    assert!(matches!(
        swapped.check(d.scores[i]),
        Err(EvidenceError::Order { .. })
    ));
    let off = f64::from_bits(d.scores[i].to_bits() ^ 1);
    assert!(matches!(e.check(off), Err(EvidenceError::Sum { .. })));
}

#[test]
fn a_score_is_the_sum_of_its_terms_and_the_earlier_results() {
    let vocab = ["pens", "books", "bought", "lost", "tom"];
    let text = "tom had 6 pens . tom bought 3 books . tom lost 2 . how many pens ?";
    let tokens: Vec<&str> = text.split(' ').collect();
    let state = qlm_block::quantity::quantity_state(&tokens, &lexicon(), &alu()).unwrap();
    let d = derive(
        &state,
        &mut scorer(templates(), &vocab).unwrap(),
        &config(),
        &alu(),
    )
    .unwrap();
    let mut s = scorer(templates(), &vocab).unwrap();
    s.begin(&state);
    let p = params(&templates(), vocab.len());
    let unit = |v: [f64; 2]| {
        let n = (v[0] * v[0] + v[1] * v[1]).sqrt().max(1e-9);
        [v[0] / n, v[1] / n]
    };
    let shared = ["pens"]; // the question's unit
    let vector = |words: &[String]| {
        let ids: Vec<usize> = (words.iter().filter(|w| !shared.contains(&w.as_str())))
            .filter_map(|w| vocab.iter().position(|v| v == w))
            .collect();
        let mut m = [0.0; 2];
        for i in &ids {
            let v = unit([p.word_vectors[i * 2], p.word_vectors[i * 2 + 1]]);
            m = [
                m[0] + v[0] / ids.len() as f64,
                m[1] + v[1] / ids.len() as f64,
            ];
        }
        unit(m)
    };
    assert!(d.items.iter().any(|i| i.level == 2));
    for i in 0..d.items.len() {
        let t = all_terms(&mut s, &state, &d.items, i);
        let mut want: f64 = t.features.iter().map(|f| p.theta[*f as usize]).sum();
        for (b, words) in t.dense {
            let v = vector(state.sentence(words.or(state.question).unwrap()));
            want += v[0] * p.dense[b * 2] + v[1] * p.dense[b * 2 + 1];
        }
        assert!((d.scores[i] - want).abs() < 1e-12, "{:?}", d.items[i]);
    }
}

#[test]
fn a_scorer_starts_again_with_each_state() {
    let mut s = scorer(templates(), &["pens"]).unwrap();
    let read = |t: &str| {
        let w: Vec<&str> = t.split(' ').collect();
        qlm_block::quantity::quantity_state(&w, &lexicon(), &alu()).unwrap()
    };
    let (a, b) = (read("6 pens . 3 more . how many ?"), read("2 or 8 ?"));
    let first = derive(&a, &mut s, &config(), &alu()).unwrap().scores;
    derive(&b, &mut s, &config(), &alu()).unwrap();
    assert_eq!(derive(&a, &mut s, &config(), &alu()).unwrap().scores, first);
}

#[test]
fn bad_data_is_refused() {
    let refused = |f: &dyn Fn(&mut Templates)| {
        let mut t = templates();
        f(&mut t);
        scorer(t, &["pens"]).err().expect("refused")
    };
    let key = |p: Part| Template {
        key: vec![p],
        words: None,
        role: None,
    };
    for (what, e) in [
        ("buckets", refused(&|t| t.buckets = 0)),
        ("dense block", refused(&|t| drop(t.dense.pop()))),
        ("roles", refused(&|t| t.roles[1] = "a".into())),
        ("cue", refused(&|t| t.question_unit.cue.clear())),
        // a fact the group does not have would silently read as false
        (
            "pair",
            refused(&|t| t.pair.push(key(Part::Flag(Flag::AsWord)))),
        ),
        (
            "value",
            refused(&|t| t.value.push(key(Part::Text("{op}".into())))),
        ),
        (
            "record",
            refused(&|t| t.record.push(key(Part::Count(Count::WordClass)))),
        ),
    ] {
        assert!(e.contains(what), "{what}: {e}");
    }
    let t = templates();
    let mut p = params(&t, 1);
    p.theta.pop();
    assert!(ScorerData::new(
        qlm_block::PolicyIdentity::Caller,
        t,
        p,
        &["pens".into()],
        []
    )
    .is_err());
    let mut j = serde_json::to_value(templates()).unwrap();
    j["pair"][1]["key"][2]["flag"] = "in_ordr".into();
    assert!(serde_json::from_value::<Templates>(j).is_err());
}

#[test]
fn an_operation_without_a_symbol_is_an_error() {
    let mut t = templates();
    t.op_symbols.remove("DIV");
    t.dense.retain(|d| d.op != "/");
    let state =
        qlm_block::quantity::quantity_state(&["6", "pens", "3"], &lexicon(), &alu()).unwrap();
    let e = derive(
        &state,
        &mut scorer(t, &["pens"]).unwrap(),
        &config(),
        &alu(),
    );
    assert!(e.err().unwrap().contains("no symbol for DIV"));
}

/// The numbers of a `.npy` file of little-endian doubles in row order, which is all that the archived weights are.
fn archived(path: &Path) -> Vec<f64> {
    const PREAMBLE: usize = 10; // the magic, the version, and the header's length in two bytes
    let bytes = std::fs::read(path).unwrap();
    let length = usize::from(u16::from_le_bytes([bytes[8], bytes[9]]));
    let (header, numbers) = bytes[PREAMBLE..].split_at(length);
    let header = std::str::from_utf8(header).unwrap();
    assert!(
        header.contains("'<f8'") && header.contains("'fortran_order': False"),
        "{header}"
    );
    let eight = |b: &[u8]| f64::from_le_bytes(b.try_into().unwrap());
    numbers.chunks_exact(8).map(eight).collect()
}

/// The scorer parameters of an archived model, by the names its manifest gives them, and its words. They are read as
/// arrays and not as a model, so the check needs no engine that still runs that model.
fn frozen_policy(model: &Path) -> (ReadPolicySection, Vec<String>) {
    let manifest = json(&std::fs::read_to_string(model.join("manifest.json")).unwrap());
    let policy = &manifest["config"]["read_policy"];
    let params = (policy["params"].as_array().unwrap().iter()).map(|p| {
        let name = p["name"].as_str().unwrap();
        let shape: Vec<usize> = serde_json::from_value(p["shape"].clone()).unwrap();
        let data = archived(&model.join(format!("arrays/read_policy_{name}.npy")));
        (name.to_string(), Parameter { shape, data })
    });
    let policy = ReadPolicySection {
        name: policy["name"].as_str().unwrap().into(),
        description: policy["description"].clone(),
        params: params.collect(),
    };
    policy.check().unwrap();
    let words = std::fs::read_to_string(model.join("vocab.txt")).unwrap();
    (policy, words.lines().map(String::from).collect())
}

/// The whole frozen fixture with a frozen model's own weights: QLM_SCORER_MODEL is its folder,
/// QLM_SCORER_FIXTURE the fixture's `expected.jsonl`, unpacked. The fixture is in the local research archive, at
/// `qlm-archive/experiments/engine-readiness-2026-12-12/r17-fixture/expected.jsonl.gz` (sha256
/// 9d85f6fbec880d9909f8cce573625231138b6ed4c69324fbe2613274c6b8bd75). It holds SVAMP text, for parity only. It was made
/// with the weights of del1-nr7-em (cb96be91); model 97cd2d6f holds the same 91 arrays.
#[test]
#[ignore = "needs the archived fixture 9d85f6fb and the weights of cb96be91 or 97cd2d6f, named above"]
fn the_full_fixture_is_reproduced() {
    let env = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("set {k}"));
    let (policy, words) = frozen_policy(Path::new(&env("QLM_SCORER_MODEL")));
    let names = serde_json::json!({"theta": "theta", "dense": "w",
        "word_classes": "word_classes", "word_vectors": "word_embedding"});
    let t = ReadTemplates {
        params: serde_json::from_value(names).unwrap(),
        templates: templates(),
    };
    let lex = &lexicon();
    let data = t.scorer(&policy, &words, lex.number_words.keys());
    let data = Arc::new(data.unwrap());
    let (derive_config, alu) = (config(), alu());
    let (mut texts, mut items, mut ds, mut dp) = (0, 0, 0f64, 0f64);
    let (mut near, mut differ) = (0, Vec::new());
    for line in std::fs::read_to_string(env("QLM_SCORER_FIXTURE"))
        .unwrap()
        .lines()
    {
        let e = json(line);
        texts += 1;
        let toks: Vec<String> = strings(&e["tokens"]);
        let state = qlm_block::quantity::quantity_state(&toks, lex, &alu).unwrap();
        let want: Vec<&Json> = (e["levels"].as_array().unwrap().iter())
            .flat_map(|l| l.as_array().unwrap())
            .collect();
        if state.records.is_empty() {
            assert!(want.is_empty(), "{toks:?}");
            continue;
        }
        let got = derive(
            &state,
            &mut TemplateScorer::new(data.clone()),
            &derive_config,
            &alu,
        )
        .unwrap();
        let mut s = TemplateScorer::new(data.clone());
        s.begin(&state);
        // beam order, operands, values, features and dense terms: exact
        let ok = got.items.len() == want.len()
            && want.iter().enumerate().all(|(i, w)| {
                let d = &got.items[i];
                let mut t = all_terms(&mut s, &state, &got.items, i);
                t.features.sort_unstable();
                let mut dense: Vec<Json> = (t.dense.iter())
                    .map(|(b, o)| serde_json::json!([b, o.map_or("q".into(), Json::from)]))
                    .collect();
                let mut wd = w["dense"].as_array().unwrap().clone();
                dense.sort_by_key(Json::to_string);
                wd.sort_by_key(Json::to_string);
                let mut wf: Vec<u32> = serde_json::from_value(w["features"].clone()).unwrap();
                wf.sort_unstable();
                let ops: Vec<Json> = (d.operands.iter())
                    .map(|o| match o {
                        Operand::Record(r) => serde_json::json!(["r", r]),
                        Operand::Derived(j) => serde_json::json!(["d", j]),
                    })
                    .collect();
                d.value.to_string() == w["value"].as_str().unwrap()
                    && d.op.as_ref().map(|o| o.name().to_string())
                        == w["op"].as_str().map(str::to_string)
                    && Json::from(ops) == w["operands"]
                    && t.features == wf
                    && dense == wd
            });
        if !ok {
            differ.push(toks.join(" "));
            continue;
        }
        items += want.len();
        let probs: Vec<f64> = serde_json::from_value(e["probs"].clone()).unwrap();
        let best = |p: &[f64]| (0..p.len()).rev().max_by(|&a, &b| p[a].total_cmp(&p[b]));
        let mut top: Vec<f64> = probs.clone();
        top.sort_by(f64::total_cmp);
        if best(&got.probs) != best(&probs) {
            // only where the reference's own order is a tie to rounding
            assert!(top[top.len() - 1] - top[top.len() - 2] < 1e-9, "{toks:?}");
            near += 1;
            println!("flipped tie: {}", toks.join(" "));
        }
        for (i, w) in want.iter().enumerate() {
            ds = ds.max((got.scores[i] - w["score"].as_f64().unwrap()).abs());
            dp = dp.max((got.probs[i] - probs[i]).abs());
        }
    }
    println!("{texts} texts, {items} derivations, {near} flipped ties; largest difference: score {ds:e}, probability {dp:e}");
    for d in differ.iter().take(20) {
        println!("DIFFERS {d}");
    }
    assert!(differ.is_empty(), "{} texts differ", differ.len());
    assert!(ds < 1e-9 && dp < 1e-9 && texts == 862, "{ds} {dp} {texts}");
}

/// The scorer's caches (an operand's features by operation, role and record; a dense term's value) are derived state:
/// a cold scorer per item gives each item exactly the terms the warm scorer gave it, and the scores are the same.
#[test]
fn the_scorer_s_caches_are_derived_state_fresh_equals_cached() {
    let vocab = ["pens", "books", "bought", "lost", "tom"];
    let text = "tom had 6 pens . tom bought 3 books . tom lost 2 . how many pens ?";
    let tokens: Vec<&str> = text.split(' ').collect();
    let state = qlm_block::quantity::quantity_state(&tokens, &lexicon(), &alu()).unwrap();
    let d = derive(
        &state,
        &mut scorer(templates(), &vocab).unwrap(),
        &config(),
        &alu(),
    )
    .unwrap();
    assert!(
        d.items.len() > 20,
        "a derivation set with repeated operands"
    );
    let mut warm = scorer(templates(), &vocab).unwrap();
    warm.begin(&state);
    let cached: Vec<Terms> = (0..d.items.len())
        .map(|i| all_terms(&mut warm, &state, &d.items, i))
        .collect();
    for (i, want) in cached.iter().enumerate() {
        let mut cold = scorer(templates(), &vocab).unwrap();
        cold.begin(&state);
        assert_eq!(&all_terms(&mut cold, &state, &d.items, i), want, "item {i}");
    }
    // and scoring again with a fresh scorer gives the same scores, bit for bit
    let again = derive(
        &state,
        &mut scorer(templates(), &vocab).unwrap(),
        &config(),
        &alu(),
    )
    .unwrap();
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&again.scores), bits(&d.scores));
}

#[test]
fn a_read_names_its_search_and_its_policy() {
    let vocab = ["pens"];
    let tokens: Vec<&str> = "6 pens . 3 more . how many ?".split(' ').collect();
    let state = qlm_block::quantity::quantity_state(&tokens, &lexicon(), &alu()).unwrap();
    // given directly: no read_policy section, untracked
    let d = derive(
        &state,
        &mut scorer(templates(), &vocab).unwrap(),
        &config(),
        &alu(),
    )
    .unwrap();
    // the run names its whole configuration (strategy and every bound), not only its strategy
    assert_ne!(d.search, qlm_block::cycle::Search::EXHAUSTIVE.content_id());
    let again = derive(
        &state,
        &mut scorer(templates(), &vocab).unwrap(),
        &config(),
        &alu(),
    )
    .unwrap();
    assert_eq!(again.search, d.search, "one configuration, one id");
    for change in [
        |c: &mut DeriveConfig| c.beam += 1,
        |c: &mut DeriveConfig| c.depth += 1,
        |c: &mut DeriveConfig| c.max_expansions += 1,
        |c: &mut DeriveConfig| c.max_work += 1,
        |c: &mut DeriveConfig| c.ops.reverse(),
        |c: &mut DeriveConfig| {
            c.ops.pop();
        },
        |c: &mut DeriveConfig| c.max_abs = None,
        |c: &mut DeriveConfig| c.bound_from += 1,
    ] {
        let mut cfg = config();
        change(&mut cfg);
        let other = derive(
            &state,
            &mut scorer(templates(), &vocab).unwrap(),
            &cfg,
            &alu(),
        )
        .unwrap();
        assert_ne!(
            other.search, d.search,
            "a changed bound is a different search id"
        );
    }
    assert_eq!(d.policy, qlm_block::PolicyIdentity::Caller);
    // from a read_policy section: named by its content id
    let t = templates();
    let p = params(&t, vocab.len());
    let vocab_s: Vec<String> = vocab.iter().map(|w| w.to_string()).collect();
    let id = qlm_block::cycle::Search::PROPOSAL.content_id(); // any content id
    let data = ScorerData::new(
        qlm_block::PolicyIdentity::Section(id),
        t,
        p,
        &vocab_s,
        lexicon().number_words.keys(),
    )
    .unwrap();
    let named = derive(
        &state,
        &mut TemplateScorer::new(Arc::new(data)),
        &config(),
        &alu(),
    )
    .unwrap();
    assert_eq!(named.policy, qlm_block::PolicyIdentity::Section(id));
    assert_eq!(named.scores, d.scores, "the name changes nothing scored");
}

#[path = "dependencies/quantity_scorer.rs"]
mod dependencies;
