//! A composition persisted as checkpoint sections (Composition::to_sections, sections::write,
//! Sections::from_checkpoint, Composition::from_sections):
//! - round trip: the reopened composition has the same configuration and gives identical
//!   distributions at every position of a document (every stage: exact memory, mask term,
//!   slots with their rules, open vocabulary, numeric read);
//! - loading: the base model loader refuses the composed checkpoint (it would ignore the
//!   composition); the composed session loads it (its base model explicitly, and the sections)
//!   with identical distributions;
//! - refusals: a word stream that is not the checkpoint vocabulary, sections the composed
//!   session cannot run (a linear exact mixture, two mask terms, the slot boost, the
//!   slot stage without its rules, no open vocabulary).

mod common;

use qlm_block::bench_data;
use qlm_block::compose::*;
use qlm_block::sections::{self, CompositionStage as St, EntryPoint};
use qlm_block::spell::SpellParams;
use qlm_block::DerivationPolicy;
use qlm_block::*;
use qlm_format::{Array, Checkpoint};
use serde_json::json;
use std::collections::BTreeMap;
use std::ops::Range;
use std::path::PathBuf;
use std::sync::Arc;

/// One Entity per word, created at its first mention: the identity policy these tests declare (C3, S2a).
const IDENTITY: qlm_block::compose::IdentityPolicy = qlm_block::compose::IdentityPolicy {
    lexical: 1.0,
    introduced: 1.0,
    introduced_beside: 0.0,
    max_candidates: 1,
    max_assignments: 1,
};

const UNK: u32 = 3;
const DIGITS: &str = "0123456789";

fn model() -> Arc<Model> {
    Arc::new(bench_data::model(bench_data::Sizes::SMALL, false, 21))
}

/// The checkpoint vocabulary (V words; a few carry text the numeric read uses).
fn vocab(m: &Model) -> Vec<String> {
    let mut w: Vec<String> = (0..m.v).map(|i| format!("x{i}")).collect();
    // the row the spell section configures as unknown ([`UNK`])
    w[UNK as usize] = "<unk>".into();
    for (i, s) in [(10, "question"), (11, ":"), (12, "3"), (13, "4"), (14, "?")] {
        w[i] = s.to_string();
    }
    w
}

fn words(m: &Model) -> Vec<String> {
    let mut w = vocab(m);
    w.push("\n".into());
    w
}

fn tables(v1: usize) -> ReadTables {
    let mut t = ReadTables {
        context: 2,
        a: 0.1,
        b: 4.0,
        n_classes: 3,
        post_k: 50.0,
        beta: 0.25,
        ..Default::default()
    };
    for k in [vec![-1i64, 2], vec![2, 3], vec![5, 1]] {
        let x = (k[1] + 2) as f64;
        t.n.insert(k.clone(), 3.0 * x);
        t.hit.insert(k.clone(), x);
        t.lam.insert(k.clone(), 0.1 * x);
        t.classes
            .insert((k.clone(), None), BTreeMap::from([(0, 2.0), (2, x)]));
        t.post
            .insert(k, BTreeMap::from([(1, x), ((v1 - 2) as u32, 1.0)]));
    }
    t
}

fn config(m: &Model) -> ComposeConfig {
    let end = m.end() as u32;
    let mut symbols: Vec<char> = DIGITS.chars().collect();
    symbols.push('?');
    let numeric = ComposeConfig::from_json(&json!({
        "version": 1, "end": end, "unk": UNK, "stages": [], "spell": {"symbols": "0123456789?",
        "fallback": 10, "lam": "0.9", "half": "1e9", "beta": "5.0", "max_len": 6},
        "top": [{"kind": "numeric_read", "ops": ["ADD", "SUB", "MUL", "DIV"], "depth": 1,
            "beam": 20, "max_abs": "1000000000", "bound_from": 2, "result_bits": 4096,
            "work_bits": 65536, "said_max_abs": "1000000000", "said_max_places": 0,
            "min_lam": "0.1", "post_n": "100.0", "sign": "-", "prefixes": ["$"],
            "group_sep": ",", "group_len": 3, "decimal_sep": ".",
            "question_delimiters": [".", "?", "!", ":", "\n"], "question_mark": "?",
            "value_key": {"question_words": 2, "empty_as_none": false},
            "bool_key": {"question_words": 1, "empty_as_none": true}, "end_word": "\n"}]}))
    .unwrap();
    ComposeConfig {
        end,
        unk: Some(UNK),
        stages: vec![
            StageConfig::Exact(ExactMixConfig {
                k_base: 0.7,
                w: 0.3,
                floor: 1e-30,
                prefix: vec![end],
            }),
            StageConfig::Evidence(MaskEvidenceConfig {
                g_new: -1.5,
                g_old: 0.4,
                after_segments: 1,
            }),
            StageConfig::Slots(SlotStageConfig {
                recency: 0.5,
                rho: 0.5,
                carry: true,
                consume: false,
                rules: SlotRulesConfig {
                    max_versions: 4,
                    identity: IDENTITY,
                    topic: true,
                    pronouns: vec![20, 21],
                    label: Some(11),
                    question: Some(14),
                },
            }),
        ],
        spell: Some(SpellStageConfig {
            symbols,
            fallback: 10,
            params: SpellParams {
                lam: 0.9,
                half: 1e9,
                beta: 5.0,
                max_len: 6,
            },
            max_words: None,
        }),
        top: numeric.top,
    }
}

fn data(m: &Model) -> ComposeData {
    let v1 = m.v1();
    let toks: Vec<u32> = (0..2000u32).map(|i| (i * 7 + i / 3) % v1 as u32).collect();
    let exact = ExactMemory::build(
        &toks,
        v1,
        ExactConfig {
            order: 3,
            discount: 0.75,
            floor: 0.01,
        },
    )
    .unwrap();
    let digits: Vec<(Vec<u16>, f64)> = ["12", "3", "45", "100"]
        .iter()
        .map(|w| (w.bytes().map(|b| (b - b'0') as u16).collect(), 1.0))
        .collect();
    let w = words(m);
    let gate = CountedGate::from_counts(
        &w[..w.len() - 1],
        [(vec![Some(":"), Some("3"), None, None], 5u64, 4u64)],
        GateParams {
            a: 1.0,
            b: 3.0,
            s: 2.0,
            width: 4,
            coarse_len: 2,
            min_lam: 0.1,
        },
    )
    .unwrap();
    let mut lexicon = QuantityLexicon {
        max_chars: 40,
        sentence_end: [".", "?", "!"].map(String::from).into(),
        question_end: ["?".to_string()].into(),
        frame_labels: ["question".to_string()].into(),
        label_sep: ":".into(),
        frame_window: 200,
        ..Default::default()
    };
    lexicon
        .number_words
        .insert("x30".into(), "2".parse().unwrap());
    ComposeData {
        exact: Some(Arc::new(exact)),
        evidence_mask: Some(Arc::new((0..v1).map(|i| i % 4 == 1).collect())),
        slots: Some(SlotData {
            slots: SlotConfig {
                slot_of: (0..v1 as u32).map(|w| w % 3).collect(),
                value: (0..v1).map(|w| w % 2 == 1 && w + 1 < v1).collect(),
                addressable: (0..v1).map(|w| w % 5 == 2).collect(),
                recency: 0.0,
                rho: 0.0,
                carry: false,
                consume: false,
            },
            tables: Arc::new(tables(v1).resolve().unwrap()),
        }),
        char_ngram: Some(Arc::new(
            CharNgram::count(&digits, 3, DIGITS.len() + 2).unwrap(),
        )),
        words: Some(Arc::new(w)),
        numeric: Some(NumericData {
            address: None,
            lexicon: Arc::new(lexicon),
            end_prior: qlm_block::compose::EndPrior::new(gate.params().a, gate.params().b).unwrap(),
            value_gate: Arc::new(gate),
            boolean: None,
        }),
        scorer: None,
        order: Vec::new(),
    }
}

struct Flat;
impl ReadPolicy for Flat {
    fn initial(&self) -> Box<dyn ReadPolicy> {
        Box::new(Flat)
    }
    fn begin(&mut self, _: &str) -> Result<(), String> {
        Ok(())
    }
}

impl DerivationPolicy for Flat {
    fn identity(&self) -> qlm_block::PolicyIdentity {
        qlm_block::PolicyIdentity::Caller
    }
    fn score(
        &mut self,
        _: &QuantityState,
        _: &[Derivation],
        new: Range<usize>,
    ) -> Result<Vec<f64>, qlm_block::PolicyError> {
        Ok(vec![0.0; new.len()])
    }
}

struct Tmp(PathBuf);
impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn write(c: &Composition, m: &Model, tag: &str) -> (Tmp, PathBuf) {
    let t = Tmp(std::env::temp_dir().join(format!("qlm-compose-sec-{tag}-{}", std::process::id())));
    let _ = std::fs::remove_dir_all(&t.0);
    let base = t.0.join("base");
    write_model(m, &base);
    let s = c.to_sections(&vocab(m), "sentences/1").unwrap();
    let names = [
        "exact_memory",
        "mixture",
        "slots",
        "spell",
        "numeric_read",
        "composition",
    ];
    let steps = (!s.steps.is_empty()).then_some("steps");
    let prov = names
        .iter()
        .chain(&steps)
        .map(|n| (n.to_string(), json!({"writer": "test", "sources": []})))
        .collect();
    let out = t.0.join("ck");
    let b = Checkpoint::open(&base).unwrap();
    sections::write(&b, &out, &s, &prov, &[], EntryPoint::PythonBinding, "now").unwrap();
    (t, out)
}

/// `m` as a base model checkpoint (the arrays and options `Model::from_checkpoint` reads).
fn write_model(m: &Model, out: &std::path::Path) {
    let Embeddings::Dense { data, .. } = &m.embed else {
        unreachable!()
    };
    let (v, d, q1) = (m.v, m.d(), m.address.q1);
    let arrays = BTreeMap::from([
        ("ein".to_string(), Array::new(vec![v + 2, d], data.clone())),
        (
            "eq1".to_string(),
            Array::new(vec![v + 2, q1], m.address.eq1.clone()),
        ),
        (
            "m".to_string(),
            Array::new(vec![q1, q1], m.relevance.m.clone()),
        ),
        (
            "bb".to_string(),
            Array::new(vec![4], m.relevance.bb.to_vec()),
        ),
        (
            "w".to_string(),
            Array::new(vec![m.width() + 1, m.v1()], m.readout.w.clone()),
        ),
    ]);
    let b = m.address.bands;
    let cfg = json!({"arm": m.arm.name(), "d": d, "dq": q1 - 1, "top": m.top,
        "bands": [b[0], b[1], b[2]], "use_att": true, "use_memory": false, "requires": []});
    qlm_format::write(out, &arrays, &vocab(m), cfg, json!({}), json!({}), "then").unwrap();
}

#[test]
fn the_base_loader_refuses_a_composed_checkpoint_and_a_composed_session_loads_it() {
    let m = model();
    let c = Composition::new(config(&m), data(&m), m.v1()).unwrap();
    let (t, p) = write(&c, &m, "load");
    // the base checkpoint loads as before, with the model's arrays
    let base = Checkpoint::open(t.0.join("base")).unwrap();
    assert!(model::composition_features(&base).unwrap().is_empty());
    let bm = Model::from_checkpoint(&base).unwrap();
    assert_eq!(bm.readout.w, m.readout.w);
    // the composed checkpoint: the base loader refuses it, naming the composition features
    let ck = Checkpoint::open(&p).unwrap();
    let e = Model::from_checkpoint(&ck).unwrap_err().to_string();
    assert!(
        e.contains(model::COMPOSED_REFUSED) && e.contains("composition/1"),
        "{e}"
    );
    assert!(model::composition_features(&ck)
        .unwrap()
        .contains(&"composition/1".to_string()));
    // the composed session loads it: its base model, explicitly, and the composition
    let cm = Arc::new(Model::from_checkpoint_base_only(&ck).unwrap());
    let r = Composition::from_sections(Sections::from_checkpoint(&ck).unwrap(), &ck.vocab).unwrap();
    let mut a = c
        .session_with(m.clone(), Policy::Threshold, 200, Some(Box::new(Flat)))
        .unwrap();
    let mut b = r
        .session_with(cm, Policy::Threshold, 200, Some(Box::new(Flat)))
        .unwrap();
    let end = m.end() as u32;
    for t in [20, 5, 7, 22, 9, end, 10, 11, 12, 13, 14, end, 11] {
        assert_eq!(a.next_log_probs().unwrap(), b.next_log_probs().unwrap());
        assert_eq!(a.push(t).unwrap(), b.push(t).unwrap());
    }
}

#[test]
fn a_composition_round_trips_through_a_checkpoint() {
    let m = model();
    let c = Composition::new(config(&m), data(&m), m.v1()).unwrap();
    let (_t, p) = write(&c, &m, "round");
    let ck = Checkpoint::open(&p).unwrap();
    let s = Sections::from_checkpoint(&ck).unwrap();
    assert_eq!(
        s.composition,
        [
            St::ExactMemory,
            St::MaskTerms,
            St::Slots,
            St::Spell,
            St::NumericRead
        ]
    );
    assert_eq!(s.exact_prefix, [m.end() as u32]);
    assert_eq!(s, c.to_sections(&vocab(&m), "sentences/1").unwrap());
    let r = Composition::from_sections(s, &ck.vocab).unwrap();
    assert_eq!(r.config(), c.config());
    let mut a = c
        .session_with(m.clone(), Policy::Threshold, 200, Some(Box::new(Flat)))
        .unwrap();
    let mut b = r
        .session_with(m.clone(), Policy::Threshold, 200, Some(Box::new(Flat)))
        .unwrap();
    let end = m.end() as u32;
    let spell = m.v1() as u32;
    let c0 = spell + 2;
    let doc = [
        vec![20, 5, 7, 22, 9, end, 10, 11, 12, 13, 14, end, 11],
        vec![spell, c0 + 1, c0 + 2, spell + 1, 21, 5, end, 24, 9, 14],
    ]
    .concat();
    for t in doc {
        assert_eq!(a.next_log_probs().unwrap(), b.next_log_probs().unwrap());
        assert_eq!(a.push(t).unwrap(), b.push(t).unwrap());
    }
    assert_eq!(a.words().unwrap(), b.words().unwrap());
}

#[test]
fn incomplete_or_unsupported_sections_are_refused() {
    let m = model();
    let c = Composition::new(config(&m), data(&m), m.v1()).unwrap();
    let v = vocab(&m);
    let s = c.to_sections(&v, "sentences/1").unwrap();
    // the word stream must be the checkpoint vocabulary
    let mut other = v.clone();
    other[4] = "renamed".into();
    assert!(c.to_sections(&other, "t").is_err());
    assert!(c.to_sections(&v[1..], "t").is_err());
    let refuse = |f: &dyn Fn(&mut Sections), want: &str| {
        let mut x = s.clone();
        f(&mut x);
        let e = Composition::from_sections(x, &v).unwrap_err();
        assert!(e.contains(want), "{want}: {e}");
    };
    refuse(&|x| x.composition.clear(), "no composition");
    refuse(&|x| x.slot_rules = None, "decision rules");
    refuse(&|x| x.spell = None, "spell section");
    refuse(
        &|x| {
            let m = x.mixture.as_mut().unwrap();
            m.mask_terms.push(m.mask_terms[0].clone());
        },
        "one mask term",
    );
    refuse(
        &|x| x.slots.as_mut().unwrap().read = SlotRead::Boost { gamma: 1.0 },
        "learned read",
    );
    refuse(
        &|x| {
            x.mixture.as_mut().unwrap().exact = Some(ExactMix::Linear {
                floor: 1e-30,
                gate: Gate {
                    bias: 0.0,
                    coef: vec![],
                },
                features: vec![],
            })
        },
        "log-linearly",
    );
}

/// The slot memory of a composed session is the document's: its entities are nodes of
/// `session.document().graph()`. A composition has at most one slot stage.
#[test]
fn a_composed_sessions_slots_are_in_its_document_graph() {
    let m = model();
    let c = Composition::new(config(&m), data(&m), m.v1()).unwrap();
    let mut s = c
        .session_with(m.clone(), Policy::Threshold, 200, Some(Box::new(Flat)))
        .unwrap();
    let end = m.end() as u32;
    for t in [20, 5, 7, 22, 9, end, 10, 11, 12, 13, 14, end, 11] {
        s.push(t).unwrap();
    }
    let mem = s
        .slot_entries()
        .unwrap()
        .expect("the configuration has a slot stage");
    let keys: Vec<u32> = mem.iter().map(|(k, _)| *k).collect();
    assert!(!keys.is_empty(), "the story wrote slots");
    let g = s.document().graph();
    let token = g.types.get("token").expect("the memory's attribute");
    for k in keys {
        let v = qlm_alu::Value::Int(qlm_alu::BigInt::from(k));
        assert_eq!(
            g.with_attr(token, &v).len(),
            1,
            "key {k} is one document node"
        );
    }
    // what the slot step decided when words were accepted is on the graph too: every end word's Token after a
    // span with a subject points at that subject's Token and carries the memory's clock as an exact attribute (never
    // an edge weight); and the transition's writes were the last word's when it was an end word
    let last = g.types.get(SLOT_LAST).expect("a subject was written");
    let clock = g.types.get(SLOT_CLOCK).expect("a subject was written");
    let tokens = g.token_nodes();
    let clocks: Vec<u64> = (tokens.iter())
        .filter(|&&n| g.token(n) == Some(end as i64))
        .filter_map(|&n| Some((n, g.outgoing(n).as_slice().iter().find(|e| e.rel == last)?)))
        .map(|(n, e)| {
            assert!(
                tokens.contains(&e.dst),
                "the subject is a Token of the document"
            );
            assert_eq!(e.weight, 1.0, "the last-subject edge carries no clock");
            match g.attr(n, clock) {
                Some(qlm_alu::Value::Int(c)) => u64::try_from(c).unwrap(),
                other => panic!("an end Token without its exact clock: {other:?}"),
            }
        })
        .collect();
    assert!(!clocks.is_empty() && clocks.windows(2).all(|w| w[0] <= w[1]));
    let newest = mem
        .iter()
        .flat_map(|(_, s)| s.values().map(|f| f.time))
        .max();
    assert_eq!(newest, clocks.last().copied());
    drop(g);
    // the last word ended no span and read no value: the slot step wrote nothing for it (the numeric read's
    // settlement of the same word, its author and the offer's expiry, is written through the same routine)
    let slot_relations = [SLOT_READ, SLOT_LAST, SLOT_CONDITION, SLOT_FOCUS];
    assert!(
        (s.last_writes().attrs.iter()).all(|a| a.1 != SLOT_CLOCK),
        "no clock either"
    );
    let w = s.last_writes();
    assert!(
        !w.nodes
            .iter()
            .any(|n| n.0 == qlm_block::state::NodeKind::Entity),
        "no Entity node: {w:?}"
    );
    assert!(
        (w.edges.iter()).all(|e| !e.1.starts_with(qlm_block::slots::SLOT_PREFIX)
            && !slot_relations.contains(&e.1.as_str())),
        "no slot edge: {w:?}"
    );
    // and the rest is the numeric settlement's: its attributes, its removals, nothing of another step
    {
        use qlm_block::compose::{
            NUMERIC_ANSWERED, NUMERIC_CONTINUES, NUMERIC_OFFER, SAID_AUTHOR, WORD_AUTHOR,
        };
        use qlm_block::quantity::graph::names as q;
        let attrs = [
            WORD_AUTHOR,
            SAID_AUTHOR,
            NUMERIC_ANSWERED,
            NUMERIC_CONTINUES,
            q::EXPIRED,
            q::SAID_VALUE,
            q::LENGTH,
        ];
        assert!(
            (w.attrs.iter()).all(|a| attrs.contains(&a.1.as_str())),
            "{w:?}"
        );
        let removed = [q::CANDIDATE, NUMERIC_OFFER];
        assert!(
            (w.removed.iter()).all(|r| removed.contains(&r.1.as_str())),
            "{w:?}"
        );
        assert!(w.rows.is_empty(), "no spelled word: {w:?}");
    }
    let mut t = c
        .session_with(m.clone(), Policy::Threshold, 200, Some(Box::new(Flat)))
        .unwrap();
    for w in [20, 5, 7, 22, 9, end] {
        t.push(w).unwrap();
    }
    let w = t.last_writes();
    assert!(
        w.nodes
            .iter()
            .any(|n| n.0 == qlm_block::state::NodeKind::Entity),
        "the span's transition added Entity nodes"
    );
    // a slot's head moves to its new version explicitly: the old head edge is removed, the new one added
    assert!(w.edges.iter().any(|e| e.1.starts_with("slot/")));
    assert!(w.removed.iter().any(|r| r.1.starts_with("slot/")));
    assert!(w.edges.iter().any(|e| e.1 == SLOT_LAST));
    let mut two = config(&m);
    let slot = (two.stages.iter())
        .find(|x| matches!(x, StageConfig::Slots(_)))
        .cloned()
        .unwrap();
    two.stages.push(slot);
    // one slot memory per document graph
    let e = Composition::new(two, data(&m), m.v1()).unwrap_err();
    assert!(e.contains("at most one stage of each kind"), "{e}");
}

/// One graph per document: the base story's Token and Sentence nodes are in the document graph beside the
/// stages' state, and every stage (exact memory on the cycle, mask term, slots, open vocabulary, numeric read in
/// its regions) reads that graph. A second session over the same composition gives the same bits.
#[test]
fn a_composed_session_keeps_one_document_graph() {
    let m = model();
    let c = Composition::new(config(&m), data(&m), m.v1()).unwrap();
    let on = || {
        c.session_with(m.clone(), Policy::Threshold, 200, Some(Box::new(Flat)))
            .unwrap()
    };
    let (mut a, mut g) = (on(), on());
    let v = g.spell().unwrap().vocab().clone();
    let ch = |c: char| v.first_char_id() + v.symbol(c).unwrap() as u32;
    let end = m.end() as u32;
    let mut doc = vec![20, 5, 7, 22, 9, end, 10, 11, 12, 13, 14, end, 10, 11];
    doc.extend([
        v.spell_id(),
        ch('1'),
        ch('2'),
        v.eow_id(),
        14,
        end,
        11,
        20,
        end,
    ]);
    for _ in 0..3 {
        doc.extend([10, 11, 12, 13, 14, end, 10, 11]);
    }
    let bits = |x: &[f64]| x.iter().map(|y| y.to_bits()).collect::<Vec<_>>();
    for &t in &doc {
        let (p, q) = (a.next_log_probs().unwrap(), g.next_log_probs().unwrap());
        assert_eq!(bits(&p), bits(&q));
        assert_eq!(a.push(t).unwrap().to_bits(), g.push(t).unwrap().to_bits());
    }
    // the document's tokens are the graph's Token nodes, one Sentence node per sentence and one
    assert_eq!(a.document().tokens(), g.document().tokens());
    let dg = g.document().graph();
    let tg = g.base().token_graph_ref().unwrap();
    assert!(std::rc::Rc::ptr_eq(&tg.graph(), &g.document().shared()));
    assert_eq!(dg.token_nodes().len(), g.document().len());
    let ends = doc.iter().filter(|&&t| t == end).count();
    assert_eq!(
        dg.nodes_of(qlm_block::state::NodeKind::Sentence).len(),
        ends + 1
    );
    // the numeric read kept its derived nodes in the same graph (in regions between tokens)
    use qlm_block::state::NodeKind::{Goal, Quantity, Result};
    let kept = |d: &Document| {
        let g = d.graph();
        [Goal, Quantity, Result].map(|k| g.nodes_of(k).len())
    };
    assert_eq!(kept(a.document()), kept(g.document()));
    assert!(
        kept(g.document()).iter().sum::<usize>() > 0,
        "the numeric read ran"
    );
    // the slot entities share the graph with the tokens
    assert!(g.slot_entries().unwrap().is_some_and(|s| !s.is_empty()));
    drop(dg);
    // a story on a document's graph cannot begin another story
    let mut s = StorySession::on_graph(
        m.clone(),
        Policy::Threshold,
        StoryLimits { max_tokens: 4 },
        g.document().shared(),
    )
    .unwrap();
    assert!(s.reset().is_err());
}

/// Every base array and configuration value of a checkpoint broken in turn (its files and hashes consistent, as a
/// writer's mistake would leave them): the loader refuses it with an error, or gives a model that
/// predicts; it never panics, and never predicts a distribution that is not one.
#[test]
fn a_broken_base_checkpoint_is_refused_never_a_panic() {
    let (t, _) = write(
        &Composition::new(config(&model()), data(&model()), model().v1()).unwrap(),
        &model(),
        "broken",
    );
    let good = Checkpoint::open(t.0.join("base")).unwrap();
    let outcome = |ck: &Checkpoint, what: &str| -> Option<String> {
        let r = std::panic::catch_unwind(|| match Model::from_checkpoint(ck) {
            Err(e) => Some(e.to_string()),
            Ok(m) => {
                let mut s = Session::new(&m, Policy::Threshold, 3).unwrap();
                for t in [1, 2, 1] {
                    let p: f64 = s.next_log_probs().iter().map(|l| l.exp()).sum();
                    assert!((p - 1.0).abs() < 1e-9, "{what}: probabilities sum to {p}");
                    s.push(t);
                }
                None
            }
        });
        r.unwrap_or_else(|_| panic!("{what}: a panic, not an error"))
    };
    assert_eq!(outcome(&good, "valid"), None);
    for name in ["ein", "eq1", "m", "bb", "w"] {
        let with = |f: &dyn Fn(&mut Array)| {
            let mut ck = good.clone();
            f(ck.arrays.get_mut(name).unwrap());
            ck
        };
        for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let last = with(&|a| *a.data.last_mut().unwrap() = x);
            let e = outcome(&last, name).unwrap_or_else(|| panic!("{name} with {x} loaded"));
            assert!(e.contains("non-finite") && e.contains(name), "{e}");
        }
        for shape in [
            vec![],
            vec![0],
            vec![0, 0],
            vec![1],
            vec![1, 1],
            vec![0, 5],
            vec![2, 3, 4],
        ] {
            let n = shape.iter().product();
            let ck = with(&|a| *a = Array::new(shape.clone(), vec![0.5; n]));
            assert!(
                outcome(&ck, name).is_some(),
                "{name} of shape {shape:?} loaded"
            );
        }
        let mut ck = good.clone();
        ck.arrays.remove(name);
        assert!(outcome(&ck, name).is_some(), "loaded without {name}");
    }
    for key in ["d", "dq", "top", "bands", "use_att", "use_memory"] {
        let big = u64::MAX;
        for x in [
            json!(null),
            json!(-1),
            json!(0),
            json!(1),
            json!(big),
            json!("2"),
            json!([0, 0, 0]),
            json!([1, big, 3]),
            json!([1, 2]),
            json!(true),
        ] {
            let mut ck = good.clone();
            ck.manifest["config"][key] = x.clone();
            outcome(&ck, &format!("config.{key} = {x}"));
        }
    }
}

/// A composition with a distribution step round-trips: the `steps` section holds the step's place, its dense
/// types and every item of the read's model data; the session read back predicts the same, with the read's
/// content id unchanged; and a step following a stage the composition lacks is refused.
#[test]
fn a_placed_step_round_trips_through_a_checkpoint() {
    use qlm_block::cycle::Operator;
    use qlm_block::evidence_read::EvidenceRead;
    let m = model();
    let read = EvidenceRead::new(Arc::new(common::evidence::read_params(&m, true))).unwrap();
    let step = || PlacedStep {
        rows: true,
        reads: Vec::new(),
        name: "memory".into(),
        from: "prediction/below".into(),
        to: "prediction/memory".into(),
        op: StepOperator::EvidenceRead(Arc::new(read.clone())),
    };
    use qlm_block::sections::{StepPlace, StepRead};
    for (after, stage) in [
        (0, StepPlace::Base),
        (2, StepPlace::Stage(St::MaskTerms)),
        (3, StepPlace::Stage(St::Slots)),
    ] {
        let d = ComposeData {
            order: qlm_block::compose::order_of(config(&m).stages.len(), [(Some(after), step())])
                .unwrap(),
            ..data(&m)
        };
        let c = Composition::new(config(&m), d, m.v1()).unwrap();
        let (_t, p) = write(&c, &m, &format!("steps{after}"));
        let ck = Checkpoint::open(&p).unwrap();
        assert!(qlm_block::model::composition_features(&ck)
            .unwrap()
            .contains(&"steps/1".to_string()));
        let s = Sections::from_checkpoint(&ck).unwrap();
        assert_eq!(s.steps.len(), 1);
        assert_eq!(s.steps[0].after, stage);
        assert_eq!(
            s.steps[0].read,
            StepRead::Evidence(std::sync::Arc::new(read.params().clone()))
        );
        assert_eq!(s, c.to_sections(&vocab(&m), "sentences/1").unwrap());
        // following a stage the composition does not list below the open vocabulary: refused
        let mut bad = s.clone();
        bad.steps[0].after = StepPlace::Stage(St::NumericRead);
        let e = bad.check().unwrap_err().to_string();
        assert!(e.contains("does not list below the open vocabulary"), "{e}");
        // a second step listed after it that stands below it: refused by name, nothing is reordered
        if after > 0 {
            let mut out_of_place = s.clone();
            let mut lower = out_of_place.steps[0].clone();
            lower.name = "lower".into();
            lower.after = StepPlace::Base;
            out_of_place.steps.push(lower);
            let Err(e) = Composition::from_sections(out_of_place, &ck.vocab) else {
                panic!("an out-of-place step was accepted")
            };
            assert!(
                e.contains("\"lower\" is out of place") && e.contains("\"memory\""),
                "{e}"
            );
        }
        let r = Composition::from_sections(s, &ck.vocab).unwrap();
        // the step comes back in the order where it stood: after that many stages
        let order = &r.data().order;
        let at = (order.iter())
            .position(|e| matches!(e, qlm_block::compose::Entry::Step(_)))
            .unwrap();
        let qlm_block::compose::Entry::Step(back) = &order[at] else {
            unreachable!()
        };
        let StepOperator::EvidenceRead(back) = &back.op else {
            panic!("an evidence read came back as another operator")
        };
        assert_eq!(back.content(), read.content());
        assert_eq!(at, after);
        let session = |c: &Composition| {
            c.session_with(m.clone(), Policy::Threshold, 200, Some(Box::new(Flat)))
                .unwrap()
        };
        let (mut a, mut b, mut plain) = (
            session(&c),
            session(&r),
            session(&Composition::new(config(&m), data(&m), m.v1()).unwrap()),
        );
        let end = m.end() as u32;
        let mut differs = false;
        for t in [20, 5, 7, 22, 9, end, 10, 11, 5, 13, 20, end, 11] {
            let lp = a.next_log_probs().unwrap();
            assert_eq!(lp, b.next_log_probs().unwrap());
            differs |= lp != plain.next_log_probs().unwrap();
            for s in [&mut a, &mut b, &mut plain] {
                s.push_from(t, qlm_block::state::Mode::Statistical).unwrap();
            }
        }
        assert!(differs, "the step changes the predictions");
    }
}

#[path = "cases/compose_forms.rs"]
mod compose_forms;
#[path = "cases/compose_copy.rs"]
mod copy_cases;

#[path = "cases/slot_edit.rs"]
mod slot_edit;

#[path = "cases/slot_destination_pins.rs"]
mod slot_destination_pins;
#[path = "cases/slot_identity_sets.rs"]
mod slot_identity_sets;

#[path = "dependence/semantic.rs"]
mod graph_dependence_001;

#[test]
fn authority_refuses_silent_schedule_loss_at_every_source_boundary() {
    let original = config(&model()).to_json();
    let mut lost = vec![];
    for path in [
        "",
        "/stages/0",
        "/stages/1",
        "/stages/2",
        "/spell",
        "/top/0",
        "/top/0/value_key",
        "/top/0/bool_key",
    ] {
        for schedule in [json!(["second", "first"]), json!(["first", "first"])] {
            let mut edited = original.clone();
            edited.pointer_mut(path).unwrap()["schedule"] = schedule;
            match ComposeConfig::from_json(&edited) {
                Ok(got) => {
                    assert_eq!(got.to_json(), original);
                    lost.push(path);
                }
                Err(why) => assert!(why.contains("schedule"), "{path}: {why}"),
            }
        }
    }
    assert!(lost.is_empty(), "silently ignored schedule at {lost:?}");
}

#[test]
fn authority_malformed_top_cannot_erase_arithmetic() {
    let mut edited = config(&model()).to_json();
    for value in [json!({"kind":"numeric_read"}), json!(false), json!(null)] {
        edited["top"] = value;
        assert!(
            ComposeConfig::from_json(&edited).is_err(),
            "dropped {}",
            edited["top"]
        );
    }
    edited.as_object_mut().unwrap().remove("top");
    assert!(ComposeConfig::from_json(&edited).unwrap().top.is_empty());
}

#[test]
fn graph_boolean_observation_is_required_even_when_no_answer_is_offered() {
    let m = model();
    let mut d = data(&m);
    let sign = 15;
    Arc::make_mut(d.words.as_mut().unwrap())[sign as usize] = "-".into();
    let numeric = d.numeric.as_mut().unwrap();
    let gate = Arc::new(
        CountedGate::from_counts(
            &[],
            [],
            GateParams {
                width: 1,
                coarse_len: 1,
                a: 1.,
                b: 3.,
                s: 2.,
                min_lam: 0.,
            },
        )
        .unwrap(),
    );
    numeric.address = Some(
        AddressTable::new(
            vec!["c1".into()],
            vec![vec![]],
            Arc::new(vec![0; m.v1()]),
            gate.clone(),
            Some(gate),
            m.v1(),
        )
        .unwrap(),
    );
    numeric.boolean = Some(BooleanData {
        gate: numeric.value_gate.clone(),
        comparison: Arc::new(
            Comparison::new(vec![1.; m.v1()], 1, false, vec![true; m.v1()], 0.4).unwrap(),
        ),
        table: Arc::new(AnswerTable::new(Default::default(), 0.5).unwrap()),
    });
    let c = Composition::new(config(&m), d, m.v1()).unwrap();
    for observation in [None, Some(-0.1), Some(1.1), Some(0.), Some(0.375), Some(1.)] {
        let mut s = c
            .session_with(m.clone(), Policy::Threshold, 64, Some(Box::new(Flat)))
            .unwrap();
        s.next_log_probs().unwrap();
        s.push_unscored(10).unwrap();
        {
            let mut g = s.document().graph_mut();
            let token = *g.token_nodes().last().unwrap();
            // Inject a partial read past the logged edit boundary.
            let value = g.declare_dense(NUMERIC_READ, 1).unwrap();
            g.set_dense(token, value, &[0.]).unwrap();
            // Supply the complete c1 row so only the Boolean value varies.
            let key = g.declare_dense(NUMERIC_READ_KEY, 1).unwrap();
            g.set_dense(token, key, &[0.]).unwrap();
            if let Some(w) = observation {
                let boolean = g.declare_dense(NUMERIC_READ_BOOLEAN, 1).unwrap();
                g.set_dense(token, boolean, &[w]).unwrap();
            }
        }
        let before = s.document().graph().clone();
        let costs = s.step_costs();
        let transitions = s.transitions().count();
        let got = s.next_log_probs();
        if observation.is_some_and(|x| (0.0..=1.0).contains(&x)) {
            got.unwrap();
            // A missing Boolean distribution must not erase a recorded weight.
            let rows = s
                .invoke_rows(
                    &[11],
                    &InvokeRowsConfig {
                        top_k: 1,
                        every: false,
                        positions: RowPositions::All,
                        classes: None,
                        evidence: None,
                    },
                )
                .unwrap();
            assert_eq!(rows.len(), 1);
            assert_eq!(
                rows[0].boolean.as_ref().map(|r| r.lam.to_bits()),
                observation.map(f64::to_bits)
            );
        } else {
            let reason = got.unwrap_err().to_string();
            // The error must reach preflight, before any other read writes
            // rows. A later error from the consumer is insufficient.
            let after = s.document().graph();
            assert_eq!(after.mutation_revision(), before.mutation_revision());
            assert_eq!(after.first_difference(&before, &|_| false), None);
            assert_eq!(s.step_costs(), costs);
            assert_eq!(s.transitions().count(), transitions);
            assert!(reason.contains(NUMERIC_READ_BOOLEAN), "{reason}");
        }
    }

    // An actual sign transfers the existing offer. No Boolean
    // observation exists or is required on that Token.
    let mut s = c
        .session_with(m.clone(), Policy::Threshold, 64, Some(Box::new(Flat)))
        .unwrap();
    for token in [10, 11, 12, 13, 14, m.end() as u32, 11, sign] {
        s.next_log_probs().unwrap();
        s.push(token).unwrap();
    }
    {
        let g = s.document().graph();
        let token = *g.token_nodes().last().unwrap();
        assert_eq!(
            g.attr(token, g.types.get(NUMERIC_CONTINUES).unwrap()),
            Some(&qlm_alu::Value::Bool(true))
        );
        assert_eq!(
            g.dense(token, g.types.get(NUMERIC_READ_BOOLEAN).unwrap()),
            None
        );
    }
    s.next_log_probs().unwrap();
    assert!(s.replay_difference().unwrap().is_none());
}
