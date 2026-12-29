//! Checkpoint sections (qlm_block::sections):
//! - round trip: every section written to a checkpoint opens with identical tables and gives
//!   identical distributions;
//! - checkpoint id: independent of the creation time and of table insertion order;
//! - backward compatibility: a checkpoint without sections stays format version 1 and has no
//!   sections; an engine lacking a section's feature refuses the checkpoint;
//! - refusals: a section without its feature or the reverse, unknown fields and versions, wrong
//!   vocabulary, dtypes or mask values, an inconsistent composition, a write without provenance
//!   or over an existing section.

use qlm_block::sections::{self, CompositionStage as St, Dependency, EntryPoint, FEATURES};
use qlm_block::*;
use qlm_format::{Array, Checkpoint};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// One Entity per word, created at its first mention: the identity policy these tests declare (C3, S2a).
const IDENTITY: qlm_block::compose::IdentityPolicy = qlm_block::compose::IdentityPolicy {
    lexical: 1.0,
    introduced: 1.0,
    introduced_beside: 0.0,
    max_candidates: 1,
    max_assignments: 1,
};

const V: usize = 7; // vocabulary; END = 7; outcomes V1 = 8
const V1: usize = V + 1;
const END: u32 = V as u32;

struct Tmp(PathBuf);
impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = writable(&self.0);
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn writable(p: &Path) -> std::io::Result<()> {
    for e in fs::read_dir(p)?.flatten() {
        let q = e.path();
        if q.is_dir() {
            writable(&q)?;
        }
        let mut perm = fs::metadata(&q)?.permissions();
        #[allow(clippy::permissions_set_readonly_false)]
        perm.set_readonly(false);
        fs::set_permissions(&q, perm)?;
    }
    Ok(())
}

fn tmp(tag: &str) -> Tmp {
    let d = std::env::temp_dir().join(format!("qlm-sections-{tag}-{}", std::process::id()));
    let _ = writable(&d);
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    Tmp(d)
}

fn base(t: &Tmp) -> Checkpoint {
    let p = t.0.join("base");
    if p.exists() {
        return Checkpoint::open(&p).unwrap();
    }
    let vocab: Vec<String> = (0..V).map(|i| format!("w{i}")).collect();
    let arrays = BTreeMap::from([("w".to_string(), Array::new(vec![2], vec![0.5, -1.0]))]);
    qlm_format::write(
        &p,
        &arrays,
        &vocab,
        json!({"d": 2, "requires": ["values/1"]}),
        json!({"corpus": "synthetic"}),
        json!({"engine_revision": "base"}),
        "then",
    )
    .unwrap();
    Checkpoint::open(&p).unwrap()
}

fn stream() -> Vec<u32> {
    (0..400u32).map(|i| (i * 7 + i / 3) % V1 as u32).collect()
}

fn exact() -> ExactMemory {
    let c = ExactConfig {
        order: 3,
        discount: 0.75,
        floor: 0.01,
    };
    ExactMemory::build(&stream(), V1, c).unwrap()
}

fn mask(f: impl Fn(usize) -> bool) -> Vec<bool> {
    (0..V1).map(f).collect()
}

fn tables(reverse: bool) -> ReadTables {
    let mut keys: Vec<Vec<i64>> = vec![vec![-1, 2], vec![2, 3], vec![3, 4], vec![5, 1]];
    if reverse {
        keys.reverse();
    }
    let mut t = ReadTables {
        context: 2,
        a: 0.1,
        b: 4.0,
        n_classes: 3,
        post_k: 50.0,
        beta: 0.25,
        ..Default::default()
    };
    for k in keys.iter() {
        let x = (k[1] + 2) as f64;
        t.n.insert(k.clone(), 3.0 * x);
        t.hit.insert(k.clone(), x);
        if k[0] >= 0 {
            t.lam.insert(k.clone(), 0.1 * x);
        }
        let cond = if k[1] % 2 == 0 { None } else { Some(4) };
        t.classes
            .insert((k.clone(), cond), BTreeMap::from([(0, 2.0), (2, x)]));
        t.post.insert(k.clone(), BTreeMap::from([(1, x), (5, 1.0)]));
    }
    t
}

fn slots(reverse: bool) -> SlotSection {
    SlotSection {
        config: SlotConfig {
            slot_of: (0..V1 as u32).map(|w| w % 3).collect(),
            value: mask(|w| w % 2 == 1 && w < V),
            addressable: mask(|w| w == 2 || w == 4),
            recency: 0.5,
            rho: 0.5,
            carry: true,
            consume: false,
        },
        end: END,
        read: SlotRead::Learned(std::sync::Arc::new(tables(reverse).resolve().unwrap())),
    }
}

fn spell() -> SpellSection {
    let vocab = SpellVocab::new(V1, 1, "abc?".chars().collect(), 3).unwrap();
    let words: Vec<(Vec<u16>, f64)> = ["ab", "cab", "a", "bbc", "ca"]
        .iter()
        .map(|w| {
            (
                w.chars().map(|c| vocab.symbol(c).unwrap() as u16).collect(),
                1.0,
            )
        })
        .collect();
    SpellSection {
        ngram: std::sync::Arc::new(CharNgram::count(&words, 3, vocab.n_sym()).unwrap()),
        vocab,
        params: SpellParams {
            lam: 0.9,
            half: 1e9,
            beta: 40.0,
            max_len: 6,
        },
        text: "sentences/1".into(),
        max_words: None,
    }
}

/// A capability library store: one acquired program, r0 = r1 + r2 (its id returned).
fn store() -> (
    qlm_program::capability::Library,
    qlm_program::capability::Id,
) {
    let op = qlm_program::capability::json::operation_from_json(&json!({
        "frame": {"data": 4, "constants": [0, 1]},
        "nodes": [["ADD", 0, 1, 2, 4, 4, [1, 1, 1]]], "operations": [],
        "interface": {"inputs": [1, 2], "output": 0, "memory": "none",
                      "steps": {"base": 6, "per_unit": 4, "max": 16384}}}))
    .unwrap();
    let mut l = qlm_program::capability::Library::new();
    let id = l.insert(&op).unwrap();
    (l, id)
}

/// The capabilities section: the add program, and add(x, 1) promoted from it with its provenance
/// (`qlm_synth::compose`), returned with the promoted id.
fn promoted() -> (ModelLibrary, qlm_program::capability::Id) {
    use qlm_program::template::{Kind, Ref, Template, TemplateStep};
    use qlm_synth::compose::{from_template, json::provenance_json, CallBounds, Case, VerifyPlan};
    let (mut l, add) = store();
    let t = Template {
        steps: vec![TemplateStep {
            kind: Kind::Invoke,
            op: add,
            operands: vec![Ref::Input(0), Ref::Constant(0)],
        }],
    };
    let plan = VerifyPlan {
        cases: (0..6)
            .map(|n: i64| Case {
                inputs: vec![qlm_alu::Value::int(n)],
                output: qlm_alu::Value::int(n + 1),
            })
            .collect(),
        domain: "integers 0..=5".into(),
    };
    let alu = qlm_alu::Alu::new(qlm_alu::Limits::bounded(64, 128));
    let bounds = CallBounds {
        work: 1000,
        store_bits: 1 << 12,
    };
    let mut meter = qlm_synth::budget::Meter::new(u64::MAX, 1 << 20);
    let constants = [qlm_alu::Value::int(1)];
    let p = from_template(&t, &constants, &mut l, &plan, &alu, bounds, &mut meter).unwrap();
    let records = BTreeMap::from([(p.id, provenance_json(&p.provenance))]);
    let lib = ModelLibrary::new(l)
        .unwrap()
        .with_provenance(records)
        .unwrap();
    (lib, p.id)
}

fn library() -> ModelLibrary {
    promoted().0
}

/// One contract, for the library's add over two integers in 0..=9 (the execution_contracts section).
fn contracts() -> qlm_block::execution_contracts::ExecutionContracts {
    let add = store().1;
    let c = json!({"format": "execution-contract/1", "program": add.to_string(),
        "inputs": [{"type": "integer", "min": "0", "max": "9"}, {"type": "integer", "min": "0", "max": "9"}],
        "outputs": ["integer"],
        "limits": {"total_steps": "4096", "result_bits": "64", "work_bits": "256", "store_bits": "4096"},
        "calls": {}});
    let id = qlm_program::contract::json::contract(&c, 64)
        .unwrap()
        .id()
        .to_string();
    let v = json!({"version": 1, "policy": "execution-qualification/1", "top": {add.to_string(): id.clone()},
        "contracts": {id: c}, "evidence": {}});
    qlm_block::execution_contracts::ExecutionContracts::from_json(&v, &library()).unwrap()
}

/// A fitted capability address over the promoted capability (the capability_address section).
fn address() -> capability_address::CapabilityAddress {
    let records = vec![capability_address::CapabilityRecord {
        features: vec!["n:1".into()],
        capability: promoted().1,
    }];
    capability_address::fit_capability_address(&records, 0.5, &["inputs.count".to_string()])
        .unwrap()
}

fn read_templates() -> sections::ReadTemplates {
    let templates: Value =
        serde_json::from_str(include_str!("fixtures/read_scorer/templates.json")).unwrap();
    sections::ReadTemplates::from_json(&json!({
        "params": {"theta": "theta", "dense": "w", "word_classes": "classes", "word_vectors": "e"},
        "templates": templates,
    }))
    .unwrap()
}

/// A small evidence read placed after the mask terms (one bucket, one fade, a state of two columns).
fn step() -> sections::StepSection {
    use qlm_block::evidence_read::{EvidenceParams, Trust};
    use qlm_block::state_read::StateSpec;
    let (v, d, s) = (V1, 1, 2);
    let seq =
        |n: usize, k: f64| -> Vec<f64> { (0..n).map(|i| k * (i as f64 + 1.0) / 8.0).collect() };
    sections::StepSection {
        name: "read".into(),
        after: sections::StepPlace::Stage(St::MaskTerms),
        reads: Vec::new(),
        from: "prediction/below".into(),
        to: "prediction/read".into(),
        read: sections::StepRead::Evidence(std::sync::Arc::new(EvidenceParams {
            words: v,
            d,
            vectors: seq(v * d, 1.0),
            bias: seq(v, -0.5),
            rec: seq(1, 0.25),
            rec_word: seq(d, 2.0),
            word_free: seq(v, 0.125),
            count: seq(1, -1.0),
            gate: seq(s, 0.5),
            state_word: seq(s * d, -0.25),
            match1: seq(1, 3.0),
            match1_word: seq(d, 1.5),
            match2: seq(1, -2.0),
            context: seq(d * d, 0.75),
            topic: seq(d * d, -0.375),
            topic_scale: vec![1.5; d],
            fades: vec![0.5],
            scale: 0.1,
            floor: Some(-700.0),
            state_scale: vec![2.0; s],
            edges: vec![],
            window: 4,
            end: END,
            cleared: vec![1],
            trust: vec![
                (qlm_block::state::Mode::Observed, Trust::zero(1)),
                (
                    qlm_block::state::Mode::Statistical,
                    Trust {
                        recency: vec![0.5],
                        ..Trust::zero(1)
                    },
                ),
            ],
            state: StateSpec {
                leading: "block.x".into(),
                groups: vec![],
                scale: vec![],
                single: false,
            },
        })),
    }
}

fn all(reverse: bool) -> Sections {
    Sections {
        graph_calls: None,
        clauses: None,
        selected: None,
        occurrences: None,
        steps: vec![step()],
        exact: Some(std::sync::Arc::new(exact())),
        mixture: Some(Mixture {
            exact: Some(ExactMix::Linear {
                floor: 1e-30,
                gate: Gate {
                    bias: -1.0,
                    coef: vec![0.5, -0.25],
                },
                features: vec![GateFeature::LogTotal(2), GateFeature::LogTypes(1)],
            }),
            mask_terms: vec![MaskTerm {
                mask: mask(|w| w == 3 || w == 5),
                g_unseen: -1.77,
                g_seen: 0.119,
                after_end: Some(END),
            }],
        }),
        slots: Some(slots(reverse)),
        spell: Some(spell()),
        numeric: Some(numeric()),
        execution_contracts: Some(contracts()),
        read_policy: Some(ReadPolicySection {
            name: "test/1".into(),
            description: json!({"features": ["op", "op x word"], "dims": 3}),
            params: vec![
                ("theta".into(), Array::new(vec![3], vec![0.5, -1.25, 2.0])),
                (
                    "w".into(),
                    Array::new(vec![2, 2], vec![1.0, 0.0, -0.5, 0.25]),
                ),
            ],
        }),
        read_templates: Some(read_templates()),
        capabilities: Some(library()),
        capability_address: Some(address()),
        composition: vec![
            St::ExactMemory,
            St::MaskTerms,
            St::Slots,
            St::Spell,
            St::NumericRead,
        ],
        exact_prefix: vec![END],
        slot_rules: Some(compose::SlotRulesConfig {
            max_versions: 4,
            identity: IDENTITY,
            topic: true,
            pronouns: vec![2, 6],
            label: Some(4),
            question: Some(5),
        }),
    }
}

/// A numeric read with counted gates (one key naming a word outside the vocabulary), the
/// Boolean read's comparison and answer table.
fn numeric() -> NumericSection {
    let vocab: Vec<String> = (0..V).map(|i| format!("w{i}")).collect();
    let p = GateParams {
        a: 0.1,
        b: 20.0,
        s: 2.0,
        width: 3,
        coarse_len: 2,
        min_lam: 0.1,
    };
    let entries = vec![
        (vec![Some("w1"), Some("w2"), None], 10, 4),
        (vec![Some("w1"), Some("w2"), Some("is")], 6, 1),
        (vec![Some("w3"), None, Some("w0")], 3, 3),
    ];
    let gate = CountedGate::from_counts(&vocab, entries, p).unwrap();
    let cfg = compose::NumericReadConfig::from_json(&json!({
        "kind": "numeric_read", "ops": ["ADD", "SUB"], "depth": 2, "beam": 20,
        "max_abs": "1000000000", "bound_from": 2, "result_bits": 4096, "work_bits": 65536,
        "said_max_abs": "1000000000", "said_max_places": 0, "min_lam": "0.1", "post_n": "8716.0",
        "sign": "-", "prefixes": ["$"], "group_sep": ",", "group_len": 3, "decimal_sep": ".",
        "question_delimiters": [".", "?"], "question_mark": "?",
        "value_key": {"question_words": 2, "empty_as_none": false},
        "bool_key": {"question_words": 1, "empty_as_none": true}, "end_word": "\n"}))
    .unwrap();
    let mut lexicon = QuantityLexicon {
        max_chars: 400,
        prefixes: vec!["$".into()],
        sentence_end: [".", "?"].map(String::from).into(),
        question_end: ["?".to_string()].into(),
        not_in_question: ["half".to_string()].into(),
        frame_labels: ["question".to_string()].into(),
        label_sep: ":".into(),
        frame_window: 200,
        ..Default::default()
    };
    lexicon
        .number_words
        .insert("two".into(), "2".parse().unwrap());
    lexicon
        .scale_after
        .insert("%".into(), "1/100".parse().unwrap());
    let table = std::collections::HashMap::from([
        (
            QuestionStatus::Match,
            std::collections::HashMap::from([("yes".to_string(), 9.0), ("no".to_string(), 1.0)]),
        ),
        (
            QuestionStatus::Unknown,
            std::collections::HashMap::from([("no".to_string(), 2.0)]),
        ),
    ]);
    NumericSection {
        config: cfg,
        data: compose::NumericData {
            address: None,
            lexicon: Arc::new(lexicon),
            end_prior: qlm_block::compose::EndPrior::new(gate.params().a, gate.params().b).unwrap(),
            value_gate: Arc::new(gate.clone()),
            boolean: Some(compose::BooleanData {
                gate: Arc::new(gate),
                comparison: Arc::new(
                    Comparison::new(
                        (0..V1 * 2).map(|i| (i as f64 * 0.3).cos()).collect(),
                        2,
                        true,
                        mask(|w| w % 2 == 0),
                        0.4,
                    )
                    .unwrap(),
                ),
                table: Arc::new(AnswerTable::new(table, 0.5).unwrap()),
            }),
        },
    }
}

fn provenance(s: &Sections) -> BTreeMap<String, Value> {
    let mut names = vec!["composition"];
    for (n, present) in [
        ("exact_memory", s.exact.is_some()),
        ("mixture", s.mixture.is_some()),
        ("slots", s.slots.is_some()),
        ("spell", s.spell.is_some()),
        ("numeric_read", s.numeric.is_some()),
        ("read_policy", s.read_policy.is_some()),
        ("read_templates", s.read_templates.is_some()),
        ("capabilities", s.capabilities.is_some()),
        ("execution_contracts", s.execution_contracts.is_some()),
        ("capability_address", s.capability_address.is_some()),
        ("steps", !s.steps.is_empty()),
    ] {
        if present {
            names.push(n);
        }
    }
    names
        .into_iter()
        .map(|n| {
            (
                n.to_string(),
                json!({"writer": "tests/sections.rs", "sources": [{"path": "synthetic", "sha256": "0"}]}),
            )
        })
        .collect()
}

fn write_all(t: &Tmp, name: &str, s: &Sections, created: &str) -> (PathBuf, String) {
    let b = base(t);
    let out = t.0.join(name);
    let mut prov = provenance(s);
    if s.composition.is_empty() {
        prov.remove("composition");
    }
    let id = sections::write(&b, &out, s, &prov, &[], EntryPoint::PythonBinding, created).unwrap();
    (out, id)
}

fn lp(pos: usize) -> Vec<f64> {
    let raw: Vec<f64> = (0..V1)
        .map(|j| (0.37 * j as f64 + 0.3 * pos as f64).sin())
        .collect();
    let lz = qlm_block::maths::logsumexp(&raw);
    raw.iter().map(|x| x - lz).collect()
}

#[test]
fn every_section_round_trips_with_identical_tables_and_distributions() {
    let t = tmp("round");
    let want = all(false);
    let (p, id) = write_all(&t, "ck", &want, "now");
    let ck = Checkpoint::open(&p).unwrap();
    assert_eq!(ck.id, id);
    assert_eq!(ck.format_version(), 2);
    let got = Sections::from_checkpoint(&ck).unwrap();
    assert_eq!(got, want);
    // the base's content is kept, requirements added, provenance recorded
    assert_eq!(ck.config("d"), Some(&json!(2)));
    let req = ck.requires().unwrap();
    assert_eq!(req[0], "values/1");
    for (_, f) in FEATURES {
        // The native readers require format 3. Graph calls require an exclusive
        // library and their own source receipt (see tests/graph_calls.rs).
        let separate = [
            "graph-calls/1",
            qlm_block::occurrence::FEATURE,
            qlm_block::clause_read::FEATURE,
            qlm_block::selected_read::FEATURE,
        ];
        assert_eq!(req.iter().any(|r| r == f), !separate.contains(f), "{f}");
    }
    assert_eq!(ck.provenance()["engine_revision"], "base");
    assert_eq!(ck.provenance()["sections_base"], base(&t).id);
    let p = Sections::provenance(&ck, "spell").unwrap();
    assert_eq!(p["writer"], "tests/sections.rs");
    assert!(p["engine_revision"].is_string());
    // identical distributions, from the read tables
    let (a, b) = (want.exact.as_ref().unwrap(), got.exact.as_ref().unwrap());
    let mix = want.mixture.as_ref().unwrap().exact.clone().unwrap();
    for h in [vec![], vec![3], vec![1, 2], vec![6, 0, 5], vec![7, 7, 7, 7]] {
        let (pa, pb) = (a.dist(&h).unwrap(), b.dist(&h).unwrap());
        assert_eq!(pa, pb);
        assert_eq!(
            mix.apply(&lp(h.len()), a, &h).unwrap(),
            mix.apply(&lp(h.len()), b, &h).unwrap()
        );
    }
    // Isolate the real composition stage. Exercise both the declared
    // section and its deserialised copy against frozen main distributions.
    use sha2::{Digest, Sha256};
    let m = Arc::new(bench_data::model(
        bench_data::Sizes {
            v: V,
            ..bench_data::Sizes::SMALL
        },
        false,
        21,
    ));
    let vocab = (0..V).map(|i| format!("w{i}")).collect::<Vec<_>>();
    let slot_rows = |section: SlotSection, rules: Option<compose::SlotRulesConfig>| {
        let c = compose::Composition::from_sections(
            Sections {
                slots: Some(section),
                slot_rules: rules,
                composition: vec![St::Slots],
                ..Default::default()
            },
            &vocab,
        )
        .unwrap();
        let mut s = c.session(m.clone(), Policy::Threshold, 100).unwrap();
        let mut hash = Sha256::new();
        for tok in [4u32, 3, 1, END, 4, 3, 5, END, 4, 1, END, 2, 5, 3] {
            for p in s.next_log_probs().unwrap() {
                hash.update(p.to_le_bytes());
            }
            s.push_unscored(tok).unwrap();
        }
        assert!(!s.slot_entries().unwrap().unwrap().is_empty());
        format!("{:x}", hash.finalize())
    };
    let original = slot_rows(want.slots.unwrap(), want.slot_rules);
    assert_eq!(original, slot_rows(got.slots.unwrap(), got.slot_rules));
    assert_eq!(
        original,
        "421f2c2cd547d654c5d14ac865513aacbb19e8bd40d53f9657f2c290f1d28582"
    );
    // a policy description holds no reals
    let mut real = all(false);
    real.read_policy.as_mut().unwrap().description = json!({"x": 0.5});
    let e = sections::write(
        &base(&t),
        t.0.join("real"),
        &real,
        &provenance(&real),
        &[],
        EntryPoint::PythonBinding,
        "now",
    )
    .unwrap_err()
    .to_string();
    assert!(e.contains("holds a real"), "{e}");
    let (pa, pb) = (want.spell.unwrap(), got.spell.unwrap());
    for pre in [&[][..], &[0], &[2, 0], &[1, 1, 2]] {
        assert_eq!(pa.ngram.cond(pre), pb.ngram.cond(pre));
    }
}

#[test]
fn the_id_depends_on_content_only() {
    let t = tmp("id");
    let (_, a) = write_all(&t, "a", &all(false), "now");
    let (_, b) = write_all(&t, "b", &all(false), "later");
    let (_, c) = write_all(&t, "c", &all(true), "now");
    assert_eq!(a, b, "creation time is not content");
    assert_eq!(a, c, "table insertion order is not content");
    let mut d = all(false);
    d.slots.as_mut().unwrap().config.recency = 0.25;
    let (_, e) = write_all(&t, "d", &d, "now");
    assert_ne!(a, e);
}

#[test]
fn the_dependency_manifest_is_part_of_the_id() {
    let t = tmp("deps");
    let b = base(&t);
    let s = Sections {
        slots: Some(slots(false)),
        composition: vec![St::Slots],
        ..Default::default()
    };
    let prov = provenance(&s);
    let dep = |path: &str, c: char| Dependency {
        path: path.into(),
        sha256: std::iter::repeat_n(c, 64).collect(),
    };
    let w = |n: &str, d: &[Dependency]| {
        let out = t.0.join(n);
        sections::write(&b, &out, &s, &prov, d, EntryPoint::PythonBinding, "now")
            .map(|id| (out, id))
    };
    let (pa, a) = w("a", &[dep("x", 'a'), dep("y", 'b')]).unwrap();
    let (_, bb) = w("b", &[dep("y", 'b'), dep("x", 'a')]).unwrap();
    let (_, c) = w("c", &[dep("x", 'a'), dep("y", 'c')]).unwrap();
    let (pe, e) = w("e", &[]).unwrap();
    assert_eq!(a, bb, "order of the manifest does not matter");
    assert_ne!(a, c, "a changed dependency changes the id");
    assert_ne!(a, e);
    assert_eq!(
        Checkpoint::open(&pa).unwrap().provenance()["dependencies"],
        json!([{"path": "x", "sha256": "a".repeat(64)}, {"path": "y", "sha256": "b".repeat(64)}])
    );
    assert!(Checkpoint::open(&pe)
        .unwrap()
        .provenance()
        .get("dependencies")
        .is_none());
    for (d, want) in [
        (vec![dep("x", 'a'), dep("x", 'b')], "repeated"),
        (vec![dep("", 'a')], "empty"),
        (vec![dep("x", 'A')], "hex"),
        (
            vec![Dependency {
                path: "x".into(),
                sha256: "ab".into(),
            }],
            "hex",
        ),
    ] {
        let e = w("bad", &d).unwrap_err().to_string();
        assert!(e.contains(want), "{want}: {e}");
    }
}

#[test]
fn checkpoints_without_sections_are_unchanged() {
    let t = tmp("compat");
    let b = base(&t);
    assert_eq!(b.format_version(), 1);
    assert!(Sections::from_checkpoint(&b).unwrap().is_empty());
    assert!(sections::write(
        &b,
        t.0.join("x"),
        &Sections::default(),
        &BTreeMap::new(),
        &[],
        EntryPoint::PythonBinding,
        "now"
    )
    .is_err());
    // the engine knows every section feature (Model::from_checkpoint then refuses the composition ones)
    for (_, f) in FEATURES {
        assert!(qlm_block::model::SUPPORTED.contains(f), "{f}");
    }
}

#[test]
fn an_engine_without_a_section_refuses_it() {
    let t = tmp("older");
    let s = Sections {
        slots: Some(slots(false)),
        composition: vec![St::Slots],
        ..Default::default()
    };
    let (p, _) = write_all(&t, "ck", &s, "now");
    let ck = Checkpoint::open(&p).unwrap();
    // an engine that knows values/1 only (the base's requirement) refuses slots/1
    let e = ck.check_requires(&["values/1"]).unwrap_err().to_string();
    assert!(e.contains("slots/1") && e.contains("composition/1"), "{e}");
    assert!(ck.check_requires(qlm_block::model::SUPPORTED).is_ok());
}

/// Rewrite a manifest and its id (as a writer that made the change would).
fn edit(ck: &Path, f: impl FnOnce(&mut serde_json::Map<String, Value>)) {
    writable(ck).unwrap();
    let mp = ck.join("manifest.json");
    let mut m: Value = serde_json::from_slice(&fs::read(&mp).unwrap()).unwrap();
    let o = m.as_object_mut().unwrap();
    f(o);
    let mut body = o.clone();
    body.remove("checkpoint_id");
    body.remove("created");
    let id = qlm_format::sha256_hex(
        qlm_format::canonical(&Value::Object(body))
            .unwrap()
            .as_bytes(),
    );
    o.insert("checkpoint_id".into(), id.into());
    fs::write(&mp, serde_json::to_string_pretty(&m).unwrap()).unwrap();
}

/// Replace an array file (and its manifest entry).
fn replace(ck: &Path, name: &str, bytes: Vec<u8>, dtype: &str) {
    writable(ck).unwrap();
    fs::write(ck.join(format!("arrays/{name}.npy")), &bytes).unwrap();
    let sha = qlm_format::sha256_hex(&bytes);
    edit(ck, |m| {
        m["arrays"][name]["sha256"] = sha.into();
        m["arrays"][name]["dtype"] = dtype.into();
    });
}

fn refused(ck: &Path, want: &str) {
    let c = Checkpoint::open(ck).unwrap();
    let e = Sections::from_checkpoint(&c).expect_err(want).to_string();
    assert!(e.contains(want), "{want}: {e}");
}

#[test]
fn malformed_sections_are_refused() {
    type Edit = Box<dyn Fn(&mut serde_json::Map<String, Value>)>;
    let drop_req = |f: &'static str| -> Edit {
        Box::new(move |m| {
            let r = m["config"]["requires"].as_array_mut().unwrap();
            r.retain(|x| x != f);
        })
    };
    let cases: Vec<(&str, Edit, &str)> = vec![
        (
            "no_end",
            Box::new(|m| {
                m["config"]["numeric_read"]
                    .as_object_mut()
                    .unwrap()
                    .remove("end_prior");
            }),
            "lacks end_prior",
        ),
        (
            "extra_end",
            Box::new(|m| m["config"]["numeric_read"]["end_prior"]["new"] = json!(0)),
            "unknown field",
        ),
        (
            "null_end",
            Box::new(|m| m["config"]["numeric_read"]["end_prior"] = Value::Null),
            "must be an object",
        ),
        (
            "nan_end",
            Box::new(|m| m["config"]["numeric_read"]["end_prior"]["a"] = json!("NaN")),
            "END needs",
        ),
        (
            "two_gates",
            Box::new(|m| {
                m["config"]["requires"]
                    .as_array_mut()
                    .unwrap()
                    .push(json!("numeric-read/1"))
            }),
            "numeric-read/1 requires",
        ),
        (
            "wrong_gate",
            Box::new(|m| m["config"]["numeric_read"]["version"] = json!(1)),
            "requires version 2",
        ),
        ("nofeature", drop_req("slots/1"), "without slots/1"),
        (
            "nosection",
            Box::new(|m| {
                m["config"].as_object_mut().unwrap().remove("spell");
            }),
            "no config.spell",
        ),
        (
            "version",
            Box::new(|m| m["config"]["slots"]["version"] = 2.into()),
            "config.slots.version must be 1",
        ),
        (
            "field",
            Box::new(|m| m["config"]["exact_memory"]["smoothing"] = "x".into()),
            "unknown field \"smoothing\"",
        ),
        (
            "vocab",
            Box::new(|m| m["config"]["slots"]["vocab"] = 9.into()),
            "the checkpoint has 8 outcomes",
        ),
        (
            "real",
            Box::new(|m| m["config"]["spell"]["lam"] = "much".into()),
            "is not a number",
        ),
        (
            "stage",
            Box::new(|m| {
                m["config"]["composition"]["stages"] =
                    json!(["exact_memory", "mask_terms", "spell", "numeric_read"])
            }),
            "\"slots\" 0 time(s)",
        ),
        (
            "outer",
            Box::new(|m| {
                m["config"]["composition"]["stages"] = json!([
                    "spell",
                    "exact_memory",
                    "mask_terms",
                    "slots",
                    "numeric_read"
                ])
            }),
            "outermost",
        ),
        (
            "keybits",
            Box::new(|m| m["config"]["exact_memory"]["key_bits"] = 14.into()),
            "packs 3 bits",
        ),
        (
            "above",
            Box::new(|m| {
                m["config"]["composition"]["stages"] = json!([
                    "exact_memory",
                    "mask_terms",
                    "slots",
                    "numeric_read",
                    "spell"
                ])
            }),
            "outermost",
        ),
        (
            "prefix",
            Box::new(|m| m["config"]["composition"]["exact_prefix"] = json!([8])),
            "not a token id below 8",
        ),
        (
            "rules",
            Box::new(|m| m["config"]["composition"]["slot_rules"]["label"] = 5.into()),
            "label and question tokens must differ",
        ),
        (
            "rulefield",
            Box::new(|m| m["config"]["composition"]["slot_rules"]["names"] = json!([])),
            "unknown field \"names\"",
        ),
        (
            "gatepool",
            Box::new(|m| m["config"]["numeric_read"]["value_gate"]["pool_extra"] = json!([])),
            "outside the pool",
        ),
        (
            "status",
            Box::new(|m| {
                m["config"]["numeric_read"]["boolean"]["answers"]["statuses"] =
                    json!(["match", "maybe"])
            }),
            "unknown status",
        ),
        (
            "readcfg",
            Box::new(|m| m["config"]["numeric_read"]["read"]["ops"] = json!(["ADD", "POW?"])),
            "config.numeric_read.read",
        ),
        (
            "policyshape",
            Box::new(|m| m["config"]["read_policy"]["params"][0]["shape"] = json!([4])),
            "read_policy_theta",
        ),
        (
            "feature",
            Box::new(|m| {
                m["config"]["mixture"]["exact"]["features"] = json!(["log_total:2", "entropy:1"])
            }),
            "log_total:L or log_types:L",
        ),
    ];
    // the capabilities section's provenance and the capability address
    let first_record = |m: &mut serde_json::Map<String, Value>| -> String {
        let p = m["config"]["capabilities"]["provenance"]
            .as_object()
            .unwrap();
        p.keys().next().unwrap().clone()
    };
    let more: Vec<(&str, Edit, &str)> = vec![
        (
            "provfrom",
            Box::new(move |m| {
                let id = first_record(m);
                m["config"]["capabilities"]["provenance"][&id]["composed_from"] =
                    json!(["ab".repeat(32)]);
            }),
            "not one of its dependencies",
        ),
        (
            "provid",
            Box::new(move |m| {
                let id = first_record(m);
                let r = m["config"]["capabilities"]["provenance"][&id].clone();
                m["config"]["capabilities"]["provenance"]["cd".repeat(32)] = r;
            }),
            "not in the library",
        ),
        (
            "provfield",
            Box::new(move |m| {
                let id = first_record(m);
                m["config"]["capabilities"]["provenance"][&id]
                    .as_object_mut()
                    .unwrap()
                    .remove("constants");
            }),
            "missing field \"constants\"",
        ),
        (
            "provempty",
            Box::new(|m| m["config"]["capabilities"]["provenance"] = json!({})),
            "a non-empty object",
        ),
        (
            "addrid",
            Box::new(|m| {
                m["config"]["capability_address"]["address"]
                    .as_object_mut()
                    .unwrap()
                    .remove("id");
            }),
            "the content id is required",
        ),
        (
            "addrtamper",
            Box::new(|m| m["config"]["capability_address"]["address"]["smoothing"] = "0.25".into()),
            "not the table's content id",
        ),
        (
            "addrversion",
            Box::new(|m| m["config"]["capability_address"]["version"] = 2.into()),
            "config.capability_address.version must be 1",
        ),
        (
            "addrfeature",
            drop_req("capability-address/1"),
            "without capability-address/1",
        ),
    ];
    let t = tmp("bad");
    for (tag, f, want) in cases.into_iter().chain(more) {
        let (p, _) = write_all(&t, tag, &all(false), "now");
        edit(&p, f);
        refused(&p, want);
    }
    // array content: a mask holding 2, a float array where an integer array is expected
    let (p, _) = write_all(&t, "mask", &all(false), "now");
    let m = qlm_format::IntArray::vector(qlm_format::IntData::U1(
        (0..V1).map(|w| (w == 3) as u8 * 2).collect(),
    ));
    replace(&p, "mixture_mask_0", qlm_format::npy_bytes_int(&m), "|u1");
    refused(&p, "a mask holds 0 or 1");
    let (p, _) = write_all(&t, "dtype", &all(false), "now");
    let f = Array::new(vec![V1], vec![0.0; V1]);
    replace(&p, "slots_slot_of", qlm_format::npy_bytes(&f), "<f8");
    refused(&p, "no integer array \"slots_slot_of\"");
}

#[test]
fn writes_need_provenance_and_a_fresh_base() {
    let t = tmp("write");
    let b = base(&t);
    let s = all(false);
    let mut prov = provenance(&s);
    prov.remove("slots");
    let e = sections::write(
        &b,
        t.0.join("a"),
        &s,
        &prov,
        &[],
        EntryPoint::PythonBinding,
        "now",
    )
    .unwrap_err();
    assert!(
        e.to_string().contains("no provenance for section slots"),
        "{e}"
    );
    let mut prov = provenance(&s);
    prov.insert("slots".into(), json!({"writer": "x"}));
    assert!(sections::write(
        &b,
        t.0.join("b"),
        &s,
        &prov,
        &[],
        EntryPoint::PythonBinding,
        "now"
    )
    .is_err());
    let mut prov = provenance(&s);
    prov.insert("other".into(), json!({"writer": "x", "sources": []}));
    assert!(sections::write(
        &b,
        t.0.join("c"),
        &s,
        &prov,
        &[],
        EntryPoint::PythonBinding,
        "now"
    )
    .is_err());
    // sections on a checkpoint that has them already
    let (p, _) = write_all(&t, "d", &s, "now");
    let ck = Checkpoint::open(&p).unwrap();
    let e = sections::write(
        &ck,
        t.0.join("e"),
        &s,
        &provenance(&s),
        &[],
        EntryPoint::PythonBinding,
        "now",
    )
    .unwrap_err();
    assert!(e.to_string().contains("already has"), "{e}");
    // inconsistent sections: an exact memory without its composition
    let mut s2 = all(false);
    s2.mixture.as_mut().unwrap().exact = None;
    assert!(sections::write(
        &b,
        t.0.join("f"),
        &s2,
        &provenance(&s2),
        &[],
        EntryPoint::PythonBinding,
        "now"
    )
    .is_err());
    // a section over another vocabulary
    let mut c = slots(false);
    c.config.slot_of.push(0);
    c.config.value.push(false);
    c.config.addressable.push(false);
    let s3 = Sections {
        slots: Some(c),
        composition: vec![St::Slots],
        ..Default::default()
    };
    let e = sections::write(
        &b,
        t.0.join("g"),
        &s3,
        &provenance(&s3),
        &[],
        EntryPoint::PythonBinding,
        "now",
    )
    .unwrap_err();
    assert!(e.to_string().contains("outcomes"), "{e}");
    // a capability address without the library, or naming a capability the library does not hold
    let s4 = Sections {
        capability_address: Some(address()),
        ..Default::default()
    };
    let e = sections::write(
        &b,
        t.0.join("h"),
        &s4,
        &provenance(&s4),
        &[],
        EntryPoint::PythonBinding,
        "now",
    )
    .unwrap_err();
    assert!(
        e.to_string().contains("without the capabilities section"),
        "{e}"
    );
    let s5 = Sections {
        capabilities: Some(ModelLibrary::new(store().0).unwrap()),
        ..s4
    };
    let e = sections::write(
        &b,
        t.0.join("i"),
        &s5,
        &provenance(&s5),
        &[],
        EntryPoint::PythonBinding,
        "now",
    )
    .unwrap_err();
    assert!(
        e.to_string().contains("not in the capabilities section"),
        "{e}"
    );
}

#[test]
fn promotion_provenance_and_the_capability_address_survive_save_and_load() {
    let t = tmp("capprov");
    let (lib, id) = promoted();
    let s = Sections {
        capabilities: Some(lib.clone()),
        capability_address: Some(address()),
        ..Default::default()
    };
    let (p, _) = write_all(&t, "ck", &s, "now");
    let ck = Checkpoint::open(&p).unwrap();
    let got = Sections::from_checkpoint(&ck).unwrap();
    let l = got.capabilities.as_ref().unwrap();
    assert_eq!(l.provenance(id), lib.provenance(id));
    let rec = l.provenance(id).unwrap();
    assert_eq!(rec["mode"], "acquired");
    assert_eq!(rec["composed_from"], json!([store().1.to_string()]));
    assert!(rec["template"].is_string() && rec["constants"].is_string());
    assert_eq!(rec["verification"]["cases"], 6);
    // provenance sits outside the capabilities map: the capabilities' content ids are unchanged
    let plain = ModelLibrary::new(lib.library().clone()).unwrap();
    assert_eq!(
        ck.config("capabilities").unwrap()["capabilities"],
        qlm_program::capability::json::capabilities_json(plain.library()).unwrap()
    );
    let a = got.capability_address.as_ref().unwrap();
    assert_eq!(a, &address());
    assert_eq!(a.content_id(), address().content_id());
    // a library without provenance writes the section exactly as before (no "provenance" field)
    let s = Sections {
        capabilities: Some(plain),
        ..Default::default()
    };
    let (p, _) = write_all(&t, "plain", &s, "now");
    let ck = Checkpoint::open(&p).unwrap();
    let c = ck.config("capabilities").unwrap().as_object().unwrap();
    assert_eq!(c.keys().collect::<Vec<_>>(), ["capabilities", "version"]);
    let got = Sections::from_checkpoint(&ck).unwrap();
    assert!(got.capabilities.unwrap().provenances().is_empty());
    assert!(got.capability_address.is_none());
}

#[test]
fn mixture_terms_contracts() {
    let m = MaskTerm {
        mask: mask(|w| w == 3),
        g_unseen: -1.0,
        g_seen: 2.0,
        after_end: Some(END),
    };
    let l = lp(0);
    let mut seen = vec![false; V1];
    assert_eq!(m.apply(&l, &seen).unwrap(), l, "off before the first end");
    seen[END as usize] = true;
    let a = m.apply(&l, &seen).unwrap();
    seen[3] = true;
    let b = m.apply(&l, &seen).unwrap();
    let z = |x: &[f64]| x.iter().map(|v| v.exp()).sum::<f64>();
    assert!((z(&a) - 1.0).abs() < 1e-12 && (z(&b) - 1.0).abs() < 1e-12);
    assert!((a[3] - a[0] - (l[3] - l[0] - 1.0)).abs() < 1e-12);
    assert!((b[3] - b[0] - (l[3] - l[0] + 2.0)).abs() < 1e-12);
    assert!(m.apply(&l[1..], &seen).is_err());
    let mem = exact();
    let g = GateFeature::LogTotal(2).value(&mem.evidence(&[1, 2]));
    let ev = mem.evidence(&[1, 2]);
    let tot = ev.iter().find(|e| e.length == 2).map_or(0, |e| e.total);
    assert_eq!(g, (tot as f64).ln_1p());
    let bad = ExactMix::Linear {
        floor: 1e-30,
        gate: Gate {
            bias: 0.0,
            coef: vec![1.0],
        },
        features: vec![],
    };
    assert!(bad.check().is_err());
}

#[test]
fn read_templates_need_their_policy_and_its_parameters() {
    let mut s = all(false);
    s.read_policy = None;
    let e = s.check().unwrap_err().to_string();
    assert!(e.contains("read templates without"), "{e}");
    // misspelt facts and fields are refused, not ignored
    let mut j = read_templates().to_json().unwrap();
    j["params"]["thetas"] = "theta".into();
    assert!(sections::ReadTemplates::from_json(&j).is_err());

    let t = read_templates();
    let vocab = ["pens".to_string(), "books".to_string()];
    let scorer = |edit: &dyn Fn(&mut ReadPolicySection)| {
        let table = |r: usize, c: usize| Array::new(vec![r, c], vec![0.5; r * c]);
        let mut p = ReadPolicySection {
            name: "test/1".into(),
            description: json!({}),
            params: vec![
                (
                    "theta".into(),
                    Array::new(vec![1 << 20], vec![0.0; 1 << 20]),
                ),
                ("w".into(), table(t.templates.dense.len(), 3)),
                ("classes".into(), Array::new(vec![2], vec![4.0, 0.0])),
                ("e".into(), table(2, 3)),
            ],
        };
        edit(&mut p);
        t.scorer(&p, &vocab, []).map(|_| ())
    };
    scorer(&|_| ()).unwrap();
    type Edit = Box<dyn Fn(&mut ReadPolicySection)>;
    let cases: Vec<(&str, Edit)> = vec![
        ("no parameter \"e\"", Box::new(|p| drop(p.params.pop()))),
        ("not a class", Box::new(|p| p.params[2].1.data[0] = 0.5)),
        ("not a table", Box::new(|p| p.params[1].1.shape = vec![36])),
        (
            "wide",
            Box::new(|p| p.params[3].1 = Array::new(vec![3, 2], vec![0.5; 6])),
        ),
        ("rows for", Box::new(|p| p.params[1].1.shape[0] += 1)),
        ("theta holds", Box::new(|p| p.params[0].1.data.truncate(1))),
    ];
    for (want, edit) in cases {
        let e = scorer(&*edit).unwrap_err();
        assert!(e.contains(want), "{want}: {e}");
    }
}

fn entries(ck: &Checkpoint) -> BTreeMap<String, Value> {
    let a = ck.manifest["arrays"].as_object().unwrap();
    a.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
}

fn given(names: &[&str]) -> BTreeMap<String, Value> {
    let p = json!({"writer": "tests/sections.rs", "sources": []});
    names.iter().map(|n| (n.to_string(), p.clone())).collect()
}

#[test]
fn a_copy_with_sections_replaced_keeps_everything_else() {
    let t = tmp("replace");
    let mut first = all(false);
    first.read_templates = None;
    let (p, pid) = write_all(&t, "parent", &first, "now");
    let parent = Checkpoint::open(&p).unwrap();
    // one section added, one replaced by a smaller one of another shape
    let mut policy = first.read_policy.clone().unwrap();
    policy.params = vec![("theta".into(), Array::new(vec![2], vec![1.0, 2.0]))];
    let new = Sections {
        read_policy: Some(policy),
        read_templates: Some(read_templates()),
        ..Default::default()
    };
    let out = t.0.join("copy");
    let mut prov = given(&["read_policy", "read_templates"]);
    prov.insert("spell".into(), json!({"audit": {"fitted": "no"}}));
    let id = sections::replace(
        &parent,
        &out,
        &new,
        &prov,
        Some("a label"),
        EntryPoint::PythonBinding,
        "now",
    )
    .unwrap();
    let ck = Checkpoint::open(&out).unwrap();
    assert!(ck.id == id && id != pid);
    for written in [&parent, &ck] {
        let by = EntryPoint::PythonBinding.name();
        assert_eq!(written.provenance()["entry_point"], by);
    }
    let want = Sections {
        read_policy: new.read_policy.clone(),
        read_templates: new.read_templates.clone(),
        ..first
    };
    assert_eq!(Sections::from_checkpoint(&ck).unwrap(), want);
    // every other array has the parent's hash; the replaced section's are gone
    let (a, mut b) = (entries(&parent), entries(&ck));
    assert!(a.contains_key("read_policy_w") && !b.contains_key("read_policy_w"));
    assert_ne!(
        a["read_policy_theta"],
        b.remove("read_policy_theta").unwrap()
    );
    let kept: BTreeMap<_, _> = (a.into_iter())
        .filter(|(k, _)| !k.starts_with("read_policy_"))
        .collect();
    assert_eq!(kept, b);
    for (k, v) in parent.manifest["config"].as_object().unwrap() {
        if k != "requires" && k != "read_policy" {
            assert_eq!(ck.config(k), Some(v), "{k}");
        }
    }
    let mut want: Vec<String> = parent.requires().unwrap();
    want.push("read-templates/1".into());
    let mut got = ck.requires().unwrap();
    want.sort();
    got.sort();
    assert_eq!(got, want);
    let pr = ck.provenance();
    assert_eq!(pr["label"], "a label");
    assert_eq!(pr["sections_base"], parent.provenance()["sections_base"]);
    let mut spell = parent.provenance()["sections"]["spell"].clone();
    spell["audit"] = json!({"fitted": "no"});
    assert_eq!(pr["sections"]["spell"], spell);
    let step = &pr["parents"][0];
    assert_eq!(step["id"], pid.as_str());
    assert_eq!(step["replaced"], json!(["read_policy"]));
    assert_eq!(step["added"], json!(["read_templates"]));

    // replaced by what it already has: the same content, one more parent
    let again = t.0.join("again");
    let same = Sections {
        read_templates: Some(read_templates()),
        ..Default::default()
    };
    sections::replace(
        &ck,
        &again,
        &same,
        &given(&["read_templates"]),
        None,
        EntryPoint::PythonBinding,
        "now",
    )
    .unwrap();
    let c2 = Checkpoint::open(&again).unwrap();
    assert_eq!(entries(&c2), entries(&ck));
    assert_eq!(c2.manifest["config"], ck.manifest["config"]);
    assert_eq!(c2.provenance()["parents"].as_array().unwrap().len(), 2);

    // the whole must still hold together, and the sources be given
    let refused = |s: &Sections, p: &[&str], want: &str| {
        let e = sections::replace(
            &parent,
            t.0.join("no"),
            s,
            &given(p),
            None,
            EntryPoint::PythonBinding,
            "now",
        )
        .unwrap_err();
        assert!(e.to_string().contains(want), "{want}: {e}");
        assert!(!t.0.join("no").exists());
    };
    refused(&Sections::default(), &[], "no sections");
    refused(&same, &[], "no provenance");
    // a kept section's provenance can be added to, not changed
    refused(&same, &["read_templates", "spell"], "already recorded");
    refused(&same, &["read_templates", "story_read"], "story_read");
    let stages = Sections {
        composition: vec![St::Spell],
        ..Default::default()
    };
    refused(&stages, &["composition"], "composition");
}

/// The numeric read's address table (minimal native E3) is written only when present, and reads back equal.
#[test]
fn the_numeric_address_table_round_trips_and_is_absent_without_one() {
    let t = tmp("address");
    let plain = all(false);
    let (p, _) = write_all(&t, "plain", &plain, "now");
    let ck = Checkpoint::open(&p).unwrap();
    assert!(ck.config("numeric_read").unwrap().get("address").is_none());
    assert!(ck.int_array("numeric_read_address_classes").is_err());
    let mut with = all(false);
    let vocab: Vec<String> = (0..V).map(|i| format!("w{i}")).collect();
    let p2 = GateParams {
        a: 100.0,
        b: 20000.0,
        s: 2000.0,
        width: 3,
        coarse_len: 2,
        min_lam: 0.1,
    };
    let entries = vec![
        (vec![Some("2"), Some("1"), Some("c4")], 12000, 9500),
        (vec![Some("2"), Some("N"), None], 3000, 10),
        (vec![Some("0"), Some("0"), Some("")], 50000, 2),
    ];
    let value = CountedGate::from_counts(&vocab, entries.clone(), p2).unwrap();
    let boolean = CountedGate::from_counts(&[], entries, p2).unwrap();
    let mut classes = vec![0u32; V1];
    classes[3] = 5;
    with.numeric.as_mut().unwrap().data.address = Some(
        compose::AddressTable::new(
            ["R", "Q", "c1"].map(String::from).to_vec(),
            vec![vec![0, 1, 2], vec![0, 1, 2], vec![]],
            Arc::new(classes),
            Arc::new(value),
            Some(Arc::new(boolean)),
            V1,
        )
        .unwrap(),
    );
    let (p, _) = write_all(&t, "with", &with, "now");
    let ck = Checkpoint::open(&p).unwrap();
    let got = Sections::from_checkpoint(&ck).unwrap();
    assert_eq!(got.numeric, with.numeric);
    assert_ne!(got.numeric, plain.numeric);
    let a = got.numeric.unwrap().data.address.unwrap();
    let key = |k: [Option<&str>; 3]| k.map(|x| x.map(String::from)).to_vec();
    let l = a
        .lam(&key([Some("2"), Some("1"), Some("c4")]), false)
        .unwrap()
        .unwrap();
    // CountedGate's estimate: the coarse key (2, 1) holds only this cell
    let lc = (9500.0 + 100.0) / (12000.0 + 100.0 + 20000.0);
    assert!(
        (l - (9500.0 + 2000.0 * lc) / (12000.0 + 2000.0)).abs() < 1e-12,
        "{l}"
    );
    assert!(a
        .lam(&key([Some("2"), Some("1"), Some("c4")]), true)
        .unwrap()
        .is_some());
}

#[test]
fn numeric_config_refuses_dangling_ids_before_writing() {
    use compose::{NumericConfigError, NumericReadConfig};
    let mut read = all(false).numeric.unwrap().config.to_json();
    let id = qlm_program::capability::Id::from_bytes([0; 32]);
    read["capabilities"] =
        json!([{"id":id.to_string(),"name":"missing","domain":"any","work":1,"store_bits":64}]);
    assert_eq!(
        NumericReadConfig::from_json_with(&read, None).unwrap_err(),
        NumericConfigError::NoLibrary
    );
    assert_eq!(
        NumericReadConfig::from_json_with(&read, Some(&library())).unwrap_err(),
        NumericConfigError::MissingCapability(id)
    );
}

#[test]
fn program_provenance_is_bound_to_program_and_claim() {
    use qlm_synth::compose::{from_program, Acquisition, CallBounds, Case, VerifyPlan};
    let (mut lib, id) = store();
    let op = lib.get(id).unwrap();
    let src = Acquisition {
        request: id,
        search: "term".into(),
        steps: 1,
        max_steps: 10,
        claim: "small integers".into(),
    };
    let plan = VerifyPlan {
        domain: "positive".into(),
        cases: vec![Case {
            inputs: vec![qlm_alu::Value::int(1), qlm_alu::Value::int(2)],
            output: qlm_alu::Value::int(3),
        }],
    };
    let result = from_program(
        &op,
        &src,
        &mut lib,
        &plan,
        &qlm_alu::Alu::new(qlm_alu::Limits::bounded(64, 128)),
        CallBounds {
            work: 20,
            store_bits: 10000,
        },
        &mut qlm_synth::budget::Meter::new(0, 100),
    )
    .unwrap();
    let mut record = result.provenance;
    let model = ModelLibrary::new(lib)
        .unwrap()
        .with_provenance([(id, record.clone())].into())
        .unwrap();
    assert_eq!(model.provenance(id), Some(&record));
    record["acquisition"]["claim"] = json!("other");
    assert!(model.with_provenance([(id, record)].into()).is_err());
}

#[test]
fn end_total_is_checked_before_writing_and_when_reloading() {
    let t = tmp("end_total");
    let mut section = all(false);
    let n = section.numeric.as_mut().unwrap();
    n.config.post_n = f64::MAX;
    n.data.end_prior = compose::EndPrior::new(0., f64::MAX).unwrap();
    let out = t.0.join("invalid");
    let message = "finite post_n + a + b";
    let err = sections::write(
        &base(&t),
        &out,
        &section,
        &provenance(&section),
        &[],
        EntryPoint::PythonBinding,
        "now",
    )
    .unwrap_err();
    assert!(err.to_string().contains(message), "{err}");
    assert!(!out.exists());

    section.numeric.as_mut().unwrap().config.post_n = f64::MAX / 4.;
    section.numeric.as_mut().unwrap().data.end_prior =
        compose::EndPrior::new(0., f64::MAX / 4.).unwrap();
    let (p, _) = write_all(&t, "finite", &section, "now");
    assert_eq!(
        Sections::from_checkpoint(&Checkpoint::open(&p).unwrap()).unwrap(),
        section
    );
    edit(&p, |m| {
        m["config"]["numeric_read"]["read"]["post_n"] = json!(format!("{:?}", f64::MAX));
    });
    refused(&p, message);
}

#[test]
fn numeric_end_prior_is_explicit_even_when_the_gate_is_replaced() {
    use compose::EndPrior;
    for (a, b) in [
        (0., 0.),
        (-1., 2.),
        (1., -1.),
        (0., f64::INFINITY),
        (f64::MAX, f64::MAX),
        (f64::NAN, 1.),
    ] {
        assert!(EndPrior::new(a, b).is_err());
    }
    let t = tmp("end_prior");
    let mut section = all(false);
    let gate = section.numeric.as_ref().unwrap().data.value_gate.params();
    let explicit = EndPrior::new(0., 123.).unwrap();
    section.numeric.as_mut().unwrap().data.end_prior = explicit;
    let (p, _) = write_all(&t, "prior", &section, "now");
    let ck = Checkpoint::open(&p).unwrap();
    assert_eq!(Sections::from_checkpoint(&ck).unwrap(), section);
    assert!(ck
        .requires()
        .unwrap()
        .contains(&"numeric-read/2".to_string()));
    assert!(ck
        .check_requires(
            &qlm_block::model::SUPPORTED
                .iter()
                .copied()
                .filter(|s| *s != "numeric-read/2")
                .collect::<Vec<_>>()
        )
        .is_err());
    edit(&p, |m| {
        let cfg = &mut m["config"];
        for f in cfg["requires"].as_array_mut().unwrap() {
            if *f == "numeric-read/2" {
                *f = json!("numeric-read/1");
            }
        }
        cfg["numeric_read"]["version"] = json!(1);
    });
    refused(&p, "requires version 2");
    edit(&p, |m| {
        m["config"]["numeric_read"]
            .as_object_mut()
            .unwrap()
            .remove("end_prior");
    });
    let ck = Checkpoint::open(&p).unwrap();
    let old = Sections::from_checkpoint(&ck).unwrap();
    section.numeric.as_mut().unwrap().data.end_prior = EndPrior::new(gate.a, gate.b).unwrap();
    assert_eq!(old, section);
    let (up, _) = write_all(&t, "upgraded", &old, "now");
    assert_eq!(
        Sections::from_checkpoint(&Checkpoint::open(&up).unwrap()).unwrap(),
        old
    );
}
