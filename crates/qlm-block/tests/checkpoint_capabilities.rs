//! Acquired capabilities in the checkpoint (section `capabilities/1`):
//! - a checkpoint with the section loads, with every content id verified; a tampered capability is refused;
//! - the numeric read names capabilities by id; they resolve against the checkpoint's library, and an unknown id,
//!   or any id without a library, is refused;
//! - a composed session loaded from the checkpoint executes the acquired capability in its derivations, and writes
//!   its Result node with the capability's identity;
//! - every session writes one Capability node per library capability, whose `ModelRef` resolves to the operation;
//! - without the section nothing changes: no Capability node, no `capabilities` field in the configuration.

use qlm_alu::{AluOp, Value};
use qlm_block::bench_data;
use qlm_block::compose::*;
use qlm_block::model_library::model_ref;
use qlm_block::quantity::{Domain, NumeralTokens, Transform};
use qlm_block::sections;
use qlm_block::spell::SpellParams;
use qlm_block::*;
use qlm_format::{Array, Checkpoint};
use qlm_program::capability::json::operation_from_json;
use qlm_program::capability::{Id, Library};
use qlm_wgraph::{Mode, NodeKind};
use serde_json::json;
use std::collections::BTreeMap;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const UNK: u32 = 3;
const DIGITS: &str = "0123456789";
const W: [(usize, &str); 8] = [
    (10, "question"),
    (11, ":"),
    (12, "3"),
    (13, "4"),
    (14, "and"),
    (15, "?"),
    (16, "answer"),
    (17, "7"),
];

fn id(w: &str) -> u32 {
    W.iter().find(|x| x.1 == w).unwrap().0 as u32
}

fn model() -> Arc<Model> {
    Arc::new(bench_data::model(bench_data::Sizes::SMALL, false, 21))
}

/// The checkpoint vocabulary (V words; a few carry text the numeric read uses).
fn vocab(m: &Model) -> Vec<String> {
    let mut w: Vec<String> = (0..m.v).map(|i| format!("x{i}")).collect();
    for (i, s) in W {
        w[i] = s.to_string();
    }
    w
}

/// MID-CURRICULUM-001's acquired arithmetic.add, as promoted (r0 = r1 + r2).
fn acquired_add() -> qlm_program::graph::Operation {
    operation_from_json(&json!({"frame": {"data": 4, "constants": [0, 1]},
        "nodes": [["ADD", 0, 1, 2, 4, 4, [1, 1, 1]]], "operations": [],
        "interface": {"inputs": [1, 2], "output": 0, "memory": "none",
                      "steps": {"base": 6, "per_unit": 4, "max": 16384}}}))
    .unwrap()
}

/// A library holding the acquired add and a second capability (a difference), and the add's id.
fn library() -> (ModelLibrary, Id) {
    let mut l = Library::new();
    let add = l.insert(&acquired_add()).unwrap();
    let sub = operation_from_json(&json!({"frame": {"data": 3, "constants": []},
        "nodes": [["SUB", 0, 1, 2, 0, 0, [1, 1, 1]]], "operations": [],
        "interface": {"inputs": [1, 2], "output": 0, "memory": "none",
                      "steps": {"base": 4, "per_unit": 0, "max": 64}}}))
    .unwrap();
    l.insert(&sub).unwrap();
    (ModelLibrary::new(l).unwrap(), add)
}

/// The numeric read: the ALU's SUB only, then the capabilities offered (7 = 3 + 4 only through the acquired add).
fn numeric(caps: Vec<invoke::Invocable>) -> NumericReadConfig {
    let cap: Value = "1000000000".parse().unwrap();
    NumericReadConfig {
        derive: DeriveConfig {
            ops: vec![AluOp::Sub],
            depth: 1,
            beam: 20,
            max_abs: Some(cap.clone()),
            bound_from: 2,
            capabilities: caps,
        },
        result_bits: 4096,
        work_bits: 1 << 16,
        expression: Expression {
            max_abs: cap,
            max_places: 0,
        },
        min_lam: 0.1,
        post_n: 0.0,
        sign: "-".into(),
        tokens: NumeralTokens {
            prefixes: vec!["$".into()],
            group_sep: Some(','),
            group_len: 3,
            decimal_sep: Some('.'),
        },
        question: QuestionSpan {
            delimiters: [".", "?", "!", ":", "\n"].map(String::from).to_vec(),
            mark: "?".into(),
        },
        value_key: QuestionKey {
            question_words: 2,
            empty_as_none: false,
        },
        bool_key: QuestionKey {
            question_words: 1,
            empty_as_none: true,
        },
        end_word: "\n".into(),
        max_offered: None,
    }
}

fn config(m: &Model, top: Vec<TopStageConfig>) -> ComposeConfig {
    let mut symbols: Vec<char> = DIGITS.chars().collect();
    symbols.push('?');
    ComposeConfig {
        end: m.end() as u32,
        unk: UNK,
        stages: vec![StageConfig::Evidence(MaskEvidenceConfig {
            g_new: -1.5,
            g_old: 0.4,
            after_segments: 1,
        })],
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
        top,
    }
}

fn data(m: &Model) -> ComposeData {
    let mut w = vocab(m);
    w.push("\n".into());
    let digits: Vec<(Vec<u16>, f64)> = ["12", "3", "45", "100"]
        .iter()
        .map(|w| (w.bytes().map(|b| (b - b'0') as u16).collect(), 1.0))
        .collect();
    let gate = GateParams {
        a: 1.0,
        b: 3.0,
        s: 2.0,
        width: 4,
        coarse_len: 2,
        min_lam: 0.1,
    };
    let lexicon = QuantityLexicon {
        max_chars: 40,
        sentence_end: [".", "?", "!"].map(String::from).into(),
        question_end: ["?".to_string()].into(),
        frame_labels: ["question".to_string()].into(),
        label_sep: ":".into(),
        frame_window: 200,
        ..Default::default()
    };
    ComposeData {
        evidence_mask: Some(Arc::new((0..m.v1()).map(|i| i % 4 == 1).collect())),
        char_ngram: Some(Arc::new(
            CharNgram::count(&digits, 3, DIGITS.len() + 2).unwrap(),
        )),
        numeric: Some(NumericData {
            lexicon: Arc::new(lexicon),
            value_gate: Arc::new(
                CountedGate::from_counts(&w[..w.len() - 1], std::iter::empty(), gate).unwrap(),
            ),
            boolean: None,
        }),
        words: Some(Arc::new(w)),
        ..Default::default()
    }
}

/// The composition whose numeric read offers the acquired add from `lib`.
fn composition(m: &Model) -> (Composition, ModelLibrary, Id) {
    let (lib, add) = library();
    let cap = lib
        .invocable(
            add,
            "arithmetic.add",
            Domain::NonNegativeIntegers,
            100_000,
            1 << 16,
        )
        .unwrap();
    let top = vec![TopStageConfig::Numeric(numeric(vec![cap]))];
    let c = Composition::new_with(config(m, top), data(m), m.v1(), Some(Arc::new(lib.clone())))
        .unwrap();
    (c, lib, add)
}

struct Flat;
impl ReadPolicy for Flat {
    fn begin(&mut self, _: &str) -> Result<(), String> {
        Ok(())
    }
    fn score(
        &mut self,
        _: &QuantityState,
        _: &[Derivation],
        new: Range<usize>,
    ) -> Result<Vec<f64>, String> {
        Ok(vec![0.0; new.len()])
    }
}

struct Tmp(PathBuf);
impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn tmp(tag: &str) -> Tmp {
    let t = Tmp(std::env::temp_dir().join(format!("qlm-ck-caps-{tag}-{}", std::process::id())));
    let _ = std::fs::remove_dir_all(&t.0);
    t
}

/// `m` as a base model checkpoint.
fn write_model(m: &Model, out: &Path) {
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

/// `s` written over `m`'s base checkpoint; the checkpoint's path.
fn write(s: &sections::Sections, m: &Model, t: &Tmp) -> PathBuf {
    let base = t.0.join("base");
    write_model(m, &base);
    let mut names = vec!["mixture", "spell", "numeric_read", "composition"];
    if s.capabilities.is_some() {
        names.push("capabilities");
    }
    if s.execution_contracts.is_some() {
        names.push("execution_contracts");
    }
    let prov = (names.iter())
        .map(|n| (n.to_string(), json!({"writer": "test", "sources": []})))
        .collect();
    let out = t.0.join("ck");
    sections::write(
        &Checkpoint::open(&base).unwrap(),
        &out,
        s,
        &prov,
        &[],
        "now",
    )
    .unwrap();
    out
}

/// `ck` rewritten as a new checkpoint with its manifest's config changed by `f` (a writer's mistake, or tampering
/// before the checkpoint was hashed: the checkpoint itself is consistent).
fn rewrite(ck: &Checkpoint, out: &Path, f: impl Fn(&mut serde_json::Value)) -> Checkpoint {
    let mut config = ck.manifest["config"].clone();
    f(&mut config);
    let m = &ck.manifest;
    qlm_format::write_typed(
        out,
        &ck.arrays,
        &ck.ints,
        &ck.vocab,
        config,
        m["data"].clone(),
        m["provenance"].clone(),
        "now",
    )
    .unwrap();
    Checkpoint::open(out).unwrap()
}

fn session(c: &Composition, m: &Arc<Model>) -> ComposedSession<Arc<Model>> {
    c.session_with(m.clone(), Policy::Threshold, 64, Some(Box::new(Flat)))
        .unwrap()
}

#[test]
fn a_checkpoint_carries_its_library_and_every_id_is_verified() {
    let m = model();
    let (c, lib, add) = composition(&m);
    let t = tmp("load");
    let s = c.to_sections(&vocab(&m), "sentences/1").unwrap();
    assert_eq!(s.capabilities.as_ref(), Some(&lib));
    let ck = Checkpoint::open(write(&s, &m, &t)).unwrap();
    assert!(ck
        .requires()
        .unwrap()
        .contains(&"capabilities/1".to_string()));
    assert_eq!(ck.manifest["config"]["capabilities"]["version"], 1);
    let back = read_both(&ck).unwrap();
    assert_eq!(back, s);
    let l = back.capabilities.as_ref().unwrap();
    assert_eq!(l.len(), 2);
    assert!(l.get(add).is_some());
    // the numeric read's capability resolved to the library's program
    let cap = &back.numeric.as_ref().unwrap().config.derive.capabilities[0];
    assert_eq!((cap.id, cap.name.as_str()), (add, "arithmetic.add"));
    assert_eq!(Some(&cap.op), l.get(add));
    // the base loader refuses it (the library is run by a composed session), as every composition section
    let e = Model::from_checkpoint(&ck).unwrap_err().to_string();
    assert!(e.contains("capabilities/1"), "{e}");
    // the configuration names the capability by id, with its bounds
    let read = &ck.manifest["config"]["numeric_read"]["read"]["capabilities"];
    assert_eq!(
        read,
        &json!([{"id": add.to_string(), "name": "arithmetic.add",
                 "domain": "non_negative_integers", "work": 100000, "store_bits": 65536}])
    );

    // a tampered capability (its content no longer has the id it is stored under) is refused
    let changed = rewrite(&ck, &t.0.join("tampered"), |c| {
        let e = &mut c["capabilities"]["capabilities"][add.to_string()];
        e["interface"]["steps"]["max"] = json!(16385);
    });
    let e = read_both(&changed).unwrap_err().to_string();
    assert!(e.contains("Mismatch"), "{e}");
    // an incomplete library (a dependency missing) or an empty one is refused
    let empty = rewrite(&ck, &t.0.join("empty"), |c| {
        c["capabilities"]["capabilities"] = json!({});
        c["numeric_read"]["read"]
            .as_object_mut()
            .unwrap()
            .remove("capabilities");
    });
    let e = read_both(&empty).unwrap_err().to_string();
    assert!(e.contains("empty library"), "{e}");
    // the section and its feature come together
    let no_feature = rewrite(&ck, &t.0.join("nofeature"), |c| {
        let r = c["requires"].as_array_mut().unwrap();
        r.retain(|x| x != "capabilities/1");
    });
    assert!(read_both(&no_feature).is_err());
}

#[test]
fn the_numeric_read_refuses_ids_it_cannot_resolve() {
    let m = model();
    let (c, _, add) = composition(&m);
    let t = tmp("refuse");
    let ck = Checkpoint::open(write(
        &c.to_sections(&vocab(&m), "sentences/1").unwrap(),
        &m,
        &t,
    ))
    .unwrap();
    // an id the library does not hold
    let other = rewrite(&ck, &t.0.join("unknown"), |c| {
        c["numeric_read"]["read"]["capabilities"][0]["id"] = json!("ab".repeat(32));
    });
    let e = read_both(&other).unwrap_err().to_string();
    assert!(e.contains("not in the checkpoint's library"), "{e}");
    // any id without a library
    let bare = rewrite(&ck, &t.0.join("bare"), |c| {
        c.as_object_mut().unwrap().remove("capabilities");
        let r = c["requires"].as_array_mut().unwrap();
        r.retain(|x| x != "capabilities/1");
    });
    let e = read_both(&bare).unwrap_err().to_string();
    assert!(e.contains("no capabilities section"), "{e}");
    // a malformed entry: unknown domain, unknown field, an empty list
    for (k, v) in [
        ("domain", json!("reals")),
        ("extra", json!(1)),
        ("work", json!(-1)),
    ] {
        let bad = rewrite(&ck, &t.0.join(format!("bad-{k}")), |c| {
            c["numeric_read"]["read"]["capabilities"][0][k] = v.clone();
        });
        assert!(read_both(&bad).is_err(), "{k}");
    }
    let empty = rewrite(&ck, &t.0.join("emptylist"), |c| {
        c["numeric_read"]["read"]["capabilities"] = json!([]);
    });
    assert!(read_both(&empty).is_err());
    // in memory: a composition offering a capability its library does not hold, or with no library
    let (lib, _) = library();
    let cap = lib
        .invocable(
            add,
            "arithmetic.add",
            Domain::NonNegativeIntegers,
            100_000,
            1 << 16,
        )
        .unwrap();
    let top = || vec![TopStageConfig::Numeric(numeric(vec![cap.clone()]))];
    assert!(Composition::new(config(&m, top()), data(&m), m.v1()).is_err());
    let mut only_sub = Library::new();
    only_sub
        .insert(lib.get(lib.ids().find(|i| *i != add).unwrap()).unwrap())
        .unwrap();
    let only_sub = Arc::new(ModelLibrary::new(only_sub).unwrap());
    assert!(Composition::new_with(config(&m, top()), data(&m), m.v1(), Some(only_sub)).is_err());
    // the library resolves only what it holds, and checks the bounds it is given
    assert!(lib
        .invocable("cd".repeat(32).parse().unwrap(), "x", Domain::Any, 1, 1)
        .is_err());
}

#[test]
fn a_checkpoint_loaded_session_executes_the_acquired_capability() {
    let m = model();
    let (c, _, add) = composition(&m);
    let t = tmp("exec");
    let ck = Checkpoint::open(write(
        &c.to_sections(&vocab(&m), "sentences/1").unwrap(),
        &m,
        &t,
    ))
    .unwrap();
    let r = Composition::from_sections(read_both(&ck).unwrap(), &ck.vocab).unwrap();
    assert_eq!(r.config(), c.config());
    let cm = Arc::new(Model::from_checkpoint_base_only(&ck).unwrap());
    let (mut a, mut b) = (session(&c, &m), session(&r, &cm));
    let doc: Vec<u32> = ["question", ":", "3", "and", "4", "?"].map(id).to_vec();
    for &tok in doc
        .iter()
        .chain([m.end() as u32].iter())
        .chain(&["answer", ":"].map(id))
    {
        assert_eq!(a.next_log_probs().unwrap(), b.next_log_probs().unwrap());
        assert_eq!(a.push(tok).unwrap(), b.push(tok).unwrap());
    }
    b.next_log_probs().unwrap();
    b.push(id("7")).unwrap();
    // 7 = arithmetic.add(3, 4): only the acquired capability derives it (the ALU offers SUB alone)
    let tr = b.traces();
    assert_eq!((tr.len(), tr[0].value.as_str()), (1, "7"));
    match tr[0].top().unwrap() {
        Node::Apply { op, .. } => assert_eq!(
            op,
            Transform::Capability {
                id: add,
                name: "arithmetic.add".into()
            }
        ),
        n => panic!("{n:?}"),
    }
    // its Result node carries the capability's identity and the Acquired mode
    let g = b.document().graph();
    let goal = *g.nodes_of(NodeKind::Goal).last().unwrap();
    let res = g.edges(goal, g.types.get("candidate").unwrap())[0].dst;
    let p = g.provenance(res).unwrap();
    assert_eq!((p.mode, p.by), (Mode::Acquired, Some(model_ref(add))));
    assert_eq!(
        g.attr(res, g.types.get("value").unwrap()),
        Some(&Value::Int(7.into()))
    );
}

#[test]
fn capability_nodes_are_written_and_resolve() {
    let m = model();
    let (c, lib, add) = composition(&m);
    let s = session(&c, &m);
    let g = s.document().graph();
    let nodes = g.nodes_of(NodeKind::Capability);
    assert_eq!(nodes.len(), lib.len());
    let l = c.capabilities().unwrap();
    for (n, id) in nodes.iter().zip(lib.ids()) {
        let r = g.model_ref(*n).unwrap();
        assert_eq!(r, model_ref(id));
        let op = l.resolve(r).unwrap();
        assert_eq!(qlm_program::capability::id(op).unwrap(), id);
        assert_eq!(l.resolve_node(&g, *n), Some(op));
        let p = g.provenance(*n).unwrap();
        assert_eq!((p.mode, p.by), (Mode::Acquired, Some(r)));
    }
    assert!(lib.ids().any(|i| i == add));
    // a hash the library does not hold, and a node that is not a Capability node, resolve to nothing
    assert!(l.resolve(qlm_wgraph::ModelRef([7; 32])).is_none());
    assert!(l.resolve_node(&g, g.len()).is_none());
    drop(g);
    // bounded: the nodes take exactly the library's size from the budget, refused whole when it does not fit
    let mut small =
        qlm_wgraph::Graph::new(&[], vec![], vec![], 0, true, qlm_wgraph::Predict::Final);
    small.set_state_budgets(qlm_wgraph::StateBudgets {
        max_nodes: lib.len() - 1,
        max_edges: 1,
        max_dense_values: 0,
    });
    assert!(lib.write_nodes(&mut small).is_err());
    assert!(small.nodes_of(NodeKind::Capability).is_empty());
}

#[test]
fn without_a_library_nothing_changes() {
    let m = model();
    let top = vec![TopStageConfig::Numeric(numeric(Vec::new()))];
    let c = Composition::new(config(&m, top), data(&m), m.v1()).unwrap();
    assert!(c.capabilities().is_none());
    let s = session(&c, &m);
    assert!(s
        .document()
        .graph()
        .nodes_of(NodeKind::Capability)
        .is_empty());
    // the configuration has no capabilities field, and the sections no capabilities section
    let TopStageConfig::Numeric(n) = &c.config().top[0];
    assert!(n.to_json().get("capabilities").is_none());
    let secs = c.to_sections(&vocab(&m), "sentences/1").unwrap();
    assert!(secs.capabilities.is_none());
    let t = tmp("none");
    let ck = Checkpoint::open(write(&secs, &m, &t)).unwrap();
    assert!(ck.manifest["config"].get("capabilities").is_none());
    assert!(!ck
        .requires()
        .unwrap()
        .contains(&"capabilities/1".to_string()));
}

/// A contract for `program` over two integers in `0..=max`, and its id.
fn contract(program: Id, max: u64) -> (String, serde_json::Value) {
    let v = json!({"format": "execution-contract/1", "program": program.to_string(),
        "inputs": [{"type": "integer", "min": "0", "max": max.to_string()},
                   {"type": "integer", "min": "0", "max": max.to_string()}],
        "outputs": ["integer"],
        "limits": {"total_steps": "4096", "result_bits": "64", "work_bits": "256", "store_bits": "4096"},
        "calls": {}});
    let id = qlm_program::contract::json::contract(&v, 64).unwrap().id();
    (id.to_string(), v)
}

/// The section giving each of `programs` the contract over `0..=max`.
fn contracts(
    lib: &ModelLibrary,
    programs: &[Id],
    max: u64,
) -> execution_contracts::ExecutionContracts {
    let each: Vec<_> = programs.iter().map(|&p| (p, contract(p, max))).collect();
    let top: serde_json::Map<_, _> = (each.iter())
        .map(|(p, (id, _))| (p.to_string(), json!(id)))
        .collect();
    let all: serde_json::Map<_, _> = each.into_iter().map(|(_, (id, c))| (id, c)).collect();
    let v = json!({"version": 1, "policy": "execution-qualification/1", "top": top, "contracts": all,
        "evidence": {}});
    execution_contracts::ExecutionContracts::from_json(&v, lib).unwrap()
}

#[test]
fn a_composition_with_contracts_executes_its_capabilities_checked() {
    use qlm_program::contract::Outcome;
    let m = model();
    let (c, lib, add) = composition(&m);
    // without the section: unchecked, and the record says so
    assert_eq!(c.acquired_execution(), "unchecked");
    let r = session(&c, &m).record();
    assert_eq!(
        (
            r["acquired_execution"].as_str(),
            r["execution_contracts"].as_array().map(Vec::len)
        ),
        (Some("unchecked"), Some(0))
    );

    let x = contracts(&lib, &[add], 9);
    let cid = x.top()[&add];
    let c = c.with_execution_contracts(x).unwrap();
    assert_eq!(c.acquired_execution(), "checked");
    let r = session(&c, &m).record();
    assert_eq!(r["acquired_execution"], "checked");
    assert_eq!(r["execution_contracts"], json!([cid.to_string()]));

    // the capability the read offers is held to the contract: inside it runs, outside it takes no step
    let TopStageConfig::Numeric(n) = &c.config().top[0];
    let cap = &n.derive.capabilities[0];
    let alu = qlm_alu::Alu::new(qlm_alu::Limits::bounded(4096, 65536));
    let int = |v: i64| Value::Int(v.into());
    let inside = cap.apply_outcome(&[int(3), int(4)], &alu, u64::MAX);
    assert_eq!(inside.outcome, Outcome::Success(vec![int(7)]));
    assert_eq!(inside.contract, Some(cid));
    assert!(inside.steps > 0);
    let outside = cap.apply_outcome(&[int(3), int(10)], &alu, u64::MAX);
    assert_eq!(
        (outside.outcome, outside.steps),
        (Outcome::OutsideDomain { argument: 1 }, 0)
    );
    // the declared domain would have admitted it: the contract decides, not the declaration
    assert!(cap.domain.admits(&int(10)));
    assert_eq!(
        cap.apply_within(&[int(3), int(10)], &alu, u64::MAX),
        (None, false, 0)
    );
    // the step budget in force is the smaller of the contract's and the caller's (this add costs one step)
    let starved = cap.apply_outcome(&[int(3), int(4)], &alu, 0);
    assert_eq!(starved.outcome.name(), "exhausted");
    assert!(cap.apply_within(&[int(3), int(4)], &alu, 0).1);

    // through a checkpoint: the section travels, and the loaded composition answers as before, checked
    let t = tmp("checked");
    let ck = Checkpoint::open(write(
        &c.to_sections(&vocab(&m), "sentences/1").unwrap(),
        &m,
        &t,
    ))
    .unwrap();
    let back = Composition::from_sections(read_both(&ck).unwrap(), &ck.vocab).unwrap();
    assert_eq!(back.acquired_execution(), "checked");
    let cm = Arc::new(Model::from_checkpoint_base_only(&ck).unwrap());
    let mut s = session(&back, &cm);
    for tok in ["question", ":", "3", "and", "4", "?"]
        .map(id)
        .into_iter()
        .chain([m.end() as u32])
        .chain(["answer", ":"].map(id))
    {
        s.next_log_probs().unwrap();
        s.push(tok).unwrap();
    }
    s.next_log_probs().unwrap();
    s.push(id("7")).unwrap();
    let tr = s.traces();
    assert_eq!((tr.len(), tr[0].value.as_str()), (1, "7"));
    assert!(
        matches!(tr[0].top().unwrap(), Node::Apply { op: Transform::Capability { id, .. }, .. } if id == add)
    );
}

#[test]
fn an_offered_capability_without_a_contract_is_refused_not_run_unchecked() {
    let m = model();
    let (c, lib, add) = composition(&m);
    // the section gives a contract to the library's other program only
    let other = lib.ids().find(|&i| i != add).unwrap();
    let e = c
        .with_execution_contracts(contracts(&lib, &[other], 9))
        .err()
        .unwrap();
    assert!(e.contains("no execution contract"), "{e}");
}

/// Acquired-only execution: a numeric read offered no supplied operation (no ALU ops) and one checked
/// capability. Every value it derives is the capability's (an Acquired Result carrying the capability's id); when
/// the contract refuses the arguments, nothing is derived. There is no fallback to supplied arithmetic.
#[test]
fn an_acquired_only_read_derives_through_its_capability_or_not_at_all() {
    let m = model();
    let (lib, add) = library();
    let cap = lib
        .invocable(
            add,
            "arithmetic.add",
            Domain::NonNegativeIntegers,
            100_000,
            1 << 16,
        )
        .unwrap();
    let mut n = numeric(vec![cap]);
    n.derive.ops = Vec::new();
    let base = Composition::new_with(
        config(&m, vec![TopStageConfig::Numeric(n)]),
        data(&m),
        m.v1(),
        Some(Arc::new(lib.clone())),
    )
    .unwrap();
    // the values the read's Results carry, with each Result's provenance
    let derived = |max: u64| -> Vec<(Mode, Option<qlm_wgraph::ModelRef>, Value)> {
        let c = base
            .clone()
            .with_execution_contracts(contracts(&lib, &[add], max))
            .unwrap();
        assert_eq!(c.acquired_execution(), "checked");
        let mut s = session(&c, &m);
        for tok in ["question", ":", "3", "and", "4", "?"]
            .map(id)
            .into_iter()
            .chain([m.end() as u32])
            .chain(["answer", ":"].map(id))
        {
            s.next_log_probs().unwrap();
            s.push(tok).unwrap();
        }
        s.next_log_probs().unwrap();
        let g = s.document().graph();
        let value = g.types.get("value").unwrap();
        (g.nodes_of(NodeKind::Result).into_iter())
            .filter_map(|r| {
                let v = g.attr(r, value)?.clone();
                let p = g.provenance(r).unwrap();
                Some((p.mode, p.by, v))
            })
            .collect()
    };
    // inside the contract: 7 = arithmetic.add(3, 4), and every derived value is the capability's
    let inside = derived(9);
    assert!(!inside.is_empty());
    assert!(inside
        .iter()
        .all(|(mode, by, _)| *mode == Mode::Acquired && *by == Some(model_ref(add))));
    assert!(inside.iter().any(|(_, _, v)| *v == Value::Int(7.into())));
    // outside it (4 > 3): the capability takes no step, and no supplied operation stands in
    assert_eq!(derived(3), Vec::new());
}

/// [`Sections::from_checkpoint`], checking on the way that the moving reader
/// ([`Sections::from_checkpoint_moving`]) reads the same sections, or refuses with the same words, and
/// leaves the checkpoint without its integer arrays and without the float arrays its sections took.
fn read_both(ck: &qlm_format::Checkpoint) -> qlm_format::Result<qlm_block::Sections> {
    let got = qlm_block::Sections::from_checkpoint(ck);
    let mut owned = ck.clone();
    let moved = qlm_block::Sections::from_checkpoint_moving(&mut owned);
    match (&got, &moved) {
        (Ok(a), Ok(b)) => assert_eq!(a, b, "the moving read differs"),
        (Err(a), Err(b)) => assert_eq!(a.to_string(), b.to_string()),
        (a, b) => panic!("borrowed {:?} but moved {:?}", a.is_ok(), b.is_ok()),
    }
    if moved.is_ok() {
        // the integer arrays are gone; of the float arrays, those a section took are gone (each a section's own)
        // and the rest are untouched, for the base model
        assert!(owned.ints.is_empty());
        for (k, a) in &owned.arrays {
            assert_eq!(Some(a), ck.arrays.get(k), "{k} changed");
        }
        for k in ck.arrays.keys().filter(|k| !owned.arrays.contains_key(*k)) {
            let section = (ck.manifest["config"].as_object().unwrap().keys())
                .find(|c| k.starts_with(&format!("{c}_")));
            assert!(section.is_some(), "{k} was taken but is no section's");
        }
    }
    got
}
