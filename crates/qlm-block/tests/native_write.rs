//! `sections::write_native` on a synthetic model, with no base checkpoint:
//! - a language-only checkpoint (no section) is written as format 3 and loads as the same model: bit-identical
//!   arrays, and bit-identical next-word predictions on a fixed sequence;
//! - its provenance records the model's stages, the sections (none), and the three identity hashes, and names no base;
//! - refusals before anything is written: a legacy config key (`use_ffn`, `role`), an undeclared one (`attention`,
//!   `memory_semantics`, `use_memory`), a key the writer sets, model provenance without sources, a part that does
//!   not make a model, and an incomplete policy block;
//! - the loader refuses a format-3 checkpoint holding a legacy key, typed, even when its manifest is otherwise valid;
//! - format 3 admits the base model's language-only stages and the reads of `NATIVE_READS` (the exact memory, composed
//!   log-linearly as the composition's only stage): a native checkpoint with them round-trips, and its composed
//!   session is bit-identical to one built from the sections in memory, and differs from the base model alone;
//! - every other section of `FEATURES` and `MODEL_FEATURES` (the interaction block as `Excluded`, the others as
//!   `UnwiredRead`), an unadmitted feature in `requires`, an unknown key, an admitted read with content format 3 does
//!   not admit, and a non-null policy group are refused by the writer and by both loaders (guardian review e6ff2578).

use qlm_block::bench_data::lcg;
use qlm_block::exact::{ExactConfig, ExactMemory};

use qlm_block::mix::ExactMix;
use qlm_block::model::native_config::EXCLUDED;
use qlm_block::model::native_config::UNADMITTED_GATED_MIXTURE;
use qlm_block::model::native_config::{DECLARED_KEYS, LEGACY_KEYS};
use qlm_block::sections::{
    replace_native, write_native, CompositionStage, EntryPoint, Mixture, ModelSections,
    NativeModel, Sections, ENTRY_POINT, FEATURES, MODEL_FEATURES, NATIVE_READS,
};
use qlm_block::*;
use qlm_format::native::{
    HASHES, HASH_CONFIG, HASH_ENGINE, HASH_POPULATION, POLICIES, POLICY_KEYS,
};
use qlm_format::{Array, Checkpoint, Error, NativeHashes, NativeRefusal, VERSION_NATIVE};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

mod common;
use common::roles::with_roles;

const CREATED: &str = "2026-12-19T00:00:00Z";
const ENGINE: &str = "c9c09c733f57f02dce696c392d7676f105fc29096f1d6823d17314a47733fcd1";
const POPULATION: &str = "a753a386eb4407a40fd7b1fb9f15e87443ffe78660e04d74a40f6ab5e585587f";
const SOURCE: &str = "3b1918968e63f92cdd8b7e0b8625d73867900bec9cc324ac34d384035f801c45";
const SEQ: &[usize] = &[0, 3, 1, 4, 1, 5, 2, 6];

fn hashes() -> NativeHashes {
    NativeHashes {
        engine: ENGINE.into(),
        population: POPULATION.into(),
    }
}

fn policies() -> Value {
    let mut p = Map::new();
    for k in POLICY_KEYS {
        p.insert((*k).into(), Value::Null);
    }
    Value::Object(p)
}

/// How format 3 refuses a section: the excluded mechanism as excluded, every other one as not yet wired.
fn not_admitted(k: &'static str) -> NativeRefusal {
    match EXCLUDED.contains(&k) {
        true => NativeRefusal::Excluded(k),
        false => NativeRefusal::UnwiredRead(k),
    }
}

/// An interaction block shaped for `m` (the guardian's reproduction).
fn excluded_interaction(m: &Model) -> Interaction {
    let (din, rank, dout) = (m.width(), 3, 2 * m.d());
    let rand = |n: usize, seed: u64| -> Vec<f64> {
        let mut s = seed;
        (0..n).map(|_| 0.4 * lcg(&mut s)).collect()
    };
    Interaction::new(InteractionParts {
        din,
        rank,
        dout,
        at: 0,
        mu: rand(din, 9),
        sd: vec![0.8; din],
        p: rand(din * rank, 11),
        r: rand(din * rank, 12),
        o: rand(rank * dout, 13),
    })
    .unwrap()
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("qlm-native-write-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// The synthetic model's parts, as a native fit would give them (no memory, attention declared).
fn parts(m: &Model) -> NativeModel {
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
    let top = 4;
    let Value::Object(config) = json!({"arm": "F1", "d": d, "dq": m.address.q1 - 1, "top": top,
        "bands": [1, 3, 7], "soft": 4, "use_att": true, "use_memory": false, "memory_semantics": 2,
        "attention": AttentionConfig::legacy(top).to_json()})
    else {
        unreachable!()
    };
    NativeModel {
        vocab: (0..m.v).map(|i| format!("w{i}")).collect(),
        arrays: ar,
        ints: BTreeMap::new(),
        config,
        provenance: json!({"writer": "test", "sources": [{"path": "readout-a1.txt", "sha256": SOURCE}]}),
    }
}

fn write(model: &NativeModel, policies: Value, out: &Path) -> qlm_format::Result<String> {
    write_native(
        model,
        &Sections::default(),
        policies,
        &BTreeMap::new(),
        &[],
        &hashes(),
        EntryPoint::FitCommand,
        out,
        CREATED,
    )
}

/// The full run's log-probabilities of each next word, as bits.
fn predictions(m: &Model) -> Vec<u64> {
    let tr = m.run(SEQ, &Policy::Threshold);
    tr.logp.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn a_language_only_checkpoint_round_trips_with_no_base() {
    let m = with_roles(false, &[], 11);
    let dir = tmp("ok");
    let out = dir.join("n0a");
    let model = parts(&m);
    let id = write(&model, policies(), &out).unwrap();
    let ck = Checkpoint::open(&out).unwrap();
    assert_eq!(ck.id, id);
    assert_eq!(ck.format_version(), VERSION_NATIVE);
    for (k, a) in &model.arrays {
        assert_eq!(&ck.array(k).unwrap().data, &a.data, "{k}");
    }
    let back = Model::from_checkpoint(&ck).unwrap();
    assert_eq!(
        predictions(&back),
        predictions(&m),
        "bit-identical predictions"
    );
    let p = ck.provenance();
    assert_eq!(p["model"], model.provenance);
    assert_eq!(p["sections"], json!({}));
    assert_eq!(p[HASHES][HASH_ENGINE], ENGINE);
    assert_eq!(p[HASHES][HASH_POPULATION], POPULATION);
    assert!(p[HASHES][HASH_CONFIG].is_string());
    assert!(p.get("sections_base").is_none() && p.get("derived_from").is_none());
    assert_eq!(ck.config(POLICIES), Some(&policies()));
    std::fs::remove_dir_all(&dir).ok();
}

fn refused_native(r: qlm_format::Result<String>, want: NativeRefusal) {
    match r {
        Err(Error::Native(got)) => assert_eq!(got, want),
        other => panic!("{other:?}: wanted {want:?}"),
    }
}

fn refused_format(r: qlm_format::Result<String>, says: &str) {
    match r {
        Err(Error::Format(m)) => assert!(m.contains(says), "{m} does not say {says:?}"),
        other => panic!("{other:?}: wanted a refusal saying {says:?}"),
    }
}

#[test]
fn refusals_come_before_anything_is_written() {
    let m = with_roles(false, &[], 12);
    let dir = tmp("refuse");
    let out = dir.join("n0a");
    for k in LEGACY_KEYS {
        let mut p = parts(&m);
        p.config.insert((*k).into(), json!(false));
        refused_native(write(&p, policies(), &out), NativeRefusal::LegacyKey(k));
    }
    for k in DECLARED_KEYS {
        let mut p = parts(&m);
        p.config.remove(*k);
        refused_native(write(&p, policies(), &out), NativeRefusal::UndeclaredKey(k));
    }
    // every section of both feature lists but the admitted reads
    for (k, _) in FEATURES
        .iter()
        .chain(MODEL_FEATURES)
        .filter(|(k, _)| !NATIVE_READS.contains(k))
    {
        let mut p = parts(&m);
        p.config.insert((*k).into(), json!({}));
        refused_native(write(&p, policies(), &out), not_admitted(k));
    }
    // an unknown key: the admitted keys are an allow-list
    let mut p = parts(&m);
    p.config.insert("a_future_read".into(), json!({}));
    refused_native(
        write(&p, policies(), &out),
        NativeRefusal::UnknownKey("a_future_read".into()),
    );
    // guardian, e6ff2578: declared budgets that no read consumes
    let mut pol = policies();
    pol["search"] = json!({"beam": 4, "depth": 3});
    pol["retention"] = json!({"max_nodes": 7});
    refused_native(
        write(&parts(&m), pol, &out),
        NativeRefusal::UnreadPolicy("search"),
    );
    // guardian, e6ff2578: the interaction block given as a model section is refused, not written
    let sections = Sections {
        model: ModelSections {
            interaction: Some(excluded_interaction(&m)),
            ..Default::default()
        },
        ..Default::default()
    };
    refused_native(
        write_native(
            &parts(&m),
            &sections,
            policies(),
            &BTreeMap::new(),
            &[],
            &hashes(),
            EntryPoint::FitCommand,
            &out,
            CREATED,
        ),
        NativeRefusal::Excluded("interaction"),
    );
    for k in ["requires", POLICIES] {
        let mut p = parts(&m);
        p.config.insert(k.into(), json!([]));
        refused_format(write(&p, policies(), &out), "which the writer sets");
    }
    let mut p = parts(&m);
    p.provenance = json!({"writer": "test"});
    refused_format(write(&p, policies(), &out), "provenance of the model");
    // a part that does not make a model: the readout's width does not match
    let mut p = parts(&m);
    let w = p.arrays.get_mut("w").unwrap();
    w.shape[0] += 1;
    w.data.extend(vec![0.0; w.shape[1]]);
    assert!(write(&p, policies(), &out).is_err());
    let mut pol = policies();
    pol.as_object_mut().unwrap().remove("retention");
    refused_native(
        write(&parts(&m), pol, &out),
        NativeRefusal::MissingPolicy("retention"),
    );
    assert!(!out.exists(), "no refusal wrote anything");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn the_loader_refuses_a_legacy_key_in_format_3() {
    let m = with_roles(false, &[], 13);
    let dir = tmp("load");
    let out = dir.join("n0a");
    write(&parts(&m), policies(), &out).unwrap();
    // the same parts, relabelled with a legacy key and re-identified: only the format-3 model rule can refuse it
    let ck = Checkpoint::open(&out).unwrap();
    let mut legacy = ck.clone();
    legacy.manifest["config"]["use_ffn"] = json!(false);
    match Model::from_checkpoint(&legacy) {
        Err(Error::Native(NativeRefusal::LegacyKey("use_ffn"))) => {}
        other => panic!("{:?}", other.map(|_| ())),
    }
    match Model::from_checkpoint_base_only(&legacy) {
        Err(Error::Native(NativeRefusal::LegacyKey("use_ffn"))) => {}
        other => panic!("{:?}", other.map(|_| ())),
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// A format-3 manifest relabelled to carry a read section is refused by both loaders, typed, before the section is
/// parsed: neither the base model nor the composition sections can read a policy block that no read consumes.
#[test]
fn the_loaders_refuse_a_read_section_in_format_3() {
    let m = with_roles(false, &[], 14);
    let dir = tmp("read");
    let out = dir.join("n0a");
    write(&parts(&m), policies(), &out).unwrap();
    let ck = Checkpoint::open(&out).unwrap();
    let loads = |edit: &dyn Fn(&mut Value), want: NativeRefusal| {
        let mut read = ck.clone();
        edit(&mut read.manifest["config"]);
        match Model::from_checkpoint(&read) {
            Err(Error::Native(r)) => assert_eq!(r, want),
            other => panic!("{want:?}: {:?}", other.map(|_| ())),
        }
        match Sections::from_checkpoint(&read) {
            Err(Error::Native(r)) => assert_eq!(r, want),
            other => panic!("{want:?}: {:?}", other.map(|_| ())),
        }
    };
    for (k, feature) in FEATURES
        .iter()
        .chain(MODEL_FEATURES)
        .filter(|(k, _)| !NATIVE_READS.contains(k))
    {
        loads(&|c| c[*k] = json!({}), not_admitted(k));
        loads(
            &|c| c["requires"] = json!([feature]),
            NativeRefusal::UnadmittedFeature((*feature).into()),
        );
    }
    loads(
        &|c| c["a_future_read"] = json!({}),
        NativeRefusal::UnknownKey("a_future_read".into()),
    );
    loads(
        &|c| c[POLICIES]["retention"] = json!({"max_nodes": 7}),
        NativeRefusal::UnreadPolicy("retention"),
    );
    // the unedited checkpoint: no read section, both load
    assert!(Model::from_checkpoint(&ck).is_ok());
    assert!(Sections::from_checkpoint(&ck).is_ok());
    std::fs::remove_dir_all(&dir).ok();
}

/// The admitted reads: an exact memory over the model's outcomes, composed log-linearly with the base model, the
/// composition's only stage, its history starting at END.
fn exact_sections(m: &Model) -> Sections {
    let v1 = m.v1();
    let toks: Vec<u32> = (0..600u32).map(|i| (i * 7 + i / 3) % v1 as u32).collect();
    let config = ExactConfig {
        order: 3,
        discount: 0.75,
        floor: 0.01,
    };
    Sections {
        exact: Some(Arc::new(ExactMemory::build(&toks, v1, config).unwrap())),
        mixture: Some(Mixture {
            exact: Some(ExactMix::LogLinear {
                k_base: 0.65,
                w: 0.35,
                floor: 1e-30,
            }),
            mask_terms: vec![],
        }),
        composition: vec![CompositionStage::ExactMemory],
        exact_prefix: vec![m.v as u32],
        ..Default::default()
    }
}

/// Each admitted read's provenance, as a fit would record it.
fn read_provenance() -> BTreeMap<String, Value> {
    NATIVE_READS
        .iter()
        .filter(|&&name| {
            let absent = ["capabilities", qlm_block::occurrence::NAME, qlm_block::clause_read::NAME, qlm_block::selected_read::NAME];
            !absent.contains(&name)
        })
        .map(|n| {
            let p = json!({"writer": "test", "sources": [{"path": "readout-a1.txt", "sha256": SOURCE}]});
            ((*n).to_string(), p)
        })
        .collect()
}

fn write_with(model: &NativeModel, sections: &Sections, out: &Path) -> qlm_format::Result<String> {
    write_native(
        model,
        sections,
        policies(),
        &read_provenance(),
        &[],
        &hashes(),
        EntryPoint::FitCommand,
        out,
        CREATED,
    )
}

/// Each word's log-probability, as bits, from a composed session over `sections`.
fn composed(m: &Model, sections: Sections, vocab: &[String]) -> Vec<u64> {
    let c = Composition::from_sections(sections, vocab).unwrap();
    let mut s = c.session(m, Policy::Threshold, 64).unwrap();
    SEQ.iter()
        .map(|&t| s.push(t as u32).unwrap().to_bits())
        .collect()
}

#[test]
fn the_exact_memory_composition_round_trips_and_is_read() {
    let m = with_roles(false, &[], 15);
    let dir = tmp("exact");
    let out = dir.join("n0b");
    let model = parts(&m);
    let sections = exact_sections(&m);
    write_with(&model, &sections, &out).unwrap();
    let ck = Checkpoint::open(&out).unwrap();
    assert_eq!(ck.format_version(), VERSION_NATIVE);
    // a composed checkpoint: the base model alone loads only explicitly
    assert!(Model::from_checkpoint(&ck).is_err());
    let back = Model::from_checkpoint_base_only(&ck).unwrap();
    let read = Sections::from_checkpoint(&ck).unwrap();
    assert_eq!(read.composition, [CompositionStage::ExactMemory]);
    assert_eq!(read.exact_prefix, [m.v as u32]);
    let mut req = ck.requires().unwrap();
    req.sort();
    assert_eq!(req, ["composition/1", "exact-memory/1", "mixture/1"]);
    let reopened = composed(&back, read, &ck.vocab);
    assert_eq!(
        reopened,
        composed(&m, sections, &model.vocab),
        "bit-identical to the sections in memory"
    );
    // the memory is read: the composed prediction is not the base model's own
    let base = predictions(&m);
    assert_ne!(reopened, base[..reopened.len().min(base.len())].to_vec());
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn an_admitted_read_with_unadmitted_content_is_refused_before_writing() {
    let m = with_roles(false, &[], 16);
    let dir = tmp("exact-refuse");
    let out = dir.join("n0b");
    let mut sections = exact_sections(&m);
    sections.mixture = Some(Mixture {
        exact: Some(ExactMix::Linear {
            floor: 1e-30,
            gate: qlm_block::mix::Gate {
                bias: -1.0,
                coef: vec![0.5],
            },
            features: vec![qlm_block::mix::GateFeature::parse("log_total:2").unwrap()],
        }),
        mask_terms: vec![],
    });
    refused_native(
        write_with(&parts(&m), &sections, &out),
        NativeRefusal::Unadmitted(UNADMITTED_GATED_MIXTURE),
    );
    assert!(!out.exists(), "the refusal wrote nothing");
    std::fs::remove_dir_all(&dir).ok();
}

/// Probe the fit objective on the exact rows offered by the live graph.
/// No optimiser, private history or second implementation of the readout.
#[test]
fn graph_readout_loss_agrees_with_the_live_base_across_sentence_boundaries() {
    let m = with_roles(false, &[], 17);
    let model = parts(&m);
    let c = Composition::from_sections(exact_sections(&m), &model.vocab).unwrap();
    let docs = [vec![1, 1, m.end(), 1, 2, m.end()], vec![1, 2, m.end()]];
    for doc in docs {
        let mut live = c.session(&m, Policy::Threshold, doc.len()).unwrap();
        let mut observed = Vec::new();
        for t in doc {
            let base = live.base();
            assert!(matches!(base.read_path(), ReadPath::Graph { .. }));
            let x = base.readout_input();
            let (loss, _) = readout::linear::nll_grad(&x, &[t], m.width(), &m.readout.w, m.v1());
            assert!((loss + base.next_log_probs()[t]).abs() < 1e-12);
            let (lp, report) = live.next_with_evidence().unwrap();
            assert_eq!(report.tokens, observed);
            assert!(report.uncovered_steps.is_empty());
            assert!(report.covered.iter().any(|f| f.name() == "exact"));
            for read in &report.reads {
                read.check().unwrap();
            }
            // the memory's evidence names the Tokens it read
            let exact = (report.decisions.iter()).find(|r| r.family.name() == "exact");
            let named: Vec<_> = (exact.unwrap().terms["nodes"].as_array().unwrap().iter())
                .map(|n| n.as_u64().unwrap() as usize)
                .collect();
            assert!(observed
                .iter()
                .map(|o| o.0)
                .collect::<Vec<_>>()
                .ends_with(&named));
            assert_eq!(named.is_empty(), observed.is_empty());
            assert_eq!(lp[t].to_bits(), live.push(t as u32).unwrap().to_bits());
            let graph = live.document().graph();
            let node = *graph.token_nodes().last().unwrap();
            assert_eq!(graph.token(node), Some(t as i64));
            observed.push((node, t as u32));
        }
    }
}

/// The evidence names the Tokens the memory read. Editing one of them changes that read; editing another does not.
#[test]
fn only_an_edit_of_a_named_token_changes_the_exact_memorys_read() {
    use qlm_block::compose::edit_request::GraphEditRequest;
    let m = with_roles(false, &[], 19);
    let model = parts(&m);
    let c = Composition::from_sections(exact_sections(&m), &model.vocab).unwrap();
    let end = m.end() as u32;
    let mut live = c.session(&m, Policy::Threshold, 8).unwrap();
    // the evidence's nodes as Token positions: a node id is valid only in its epoch (a word edit can move the ids
    // of later Tokens), so each is read in the graph of the report's epoch, and must be a Token there
    let exact = |live: &mut ComposedSession<&Model>| {
        let (_, report) = live.next_with_evidence().unwrap();
        assert_eq!(report.epoch, live.epoch().0 as usize, "the report's epoch");
        let mut found = (report.decisions.into_iter()).filter(|r| r.family.name() == "exact");
        let terms = found.next().unwrap().terms;
        assert!(found.next().is_none());
        let tokens = live.document().graph().token_nodes().to_vec();
        let at = |n: &serde_json::Value| {
            let n = n.as_u64().unwrap() as usize;
            (tokens.iter().position(|&t| t == n)).expect("the memory names a Token")
        };
        (
            json!(terms["nodes"]
                .as_array()
                .unwrap()
                .iter()
                .map(at)
                .collect::<Vec<_>>()),
            terms["context"].clone(),
            terms["memory"].clone(),
        )
    };
    // the two words the memory counted before END, with different words after it
    let (seen, other) = (32, 33);
    // a new document: no Token yet, so the context is the prefix
    let (nodes, context, _) = exact(&mut live);
    assert_eq!((nodes, context), (json!([]), json!([end])));
    for t in [1, 1, seen, end] {
        live.push(t).unwrap();
    }
    // the Tokens' ids, taken in epoch 0
    let at = live.document().graph().token_nodes().to_vec();
    let taken = live.epoch();
    // the context crosses the end of the sentence
    let before = exact(&mut live);
    assert_eq!(before.0, json!([2, 3]));
    assert_eq!(before.1, json!([seen, end]));
    let set = |node, token| GraphEditRequest::TokenSet { node, token };
    live.apply_graph_edit(set(at[0], 2)).unwrap();
    assert_eq!(exact(&mut live), before, "a Token the memory did not read");
    // an id is read in the epoch it was taken in, which carries it to the same Token
    live.apply_graph_edit(set(at[2], other).at(taken)).unwrap();
    let after = exact(&mut live);
    assert_eq!(after.0, before.0, "the same occurrences");
    assert_eq!(after.1, json!([other, end]));
    assert_ne!(after.2, before.2);
    live.apply_graph_edit(set(at[2], seen).at(taken)).unwrap();
    assert_eq!(exact(&mut live), before, "undone");
}

#[test]
fn acquired_read_composes_with_live_exact_mix_and_reloads() {
    use qlm_block::fit::occurrence::{fit_on, Limits};
    let m = with_roles(false, &[], 15);
    let mut model = parts(&m);
    model.vocab[0] = "amber".into();
    model.vocab[1] = "blue".into();
    model.vocab[2] = "green".into();
    model.vocab[3] = ".".into();
    let upstream = exact_sections(&m);
    let limits = Limits {
        documents: 2,
        tokens: 12,
        paths: 256,
        trials: 100000,
        rules: 8,
        positions: 24,
        symbols: 40,
    };
    let doc = "amber blue amber blue. amber blue amber blue amber blue";
    let mut excluded = upstream.clone();
    excluded.model.interaction = Some(excluded_interaction(&m));
    assert!(
        fit_on(&model, &excluded, doc, limits, &|| false, &mut |_| panic!(
            "ignored model section"
        ))
        .is_err()
    );
    let mut bad = model.clone();
    bad.config.insert("requires".into(), json!([]));
    assert!(
        fit_on(&bad, &upstream, doc, limits, &|| false, &mut |_| panic!(
            "writer key"
        ))
        .is_err()
    );
    let fit = fit_on(&model, &upstream, doc, limits, &|| false, &mut |_| true).unwrap();
    assert!(!fit.read.policy.rules.is_empty());
    let mut joint = upstream.clone();
    joint.occurrences = Some(fit.read.clone().into());
    joint.composition.push(CompositionStage::Occurrences);
    let mut reversed = joint.clone();
    reversed.composition.reverse();
    assert!(reversed.check().is_err());
    let mut provenance = read_provenance();
    provenance.insert(
        qlm_block::occurrence::NAME.to_owned(),
        json!({"writer":"test","sources":[{"path":"training","sha256":SOURCE}]}),
    );
    let dir = tmp("exact-occurrence");
    let out = dir.join("joint");
    write_native(
        &model,
        &joint,
        policies(),
        &provenance,
        &[],
        &hashes(),
        EntryPoint::FitCommand,
        &out,
        CREATED,
    )
    .unwrap();
    let ck = Checkpoint::open(&out).unwrap();
    let loaded = Sections::from_checkpoint(&ck).unwrap();
    let back = Model::from_checkpoint_base_only(&ck).unwrap();
    let layer = TextLayer::for_sections(ck.vocab.clone(), &loaded).unwrap();
    let ids = layer.encode_document(doc).unwrap();
    assert_eq!(ids.len(), limits.tokens + 1);
    assert_eq!(ids.iter().filter(|&&y| y == layer.end()).count(), 2);
    let allowance = loaded.occurrences.as_ref().unwrap().allowance();
    let score = |parts: Sections| {
        let c = Composition::from_sections(parts, &ck.vocab).unwrap();
        let mut s = c
            .session(&back, Policy::Threshold, limits.tokens)
            .unwrap()
            .with_allowance(allowance);
        let mut loss = 0.;
        let mut rows = Vec::new();
        for (i, &y) in ids.iter().enumerate() {
            let row = s.next_log_probs().unwrap();
            loss -= row[y as usize] / std::f64::consts::LN_2;
            rows.push(row);
            if i + 1 < ids.len() {
                s.push_unscored_from(y, qlm_wgraph::Mode::Observed).unwrap();
            }
        }
        assert!(s.replay_difference().unwrap().is_none());
        (loss, rows)
    };
    // Only the learned successor is redirected. The exact context and the
    // base model stay fixed. Replay must recover each intermediate state.
    use qlm_block::compose::edit_request::GraphEditRequest as Edit;
    use qlm_block::occurrence::Change;
    let c = Composition::from_sections(loaded.clone(), &ck.vocab).unwrap();
    let mut session = c
        .session(&back, Policy::Threshold, limits.tokens)
        .unwrap()
        .with_allowance(allowance);
    for t in layer.encode("amber blue green amber").unwrap() {
        session
            .push_unscored_from(t, qlm_wgraph::Mode::Observed)
            .unwrap();
    }
    let order = session.document().graph().token_sequence().unwrap();
    let change = |old, new| Edit::OccurrenceLinks {
        distance: 1,
        changes: vec![Change {
            source: order[0],
            old: Some(old),
            new: Some(new),
        }],
    };
    let original = session.next_log_probs().unwrap();
    session
        .apply_graph_edit(Edit::ControlEdge {
            from: order[3],
            to: order[0],
        })
        .unwrap();
    assert_eq!(original, session.next_log_probs().unwrap());
    session
        .apply_graph_edit(change(order[1], order[2]))
        .unwrap();
    let redirected = session.next_log_probs().unwrap();
    assert!(redirected[1] < original[1] && redirected[2] > original[2]);
    assert!(session.replay_difference().unwrap().is_none());
    session
        .apply_graph_edit(change(order[2], order[1]))
        .unwrap();
    assert_eq!(
        original.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        session
            .next_log_probs()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );
    assert!(session.replay_difference().unwrap().is_none());
    let (loss, rows) = score(loaded);
    assert_eq!(loss.to_bits(), fit.winner.loss.to_bits());
    assert_eq!(rows, score(joint.clone()).1);
    let only_exact = score(upstream).1;
    joint.exact = None;
    joint.mixture = None;
    joint.exact_prefix.clear();
    joint.composition.remove(0);
    let only_occurrences = score(joint).1;
    assert!(rows
        .iter()
        .enumerate()
        .any(|(i, row)| row != &only_exact[i] && row != &only_occurrences[i]));
    std::fs::remove_dir_all(dir).unwrap();
}

/// The name comes from the entry point alone, and a copy names its own writer, never its parent's.
#[test]
fn a_checkpoint_names_the_entry_point_that_wrote_it() {
    let m = with_roles(false, &[], 18);
    let dir = tmp("entry-point");
    let mut model = parts(&m);
    model.provenance[ENTRY_POINT] = json!(EntryPoint::FitCommand.name());
    let named = |by: EntryPoint, out: &Path| {
        write_native(
            &model,
            &Sections::default(),
            policies(),
            &BTreeMap::new(),
            &[],
            &hashes(),
            by,
            out,
            CREATED,
        )
        .unwrap();
        Checkpoint::open(out).unwrap()
    };
    let every = [
        EntryPoint::FitCommand,
        EntryPoint::RecountCommand,
        EntryPoint::AcquireCommand,
        EntryPoint::PythonBinding,
    ];
    let names: BTreeSet<_> = every.iter().map(|by| by.name()).collect();
    assert_eq!(names.len(), every.len());
    for by in every {
        let ck = named(by, &dir.join(by.name().replace(' ', "-")));
        assert_eq!(ck.provenance()[ENTRY_POINT], by.name());
    }
    let fitted = Checkpoint::open(dir.join("qlm-fit")).unwrap();
    let copy = dir.join("copy");
    let provenance = read_provenance();
    let new = exact_sections(&m);
    qlm_block::sections::replace(
        &fitted,
        &copy,
        &new,
        &provenance,
        None,
        EntryPoint::PythonBinding,
        CREATED,
    )
    .unwrap();
    let copied = Checkpoint::open(&copy).unwrap();
    assert_eq!(copied.provenance()["parents"][0]["id"], fitted.id);
    let python = EntryPoint::PythonBinding.name();
    assert_eq!(copied.provenance()[ENTRY_POINT], python);

    let native = dir.join("native-copy");
    let by = EntryPoint::RecountCommand;
    replace_native(&fitted, &native, &new, &provenance, &hashes(), by, CREATED).unwrap();
    let copied = Checkpoint::open(&native).unwrap();
    let (made, step) = (copied.provenance(), &copied.provenance()["parents"][0]);
    assert_eq!(made[ENTRY_POINT], by.name());
    let first = EntryPoint::FitCommand.name();
    assert_eq!(step["recorded"][ENTRY_POINT], first);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn cumulative_program_fit_preserves_language_and_calls_the_parent() {
    use qlm_block::fit::base::Task;
    let dir = tmp("cumulative");
    let m = with_roles(false, &[], 15);
    let model = parts(&m);
    let mut path = dir.join("base");
    let sections = exact_sections(&m);
    let language = composed(&m, sections.clone(), &model.vocab);
    let mut id = write_with(&model, &sections, &path).unwrap();
    let mut first = None;
    for stage in 1..=2 {
        let examples: Vec<_> = [(2, 5), (6, 1), (3, 8), (4, 3)]
            .into_iter()
            .map(|(a, b)| {
                json!({
                    "inputs":[[1,a],[2,b]],"memory":[],"output":a*stage+b,"budget":20,"size":1
                })
            })
            .collect();
        let ops = if stage == 1 {
            json!(["SUB", "ADD"])
        } else {
            json!([])
        };
        let mut request = json!({"task":"capability","parent":path,"parent_id":id,
          "search":{"frame":{"data":3,"constants":[]},"ops":ops,"read":false,"output":0,
            "initial":examples,"pool":[],"terms":{"max_applications":2,"keep":"distinct","max_terms":500,"max_bytes":100000},
            "plan":{"max_nodes":3,"max_expansions_per_query":10000,"max_steps_per_query":100000,
              "max_rounds":4,"result_bits":128,"work_bits":256,"order":"reuse_first"}}});
        let run = |r: &Value| {
            Task::new(r.to_string().as_bytes(), &|| false)
                .unwrap()
                .fit(&|| false, &|_, _| {})
        };
        let fit = run(&request).unwrap();
        let report = fit.report().unwrap();
        assert_eq!(report["after"], stage);
        if stage == 1 {
            first = Some(report["id"].clone());
        } else {
            assert_eq!(report["dependencies"], json!([first]));
        }
        assert_eq!(run(&request).unwrap().report(), Some(report));
        request["search"]["plan"]["max_expansions_per_query"] = json!(1);
        assert!(run(&request).is_err());
        request["parent_id"] = json!("wrong");
        assert!(run(&request).is_err());
        path = dir.join(stage.to_string());
        id = fit.save(&path, ENGINE.into(), CREATED).unwrap();
        let ck = Checkpoint::open(&path).unwrap();
        assert_eq!(ck.id, id);
        let back = Sections::from_checkpoint(&ck).unwrap();
        let lib = back.capabilities.as_ref().unwrap();
        assert_eq!(lib.len(), stage as usize);
        assert!(lib
            .ids()
            .any(|i| json!(i.to_string()) == first.clone().unwrap()));
        let base = Model::from_checkpoint_base_only(&ck).unwrap();
        assert_eq!(composed(&base, back, &ck.vocab), language);
    }
}
