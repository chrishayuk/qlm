//! Frozen programs and base. Only the declared composition or observations change.
use qlm_block::state::Mode::{Observed, Statistical};
use qlm_block::{
    compose::{ComposedSession, Composition},
    invoke::scoped::status,
    Model, Policy, Sections, TextLayer,
};
use qlm_format::Checkpoint;
use serde_json::{json, Value};
use std::{
    path::PathBuf,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
};

type Session = ComposedSession<Arc<Model>>;
const OPEN: &str = "B holds D . A holds B . final A holds";

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/graph_calls")
}
fn frozen() -> Checkpoint {
    Checkpoint::open(fixture().join("join")).unwrap()
}
fn variant(key: &str) -> Value {
    serde_json::from_slice(&std::fs::read(fixture().join(format!("{key}.json"))).unwrap()).unwrap()
}
fn reissue(graph: Value) -> Checkpoint {
    let base = frozen();
    let mut cfg = base.manifest["config"].clone();
    cfg["graph_calls"] = graph;
    let ck = issue_config(&base, cfg);
    assert_eq!(ck.config("capabilities"), base.config("capabilities"));
    ck
}
fn issue_config(base: &Checkpoint, cfg: Value) -> Checkpoint {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "qlm-graph-test-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir(&path).unwrap();
    let src = json!({"path":format!("{}/manifest.json",base.id),"sha256":qlm_format::sha256_hex(&std::fs::read(fixture().join("join/manifest.json")).unwrap())});
    let receipt = json!({"writer":"graph composition/1","sources":[src]});
    let mut section = receipt.clone();
    section["engine_revision"] = json!("local intervention");
    let provenance = json!({"entry_point":"graph composition/1","model":receipt,"sections_base":base.id,
 "engine_revision":"local intervention","sections":{"graph_calls":section,"capabilities":section}});
    let out = path.join("case");
    qlm_format::write(
        &out,
        &base.arrays,
        &base.vocab,
        cfg,
        json!({}),
        provenance,
        "2026-12-25T12:40:00Z",
    )
    .unwrap();
    let ck = Checkpoint::open(&out).unwrap();
    assert_eq!(ck.manifest["arrays"], base.manifest["arrays"]);
    std::fs::remove_dir_all(path).unwrap();
    ck
}
fn prepare(ck: &Checkpoint, n: usize) -> (Session, TextLayer) {
    let mut parts = Sections::from_checkpoint(ck).unwrap();
    assert!(Model::from_checkpoint(ck).is_err());
    let text = TextLayer::for_sections(ck.vocab.clone(), &parts).unwrap();
    let model =
        Model::from_checkpoint_base_only_with(ck, std::mem::take(&mut parts.model)).unwrap();
    let graph = Composition::from_sections(parts.clone(), &ck.vocab)
        .unwrap()
        .of_checkpoint(&ck.id);
    assert_eq!(
        graph.to_sections(&ck.vocab, TextLayer::DOCUMENT_1).unwrap(),
        parts
    );
    (
        graph
            .session(Arc::new(model), Policy::Threshold, n)
            .unwrap(),
        text,
    )
}
fn append(s: &mut Session, text: &TextLayer, p: &str) {
    for w in text.encode(p).unwrap() {
        s.push_unscored_from(w, Observed).unwrap()
    }
}
fn opening(ck: &Checkpoint, n: usize) -> (Session, TextLayer) {
    let (mut s, text) = prepare(ck, n);
    append(&mut s, &text, OPEN);
    (s, text)
}
fn waits(s: &Session) -> status::Status {
    status::inspect(s, &mut |_, _| Ok(())).unwrap()
}
fn scores(s: &mut Session, winner: usize) -> Vec<u64> {
    let p = s.next_log_probs().unwrap();
    assert_eq!(
        p.iter()
            .enumerate()
            .max_by(|x, y| x.1.total_cmp(y.1))
            .unwrap()
            .0,
        winner
    );
    assert!(s.replay_difference().unwrap().is_none());
    p.into_iter().map(f64::to_bits).collect()
}

#[test]
fn same_revision_reactivates_each_consumer_before_the_join() {
    let parent = frozen();
    let mut reference = None;
    for slot in [1, 2] {
        for scope in ["historical", "current"] {
            for reverse in [false, true] {
                for swap in [false, true] {
                    let mut g = parent.config("graph_calls").unwrap().clone();
                    g["ordinal"]["scope"] = json!(scope);
                    if reverse {
                        g["ordinal"]["stream"] = json!("value_key");
                    }
                    let calls = &mut g["wiring"]["calls"];
                    calls[2]["operands"][0]["step"] = json!(0);
                    calls[2]["operands"][1]["constant"] = json!(slot);
                    if swap {
                        calls[5]["operands"].as_array_mut().unwrap().reverse();
                    }
                    let c = reissue(g);
                    let (mut s, text) = opening(&c, 24);
                    let d = waits(&s).demands;
                    assert_eq!(d.len(), 2);
                    assert_eq!(d[0].address, d[1].address);
                    assert_ne!(d[0].frame, d[1].frame);
                    append(&mut s, &text, if reverse { "C D" } else { "D C" });
                    assert!(waits(&s).demands.is_empty());
                    let p = scores(&mut s, 6);
                    assert_eq!(&p, reference.get_or_insert(p.clone()));
                }
            }
        }
    }
}

#[test]
fn scoring_and_acceptance_share_the_output_domain() {
    let c = frozen();
    for (suffix, expected) in [
        ("D F F G", Some(11)),
        ("D F F H", Some(12)),
        ("D H H G", None),
    ] {
        for scored in [true, false] {
            let (mut s, text) = opening(&c, 24);
            append(&mut s, &text, suffix);
            if let Some(n) = expected {
                scores(&mut s, n);
            } else {
                assert!(s.next_log_probs().is_err());
            }
            let before = (
                s.record(),
                s.step_costs(),
                s.last_writes().clone(),
                s.pushed(),
            );
            let r = if scored {
                s.push_from(1, Statistical).map(|_| ())
            } else {
                s.push_unscored_from(1, Statistical)
            };
            assert_eq!(r.is_ok(), expected.is_some());
            if expected.is_none() {
                assert_eq!(
                    before,
                    (
                        s.record(),
                        s.step_costs(),
                        s.last_writes().clone(),
                        s.pushed()
                    )
                );
            } else {
                assert_eq!(waits(&s).next_fields, None);
            }
            assert!(!s.broken());
            assert!(s.replay_difference().unwrap().is_none());
        }
    }
}
#[test]
fn revised_guard_releases_the_previous_arm_at_original_limits() {
    let c = reissue(variant("branch-control"));
    let (mut s, t) = opening(&c, 24);
    append(&mut s, &t, "D C");
    assert_eq!(waits(&s).demands.len(), 1);
    append(&mut s, &t, "D H");
    assert!(waits(&s).demands.is_empty());
    scores(&mut s, 7);
    s.push_unscored_from(7, Statistical).unwrap();
    assert!(s.replay_difference().unwrap().is_none());
}

fn receipts(s: &Session) -> Value {
    qlm_block::invoke::scoped::invocations(s, &mut |_, _| Ok(())).unwrap()
}

#[test]
fn ordered_receipts_survive_reactivation_and_replay() {
    let c = frozen();
    let (mut s, t) = opening(&c, 24);
    let pending = receipts(&s);
    assert_eq!(pending["model"], c.id);
    let first = pending["calls"][1]["attempts"][0].clone();
    assert_eq!(first["blocked"], true);
    let next = waits(&s).demands[0].address;
    assert_eq!(first["need"], next);
    append(&mut s, &t, "D F");
    let second = waits(&s).demands[0].address;
    assert_ne!(next, second);
    append(&mut s, &t, "F G");
    let actual = receipts(&s);
    let calls = actual["calls"].as_array().unwrap();
    assert_eq!(
        calls
            .iter()
            .map(|c| c["declaration"]["declared"].as_u64().unwrap())
            .collect::<Vec<_>>(),
        [0, 1, 4, 2, 3, 5]
    );
    assert_eq!(calls[1]["attempts"][0], first);
    let done = &calls[1]["attempts"][1];
    assert_eq!(done["ordered_loads"], json!([next]));
    assert_eq!(done["pins"].as_array().unwrap().len(), 1);
    assert_eq!(
        done["output"]["node"],
        calls[3]["attempts"][0]["address"]["node"]
    );
    assert_eq!(
        calls[5]["attempts"][0]["uses"][0]["source"],
        calls[2]["attempts"][0]["node"]
    );
    assert_eq!(
        calls[5]["attempts"][0]["uses"][1]["source"],
        calls[4]["attempts"][0]["node"]
    );
    for call in calls {
        let decl = &call["declaration"];
        for row in call["attempts"].as_array().unwrap() {
            assert!(
                row["work_through_attempt"].as_u64().unwrap()
                    <= decl["instructions"].as_u64().unwrap()
            );
            assert!(
                row["attempt_trace_bits"].as_u64().unwrap() <= decl["trace_bits"].as_u64().unwrap()
            );
        }
    }
    let before = s.step_costs();
    assert!(qlm_block::invoke::scoped::invocations(&s, &mut |_, _| Err(
        qlm_block::cycle::selection::EligibilityError::Cancelled
    ))
    .is_err());
    assert_eq!(before, s.step_costs());
    let (p, e) = s.next_with_evidence().unwrap();
    assert!(e.uncovered_steps.is_empty());
    assert_eq!(e.decisions.len(), 6);
    assert_eq!(e.decisions[5].terms["column"], 11);
    assert_eq!(
        e.decisions[5].terms["source"],
        calls[5]["attempts"][0]["node"]
    );
    let (mut cold, t) = opening(&frozen(), 24);
    append(&mut cold, &t, "D F F G");
    assert_eq!(receipts(&cold), actual);
    assert_eq!(
        scores(&mut cold, 11),
        p.into_iter().map(f64::to_bits).collect::<Vec<_>>()
    );
}

#[test]
fn additional_evidence_separates_the_two_stock_address_controls() {
    let mut results = Vec::new();
    for label in ["one-control", "one-single", "one-control"] {
        let c = reissue(variant(label));
        let mut rows = vec![];
        for first in ["B", "C"] {
            let (mut s, t) = prepare(&c, 24);
            append(
                &mut s,
                &t,
                &format!("{first} holds D . A holds B . F holds C . G holds H . final A holds"),
            );
            let early = s.next_log_probs().unwrap();
            assert!(!waits(&s).demands.is_empty());
            assert!(s.push_unscored_from(1, Statistical).is_err());
            append(&mut s, &t, "D F B G");
            let expected = if first == "B" && label == "one-control" {
                5
            } else {
                6
            };
            rows.push((early, scores(&mut s, expected)));
        }
        assert_eq!(rows[0].0, rows[1].0);
        assert_eq!(rows[0].1 == rows[1].1, label == "one-single");
        results.push(rows);
    }
    assert_eq!(results[0], results[2]);
}

#[test]
fn removed_or_cyclic_dependencies_cannot_fall_back_to_base() {
    for value in [json!(0), json!(99), Value::Null] {
        let mut d = variant("serial-control");
        d["wiring"]["calls"][0]["operands"][0] = json!({"step":value,"output":0});
        let c = reissue(d);
        assert!(Model::from_checkpoint(&c).is_err());
        assert!(
            Sections::from_checkpoint(&c)
                .and_then(
                    |s| Composition::from_sections(s, &c.vocab).map_err(qlm_format::Error::Format)
                )
                .is_err()
        );
    }
}

fn reversed(mut d: Value) -> Value {
    let n = d["wiring"]["calls"].as_array().unwrap().len();
    let remap = |v: &mut Value| *v = json!(n - 1 - v.as_u64().unwrap() as usize);
    let rows = d["wiring"]["calls"].as_array_mut().unwrap();
    rows.reverse();
    for r in rows {
        for arg in r["operands"].as_array_mut().unwrap() {
            if let Some(target) = arg.get_mut("step") {
                remap(target);
            }
        }
    }
    remap(&mut d["wiring"]["output"]);
    if let Some(s) = d.get_mut("select") {
        remap(&mut s["test"]);
        remap(&mut s["otherwise"]);
    }
    d["views"].as_array_mut().unwrap().reverse();
    d
}

#[test]
fn persisted_dependencies_determine_the_schedule_and_the_query() {
    let mut result = None;
    for declaration in [
        variant("serial-control"),
        reversed(variant("serial-control")),
    ] {
        let c = reissue(declaration);
        let (mut s, t) = opening(&c, 24);
        let mut history = vec![];
        for part in ["", "D F", "B G", "F A", "G C"] {
            if !part.is_empty() {
                append(&mut s, &t, part);
            }
            let events = receipts(&s);
            let root = &events["calls"][0]["attempts"][0];
            let routes = root["lookups"].as_array().unwrap();
            assert!(routes.len() >= 2);
            for pair in routes.windows(2) {
                assert_eq!(pair[0]["target"], pair[1]["key"]);
            }
            let offer = events["calls"]
                .as_array()
                .unwrap()
                .iter()
                .map(|e| (e["declaration"]["operator"].clone(), e["attempts"].clone()))
                .collect::<Vec<_>>();
            let bits = s
                .next_log_probs()
                .unwrap()
                .into_iter()
                .map(f64::to_bits)
                .collect::<Vec<_>>();
            history.push((waits(&s), offer, bits, s.step_costs()));
        }
        assert_ne!(
            history[0].0.demands[0].address,
            history[1].0.demands[0].address
        );
        assert_eq!(
            history[1].0,
            status::Status {
                remaining: history[1].0.remaining,
                ..history[2].0.clone()
            }
        );
        assert_eq!(history[1].2, history[2].2);
        assert_eq!(history[3].2, history[4].2);
        scores(&mut s, 1);
        assert_eq!(&history, result.get_or_insert(history.clone()));
    }
}

#[test]
fn bounded_reactivation_rejects_atomically_and_can_be_retried() {
    let c = reissue(variant("branch-control"));
    let ready = || {
        let (mut s, t) = opening(&c, 13);
        append(&mut s, &t, "D");
        s
    };
    let mut expected = ready();
    let original = expected.allowance();
    expected.push_unscored_from(5, Observed).unwrap();
    let mut charged = ready();
    let mut short = original;
    short.nodes_per_token = 0;
    charged = charged.with_allowance(short);
    let before = (
        charged.record(),
        charged.step_costs(),
        receipts(&charged),
        charged.last_writes().clone(),
    );
    assert!(charged.push_unscored_from(5, Observed).is_err());
    assert_eq!(
        before,
        (
            charged.record(),
            charged.step_costs(),
            receipts(&charged),
            charged.last_writes().clone()
        )
    );
    let mut retried = charged.with_allowance(original);
    retried.push_unscored_from(5, Observed).unwrap();
    assert_eq!(receipts(&retried), receipts(&expected));
    let seen = std::cell::Cell::new(0);
    ready()
        .push_unscored_cancellable(5, Some(Observed), &|| {
            seen.set(seen.get() + 1);
            false
        })
        .unwrap();
    assert!(seen.get() > 1);
    for stop in [1, seen.get() / 2, seen.get()] {
        let mut s = ready();
        let before = receipts(&s);
        let at = std::cell::Cell::new(0);
        assert!(s
            .push_unscored_cancellable(5, Some(Observed), &|| {
                at.set(at.get() + 1);
                at.get() >= stop
            })
            .is_err());
        assert_eq!(receipts(&s), before);
        assert!(!s.broken());
        s.push_unscored_from(5, Observed).unwrap();
        assert_eq!(receipts(&s), receipts(&expected));
        assert_eq!(s.step_costs(), expected.step_costs());
        assert!(s.replay_difference().unwrap().is_none());
    }
}

#[test]
fn activated_and_inactive_results_are_both_inspectable() {
    let c = reissue(variant("branch-control"));
    let run = |pairs: &str| {
        let (mut s, t) = opening(&c, 24);
        append(&mut s, &t, pairs);
        s
    };
    let mut original = run("D C C A");
    let prior = scores(&mut original, 1);
    let mut s = run("D C C A D H");
    let revised = scores(&mut s, 7);
    assert_ne!(prior, revised);
    let a = receipts(&s);
    assert_eq!(a["calls"][1]["attempts"].as_array().unwrap().len(), 3);
    let attempts = a["calls"][1]["attempts"].as_array().unwrap();
    assert_eq!(
        a["calls"][1]["dependencies_current"],
        json!([attempts[2]["node"]])
    );
    let initial = receipts(&original);
    assert_eq!(
        initial["calls"][1]["dependencies_current"],
        json!([attempts[1]["node"]])
    );
    assert_eq!(initial["calls"][1]["attempts"], json!(&attempts[..2]));
    let mut restored = run("D C C A");
    assert_eq!(scores(&mut restored, 1), prior);
    assert_eq!(receipts(&restored), receipts(&original));
    assert_eq!(receipts(&run("D C C A D H")), a);
}

#[path = "graph_calls/admission.rs"]
mod admission;

#[test]
fn delivery_exhaustion_stops_inspection_without_touching_the_session() {
    use qlm_block::invoke::scoped::bounded_invocations;
    let (mut session, text) = prepare(&frozen(), 24);
    for input in ["", OPEN, "D F", "F C"] {
        if !input.is_empty() {
            append(&mut session, &text, input);
        }
        let expected = receipts(&session);
        let size = serde_json::to_vec(&expected).unwrap().len() as u64;
        let mut prefix = expected.clone();
        let calls = prefix["calls"].take();
        prefix["calls"] = json!([]);
        let mut cuts = vec![0, 1];
        for entry in calls.as_array().unwrap() {
            let cap = serde_json::to_vec(&prefix).unwrap().len() as u64;
            cuts.extend([cap - 1, cap]);
            prefix["calls"].as_array_mut().unwrap().push(entry.clone());
        }
        assert_eq!(prefix, expected);
        cuts.push(size - 1);
        let inspect = |cap| {
            let mut trace = Vec::new();
            let answer = bounded_invocations(&session, cap, &mut |n, h| {
                trace.push((n, h));
                Ok(())
            });
            (answer, trace)
        };
        let (result, trace) = inspect(size);
        assert_eq!(result.unwrap(), (expected.clone(), size));
        let mut ordinary = Vec::new();
        qlm_block::invoke::scoped::invocations(&session, &mut |n, h| {
            ordinary.push((n, h));
            Ok(())
        })
        .unwrap();
        assert_eq!(trace, ordinary);
        let mut previous = 0;
        for cap in cuts {
            let (failure, partial) = inspect(cap);
            assert!(failure.unwrap_err().contains("exceeds byte limit"));
            assert!(trace.starts_with(&partial));
            assert!(partial.len() >= previous);
            if cap <= 1 {
                assert!(partial.len() < trace.len());
            }
            previous = partial.len();
        }
        assert_eq!(inspect(size + 1), inspect(size));
        assert_eq!(receipts(&session), expected);
        assert!(session.replay_difference().unwrap().is_none());
    }
}

#[path = "graph_calls/reuse.rs"]
mod reuse;

#[path = "graph_calls/expression.rs"]
mod expression;

/// The frozen composition with its calls' simultaneous store capacity replaced.
fn with_store_bits(store_bits: u64) -> Checkpoint {
    let mut graph = frozen().manifest["config"]["graph_calls"].clone();
    graph["wiring"]["store_bits"] = json!(store_bits);
    reissue(graph)
}

/// The receipts without the declared limits, which the cases below vary.
fn undeclared(mut receipts: Value) -> Value {
    for call in receipts["calls"].as_array_mut().unwrap() {
        call["declaration"] = Value::Null;
    }
    receipts["model"] = Value::Null;
    receipts
}

/// The store a retried link read needs: its frame after the read holds two references.
const RETRY_STORE_BITS: u64 = 129;
const RETRY_REFUSED: &str = "insufficient capacity for a node retry";

#[test]
fn a_demand_is_published_exactly_when_its_retry_fits_the_store() {
    let (mut reference, t) = opening(&frozen(), 24);
    append(&mut reference, &t, "D F");

    let (mut exact, t) = opening(&with_store_bits(RETRY_STORE_BITS), 24);
    assert_eq!(waits(&exact).demands.len(), 1);
    append(&mut exact, &t, "D F");
    assert_eq!(
        undeclared(receipts(&exact)),
        undeclared(receipts(&reference))
    );
    assert!(exact.replay_difference().unwrap().is_none());

    // One bit short: the first attempt would still run, but its retry could not, so no demand is published.
    let (mut short, t) = prepare(&with_store_bits(RETRY_STORE_BITS - 1), 24);
    let refusal = (t.encode(OPEN).unwrap().into_iter())
        .find_map(|w| short.push_unscored_from(w, Observed).err())
        .map(|e| format!("{e:?}"));
    assert!(refusal.is_some_and(|e| e.contains(RETRY_REFUSED)));
    assert!(waits(&short).demands.is_empty());
}
