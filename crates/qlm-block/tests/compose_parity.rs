//! The native composition (qlm_block::compose), parity with the numpy references run unchanged
//! on synthetic data: the mask evidence term against q-lm-arch v6/entcons.py
//! (fixtures/compose.json), and the slot decision rules and the slot stage against v6/state.py
//! (fixtures/slot_state.json: the reference's own decisions at every position, its output
//! distributions and its final state). Sessions, contracts, errors and limits: compose.rs.

use qlm_block::compose::*;
use qlm_block::slots::read::Key;
use qlm_block::*;
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

/// One Entity per word, created at its first mention: the identity policy these tests declare (C3, S2a).
const IDENTITY: qlm_block::compose::IdentityPolicy = qlm_block::compose::IdentityPolicy {
    lexical: 1.0,
    introduced: 1.0,
    introduced_beside: 0.0,
    max_candidates: 1,
    max_assignments: 1,
};

fn json(s: &str) -> Value {
    serde_json::from_str(s).expect("fixture json")
}
fn u32s(v: &Value) -> Vec<u32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect()
}
fn bools(v: &Value) -> Vec<bool> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_bool().unwrap())
        .collect()
}
fn f64s(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}
fn key(v: &Value) -> Key {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_i64().unwrap())
        .collect()
}
fn counts(v: &Value) -> BTreeMap<u32, f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|p| (p[0].as_u64().unwrap() as u32, p[1].as_f64().unwrap()))
        .collect()
}
fn keyed(v: &Value) -> HashMap<Key, f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|p| (key(&p[0]), p[1].as_f64().unwrap()))
        .collect()
}

/// The fixtures' stand-in model: raw_j = 3 sin(0.37 j + 0.1 pos), normalised.
fn base_lp(pos: usize, v: usize) -> Vec<f64> {
    let raw: Vec<f64> = (0..v)
        .map(|j| 3.0 * (0.37 * j as f64 + 0.1 * pos as f64).sin())
        .collect();
    let lz = qlm_block::maths::logsumexp(&raw);
    raw.iter().map(|x| x - lz).collect()
}

fn max_diff(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| if x == y { 0.0 } else { (x - y).abs() })
        .fold(0.0, f64::max)
}

#[test]
fn mask_evidence_matches_the_reference() {
    let f = json(include_str!("fixtures/compose.json"));
    let v = f["vocab"].as_u64().unwrap() as usize;
    let end = f["end"].as_u64().unwrap() as u32;
    let mask = Arc::new(bools(&f["mask"]));
    let mut n = 0;
    for (_, c) in f["configs"].as_object().unwrap() {
        let cfg = MaskEvidenceConfig {
            g_new: c["g_new"].as_f64().unwrap(),
            g_old: c["g_old"].as_f64().unwrap(),
            after_segments: 1,
        };
        for run in c["runs"].as_array().unwrap() {
            let s = MaskEvidence::new(cfg.clone(), mask.clone(), end).unwrap();
            let mut d = Document::new(qlm_block::state::StateBudgets {
                max_nodes: 64,
                max_edges: 64,
                max_dense_values: 0,
            });
            for (pos, st) in run.as_array().unwrap().iter().enumerate() {
                let out = s.apply_to(&d.graph(), &base_lp(pos, v)).unwrap();
                assert!(max_diff(&out, &f64s(&st["out"])) < 1e-12, "position {pos}");
                let t = st["tok"].as_u64().unwrap() as u32;
                d.push(t).unwrap();
                n += 1;
            }
        }
    }
    assert!(n > 300);
}

/// The Entity label type of a document's graph.
fn label_of(d: &Document) -> qlm_block::state::TypeId {
    d.graph().types.get(qlm_block::cycle::ENTITY_WORD).unwrap()
}

/// The slot fixture's settings (tests/fixtures/slot_state.py): pronouns 20 and 21, label 27,
/// question 28; topic on for learned_em only.
fn rules_for(name: &str) -> SlotRulesConfig {
    SlotRulesConfig {
        max_versions: 4,
        identity: IDENTITY,
        topic: name == "learned_em",
        pronouns: vec![20, 21],
        label: Some(27),
        question: Some(28),
    }
}

fn slot_data(f: &Value, c: &Value) -> SlotConfig {
    SlotConfig {
        slot_of: u32s(&f["slot_of"]),
        value: bools(&f["value"]),
        addressable: bools(&f["addressable"]),
        recency: c["recency"].as_f64().unwrap(),
        rho: c["rho"].as_f64().unwrap(),
        carry: c["carry"].as_bool().unwrap(),
        consume: c["consume"].as_bool().unwrap(),
    }
}

fn read_tables(f: &Value, t: &Value, beta: f64) -> ReadTables {
    ReadTables {
        context: 2,
        gate: qlm_block::slots::Columns {
            n: keyed(&t["n"]),
            hit: keyed(&t["hit"]),
            lam: keyed(&t["lam"]),
        },
        a: f["lam_a"].as_f64().unwrap(),
        b: f["lam_b"].as_f64().unwrap(),
        classes: t["classes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| ((key(&c[0]), c[1].as_u64().map(|q| q as u32)), counts(&c[2])))
            .collect(),
        n_classes: f["n_classes"].as_u64().unwrap() as usize,
        post: t["post"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| (key(&p[0]), counts(&p[1])))
            .collect(),
        post_k: f["post_k"].as_f64().unwrap(),
        beta,
    }
}

fn opt(v: &Value) -> Option<u32> {
    v.as_u64().map(|x| x as u32)
}

#[test]
fn slot_rules_make_the_reference_decisions() {
    let f = json(include_str!("fixtures/slot_state.json"));
    let end = f["end"].as_u64().unwrap() as u32;
    let mut checked = 0;
    for (name, c) in f["configs"].as_object().unwrap() {
        let cfg = slot_data(&f, c);
        let rules = SlotRules::new(rules_for(name));
        for run in c["runs"].as_array().unwrap() {
            // Focus needs only membership. Derive that independently from the
            // recorded commits, without calling the implementation under test.
            let mut keys = std::collections::BTreeSet::new();
            let mut span = Vec::new();
            let (mut last, mut cond) = (None, None);
            for st in run["steps"].as_array().unwrap() {
                let focus = rules.focus(&span, &cfg, |w| keys.contains(&w), last);
                assert_eq!(focus, u32s(&st["focus"]), "{name}: focus");
                assert_eq!(cond, opt(&st["cond"]), "{name}: condition");
                let tok = st["tok"].as_u64().unwrap() as u32;
                if tok != end {
                    span.push(tok);
                } else {
                    let write = rules.writes(&span);
                    let carry = rules.focus(&span, &cfg, |w| keys.contains(&w), last);
                    let subject = if write {
                        rules.subject(&span, &cfg, last)
                    } else {
                        None
                    };
                    let cm = &st["commit"];
                    assert_eq!(write, cm["write"].as_bool().unwrap(), "{name}: write");
                    assert_eq!(subject, opt(&cm["subject"]), "{name}: subject");
                    assert_eq!(carry, u32s(&cm["carry"]), "{name}: carry");
                    if let Some(owner) = opt(&cm["subject"]).filter(|_| write) {
                        for &w in &span {
                            if w != owner && cfg.value[w as usize] {
                                keys.insert(owner);
                                if cfg.addressable[w as usize] {
                                    keys.insert(w);
                                }
                            }
                        }
                    }
                    if subject.is_some() {
                        last = subject;
                    }
                    cond = rules.condition(&span);
                    span.clear();
                }
                checked += 1;
            }
        }
    }
    assert!(checked > 500);
}

fn state_of(entries: impl IntoIterator<Item = (u32, BTreeMap<u32, Fact>)>) -> Vec<Value> {
    entries
        .into_iter()
        .map(|(k, s)| {
            let slots: Vec<Value> = s
                .iter()
                .map(|(&c, x)| serde_json::json!([c, x.value, x.time]))
                .collect();
            serde_json::json!([k, slots])
        })
        .collect()
}

/// Run under the original 64-node limit through the first refusal.
/// Verify atomicity before reserving one request per possible version.
/// The extra room is local to this test document.
fn settle_with_requests(
    g: &mut qlm_block::state::Graph,
    token: usize,
    writes: &[qlm_block::cycle::GraphWrite],
    exhausted: &mut usize,
) {
    use qlm_block::cycle::{apply_writes, WriteRefusal};
    if writes.is_empty() {
        return;
    }
    let before = g.clone();
    if let Err(e) = apply_writes(g, Some(token), writes) {
        assert_eq!(e, WriteRefusal::Budget("max_nodes"));
        assert_eq!(g.first_difference(&before, &|_| false), None);
        assert_eq!(g.mutation_revision(), before.mutation_revision());
        let mut limits = g.state_budgets().unwrap();
        assert_eq!(limits.max_nodes, 64);
        limits.max_nodes += 64;
        g.set_state_budgets(limits);
        *exhausted += 1;
        apply_writes(g, Some(token), writes).unwrap();
    }
}

#[test]
fn the_slot_step_matches_the_reference() {
    let mut exhausted = 0;
    let f = json(include_str!("fixtures/slot_state.json"));
    let v = f["vocab"].as_u64().unwrap() as usize;
    let end = f["end"].as_u64().unwrap() as u32;
    for name in ["learned_em", "learned_counts_consume_beta"] {
        let c = &f["configs"][name];
        let sc = SlotStageConfig {
            recency: c["recency"].as_f64().unwrap(),
            rho: c["rho"].as_f64().unwrap(),
            carry: c["carry"].as_bool().unwrap(),
            consume: c["consume"].as_bool().unwrap(),
            rules: rules_for(name),
        };
        let tab = read_tables(&f, &c["tables"], c["beta"].as_f64().unwrap());
        let mut worst = 0.0f64;
        for run in c["runs"].as_array().unwrap() {
            let s = SlotStep::new(
                slot_data(&f, c),
                Arc::new(tab.clone().resolve().unwrap()),
                &sc,
                end,
            )
            .unwrap();
            let mut d = Document::new(qlm_block::state::StateBudgets {
                max_nodes: 64,
                max_edges: 64,
                max_dense_values: 0,
            });
            qlm_block::slots::declare_relations(&mut d.graph_mut(), &[s.declared()]);
            for (pos, st) in run["steps"].as_array().unwrap().iter().enumerate() {
                // everything the step reads is on the document's graph: its Token nodes, the memory, and the
                // edges earlier settlements wrote
                assert_eq!(s.focus(&d.graph()).unwrap(), u32s(&st["focus"]));
                worst = worst.max(max_diff(
                    &s.read(&d.graph(), &base_lp(pos, v)).unwrap(),
                    &f64s(&st["out"]),
                ));
                let t = st["tok"].as_u64().unwrap() as u32;
                let writes = s.writes(&d.graph(), t).unwrap();
                d.push(t).unwrap();
                let mut g = d.graph_mut();
                let token = *g.token_nodes().last().unwrap();
                settle_with_requests(&mut g, token, &writes, &mut exhausted);
            }
            let want: Vec<Value> = run["state"].as_array().unwrap().clone();
            let got = state_of(SlotView::of(&d.graph()).entries().unwrap());
            assert_eq!(got, want, "{name}: final state");
        }
        assert!(worst < 1e-12, "{name}: max |diff| {worst:e}");
    }
    // Retaining resolved duplicate requests also exhausts a seventh document.
    assert_eq!(exhausted, 7);
}

/// A causal intervention on the working graph (review A2/D1; the owner's graph-state test): the slot read takes
/// its memory from the graph alone, so re-pointing one slot relation in the graph, with the text (the Token nodes)
/// unchanged, changes the next-word distribution: mass moves from the old value to the new one. Control:
/// re-writing the same relation never weakens it. The new value is outside the focus
/// (the read excludes focused words by design). The edit is an ordinary graph write
/// (labelled Supplied, op "intervention"); no mechanism is added.
#[test]
fn editing_a_slot_relation_in_the_graph_changes_the_prediction() {
    let mut exhausted = 0;
    let f = json(include_str!("fixtures/slot_state.json"));
    let v = f["vocab"].as_u64().unwrap() as usize;
    let end = f["end"].as_u64().unwrap() as u32;
    let (mut tested, mut fell) = (0, 0);
    let mut edits_refused = 0;
    for name in ["learned_em", "learned_counts_consume_beta"] {
        let c = &f["configs"][name];
        let sc = SlotStageConfig {
            recency: c["recency"].as_f64().unwrap(),
            rho: c["rho"].as_f64().unwrap(),
            carry: c["carry"].as_bool().unwrap(),
            consume: c["consume"].as_bool().unwrap(),
            rules: rules_for(name),
        };
        let cfg = slot_data(&f, c);
        let tab = read_tables(&f, &c["tables"], c["beta"].as_f64().unwrap());
        for run in c["runs"].as_array().unwrap() {
            let s = SlotStep::new(
                cfg.clone(),
                Arc::new(tab.clone().resolve().unwrap()),
                &sc,
                end,
            )
            .unwrap();
            let mut d = Document::new(qlm_block::state::StateBudgets {
                max_nodes: 64,
                max_edges: 64,
                max_dense_values: 0,
            });
            qlm_block::slots::declare_relations(&mut d.graph_mut(), &[s.declared()]);
            for (pos, st) in run["steps"].as_array().unwrap().iter().enumerate() {
                let lp = base_lp(pos, v);
                let before = s.read(&d.graph(), &lp).unwrap();
                // a focused key with a slot whose class has another value word to point it at
                let focus = s.focus(&d.graph()).unwrap();
                let target = focus.iter().find_map(|&k| {
                    let slots = SlotView::of(&d.graph()).slots(k).unwrap()?;
                    slots.iter().find_map(|(&class, fact)| {
                        let new = (0..v as u32).find(|&w| {
                            w != fact.value
                                && w != k
                                && !focus.contains(&w)
                                && cfg.value[w as usize]
                                && cfg.slot_of[w as usize] == class
                        })?;
                        Some((k, class, fact.value, new, fact.time))
                    })
                });
                // only where the read raises the slot's value above the base (log-probabilities; the memory is addressed here)
                let target = target.filter(|t| before[t.2 as usize] > lp[t.2 as usize]);
                if let Some((k, class, old, new, _time)) = target {
                    let ids = |g: &qlm_block::state::Graph| -> Vec<String> {
                        g.token_nodes()
                            .iter()
                            .map(|&n| format!("{:?}", g.token(n)))
                            .collect()
                    };
                    let tokens = ids(&d.graph());
                    // Score every arm with the same fixed ceiling. The old 64-node
                    // limit is a separate atomicity check, never a scoring arm.
                    let mut control = d.graph().clone();
                    let mut limits = control.state_budgets().unwrap();
                    limits.max_nodes = 128;
                    control.set_state_budgets(limits);
                    let reference = s.read(&control, &lp).unwrap();
                    assert!(before
                        .iter()
                        .zip(&reference)
                        .all(|(a, b)| a.to_bits() == b.to_bits()));
                    let before = reference;
                    // an intervention through the edit API: a new version of the slot at the memory's clock
                    let mut edit = |value: u32| {
                        let mut g2 = d.graph().clone();
                        use qlm_block::compose::slot_edit::{set_slot, SlotEditError};
                        let write = |g: &mut qlm_block::state::Graph| {
                            set_slot(g, &cfg, (4, &IDENTITY), k, class, value)
                        };
                        // The extra incidences can exhaust settlement before
                        // the original edit at 64. Also test each edit exactly
                        // at a full graph, independently of the scoring arm.
                        let mut full = limits;
                        full.max_nodes = g2.len() - g2.token_nodes().len();
                        g2.set_state_budgets(full);
                        let snapshot = g2.clone();
                        assert!(matches!(
                            write(&mut g2),
                            Err(SlotEditError::Write(
                                qlm_block::cycle::WriteRefusal::Budget("max_nodes")
                            ))
                        ));
                        assert_eq!(g2.first_difference(&snapshot, &|_| false), None);
                        assert_eq!(g2.mutation_revision(), snapshot.mutation_revision());
                        edits_refused += 1;
                        let mut g2 = control.clone();
                        write(&mut g2).unwrap();
                        assert_eq!(ids(&g2), tokens, "the text is unchanged");
                        s.read(&g2, &lp).unwrap()
                    };
                    // restating the same value is a newer statement of it: it never loses mass (the slot's other
                    // relations may age relative to it)
                    let same = edit(old);
                    assert!(
                        same[old as usize] >= before[old as usize],
                        "{name} pos {pos}: restating the same relation never weakens it"
                    );
                    let after = edit(new);
                    assert_ne!(after, before);
                    assert!(
                        after[new as usize] > before[new as usize],
                        "{name} pos {pos}: mass moves to the new value"
                    );
                    // the old value loses mass, except where the memory still reaches it by another relation (e.g. a
                    // hop through the new value's own slots): counted, not asserted per case
                    if after[old as usize] < before[old as usize] {
                        fell += 1;
                    }
                    tested += 1;
                }
                let t = st["tok"].as_u64().unwrap() as u32;
                let writes = s.writes(&d.graph(), t).unwrap();
                d.push(t).unwrap();
                let mut g = d.graph_mut();
                let token = *g.token_nodes().last().unwrap();
                settle_with_requests(&mut g, token, &writes, &mut exhausted);
            }
        }
    }
    // Retaining resolved duplicate requests also exhausts a seventh document.
    assert_eq!(exhausted, 7);
    assert_eq!(edits_refused, 2 * tested);
    assert!(tested > 0, "the fixture reaches addressed slot values");
    assert!(
        10 * fell >= 9 * tested,
        "the old value loses mass in {fell} of {tested}"
    );
    eprintln!("interventions tested: {tested}; the old value lost mass in {fell}");
}

#[test]
fn slot_settlement_credits_the_actual_supporting_entities() {
    use qlm_block::cycle::{apply_writes, ENTITY_WORD};
    use qlm_block::state::{Mode, NodeKind, Provenance, StateBudgets};
    let f = json(include_str!("fixtures/slot_state.json"));
    let c = &f["configs"]["learned_em"];
    let mut stage = SlotStageConfig {
        recency: 0.5,
        rho: 0.,
        carry: false,
        consume: false,
        rules: rules_for("learned_em"),
    };
    // the fixture duplicates the value label (two Entities carry word 2): a mention of it has two candidates
    stage.rules.identity.max_candidates = 2;
    let tab = read_tables(&f, &c["tables"], c["beta"].as_f64().unwrap());
    let mut cfg = slot_data(&f, c);
    cfg.addressable[1] = true;
    let step = SlotStep::new(
        cfg,
        Arc::new(tab.resolve().unwrap()),
        &stage,
        f["end"].as_u64().unwrap() as u32,
    )
    .unwrap();
    for (left, right, want) in [
        (1, 2, vec![(3, 0.5), (4, 1.)]),
        (2, 1, vec![(3, 1.), (4, 0.5)]),
        (2, 2, vec![(3, 1.), (4, 1.)]),
        (0, 2, vec![(4, 1.)]),
    ] {
        let mut d = Document::new(StateBudgets {
            max_nodes: 16,
            max_edges: 8,
            max_dense_values: 0,
        });
        qlm_block::slots::declare_relations(&mut d.graph_mut(), &[step.declared()]);
        d.push(1).unwrap();
        {
            let mut g = d.graph_mut();
            let label = g.types.id(ENTITY_WORD);
            // Duplicate both the source and destination labels. An unrelated
            // Token also carries the target label and must receive no credit.
            g.set_attr(0, label, qlm_alu::Value::int(2)).unwrap();
            for w in [1, 1, 2, 2, 3] {
                let n = g
                    .add_node(
                        NodeKind::Entity,
                        Provenance {
                            mode: Mode::Supplied,
                            by: None,
                            op: "fixture".into(),
                        },
                    )
                    .unwrap();
                g.set_attr(n, label, qlm_alu::Value::int(w)).unwrap();
            }
            // each source's class-0 version at revision `t` (none at 0) and its class-1 version at revision 2
            let bind = |g: &mut qlm_block::state::Graph, source, class, target, revision| {
                let b = qlm_block::slots::Binding {
                    source,
                    class,
                    target,
                    revision,
                };
                qlm_block::slots::commit_binding(g, b, 2).unwrap();
            };
            for (src, dst, t) in [(1, 3, left), (2, 4, right)] {
                if t > 0 {
                    bind(&mut g, src, 0, dst, t);
                }
                bind(&mut g, src, 1, 5, 2);
            }
        }
        // both sources carry word 1: the read takes one referent, so it refuses rather than pool them (C3, S2a)
        assert_eq!(
            step.writes(&d.graph(), 2).unwrap_err(),
            "word 1 labels 2 Entities: a slot read takes one referent"
        );
        // relabel the second source: the read is entity 1's alone, crediting only what entity 1 supports
        let sole_word = 6;
        let label = label_of(&d);
        d.graph_mut()
            .set_attr(2, label, qlm_alu::Value::int(sole_word))
            .unwrap();
        let writes = step.writes(&d.graph(), 2).unwrap();
        d.push(2).unwrap();
        let mut g = d.graph_mut();
        let token = *g.token_nodes().last().unwrap();
        apply_writes(&mut g, Some(token), &writes).unwrap();
        let actual: Vec<_> = (g
            .types
            .get(SLOT_READ)
            .map(|r| g.edges(token, r))
            .unwrap_or_default()
            .iter())
        .map(|e| e.dst)
        .collect();
        // entity 1's supported value (node 3, class 0) when it has one; never entity 2's (node 4), never Token 0
        let supported: Vec<_> = (want.iter()).map(|w| w.0).filter(|&n| n == 3).collect();
        assert_eq!(actual, supported, "{left} {right}");
    }
}

#[test]
fn slot_support_at_width_and_beyond_is_all_or_nothing() {
    use qlm_block::cycle::{Operator, ENTITY_WORD};
    use qlm_block::state::{Mode, NodeKind, Provenance, StateBudgets};
    let f = json(include_str!("fixtures/slot_state.json"));
    let c = &f["configs"]["learned_em"];
    let mut stage = SlotStageConfig {
        recency: 0.5,
        rho: 0.,
        carry: false,
        consume: false,
        rules: rules_for("learned_em"),
    };
    let tab = read_tables(&f, &c["tables"], c["beta"].as_f64().unwrap());
    let mut cfg = slot_data(&f, c);
    cfg.addressable[1] = false;
    let width = cfg.slot_of.len();
    // the fixture writes width + 1 value Entities carrying word 2: a mention of it has that many candidates
    stage.rules.identity.max_candidates = width + 1;
    let step = SlotStep::new(
        cfg,
        Arc::new(tab.resolve().unwrap()),
        &stage,
        f["end"].as_u64().unwrap() as u32,
    )
    .unwrap();
    // each supporting path can pin both hops' versions beside its read edge, and the Token holds its identity set
    assert_eq!(step.token_room(), (0, 3 * width + 3 + width + 1));
    // three entities, then one value entity and one version node per slot
    let mut d = Document::new(StateBudgets {
        max_nodes: 2 * width + 6,
        max_edges: width + 3,
        max_dense_values: 0,
    });
    // this test binds every class up to the vocabulary's width, and one beyond it
    qlm_block::slots::declare_relations(
        &mut d.graph_mut(),
        &[qlm_block::slots::Declared::SlotClasses(width as u32 + 1)],
    );
    d.push(1).unwrap();
    let mut g = d.graph_mut();
    let label = g.types.id(ENTITY_WORD);
    g.set_attr(0, label, qlm_alu::Value::int(1)).unwrap();
    let prov = Provenance {
        mode: Mode::Supplied,
        by: None,
        op: "fixture".into(),
    };
    // Two Entities, the second the one referent of word 1 (C3, S2a: a read takes one referent; Token 0 carries the
    // label and is never one). An invalid target must fail the checked read, without an unwrap in focus discovery.
    for w in [3, 1] {
        let n = g.add_node(NodeKind::Entity, prov.clone()).unwrap();
        g.set_attr(n, label, qlm_alu::Value::int(w)).unwrap();
    }
    let rel = g.types.id("slot/0");
    g.add_edge(2, rel, 0, 1.).unwrap();
    assert_eq!(step.focus(&g).unwrap(), [1]);
    assert!(step.writes(&g, 2).is_err());
    g.remove_edges(2, rel).unwrap();
    for i in 0..=width {
        let n = g.add_node(NodeKind::Entity, prov.clone()).unwrap();
        g.set_attr(n, label, qlm_alu::Value::int(2)).unwrap();
        let b = qlm_block::slots::Binding {
            source: 2,
            class: i as u32,
            target: n,
            revision: 1,
        };
        qlm_block::slots::commit_binding(&mut g, b, 1).unwrap();
        if i + 1 == width {
            // one read edge per supported value, each with its dependency on the version it went through
            let w = step.writes(&g, 2).unwrap();
            let reads = (w.iter())
                .filter(|x| matches!(x, qlm_block::cycle::GraphWrite::Edge { relation, .. } if relation == SLOT_READ))
                .count();
            // and the accepted word's mention gets its identity set
            assert_eq!((reads, w.len()), (width, 2 * width + 1));
        }
    }
    assert_eq!(step.writes(&g, 2).unwrap_err(), "slot offer width exceeded");
    assert!(step.read(&g, &base_lp(0, width)).is_err());
    assert!(g.types.get(SLOT_READ).is_none());
}
