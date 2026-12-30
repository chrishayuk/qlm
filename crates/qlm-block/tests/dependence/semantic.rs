//! Fixed development cases. Exercise the composed engine with arithmetic disabled.
use super::*;
use qlm_block::compose::edit_request::GraphEditRequest as R;
use qlm_block::cycle::identity::candidates;
use qlm_block::slots::{SlotView, SLOT_PREFIX};
use qlm_block::state::sequence::{IN_SENTENCE, PRECEDES};
use std::collections::BTreeMap;
mod permutation;
mod score;
use score::*;
type Live = ComposedSession<Arc<Model>>;

fn setup(m: &Model, ambiguous: bool) -> Composition {
    let mut cfg = config(m);
    cfg.numeric = None;
    cfg.spell = None;
    cfg.unk = None;
    cfg.stages.retain(|x| matches!(x, StageConfig::Slots(_)));
    let StageConfig::Slots(stage) = &mut cfg.stages[0] else {
        unreachable!()
    };
    if ambiguous {
        stage.rules.identity = IdentityPolicy {
            introduced_beside: 1.,
            max_candidates: 3,
            max_assignments: 9,
            ..IDENTITY
        };
    }
    let mut d = data(m);
    d.numeric = None;
    d.words = None;
    d.char_ngram = None;
    d.exact = None;
    d.evidence_mask = None;
    Composition::new(cfg, d, m.v1()).unwrap()
}

fn session(c: &Composition, m: &Arc<Model>, words: &[u32]) -> Live {
    let mut s = c
        .session_with(m.clone(), Policy::Threshold, 200, None)
        .unwrap();
    for &w in words {
        s.push(w).unwrap();
    }
    s
}

fn row(s: &mut Live) -> Vec<f64> {
    s.next_log_probs().unwrap()
}

#[test]
fn ownership_history_and_family_removal() {
    let m = model();
    let c = setup(&m, false);
    let words = [20, 5, 7, 22, 9, m.end() as u32];
    let probe = session(&c, &m, &words);
    // Pinned before milestone comparisons. Never choose targets from a model's output.
    let (key, class, old, other, replacement) = (7, 0, 9, 5, 15);
    let entries = probe.slot_entries().unwrap().unwrap();
    assert!(entries
        .iter()
        .any(|(k, v)| *k == key && v[&class].value == old));
    let run = |edits: &[R]| {
        measure(|| {
            let mut s = session(&c, &m, &words);
            let snapshot = |s: &Live| {
                let g = s.document().graph();
                let view = SlotView::of(&g);
                let source = view.referent(key).unwrap().unwrap();
                view.binding_at(source, class, u64::MAX).unwrap().unwrap()
            };
            let before = snapshot(&s);
            let version = {
                let g = s.document().graph();
                let rel = g.types.get(&format!("{SLOT_PREFIX}{class}")).unwrap();
                g.edges(before.source, rel)[0].dst
            };
            for e in edits {
                s.apply_graph_edit(e.clone()).unwrap();
            }
            if matches!(edits.first(), Some(R::SlotSet { key:k,.. }) if *k==key) {
                let after = snapshot(&s);
                assert_ne!(before.target, after.target);
                let g = s.document().graph();
                // A same-tick write shares its clock. Address the old version by node.
                let value = g
                    .types
                    .get(qlm_block::slots::versions::names::VALUE_OF)
                    .unwrap();
                assert!(!qlm_block::slots::versions::is_current(&g, version));
                assert_eq!(g.edges(version, value)[0].dst, before.target);
            }
            assert_eq!(s.document().tokens(), words);
            let lp = row(&mut s);
            assert_eq!(s.replay_difference().unwrap(), None);
            (
                vec![lp],
                json!({"source":before.source,"revision":before.revision,"version":version,"value_node":before.target,
        "edits":format!("{:?}",s.graph_edits()),"work":s.step_costs().work}),
            )
        })
    };
    let full = run(&[]);
    let transfer = R::SlotMove {
        key,
        class,
        to_key: other,
    };
    let moved = run(std::slice::from_ref(&transfer));
    compare("ownership/transfer", &[old], &full, &moved, Expect::Lower);
    let undo = run(&[
        transfer,
        R::SlotMove {
            key: other,
            class,
            to_key: key,
        },
    ]);
    compare("ownership/inverse", &[old], &full, &undo, Expect::Equal);
    let replace = run(&[R::SlotSet {
        key,
        class,
        value: replacement,
    }]);
    compare("history/old", &[old], &full, &replace, Expect::Lower);
    compare(
        "history/new",
        &[replacement],
        &replace,
        &full,
        Expect::Lower,
    );
    let independent = run(&[R::SlotSet {
        key: 27,
        class,
        value: replacement,
    }]);
    compare(
        "history/unrelated",
        &[old],
        &full,
        &independent,
        Expect::Equal,
    );
    let mut effects = BTreeMap::new();
    for family in ["identity", "slot", "joint", "all"] {
        // One fresh, unread position per arm. No session or cache survives the edit.
        let start = std::time::Instant::now();
        let mut s = session(&c, &m, &words);
        let mut cut = vec![];
        {
            let mut g = s.document().graph_mut();
            for src in 0..g.len() {
                let edges = g.outgoing(src).as_slice().to_vec();
                for e in &edges {
                    let name = g.types.name(e.rel);
                    let remove = match family {
                        "identity" => name == "identity",
                        "slot" => name.starts_with(SLOT_PREFIX),
                        "joint" => name == "identity" || name.starts_with(SLOT_PREFIX),
                        _ => !matches!(name, PRECEDES | IN_SENTENCE),
                    };
                    if remove {
                        cut.push((
                            src,
                            name.to_string(),
                            e.dst,
                            e.weight.to_bits(),
                            format!("{:?}", e.qualifier),
                        ));
                    }
                }
                for e in edges {
                    if cut
                        .iter()
                        .any(|(n, r, ..)| *n == src && r == g.types.name(e.rel))
                    {
                        g.remove_edges(src, e.rel).unwrap();
                    }
                }
            }
            assert!(!cut.is_empty());
            if family == "all" {
                for n in 0..g.len() {
                    assert!(g
                        .outgoing(n)
                        .as_slice()
                        .iter()
                        .all(|e| matches!(g.types.name(e.rel), PRECEDES | IN_SENTENCE)));
                }
            }
            assert_eq!(g.token_sequence().unwrap().len(), words.len());
        }
        let name = format!("ownership/remove-{family}");
        match s.next_log_probs() {
            Ok(lp) => {
                let arm = score::Arm {
                    rows: vec![lp],
                    witness: json!({"removed":cut,"work":s.step_costs().work}),
                    micros: start.elapsed().as_micros(),
                };
                effects.insert(family, compare(&name, &[old], &full, &arm, Expect::Lower));
            }
            Err(e) => {
                println!(
                    "GD001 {}",
                    json!({"case":name,"scheduled":1,"paired":0,"refused":1,"reason":e,"removed":cut})
                );
                panic!("{name} refused instead of scoring the removal: {e}");
            }
        }
    }
    let joint = effects
        .get("joint")
        .and_then(|j| Some(j - effects.get("identity")? - effects.get("slot")?));
    println!(
        "GD001 {}",
        json!({"case":"ownership/interaction","joint_minus_singles_bits":joint,
        "complete":joint.is_some_and(f64::is_finite)})
    );
    assert_eq!(effects.len(), 4, "a required removal was refused");
}

#[test]
fn coreference_and_alternatives() {
    let m = model();
    let c = setup(&m, true);
    let span = [20, 5, 7, 22, 9, m.end() as u32];
    let mut s = session(&c, &m, &span.repeat(2));
    let at = 2;
    for &w in &span[..=at] {
        s.push(w).unwrap();
    }
    let (mention, holder, new) = {
        let g = s.document().graph();
        let t = g.current().unwrap();
        let set = candidates(&g, t).unwrap();
        assert_eq!(set.len(), 3);
        let established = set
            .iter()
            .filter(|c| {
                g.outgoing(c.node)
                    .as_slice()
                    .iter()
                    .any(|e| g.types.name(e.rel).starts_with(SLOT_PREFIX))
            })
            .collect::<Vec<_>>();
        assert_eq!(established.len(), 1);
        let new = set
            .iter()
            .find(|c| c.reason == qlm_block::cycle::identity::IdentityReason::Introduced)
            .unwrap();
        (t, established[0].node, new.node)
    };
    let suffix = &span[at + 1..];
    let run = |to: &[usize], sham: bool| {
        measure(|| {
            let mut s = session(&c, &m, &span.repeat(2));
            for &w in &span[..=at] {
                s.push(w).unwrap();
            }
            for &dest in to {
                s.apply_graph_edit(R::MentionRepoint { mention, to: dest })
                    .unwrap();
            }
            if sham {
                let dest = s.document().graph().token_sequence().unwrap()[0];
                s.apply_graph_edit(R::ControlEdge {
                    from: mention,
                    to: dest,
                })
                .unwrap();
            }
            let mut rows = vec![];
            let mut support = vec![];
            for &w in suffix {
                rows.push(row(&mut s));
                s.push(w).unwrap();
                let g = s.document().graph();
                let t = g.current().unwrap();
                for r in crate::common::slots::read_support(&g, t) {
                    if r.identities
                        .iter()
                        .any(|&(n, e, _)| n == mention && e == holder)
                    {
                        support.push((rows.len() - 1, t, r.value, r.identities, r.versions));
                    }
                }
            }
            assert_eq!(s.replay_difference().unwrap(), None);
            (
                rows,
                json!({"mention":mention,"targets":to,"control":sham,"support":support,"work":s.step_costs().work}),
            )
        })
    };
    let open = run(&[], false);
    let bound = run(&[holder], false);
    let away = run(&[new], false);
    compare(
        "coreference/control",
        suffix,
        &open,
        &run(&[], true),
        Expect::Equal,
    );
    compare(
        "coreference/repeated",
        suffix,
        &bound,
        &run(&[holder, holder], false),
        Expect::Equal,
    );
    compare(
        "alternatives/keep-holder-only",
        suffix,
        &open,
        &bound,
        Expect::Equal,
    );
    compare(
        "alternatives/keep-new-only",
        suffix,
        &open,
        &away,
        Expect::Directions(&[false, true, false]),
    );
    compare(
        "coreference/bound-control",
        suffix,
        &bound,
        &run(&[holder], true),
        Expect::Equal,
    );
    compare(
        "coreference/away-control",
        suffix,
        &away,
        &run(&[new], true),
        Expect::Equal,
    );
    let supported = bound.witness["support"].as_array().unwrap();
    assert_eq!(supported.len(), 1);
    for r in supported {
        let i = r[0].as_u64().unwrap() as usize;
        assert_eq!((i, suffix[i]), (1, 9));
        let one = |a: &score::Arm| score::Arm {
            rows: vec![a.rows[i].clone()],
            micros: a.micros,
            witness: a.witness.clone(),
        };
        compare(
            &format!("language/redirect-{i}"),
            &[suffix[i]],
            &one(&bound),
            &one(&away),
            Expect::Lower,
        );
    }
}

#[test]
fn detached_slot_ids_with_fixed_token_order() {
    let m = model();
    let c = setup(&m, false);
    let words = [20, 5, 7, 22, 9, m.end() as u32];
    let mut s = session(&c, &m, &words);
    let live = row(&mut s);
    let StageConfig::Slots(stage) = &c.config().stages[0] else {
        unreachable!()
    };
    let d = data(&m).slots.unwrap();
    let step = SlotStep::new(d.slots, d.tables, stage, m.end() as u32).unwrap();
    let mut cfg = c.config().clone();
    cfg.stages.clear();
    let mut d = data(&m);
    d.slots = None;
    d.numeric = None;
    d.words = None;
    d.char_ngram = None;
    d.exact = None;
    d.evidence_mask = None;
    let base = Composition::new(cfg, d, m.v1()).unwrap();
    let input = row(&mut session(&base, &m, &words));
    let g = s.document().graph();
    let read = |g: &qlm_block::state::Graph| {
        measure(|| {
            (
                vec![step.read(g, &input).unwrap()],
                json!({"order":g.token_sequence().unwrap()}),
            )
        })
    };
    let full = read(&g);
    assert!(live
        .iter()
        .map(|x| x.to_bits())
        .eq(full.rows[0].iter().map(|x| x.to_bits())));
    assert!(permutation::relabel(&g, &vec![0; g.len()]).is_none());
    for (name, mut map) in [
        ("reverse", (0..g.len()).rev().collect::<Vec<_>>()),
        ("rotate", (0..g.len()).map(|n| (n + 3) % g.len()).collect()),
    ] {
        permutation::preserve_tokens(&g, &mut map);
        assert!(map.iter().enumerate().any(|(i, &j)| i != j));
        let p = permutation::relabel(&g, &map).unwrap();
        let mut inverse = vec![0; g.len()];
        for (i, &j) in map.iter().enumerate() {
            inverse[j] = i;
            assert_eq!(g.kind(i), p.kind(j));
            assert_eq!(g.provenance(i), p.provenance(j));
            assert_eq!(g.token(i), p.token(j));
            let mut edges = g.outgoing(i).as_slice().to_vec();
            for e in &mut edges {
                e.dst = map[e.dst];
            }
            assert_eq!(edges, p.outgoing(j).as_slice());
        }
        let restored = permutation::relabel(&p, &inverse).unwrap();
        assert_eq!(
            g.token_sequence().unwrap(),
            restored.token_sequence().unwrap()
        );
        compare(
            &format!("ids/{name}"),
            &[9],
            &full,
            &read(&p),
            Expect::Equal,
        );
        compare(
            &format!("ids/{name}-undo"),
            &[9],
            &full,
            &read(&restored),
            Expect::Equal,
        );
    }
}

#[test]
fn coverage_and_signed_bits() {
    println!(
        "GD001 {}",
        json!({"case":"suspension/disabled","scheduled":1,"paired":0,"unsupported":1,
    "reason":"no production suspend and automatic wake policy on this composition"})
    );
    let a = measure(|| (vec![vec![0.75f64.ln(), 0.25f64.ln()]], json!(null)));
    let b = measure(|| (vec![vec![0.5f64.ln(), 0.5f64.ln()]], json!(null)));
    // This scoring self-check stays out of the population.
    assert_eq!(score::signed_bits(a.rows[0][1], b.rows[0][1]), -1.);
    assert_eq!(score::signed_bits(0., f64::NEG_INFINITY), f64::INFINITY);
    assert!(score::signed_bits(f64::NEG_INFINITY, f64::NEG_INFINITY).is_nan());
}
