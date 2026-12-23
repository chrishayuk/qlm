//! LI-12. Two different destinations within a single assignment can
//! realise one word. Keep support local to the paths that reach each.
use super::*;
use qlm_block::cycle::{
    apply_writes, identity::IdentityReason, selection::is_eligible, GraphWrite, Place, ENTITY_WORD,
};
use qlm_block::slots::{commit_binding, declare_relations, read_support, Binding};
use qlm_wgraph::{Graph, Mode, NodeKind, Predict, Provenance, StateBudgets};

#[test]
fn changing_one_same_word_destination_leaves_its_sibling_eligible() {
    let m = model();
    let mut c = config(&m);
    let StageConfig::Slots(stage) = &mut c.stages[2] else {
        unreachable!()
    };
    stage.rules.identity = IdentityPolicy {
        max_candidates: 2,
        max_assignments: 2,
        ..IDENTITY
    };
    let d = data(&m).slots.unwrap();
    let step = SlotStep::new(d.slots, d.tables, stage, m.end() as u32).unwrap();
    for reverse in [false, true] {
        let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
        g.set_state_budgets(StateBudgets {
            max_nodes: 64,
            max_edges: 32,
            max_dense_values: 0,
        });
        declare_relations(&mut g, &[step.declared()]);
        let label = g.types.id(ENTITY_WORD);
        let mut nodes = [0; 6];
        for (n, w) in nodes.iter_mut().zip([7, 7, 17, 17, 11, 13]) {
            *n = g
                .add_node(
                    NodeKind::Entity,
                    Provenance {
                        mode: Mode::Supplied,
                        by: None,
                        op: "fixture".into(),
                    },
                )
                .unwrap();
            g.set_attr(*n, label, qlm_alu::Value::int(w)).unwrap();
        }
        let [a, b, mut x, mut y, z, other] = nodes;
        if reverse {
            std::mem::swap(&mut x, &mut y);
        }
        let write = |g: &mut Graph, source, class, target, revision| {
            commit_binding(
                g,
                Binding {
                    source,
                    class,
                    target,
                    revision,
                },
                4,
            )
            .unwrap();
            g.edges(source, g.types.get(&format!("slot/{class}")).unwrap())[0].dst
        };
        // Direct paths and two weaker explanations with a shared first hop.
        let vx = write(&mut g, a, 0, x, 1);
        let vy = write(&mut g, a, 1, y, 1);
        let shared = write(&mut g, a, 2, z, 1);
        let zx = write(&mut g, z, 0, x, 1);
        let zy = write(&mut g, z, 1, y, 1);
        let peer = write(&mut g, b, 0, y, 1);
        g.add(7);
        let mention = g.token_nodes()[0];
        apply_writes(
            &mut g,
            None,
            &[GraphWrite::Identity {
                mention: Place::Node(mention),
                candidates: [a, b]
                    .map(|n| (Place::Node(n), 1., IdentityReason::Asserted))
                    .into(),
            }],
        )
        .unwrap();
        assert_eq!(step.focus(&g).unwrap(), [7]);
        let writes = step.checked_writes(&g, 17).unwrap();
        g.add(17);
        let token = g.token_nodes()[1];
        let order = g.types.id(qlm_wgraph::sequence::PRECEDES);
        g.add_edge(mention, order, token, 1.).unwrap();
        apply_writes(&mut g, Some(token), &writes).unwrap();
        let before = read_support(&g, token);
        assert_eq!(before.len(), 3);
        let get = |source, value, mut want: Vec<usize>| {
            let r = before
                .iter()
                .find(|r| r.value == value && r.identities == [(mention, source, 0.5)])
                .unwrap();
            want.sort_unstable();
            assert_eq!(r.versions, want);
            assert_eq!(r.offer, 1.);
            r.node.unwrap()
        };
        let uses = [
            get(a, x, vec![vx, shared, zx]),
            get(a, y, vec![vy, shared, zy]),
            get(b, y, vec![peer]),
        ];
        let eligible = |g: &Graph| uses.map(|n| is_eligible(g, n).unwrap());
        assert_eq!(eligible(&g), [true; 3]);
        for (owner, class, expected) in [
            (a, 0, [false, true, true]),
            (a, 1, [true, false, true]),
            (z, 0, [false, true, true]),
            (z, 1, [true, false, true]),
            (a, 2, [false, false, true]),
            (b, 0, [true, true, false]),
        ] {
            let mut changed = g.clone();
            write(&mut changed, owner, class, other, 2);
            assert_eq!(eligible(&changed), expected);
            assert_eq!(read_support(&changed, token), before);
            assert_eq!(eligible(&g), [true; 3]);
        }
    }
}

fn two_destination_composition(m: &Model) -> Composition {
    let mut c = config(m);
    c.top.clear();
    let StageConfig::Slots(stage) = &mut c.stages[2] else {
        unreachable!()
    };
    stage.rules.identity = IdentityPolicy {
        introduced_beside: 1.,
        max_candidates: 3,
        max_assignments: 12, // after push the next read has 2 × 2 × 3 assignments
        ..IDENTITY
    };
    let mut d = data(m);
    d.numeric = None;
    d.words = None;
    Composition::new(c, d, m.v1()).unwrap()
}

struct ObservedPair {
    mentions: [usize; 2],
    targets: [usize; 2],
    token: usize,
    before: Vec<qlm_block::slots::ReadSupport>,
    uses: [usize; 2],
}

fn observe_pair(s: &mut ComposedSession<Arc<Model>>, end: u32) -> ObservedPair {
    use qlm_block::compose::edit_request::GraphEditRequest::MentionRepoint;
    use qlm_block::cycle::identity::candidates;
    let start = s.document().len();
    for word in [7, 17, end, 37, 17, end] {
        s.push(word).unwrap();
    }
    // The second occurrence of 17 can denote the first or a new Entity.
    let (mentions, targets) = {
        let g = s.document().graph();
        let t = &g.token_nodes()[start..];
        let first = candidates(&g, t[1]).unwrap()[0].node;
        let second = candidates(&g, t[4])
            .unwrap()
            .into_iter()
            .find(|c| c.node != first)
            .unwrap()
            .node;
        ([t[1], t[4]], [first, second])
    };
    s.apply_graph_edit(MentionRepoint {
        mention: mentions[1],
        to: targets[1],
    })
    .unwrap();
    for word in [7, 37, 17] {
        s.push(word).unwrap();
    }
    let (token, before, uses) = {
        let g = s.document().graph();
        let token = *g.token_nodes().last().unwrap();
        let before = read_support(&g, token);
        let pair = before
            .iter()
            .find_map(|x| {
                if x.value != targets[0] {
                    return None;
                }
                let y = before
                    .iter()
                    .find(|r| r.value == targets[1] && r.identities == x.identities)?;
                assert_eq!(x.versions.len(), 1);
                assert_eq!(y.versions.len(), 1);
                assert_ne!(x.versions, y.versions);
                Some([x.node?, y.node?])
            })
            .expect("one assignment offers both occurrences");
        assert!(pair.iter().all(|&n| is_eligible(&g, n).unwrap()));
        (token, before, pair)
    };
    ObservedPair {
        mentions,
        targets,
        token,
        before,
        uses,
    }
}

#[test]
fn replay_retains_separate_same_word_support_after_a_single_identity_correction() {
    use qlm_block::compose::edit_request::GraphEditRequest::MentionRepoint;
    let m = model();
    let end = m.end() as u32;
    let composition = two_destination_composition(&m);
    // Only the public read, token and intervention inputs cross the process
    // boundary. Both mentioned Token and Entity have unanchored logical keys.
    use qlm_block::compose::reconstruct::{KeyMap, LoggedEdit, LogicalKey, ReadKind, Transition};
    type Session = ComposedSession<Arc<Model>>;
    type Inputs = Vec<(Option<u32>, Option<(usize, String, usize)>)>;
    const SAVED: &str = "QLM_TEST_SLOT_DESTINATIONS";
    let input = |s: &Session| -> Inputs {
        s.transitions()
            .map(|t| match t {
                Transition::Read(ReadKind::Next) => (None, None),
                Transition::Push {
                    id, origin: None, ..
                } => (Some(*id), None),
                Transition::Intervention {
                    edit:
                        LoggedEdit::MentionRepoint {
                            mention: LogicalKey::Token(index),
                            to: LogicalKey::Entity { word, ordinal },
                        },
                    ..
                } => (None, Some((*index, word.clone(), *ordinal))),
                _ => panic!("unexpected transition {t:?}"),
            })
            .collect()
    };
    let inspect = |s: &mut Session| {
        let row = s
            .next_log_probs()
            .unwrap()
            .into_iter()
            .map(f64::to_bits)
            .collect::<Vec<_>>();
        assert_eq!(s.replay_difference().unwrap(), None);
        let g = s.document().graph();
        let supports = read_support(&g, *g.token_nodes().last().unwrap());
        let current = supports
            .iter()
            .map(|r| is_eligible(&g, r.node.unwrap()).unwrap())
            .collect::<Vec<_>>();
        format!("LI12={supports:?} {current:?} {row:?}")
    };
    if let Ok(serialized) = std::env::var(SAVED) {
        let mut s = composition
            .session_with(m.clone(), Policy::Threshold, 200, None)
            .unwrap();
        let saved: Inputs = serde_json::from_str(&serialized).unwrap();
        for item in &saved {
            match item {
                (None, None) => {
                    s.next_log_probs().unwrap();
                }
                (Some(id), None) => {
                    s.push_unscored(*id).unwrap();
                }
                (None, Some((index, word, ordinal))) => {
                    let keys = KeyMap::of(&s.document().graph(), &[]);
                    s.apply_graph_edit(MentionRepoint {
                        mention: keys.node(&LogicalKey::Token(*index)).unwrap(),
                        to: keys
                            .node(&LogicalKey::Entity {
                                word: word.clone(),
                                ordinal: *ordinal,
                            })
                            .unwrap(),
                    })
                    .unwrap();
                }
                _ => panic!(),
            }
        }
        assert_eq!(input(&s), saved);
        println!("{}", inspect(&mut s));
        return;
    }
    for side in [0, 1] {
        let mut s = composition
            .session_with(m.clone(), Policy::Threshold, 200, None)
            .unwrap();
        let ObservedPair {
            mentions,
            targets,
            token,
            before,
            uses,
        } = observe_pair(&mut s, end);
        assert_eq!(s.replay_difference().unwrap(), None);
        // A new revision at an unchanged endpoint stales only its own support.
        s.apply_graph_edit(MentionRepoint {
            mention: mentions[side],
            to: targets[side],
        })
        .unwrap();
        {
            let g = s.document().graph();
            assert_eq!(read_support(&g, token), before);
            assert!(!is_eligible(&g, uses[side]).unwrap());
            assert!(is_eligible(&g, uses[1 - side]).unwrap());
        }
        let saved = serde_json::to_string(&input(&s)).unwrap();
        let expected = inspect(&mut s);
        for _ in 0..2 {
            let output=std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact","slot_destination_pins::replay_retains_separate_same_word_support_after_a_single_identity_correction","--nocapture"])
                .env(SAVED,&saved).output().unwrap();
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(String::from_utf8(output.stdout)
                .unwrap()
                .lines()
                .any(|line| line.ends_with(&expected)));
        }
    }
}

#[test]
fn a_fresh_prediction_follows_each_same_word_destination_and_its_inverse() {
    use qlm_block::compose::edit_request::GraphEditRequest::{MentionRepoint, SlotSet};
    use qlm_block::cycle::identity::candidates;
    let m = model();
    let end = m.end() as u32;
    let composition = two_destination_composition(&m);
    let mut outcomes = Vec::new();
    for side in 0..2 {
        let mut s = composition
            .session_with(m.clone(), Policy::Threshold, 200, None)
            .unwrap();
        for word in [2, 5, end] {
            s.push(word).unwrap();
        }
        let other = s.document().graph().token_nodes()[1];
        let rival = candidates(&s.document().graph(), other).unwrap()[0].node;
        let ObservedPair {
            mentions,
            targets,
            token,
            before: history,
            uses: pair,
        } = observe_pair(&mut s, end);
        // End the question without asserting an answer. Address both
        // holders again. This reads their current bindings. The old
        // Supports serve as witnesses and are checked separately.
        for word in [14, end, 7, 37] {
            s.push(word).unwrap();
        }
        let inspect = |s: &mut ComposedSession<Arc<Model>>| {
            let row = s.next_log_probs().unwrap();
            assert_eq!(s.replay_difference().unwrap(), None);
            let g = s.document().graph();
            assert_eq!(read_support(&g, token), history);
            let active = pair.map(|n| is_eligible(&g, n).unwrap());
            (row, active)
        };
        let (base, active) = inspect(&mut s);
        let endpoint = |s: &ComposedSession<Arc<Model>>, mention| {
            let g = s.document().graph();
            let c = candidates(&g, mention).unwrap();
            assert_eq!(c.len(), 1);
            c[0].node
        };
        assert_eq!(active, [true, true]);
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        // A word-keyed edit cannot choose between an existing and a
        // possible new Entity. Keep that refusal separate from the
        // admitted intervention below.
        let rev = s.document().graph().mutation_revision();
        let log = s.transitions().count();
        let paid = s.step_costs();
        assert!(matches!(
            s.apply_graph_edit(SlotSet {
                key: 2,
                class: 1,
                value: 13
            }),
            Err(edit_request::GraphEditError::Slot(
                qlm_block::compose::slot_edit::SlotEditError::Version(
                    qlm_block::slots::SlotWriteError::Ambiguous { word: 2, .. }
                )
            ))
        ));
        assert_eq!(s.document().graph().mutation_revision(), rev);
        assert_eq!(s.transitions().count(), log);
        assert_eq!(s.step_costs(), paid);
        s.apply_graph_edit(SlotSet {
            key: 0,
            class: 1,
            value: 13,
        })
        .unwrap();
        let (control, active) = inspect(&mut s);
        assert_eq!(active, [true, true]);
        assert_eq!(bits(&control), bits(&base));
        // Change the same endpoint on an unrelated owner and undo it.
        // Both predictions must match before editing either live holder.
        for to in [targets[side], rival] {
            s.apply_graph_edit(MentionRepoint { mention: other, to })
                .unwrap();
            assert_eq!(endpoint(&s, other), to);
            let (control, active) = inspect(&mut s);
            assert_eq!(active, [true, true]);
            assert_eq!(bits(&control), bits(&base));
        }
        s.apply_graph_edit(MentionRepoint {
            mention: mentions[side],
            to: rival,
        })
        .unwrap();
        assert_eq!(endpoint(&s, mentions[side]), rival);
        let (changed, active) = inspect(&mut s);
        assert!(!active[side] && active[1 - side]);
        assert!(changed[5] > base[5] && changed[17] < base[17]);
        s.apply_graph_edit(MentionRepoint {
            mention: mentions[side],
            to: targets[side],
        })
        .unwrap();
        assert_eq!(endpoint(&s, mentions[side]), targets[side]);
        let (restored, active) = inspect(&mut s);
        assert!(!active[side] && active[1 - side]);
        assert_eq!(bits(&restored), bits(&base));
        outcomes.push((bits(&base), bits(&changed)));
    }
    // Equal predictions across sides conceal opposite stale Supports.
    assert_eq!(outcomes[0], outcomes[1]);
}
