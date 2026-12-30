//! Identity sets at mention time (C3, S2a), through a composed session on ordinary text, asserted on node ids:
//! - every key and value Token of a slot transition has one identity set, of one candidate, an Entity carrying the
//!   Token's word; an Entity is `Introduced` at its word's first mention and read as `Lexical` after;
//! - every Entity the memory holds is some mention's referent (none is found by its word alone);
//! - the stage's identity policy is declared data: refused when absent or invalid, and part of the operator's id;
//! - more candidates than the policy allows is a typed refusal of the write, never a pick.
use super::*;
use qlm_block::cycle::identity::{candidates, IdentityReason};
use qlm_block::cycle::ENTITY_WORD;
use qlm_block::state::NodeKind;
use std::collections::BTreeMap;

type Session = ComposedSession<Arc<Model>>;

fn pushed(c: &Composition, m: &Arc<Model>, words: &[u32]) -> Session {
    pushed_within(c, m, words, 200)
}

fn pushed_within(c: &Composition, m: &Arc<Model>, words: &[u32], bound: usize) -> Session {
    let scorer = (!c.config().top.is_empty()).then(|| Box::new(Flat) as Box<dyn ReadPolicy>);
    let mut s = c
        .session_with(m.clone(), Policy::Threshold, bound, scorer)
        .unwrap();
    for &w in words {
        s.push(w).unwrap();
    }
    s
}

/// Two spans of the slot tests' document, the second mentioning the first's words again.
fn text(m: &Model) -> Vec<u32> {
    let end = m.end() as u32;
    vec![20, 5, 7, 22, 9, end, 20, 7, 9, end]
}

fn label(g: &qlm_block::state::Graph, n: usize) -> Option<i64> {
    match g.attr(n, g.types.get(ENTITY_WORD)?) {
        Some(qlm_alu::Value::Int(i)) => i64::try_from(i).ok(),
        _ => None,
    }
}

#[test]
fn every_slot_mention_has_one_candidate_introduced_once_then_lexical() {
    let m = model();
    let c = Composition::new(config(&m), data(&m), m.v1()).unwrap();
    let s = pushed(&c, &m, &text(&m));
    let g = s.document().graph();
    let mut introduced: BTreeMap<usize, usize> = BTreeMap::new();
    let mut mentions = 0;
    for &t in g.token_nodes() {
        let set = candidates(&g, t).unwrap();
        if set.is_empty() {
            continue;
        }
        mentions += 1;
        assert_eq!(set.len(), 1, "token {t}: {set:?}");
        let e = set[0].node;
        assert_eq!(g.kind(e), Some(NodeKind::Entity));
        assert_eq!(label(&g, e), g.token(t), "token {t} names entity {e}");
        match set[0].reason {
            IdentityReason::Introduced => {
                assert!(
                    introduced.insert(e, t).is_none(),
                    "entity {e} introduced twice"
                );
            }
            IdentityReason::Lexical => {
                let first = introduced.get(&e).copied();
                assert!(
                    first.is_some_and(|f| f < t),
                    "entity {e} read before it was introduced"
                );
            }
            r => panic!("token {t}: reason {r:?}"),
        }
    }
    assert!(
        mentions > 0 && introduced.len() < mentions,
        "the text mentions its words again"
    );
    // every Entity is the referent of a mention: none exists without one
    for e in g.nodes_of(NodeKind::Entity) {
        assert!(
            introduced.contains_key(&e),
            "entity {e} has no introducing mention"
        );
    }
    assert_eq!(s.replay_difference().unwrap(), None);
}

#[test]
fn the_identity_policy_is_declared_data() {
    use qlm_block::compose::{IdentityPolicy, MISSING_IDENTITY};
    use qlm_block::cycle::Operator;
    let m = model();
    let mut cfg = config(&m);
    let d = data(&m).slots.unwrap();
    let step =
        |s: &SlotStageConfig| SlotStep::new(d.slots.clone(), d.tables.clone(), s, m.end() as u32);
    let StageConfig::Slots(stage) = &mut cfg.stages[2] else {
        unreachable!()
    };
    let one = step(stage).unwrap().content();
    stage.rules.identity = IdentityPolicy {
        introduced_beside: 0.5,
        max_candidates: 2,
        ..stage.rules.identity
    };
    assert_ne!(
        one,
        step(stage).unwrap().content(),
        "the policy is part of the operator"
    );
    stage.rules.identity.lexical = 0.0;
    assert!(step(stage).is_err(), "an invalid policy is refused");
    assert!(ComposeConfig::from_json(&cfg.to_json()).is_err());
    // round trip, then a stage that does not declare it is refused, naming the declaration (no default)
    let StageConfig::Slots(stage) = &mut cfg.stages[2] else {
        unreachable!()
    };
    stage.rules.identity = IDENTITY;
    let back = ComposeConfig::from_json(&cfg.to_json()).unwrap();
    assert_eq!(back.to_json(), cfg.to_json());
    let mut j = cfg.to_json();
    for st in j["stages"].as_array_mut().unwrap() {
        st.as_object_mut().unwrap().remove("identity");
    }
    let e = ComposeConfig::from_json(&j).unwrap_err().to_string();
    assert!(e.contains(MISSING_IDENTITY), "{e}");
}

#[test]
fn more_candidates_than_the_policy_allows_refuses_the_write() {
    use qlm_block::cycle::construct::ConstructError;
    use qlm_block::slots::{SlotView, SlotWriteError};
    let m = model();
    let c = Composition::new(config(&m), data(&m), m.v1()).unwrap();
    let s = pushed(&c, &m, &text(&m)[..6]);
    let mut g = s.document().graph().clone();
    // a second Entity carrying a word the memory holds: one more candidate than the policy's one
    let e = g.nodes_of(NodeKind::Entity)[0];
    let word = label(&g, e).unwrap();
    let prov = qlm_block::state::Provenance {
        mode: qlm_block::state::Mode::Supplied,
        by: None,
        op: "fixture".into(),
    };
    let twin = g.add_node(NodeKind::Entity, prov).unwrap();
    let t = g.types.id(ENTITY_WORD);
    g.set_attr(twin, t, qlm_alu::Value::int(word)).unwrap();
    let cfg = data(&m).slots.unwrap().slots.clone();
    let value = (0..cfg.value.len() as u32)
        .find(|&w| cfg.value[w as usize] && i64::from(w) != word && w != UNK)
        .unwrap();
    let r = SlotView::of(&g).transition(word as u32, &[value], &cfg, 9, (4, &IDENTITY));
    assert_eq!(
        r,
        Err(SlotWriteError::Identity(ConstructError::TooMany {
            word: word as u32,
            candidates: 2,
            max: 1
        }))
    );
    // a read of the word refuses too: one referent, never a pick
    assert!(matches!(
        SlotView::of(&g).slots(word as u32),
        Err(SlotWriteError::Ambiguous { candidates: 2, .. })
    ));
}

// ---- S2b-1: reads marginalise over identity assignments; bindings wait on their mentions ----

/// A fixture policy (test data, not a delivered model): a mention of a word with Entities also proposes a new one
/// beside them (so the n-th mention of a word has n candidates), three at most, and a read may marginalise over up to
/// nine assignments (two unresolved mentions of three).
const BESIDE: qlm_block::compose::IdentityPolicy = qlm_block::compose::IdentityPolicy {
    lexical: 1.0,
    introduced: 1.0,
    introduced_beside: 1.0,
    max_candidates: 3,
    max_assignments: 9,
};

fn composition(m: &Model, identity: qlm_block::compose::IdentityPolicy) -> Composition {
    Composition::new(slot_config(m, identity), data(m), m.v1()).unwrap()
}

fn slot_config(m: &Model, identity: qlm_block::compose::IdentityPolicy) -> ComposeConfig {
    let mut cfg = config(m);
    let StageConfig::Slots(stage) = &mut cfg.stages[2] else {
        unreachable!()
    };
    stage.rules.identity = identity;
    cfg
}

/// The span the slot tests' document opens with, which writes slots.
fn span(m: &Model) -> Vec<u32> {
    vec![20, 5, 7, 22, 9, m.end() as u32]
}

fn versions(g: &qlm_block::state::Graph) -> usize {
    (0..g.len())
        .filter(|&n| qlm_block::slots::is_version(g, n))
        .count()
}

/// The Tokens of the newest span ending at the graph's last Token.
fn last_span(g: &qlm_block::state::Graph, end: u32) -> Vec<usize> {
    let t = g.token_nodes();
    let mut i = t.len() - 1;
    while i > 0 && g.token(t[i - 1]).map(|w| w as u32) != Some(end) {
        i -= 1;
    }
    t[i..].to_vec()
}

#[test]
fn binding_is_a_declared_pending_role() {
    use qlm_block::cycle::identity::PendingRole;
    assert!(PendingRole::ALL.contains(&PendingRole::Binding));
    let q = PendingRole::Binding.qualifier();
    assert_eq!(PendingRole::from_qualifier(q), Some(PendingRole::Binding));
    assert_ne!(q, PendingRole::Identity.qualifier());
}

#[test]
fn an_unresolved_binding_waits_on_each_unresolved_mention_and_writes_no_version() {
    use qlm_block::cycle::identity::{pending, PendingRole};
    let m = model();
    let c = composition(&m, BESIDE);
    let s = pushed(&c, &m, &span(&m));
    let before = versions(&s.document().graph());
    assert!(before > 0, "the first span binds");
    let mut s = s;
    for w in span(&m) {
        s.push(w).unwrap();
    }
    let g = s.document().graph();
    // the second span's mentions of known words have two candidates: the Entity and one introduced beside it
    let mut waiting = Vec::new();
    for t in last_span(&g, m.end() as u32) {
        let set = candidates(&g, t).unwrap();
        if set.len() == 2 {
            assert_eq!(set[0].reason, IdentityReason::Lexical);
            assert_eq!(set[1].reason, IdentityReason::Introduced);
            assert_eq!(label(&g, set[0].node), label(&g, set[1].node));
        }
        for (role, scope) in pending(&g, t).unwrap() {
            assert_eq!(role, PendingRole::Binding);
            assert_eq!(g.kind(scope), Some(NodeKind::Sentence));
            assert!(scope < t, "it waits in its own sentence");
            assert!(set.len() >= 2, "only an unresolved mention waits");
            waiting.push(t);
        }
        // every unresolved mention of the span waits (a holder's or a target's): resolving any of them wakes it
        if set.len() >= 2 {
            assert!(waiting.contains(&t), "unresolved mention {t} is not marked");
        }
    }
    assert!(!waiting.is_empty(), "the second span's binding waits");
    // a binding never takes a share: no version was written for the waiting span
    assert_eq!(versions(&g), before);
    assert_eq!(s.replay_difference().unwrap(), None);
}

/// A session over three repeats of the span: the third span's reads of the subject see two candidates.
fn three_spans(c: &Composition, m: &Arc<Model>) -> ComposedSession<Arc<Model>> {
    let mut words = span(m);
    words.extend(span(m));
    words.extend(span(m));
    pushed(c, m, &words)
}

#[test]
fn a_read_over_two_candidates_is_their_marginal_and_records_its_support() {
    use qlm_block::slots::{read_support, SLOT_SUPPORT};
    let m = model();
    let c = composition(&m, BESIDE);
    let s = three_spans(&c, &m);
    let g = s.document().graph();
    let read = g.types.get(qlm_block::compose::SLOT_READ).unwrap();
    let mut supported = 0;
    for t in last_span(&g, m.end() as u32) {
        let support = read_support(&g, t);
        let marginal: Vec<_> = support.iter().filter(|r| r.node.is_some()).collect();
        if marginal.is_empty() {
            continue;
        }
        supported += 1;
        for r in &marginal {
            let n = r.node.unwrap();
            assert_eq!(g.kind(n), Some(NodeKind::Support));
            assert!(g.attr(n, g.types.get(SLOT_SUPPORT).unwrap()).is_some());
            assert!(r.offer > 0.0);
            // each names the identity edge it went through: a mention, one of its candidates, that candidate's share
            assert!(!r.identities.is_empty());
            for &(mention, e, share) in &r.identities {
                let set = candidates(&g, mention).unwrap();
                assert!(set.iter().any(|c| c.node == e));
                // equal evidence (lexical 1 per Entity, introduced 1): equal shares
                assert!((share - 1.0 / set.len() as f64).abs() < 1e-12);
            }
        }
        // the read edge's weight is the marginal: the sum over assignments of P(a) · offer_a
        for e in g.edges(t, read) {
            let want: f64 = (marginal.iter())
                .filter(|r| r.value == e.dst)
                .map(|r| r.offer * r.identities.iter().map(|i| i.2).product::<f64>())
                .sum();
            assert!((e.weight - want).abs() < 1e-12, "{} vs {want}", e.weight);
        }
    }
    assert!(supported > 0, "the third span reads over two candidates");
    // nothing but the read's account consumes a support node
    let support: Vec<_> = g.nodes_of(NodeKind::Support);
    assert!(!support.is_empty());
    let results = g.nodes_of(NodeKind::Result);
    assert!(support.iter().all(|n| !results.contains(n)));
    assert!(support
        .iter()
        .all(|&n| !qlm_block::compose::reconstruct::node_is_authoritative(&g, n)));
    // replay rebuilds the support nodes equal (derived, never authoritative)
    assert_eq!(s.replay_difference().unwrap(), None);
}

#[test]
fn a_repoint_resolves_the_read_and_its_trace_names_the_identity_edge() {
    let m = model();
    check_repoint(&m, &composition(&m, BESIDE));
}

#[test]
fn identity_controls_word_prediction_without_a_numeric_stage() {
    let m = model();
    let mut cfg = slot_config(&m, BESIDE);
    cfg.top.clear();
    let mut inputs = data(&m);
    inputs.numeric = None;
    inputs.words = None;
    let c = Composition::new(cfg, inputs, m.v1()).unwrap();
    check_repoint(&m, &c);
}

/// In a session whose graph an edit has numbered anew, the relation still decides: with one mention pointed at the other
/// Entity and nothing else changed, the same words are predicted otherwise, and pointing it back restores every bit. The
/// ids that the two Entities had before the edit are refused, never read as whichever nodes have those numbers now.
#[test]
fn in_an_edited_session_a_mention_pointed_elsewhere_and_back_changes_and_restores_the_answer() {
    use qlm_block::compose::{
        edit_request::{GraphEditError, GraphEditRequest as R},
        reconstruct::Epoch,
    };
    // the word of the first span that is no name, no key and no value, and a word to put there
    const EDITED: usize = 3;
    const OTHER: u32 = 11;
    let m = model();
    let c = composition(&m, BESIDE);
    let mut before = span(&m);
    before.extend(span(&m));
    let rest = span(&m);
    // the waiting mention of a session, with the Entities it may mean
    let waiting = |s: &Session| {
        let g = s.document().graph();
        let mention = *g.token_nodes().last().unwrap();
        let set = candidates(&g, mention).unwrap();
        (mention, set.iter().map(|c| c.node).collect::<Vec<_>>())
    };
    let at = (0..rest.len())
        .find(|&i| {
            let mut words = before.clone();
            words.extend(&rest[..=i]);
            let s = pushed(&c, &m, &words);
            let (_, set) = waiting(&s);
            let g = s.document().graph();
            set.len() == 3
                && (g.outgoing(set[0]).as_slice().iter())
                    .any(|e| g.types.name(e.rel).starts_with("slot/"))
        })
        .expect("a waiting mention whose first Entity holds slots");
    before.extend(&rest[..=at]);
    let said = |to: &[usize]| {
        let mut s = pushed(&c, &m, &before);
        let (mention, old) = waiting(&s);
        let node = s.document().graph().token_nodes()[EDITED];
        s.apply_graph_edit(R::TokenSet { node, token: OTHER })
            .unwrap();
        let (now, set) = waiting(&s);
        assert_eq!((s.epoch(), set.len()), (Epoch(1), old.len()));
        assert!(mention != now && old[0] != set[0], "the ids moved");
        let stale = R::MentionRepoint {
            mention,
            to: old[0],
        };
        assert!(matches!(
            s.apply_graph_edit(stale.at(Epoch(0))),
            Err(GraphEditError::StaleNodeId { .. })
        ));
        for &to in to {
            let to = set[to];
            let edit = R::MentionRepoint { mention: now, to };
            s.apply_graph_edit(edit.at(s.epoch())).unwrap();
            assert_eq!(waiting(&s), (now, vec![to]));
        }
        let mut rows = Vec::new();
        for &w in &rest[at + 1..] {
            rows.extend(s.next_log_probs().unwrap().iter().map(|x| x.to_bits()));
            s.push(w).unwrap();
        }
        assert_eq!(s.replay_difference().unwrap(), None);
        rows
    };
    const HOLDER: usize = 0;
    const NEWCOMER: usize = 2;
    let holder = said(&[HOLDER]);
    assert_ne!(said(&[NEWCOMER]), holder);
    assert_eq!(said(&[NEWCOMER, HOLDER]), holder);
}

fn check_repoint(m: &Arc<Model>, c: &Composition) {
    use qlm_block::compose::edit_request::GraphEditRequest as R;
    use qlm_block::slots::read_support;
    let mut two = span(m);
    two.extend(span(m));
    // the third span's key mention: unresolved between the two earlier Entities and one introduced beside them
    let probe = three_spans(c, m);
    let (at, mention, first, beside) = {
        let g = probe.document().graph();
        let tokens = last_span(&g, m.end() as u32);
        // a waiting mention whose first candidate holds slots: the reads after it start from that holder
        let holds = |e: usize| {
            (g.outgoing(e).as_slice().iter()).any(|x| g.types.name(x.rel).starts_with("slot/"))
        };
        let (i, t) = (tokens.iter().copied().enumerate())
            .find(|&(_, t)| {
                !qlm_block::cycle::identity::pending(&g, t)
                    .unwrap()
                    .is_empty()
                    && holds(candidates(&g, t).unwrap()[0].node)
            })
            .expect("a waiting holder mention");
        let set = candidates(&g, t).unwrap();
        assert_eq!(set.len(), 3);
        (i, t, set[0].node, set[2].node)
    };
    // the session up to and including the key mention, then (perhaps) one re-point, then the rest of the span
    let run = |to: &[usize], control: bool| {
        let mut s = pushed(c, m, &two);
        let words = span(m);
        for &w in &words[..=at] {
            s.push(w).unwrap();
        }
        for &to in to {
            s.apply_graph_edit(R::MentionRepoint { mention, to })
                .unwrap();
        }
        if control {
            use qlm_block::compose::control_edit::CONTROL_RELATION;
            let from = mention;
            let to = s.document().graph().token_nodes()[0];
            assert_ne!(from, to);
            s.apply_graph_edit(R::ControlEdge { from, to }).unwrap();
            let g = s.document().graph();
            assert!(g
                .edges(from, g.types.get(CONTROL_RELATION).unwrap())
                .iter()
                .any(|e| e.dst == to));
        }
        let mut lps = Vec::new();
        for &w in &words[at + 1..] {
            lps.push(s.next_log_probs().unwrap());
            s.push(w).unwrap();
        }
        (s, lps)
    };
    let (open, open_lp) = run(&[], false);
    let (to_first, first_lp) = run(&[first], false);
    let (to_beside, beside_lp) = run(&[beside], false);
    // only the first Entity holds values: the open read's marginal, normalised, is its read (a candidate holding
    // nothing adds no support); re-pointed to the newcomer, which holds nothing, the prediction moves
    assert_eq!(first_lp, open_lp);
    assert_ne!(first_lp, beside_lp);
    // Same prefix and suffix, with an irrelevant relationship from the very mention under test.
    // Check all outcomes under uncertainty and under each resolution.
    for (target, expected) in [
        (&[][..], &open_lp),
        (&[first][..], &first_lp),
        (&[beside][..], &beside_lp),
    ] {
        let (control, actual) = run(target, true);
        let bits = |rows: &[Vec<f64>]| {
            rows.iter()
                .map(|row| row.iter().map(|x| x.to_bits()).collect::<Vec<_>>())
                .collect::<Vec<_>>()
        };
        assert_eq!(bits(&actual), bits(expected));
        assert_eq!(control.replay_difference().unwrap(), None);
    }
    // re-pointed, the reads through it are resolved, and their trace names the re-pointed identity edge
    let g = to_first.document().graph();
    let mut traced = 0;
    let mut raised = 0;
    for (row, t) in last_span(&g, m.end() as u32)
        .into_iter()
        .skip(at + 1)
        .enumerate()
    {
        for r in read_support(&g, t) {
            if r.identities
                .iter()
                .any(|&(mm, e, share)| mm == mention && e == first && share == 1.0)
            {
                assert_eq!(r.node, None, "a resolved read has no support node");
                let word = usize::try_from(label(&g, r.value).unwrap()).unwrap();
                assert_eq!(word, span(m)[at + 1 + row] as usize);
                if first_lp[row][word] > beside_lp[row][word] {
                    raised += 1;
                }
                traced += 1;
            }
        }
    }
    assert!(
        traced > 0,
        "the changed prediction came through the re-pointed identity edge"
    );
    assert!(
        raised > 0,
        "the holder must raise a value traced through its identity"
    );
    // a sham re-point (the set it already has, again) moves nothing
    let (_, sham_lp) = run(&[first, first], false);
    assert_eq!(sham_lp, first_lp);
    // a re-point to a node that is not an Entity is refused, and changes nothing
    let mut bad = pushed(c, m, &two);
    for &w in &span(m)[..=at] {
        bad.push(w).unwrap();
    }
    let before = bad.next_log_probs().unwrap();
    assert!(bad
        .apply_graph_edit(R::MentionRepoint {
            mention,
            to: mention
        })
        .is_err());
    assert_eq!(bad.next_log_probs().unwrap(), before);
    for s in [&open, &to_first, &to_beside] {
        assert_eq!(s.replay_difference().unwrap(), None);
    }
}

#[test]
fn the_assignment_limit_is_declared_and_refused_past() {
    let m = model();
    // a policy that admits two candidates but reads over one assignment: the third span's read is refused, typed
    let one = qlm_block::compose::IdentityPolicy {
        max_assignments: 1,
        ..BESIDE
    };
    let c = composition(&m, one);
    let mut s = pushed(&c, &m, &span(&m));
    let mut refused = None;
    for w in span(&m).into_iter().chain(span(&m)) {
        if let Err(e) = s.push(w) {
            refused = Some(e.to_string());
            break;
        }
    }
    let e = refused.expect("a read over several assignments is refused under max_assignments 1");
    assert!(e.contains("identity assignments"), "{e}");
    // and a policy of no assignment at all is not one
    let none = qlm_block::compose::IdentityPolicy {
        max_assignments: 0,
        ..BESIDE
    };
    let mut cfg = config(&m);
    let StageConfig::Slots(stage) = &mut cfg.stages[2] else {
        unreachable!()
    };
    stage.rules.identity = none;
    assert!(Composition::new(cfg, data(&m), m.v1()).is_err());
}

#[test]
fn committed_reference_uses_protect_the_slot_mention() {
    use qlm_block::compose::{
        edit_request::{GraphEditError, GraphEditRequest as R},
        graph_edit::MentionEditError,
    };
    use qlm_block::cycle::{apply_writes, identity::reference, selection};
    use qlm_block::state::{Mode, Provenance};
    let m = model();
    let c = composition(&m, IDENTITY);
    for rival in [false, true] {
        let mut s = pushed(&c, &m, &span(&m));
        let (mention, pin, target, to, consumer) = {
            let mut g = s.document().graph_mut();
            let n = g.token_nodes()[1];
            let pin = qlm_block::cycle::identity::revision(&g, n)
                .unwrap()
                .unwrap();
            let target = reference::target(&g, pin).unwrap();
            let to = if rival {
                g.nodes_of(NodeKind::Entity)
                    .into_iter()
                    .find(|x| *x != target)
                    .unwrap()
            } else {
                target
            };
            let goal = g
                .add_node(
                    NodeKind::Goal,
                    Provenance {
                        mode: Mode::Supplied,
                        op: "test".into(),
                        by: None,
                    },
                )
                .unwrap();
            let types = qlm_block::quantity::graph::QuantityTypes::intern(&mut g);
            let consumer = qlm_block::quantity::graph::write_result(
                &mut g,
                (types.value, types.derived_from),
                qlm_alu::Value::int(1),
                &[n],
                Provenance {
                    mode: Mode::Supplied,
                    op: "commitment control".into(),
                    by: None,
                },
            )
            .unwrap();
            assert_eq!(reference::uses(&g, consumer).unwrap()[0].revision, pin);
            let writes = selection::commit(&g, goal, consumer);
            apply_writes(&mut g, None, &writes).unwrap();
            (n, pin, target, to, consumer)
        };
        let before = s.document().graph().clone();
        let steps = s.transitions().count();
        let log = s.record().to_string();
        let changed = s.apply_graph_edit(R::MentionRepoint { mention, to });
        assert!(
            matches!(changed,Err(GraphEditError::Mention(MentionEditError::Committed{mention:n,result})) if n==mention && result==consumer),
            "{changed:?}"
        );
        assert_eq!(s.record().to_string(), log);
        assert_eq!(s.transitions().count(), steps);
        let g = s.document().graph();
        assert_eq!(g.first_difference(&before, &|_| false), None);
        assert_eq!(reference::target(&g, pin), Ok(target));
    }
}

/// S3 §3 (LI-9), the stale-dependency gate on a slot read: a read that marginalised over a mention's candidates
/// pins the revision it read (through its support nodes); a re-point supersedes it, so the read's support is not
/// eligible, while its trace still names the identity edges it went through. Replay is equal.
#[test]
fn a_repoint_makes_a_slot_read_made_before_it_ineligible() {
    use qlm_block::compose::edit_request::GraphEditRequest as R;
    use qlm_block::cycle::identity::{history, revision};
    use qlm_block::cycle::selection::is_eligible;
    use qlm_block::slots::read_support;
    let m = model();
    let c = composition(&m, BESIDE);
    let mut s = three_spans(&c, &m);
    // a settled read of the third span with support nodes, and the mention its first support went through
    let (t, support, mention, to, before) = {
        let g = s.document().graph();
        let (t, support, mention) = (last_span(&g, m.end() as u32).into_iter())
            .find_map(|t| {
                let r = read_support(&g, t).into_iter().find(|r| r.node.is_some())?;
                Some((t, r.node?, r.identities.first()?.0))
            })
            .expect("a read that marginalised");
        assert!(is_eligible(&g, support).unwrap());
        let to = candidates(&g, mention).unwrap()[0].node;
        (
            t,
            support,
            mention,
            to,
            revision(&g, mention).unwrap().unwrap(),
        )
    };
    s.apply_graph_edit(R::MentionRepoint { mention, to })
        .unwrap();
    let g = s.document().graph();
    assert!(
        !is_eligible(&g, support).unwrap(),
        "the read went through the old identity"
    );
    assert_eq!(history(&g, mention).unwrap()[1], before);
    // its trace is unchanged: the support node still names the mention it went through
    let traced = read_support(&g, t);
    let r = traced
        .iter()
        .find(|r| r.node == Some(support))
        .expect("the support is still traced");
    assert!(r.identities.iter().any(|i| i.0 == mention));
    drop(g);
    assert_eq!(s.replay_difference().unwrap(), None);
}

fn pending_pair() -> (Session, Vec<(usize, usize)>) {
    let m = model();
    let c = composition(&m, BESIDE);
    let words = span(&m).repeat(2);
    let s = pushed(&c, &m, &words);
    let roles = {
        let g = s.document().graph();
        last_span(&g, m.end() as u32)
            .into_iter()
            .filter_map(|t| {
                let set = candidates(&g, t).unwrap();
                (set.len() == 2).then(|| (t, set[0].node))
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(roles.len(), 3);
    (s, roles)
}

fn requests(s: &Session) -> Vec<qlm_block::slots::deferred::BindingRequest> {
    let g = s.document().graph();
    (0..g.len())
        .filter_map(|n| qlm_block::slots::deferred::binding(&g, n).unwrap())
        // The initial span now records its ordinary operations as well.
        .filter(|r| r.tick > 1)
        .collect()
}

#[test]
fn late_bindings_check_only_incident_requests_and_execute_once_in_every_order() {
    use qlm_block::compose::edit_request::GraphEditRequest as R;
    use qlm_block::cycle::{
        identity::revision,
        selection::{is_eligible, names::DERIVED_FROM},
    };
    for order in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        let (mut s, roles) = pending_pair();
        let before = versions(&s.document().graph());
        assert_eq!(requests(&s).len(), 2);
        let mut ready = [false; 3];
        let mut completed = 0;
        for i in order {
            let (mention, to) = roles[i];
            let prior = s.step_costs();
            s.apply_graph_edit(R::MentionRepoint { mention, to })
                .unwrap();
            ready[i] = true;
            let expected = usize::from(ready[1]) * (usize::from(ready[0]) + usize::from(ready[2]));
            let checks = if i == 1 { 2 } else { 1 };
            let work = (checks + expected - completed) as u64;
            assert_eq!(s.step_costs().work - prior.work, work);
            assert_eq!(s.step_costs().applications - prior.applications, work);
            completed = expected;
            let g = s.document().graph();
            assert_eq!(versions(&g), before + expected);
            for op in requests(&s) {
                assert_eq!(op.holder, roles[1].0);
                let j = roles.iter().position(|r| r.0 == op.target).unwrap();
                assert_eq!(op.effect.is_some(), ready[1] && ready[j]);
                assert_eq!(
                    op.checks.len(),
                    usize::from(ready[1]) + usize::from(ready[j])
                );
                if let Some(effect) = op.effect {
                    assert!(is_eligible(&g, effect).unwrap());
                    let uses = qlm_block::cycle::identity::reference::uses(&g, effect).unwrap();
                    assert_eq!(
                        uses.iter().map(|u| u.owner).collect::<Vec<_>>(),
                        [op.holder, op.target]
                    );
                    for (u, expected) in uses.iter().zip([roles[1].1, roles[j].1]) {
                        assert_eq!(
                            qlm_block::cycle::identity::reference::target(&g, u.revision),
                            Ok(expected)
                        );
                    }
                    let deps = g.edges(effect, g.types.get(DERIVED_FROM).unwrap());
                    for role in [op.holder, op.target] {
                        let rev = revision(&g, role).unwrap().unwrap();
                        assert!(deps.iter().any(|e| e.dst == rev));
                    }
                }
            }
            drop(g);
            assert!(s.replay_difference().unwrap().is_none());
        }
        let done = requests(&s);
        let first = s.next_log_probs().unwrap();
        assert_eq!(first, s.next_log_probs().unwrap());
        assert_eq!(done, requests(&s));
        assert!(s.replay_difference().unwrap().is_none());
    }
}

#[test]
fn cancellation_at_every_wake_cut_preserves_both_pending_requests() {
    use qlm_block::compose::edit_request::{GraphEditError, GraphEditRequest as R};
    use std::cell::Cell;
    let (mut s, roles) = pending_pair();
    let edit = |i: usize| {
        let (mention, to) = roles[i];
        R::MentionRepoint { mention, to }
    };
    s.apply_graph_edit(edit(0)).unwrap();
    s.apply_graph_edit(edit(2)).unwrap();
    let before = requests(&s);
    assert!(before.iter().all(|r| r.effect.is_none()));
    let costs = s.step_costs();
    let log = s.transitions().count();
    let rev = s.document().graph().mutation_revision();
    let mut cut = 0;
    loop {
        let polls = Cell::new(0);
        let outcome = s.apply_graph_edit_cancellable(edit(1), &|| {
            let i = polls.get();
            polls.set(i + 1);
            i == cut
        });
        if outcome.is_ok() {
            break;
        }
        assert_eq!(outcome, Err(GraphEditError::Cancelled));
        assert_eq!(requests(&s), before);
        assert_eq!(s.step_costs(), costs);
        assert_eq!(s.transitions().count(), log);
        assert_eq!(s.document().graph().mutation_revision(), rev);
        assert!(s.replay_difference().unwrap().is_none());
        cut += 1;
        assert!(cut <= 247);
    }
    // Physical traversal changed. Keep the old ceiling above, and check
    // every cut of the shorter path including both writes and finalisation.
    // The count is a work pin only. Independently compare the complete
    // committed graph to the ordinary uncancelled transaction.
    assert!(cut < 116);
    // The prior sweep took 81 polls. Two immutable requests no longer
    // repeat five trigger history visits. Each event head now adds
    // three cancellation points before the corresponding effect.
    assert_eq!(cut, 81 - 2 * (5 - 3));
    let (mut fresh, fresh_roles) = pending_pair();
    assert_eq!(fresh_roles, roles);
    for i in [0, 2, 1] {
        fresh.apply_graph_edit(edit(i)).unwrap();
    }
    assert_eq!(fresh.step_costs(), s.step_costs());
    assert_eq!(
        fresh
            .document()
            .graph()
            .first_difference(&s.document().graph(), &|_| false),
        None
    );
    assert_eq!(
        fresh.document().graph().mutation_revision(),
        s.document().graph().mutation_revision()
    );
    assert!(requests(&s).iter().all(|r| r.effects.len() == 1));
    assert_eq!(s.transitions().count(), log + 1);
    assert!(s.replay_difference().unwrap().is_none());
}

#[test]
fn a_refused_wake_undoes_the_identity_edit_and_its_work() {
    use qlm_block::compose::edit_request::{GraphEditError, GraphEditRequest as R};
    use qlm_block::cycle::identity::history;
    let (s, roles) = pending_pair();
    let original = s.allowance();
    let mut low = original;
    low.nodes_per_token = 0;
    let mut s = s.with_allowance(low);
    let (mention, to) = roles[1];
    let before = requests(&s);
    let revisions = history(&s.document().graph(), mention).unwrap();
    let costs = s.step_costs();
    let edit = || R::MentionRepoint { mention, to };
    let mut attempt = None;
    assert!(matches!(
        s.apply_graph_edit_observed(edit(), &|| false, &mut attempt),
        Err(GraphEditError::Slot(_))
    ));
    let work = attempt.unwrap();
    assert_eq!(work.admitted_reads, 2);
    assert_eq!(work.writes.changes, 0);
    assert_eq!(history(&s.document().graph(), mention).unwrap(), revisions);
    assert_eq!(before, requests(&s));
    assert_eq!(costs, s.step_costs());
    let mut s = s.with_allowance(original);
    s.apply_graph_edit(edit()).unwrap();
    assert!(requests(&s)
        .iter()
        .all(|r| r.checks.len() == 1 && r.effect.is_none()));
    assert!(s.replay_difference().unwrap().is_none());
}

#[test]
fn live_requests_replace_only_uses_of_the_revised_mention() {
    use qlm_block::{
        compose::edit_request::GraphEditRequest::MentionRepoint, cycle::selection::is_eligible,
    };
    for (index, change) in [(0, false), (1, false), (2, true), (1, true)] {
        let (mut s, roles) = pending_pair();
        let mention = roles[index].0;
        let to = candidates(&s.document().graph(), mention).unwrap()[usize::from(change)].node;
        for &(mention, to) in &roles {
            s.apply_graph_edit(MentionRepoint { mention, to }).unwrap();
        }
        let original = requests(&s);
        let before = s.step_costs();
        s.apply_graph_edit(MentionRepoint { mention, to }).unwrap();
        let fresh = requests(&s);
        let n = if index == 1 { 2 } else { 1 };
        assert_eq!(
            s.step_costs().work - before.work,
            n * (2 + u64::from(index == 1 && change))
        );
        {
            let g = s.document().graph();
            for (old, new) in original.iter().zip(&fresh) {
                assert!(is_eligible(&g, new.effect.unwrap()).unwrap());
                let affected = old.holder == mention || old.target == mention;
                assert_eq!(is_eligible(&g, old.effect.unwrap()).unwrap(), !affected);
                if affected {
                    assert_eq!(new.effects, vec![old.effect.unwrap(), new.effect.unwrap()]);
                    assert_eq!(new.checks.len(), 3);
                    let role = if index == 1 { "state_of" } else { "value_of" };
                    assert_eq!(
                        g.edges(new.effect.unwrap(), g.types.get(role).unwrap())[0].dst,
                        to
                    );
                } else {
                    assert_eq!(old, new);
                }
            }
        }
        let first = s.next_log_probs().unwrap();
        assert_eq!(first, s.next_log_probs().unwrap());
        assert_eq!(requests(&s), fresh);
        assert!(s.replay_difference().unwrap().is_none());
    }
}

#[test]
fn a_replaced_binding_cannot_overwrite_its_successor() {
    use qlm_block::compose::edit_request::GraphEditRequest as R;
    let (mut s, roles) = pending_pair();
    for &(mention, to) in &roles {
        s.apply_graph_edit(R::MentionRepoint { mention, to })
            .unwrap();
    }
    let m = model();
    for w in span(&m) {
        s.push(w).unwrap();
    }
    let later = last_span(&s.document().graph(), m.end() as u32);
    for (i, &(_, to)) in roles.iter().enumerate() {
        let mention = later[[1, 2, 4][i]];
        s.apply_graph_edit(R::MentionRepoint { mention, to })
            .unwrap();
    }
    let original = requests(&s);
    let op = &original[0];
    assert!(!qlm_block::slots::is_current(
        &s.document().graph(),
        op.effect.unwrap()
    ));
    let to = roles.iter().find(|r| r.0 == op.target).unwrap().1;
    let before = s.step_costs();
    s.apply_graph_edit(R::MentionRepoint {
        mention: op.target,
        to,
    })
    .unwrap();
    // The old request still costs an inspection, with no new execution.
    assert!(before.nodes_read_bound < s.step_costs().nodes_read_bound);
    assert_eq!(before.work, s.step_costs().work);
    assert_eq!(before.applications, s.step_costs().applications);
    assert_eq!(original, requests(&s));
    assert!(s.replay_difference().unwrap().is_none());
}

#[test]
fn a_holder_can_return_to_its_own_withdrawn_slot() {
    use qlm_block::{
        compose::edit_request::GraphEditRequest::MentionRepoint, cycle::selection::is_eligible,
    };
    let (mut s, roles) = pending_pair();
    let (mention, first) = roles[1];
    let second = candidates(&s.document().graph(), mention).unwrap()[1].node;
    for &(mention, to) in &roles {
        s.apply_graph_edit(MentionRepoint { mention, to }).unwrap();
    }
    for to in [second, first] {
        s.apply_graph_edit(MentionRepoint { mention, to }).unwrap();
        let g = s.document().graph();
        for op in requests(&s) {
            assert_eq!(op.withdrawals.len() + 1, op.effects.len());
            let current = op.effect.unwrap();
            for v in op.effects {
                assert_eq!(is_eligible(&g, v).unwrap(), v == current);
            }
            assert_eq!(
                g.edges(current, g.types.get("state_of").unwrap())[0].dst,
                to
            );
        }
        // Exercise all request fields, including withdrawal. Unknown
        // fields must stay visible to the reconstruction audit.
        use qlm_block::compose::reconstruct::{category, Category};
        let declared = s.derived_types();
        for name in (0..g.types.len()).map(|t| g.types.name(t as _)) {
            let kind = category(name, &declared);
            assert!(kind.is_some(), "unclassified {name}");
            if name.starts_with("slot.binding.") || name == "identity.use" {
                assert_eq!(kind, Some(Category::Derived), "{name}");
            }
        }
        assert_eq!(category("slot.binding.unknown", &declared), None);
        drop(g);
        assert!(s.replay_difference().unwrap().is_none());
    }
}

#[test]
fn resolved_equal_holders_keep_both_requests_when_only_one_slot_is_written() {
    use qlm_block::compose::edit_request::GraphEditRequest::MentionRepoint;
    use qlm_block::cycle::{identity::reference, selection::is_eligible};
    let m = model();
    let c = Composition::new(config(&m), data(&m), m.v1()).unwrap();
    let end = m.end() as u32;
    let mut s = pushed(&c, &m, &[20, 7, 17, 9, end, 20, 7, 17, 17, end]);
    let (first, last, to, original) = {
        let g = s.document().graph();
        let span = last_span(&g, end);
        let entity = |n| candidates(&g, n).unwrap()[0].node;
        let old = entity(span[3]);
        assert_eq!(entity(span[2]), old);
        let to = entity(g.token_nodes()[3]);
        assert_ne!(to, old);
        assert_eq!(label(&g, to), Some(9));
        (span[2], span[3], to, old)
    };
    let binding = |s: &Session, owner| {
        let mut ops = requests(s).into_iter().filter(|r| r.holder == owner);
        let op = ops.next().unwrap();
        assert!(ops.next().is_none());
        op
    };
    let before = binding(&s, first);
    let peer = binding(&s, last);
    assert_eq!(before.effect, None);
    assert_eq!(peer.target, before.target);
    let active = peer.effect.unwrap();
    let n = s.transitions().count();
    s.apply_graph_edit(MentionRepoint { mention: first, to })
        .unwrap();
    assert_eq!(s.transitions().count(), n + 1);
    let after = binding(&s, first);
    assert_eq!(before.node, after.node);
    assert_eq!((after.checks.len(), after.effects.len()), (1, 1));
    assert_eq!(binding(&s, last), peer);
    {
        let g = s.document().graph();
        for (effect, owner, endpoint) in
            [(after.effect.unwrap(), first, to), (active, last, original)]
        {
            assert!(is_eligible(&g, effect).unwrap());
            let uses = reference::uses(&g, effect).unwrap();
            assert_eq!(uses.len(), 2);
            assert_eq!(uses[0].owner, owner);
            assert_eq!(reference::target(&g, uses[0].revision).unwrap(), endpoint);
            assert_eq!(uses[1].owner, peer.target);
        }
    }
    assert_eq!(s.replay_difference().unwrap(), None);
}

#[test]
fn moving_any_duplicate_preserves_the_last_remaining_witness() {
    use qlm_block::compose::edit_request::GraphEditRequest::MentionRepoint;
    use qlm_block::cycle::{identity::reference, selection::is_eligible};
    use qlm_block::slots::{is_current, SlotView};
    let m = model();
    let c = Composition::new(config(&m), data(&m), m.v1()).unwrap();
    let end = m.end() as u32;
    for count in [2, 3] {
        let mut input = vec![20, 7, 17, 9, end, 20, 7];
        input.extend(vec![17; count]);
        input.push(end);
        for moved in 0..count {
            for restated in 0..count {
                if moved == restated {
                    continue;
                }
                for reverse in [false, true] {
                    let mut s = pushed(&c, &m, &input);
                    let (owners, original, to) = {
                        let g = s.document().graph();
                        let span = last_span(&g, end);
                        let entity = |n| candidates(&g, n).unwrap()[0].node;
                        (
                            span[2..2 + count].to_vec(),
                            entity(span[2]),
                            entity(g.token_nodes()[3]),
                        )
                    };
                    let mut edits = [(moved, to), (restated, original)];
                    if reverse {
                        edits.reverse();
                    }
                    let mut split = false;
                    for (index, dest) in edits {
                        let n = s.transitions().count();
                        s.apply_graph_edit(MentionRepoint {
                            mention: owners[index],
                            to: dest,
                        })
                        .unwrap();
                        split |= index == moved;
                        assert_eq!(s.transitions().count(), n + 1);
                        let ops = requests(&s);
                        let g = s.document().graph();
                        let mut live = 0;
                        let remaining = owners
                            .iter()
                            .enumerate()
                            .rev()
                            .find(|(i, _)| !split || *i != moved)
                            .unwrap()
                            .1;
                        for (i, &owner) in owners.iter().enumerate() {
                            let b = ops.iter().find(|b| b.holder == owner).unwrap();
                            let selected = owner == *remaining || (split && i == moved);
                            for &v in &b.effects {
                                let expected = selected && Some(v) == b.effect;
                                assert_eq!(is_current(&g, v), expected);
                                assert_eq!(is_eligible(&g, v).unwrap(), expected);
                                if !expected {
                                    continue;
                                }
                                live += 1;
                                let uses = reference::uses(&g, v).unwrap();
                                assert_eq!(uses.len(), 2);
                                assert_eq!((uses[0].owner, uses[1].owner), (owner, b.target));
                                let endpoint = reference::target(&g, uses[0].revision).unwrap();
                                assert_eq!(
                                    endpoint,
                                    if split && i == moved { to } else { original }
                                );
                                assert_eq!(
                                    label(&g, reference::target(&g, uses[1].revision).unwrap()),
                                    Some(7)
                                );
                                let slots = SlotView::of(&g)
                                    .slots(label(&g, endpoint).unwrap() as u32)
                                    .unwrap()
                                    .unwrap();
                                assert_eq!(slots[&b.class].value, 7);
                            }
                        }
                        assert_eq!(live, 1 + usize::from(split));
                        drop(g);
                        assert_eq!(s.replay_difference().unwrap(), None);
                    }
                }
            }
        }
    }
}

#[test]
fn a_cancelled_split_preserves_the_original_head_until_retry() {
    use qlm_block::compose::edit_request::{GraphEditError, GraphEditRequest::MentionRepoint};
    use std::cell::Cell;
    let m = model();
    let c = Composition::new(config(&m), data(&m), m.v1()).unwrap();
    let end = m.end() as u32;
    let input = [20, 7, 17, 9, end, 20, 7, 17, 17, end];
    let mut s = pushed(&c, &m, &input);
    let (mention, to) = {
        let g = s.document().graph();
        (
            last_span(&g, end)[3],
            candidates(&g, g.token_nodes()[3]).unwrap()[0].node,
        )
    };
    let edit = || MentionRepoint { mention, to };
    let before = requests(&s);
    let revision = s.document().graph().mutation_revision();
    let costs = s.step_costs();
    let log = s.transitions().count();
    let mut twin = pushed(&c, &m, &input);
    let total = Cell::new(0);
    twin.apply_graph_edit_cancellable(edit(), &|| {
        total.set(total.get() + 1);
        false
    })
    .unwrap();
    assert!(total.get() > 0);
    for cut in 0..total.get() {
        let polls = Cell::new(0);
        let result = s.apply_graph_edit_cancellable(edit(), &|| {
            let i = polls.get();
            polls.set(i + 1);
            i == cut
        });
        assert_eq!(result, Err(GraphEditError::Cancelled));
        assert_eq!(s.document().graph().mutation_revision(), revision);
        assert_eq!(s.step_costs(), costs);
        assert_eq!(s.transitions().count(), log);
        assert_eq!(requests(&s), before);
    }
    s.apply_graph_edit(edit()).unwrap();
    assert_eq!(s.step_costs(), twin.step_costs());
    assert_eq!(requests(&s), requests(&twin));
    assert_eq!(s.replay_difference().unwrap(), None);
}

#[test]
fn a_duplicate_cannot_revive_a_slot_replaced_in_a_later_span() {
    use qlm_block::compose::edit_request::GraphEditRequest::{MentionRepoint, SlotSet};
    use qlm_block::slots::SlotView;
    let m = model();
    let c = Composition::new(config(&m), data(&m), m.v1()).unwrap();
    let end = m.end() as u32;
    for size in 2..=4 {
        let mut words = vec![20, 7, 17, 9, end, 20, 7];
        words.extend(vec![17; size]);
        words.push(end);
        for moved in 0..size {
            for stayed in (0..size).filter(|&i| i != moved) {
                for move_first in [false, true] {
                    let mut s = pushed(&c, &m, &words);
                    let (writer, peer, original, destination) = {
                        let g = s.document().graph();
                        let span = last_span(&g, end);
                        let peer = span[2 + stayed];
                        (
                            span[2 + moved],
                            peer,
                            candidates(&g, peer).unwrap()[0].node,
                            candidates(&g, g.token_nodes()[3]).unwrap()[0].node,
                        )
                    };
                    for word in [20, 37, 17, end] {
                        s.push(word).unwrap();
                    }
                    s.apply_graph_edit(SlotSet {
                        key: 17,
                        class: 1,
                        value: 13,
                    })
                    .unwrap();
                    let mut redirected = false;
                    for moving in [move_first, !move_first] {
                        let before = requests(&s);
                        let cost = s.step_costs();
                        let (mention, to) = if moving {
                            (writer, destination)
                        } else {
                            (peer, original)
                        };
                        s.apply_graph_edit(MentionRepoint { mention, to }).unwrap();
                        redirected |= moving;
                        if !moving {
                            assert_eq!(s.step_costs().applications, cost.applications);
                            assert_eq!(s.step_costs().work, cost.work);
                        }
                        let after = requests(&s);
                        assert_eq!(before.len(), after.len());
                        for (old, new) in before.iter().zip(after) {
                            if moving && old.holder == writer {
                                assert_eq!(new.effects.len(), old.effects.len() + 1);
                                assert_eq!(new.withdrawals, old.withdrawals);
                            } else {
                                assert_eq!(*old, new);
                            }
                        }
                        let state = |key| {
                            SlotView::of(&s.document().graph())
                                .slots(key)
                                .unwrap()
                                .and_then(|slots| slots.get(&1).map(|v| (v.value, v.time)))
                        };
                        assert_eq!(state(17), Some((13, 3)));
                        assert_eq!(state(9), redirected.then_some((7, 2)));
                        assert_eq!(s.replay_difference().unwrap(), None);
                    }
                }
            }
        }
    }
}

#[test]
fn historical_redirect_uses_the_destination_at_the_original_tick() {
    use qlm_block::compose::edit_request::{
        GraphEditError,
        GraphEditRequest::{MentionRepoint, SlotSet},
    };
    use qlm_block::compose::slot_edit::SlotEditError;
    use qlm_block::cycle::{
        identity::{reference, revision},
        selection::is_eligible,
    };
    use qlm_block::slots::{SlotView, SlotWriteError};
    let m = model();
    let c = Composition::new(config(&m), data(&m), m.v1()).unwrap();
    let end = m.end() as u32;
    for (size, moved) in (2..=4).flat_map(|size| (2..size + 2).map(move |m| (size, m))) {
        for overwrite in [7, 13] {
            for (early, conflict) in [(true, false), (false, false), (false, true)] {
                let mut words = vec![20, 7, 17, 9, end, 20, 7];
                words.extend(vec![17; size]);
                words.push(end);
                let mut s = pushed(&c, &m, &words);
                let (mention, to) = {
                    let g = s.document().graph();
                    (
                        last_span(&g, end)[moved],
                        candidates(&g, g.token_nodes()[3]).unwrap()[0].node,
                    )
                };
                let op = |s: &Session| {
                    requests(s)
                        .into_iter()
                        .find(|r| r.holder == mention)
                        .unwrap()
                };
                let before = op(&s);
                let class = before.class;
                let prior = before
                    .effect
                    .map(|v| reference::uses(&s.document().graph(), v).unwrap());
                let edit = || MentionRepoint { mention, to };
                if early {
                    s.apply_graph_edit(edit()).unwrap();
                }
                for word in [20, 37, 17, end] {
                    s.push(word).unwrap();
                }
                s.apply_graph_edit(SlotSet {
                    key: 17,
                    class,
                    value: overwrite,
                })
                .unwrap();
                if conflict {
                    s.apply_graph_edit(SlotSet {
                        key: 9,
                        class,
                        value: overwrite,
                    })
                    .unwrap();
                }
                let fact = |s: &Session, k| {
                    let f = SlotView::of(&s.document().graph())
                        .slots(k)
                        .unwrap()
                        .unwrap()[&class];
                    (f.value, f.time)
                };
                let old = requests(&s);
                if !early {
                    let log = s.transitions().count();
                    let costs = s.step_costs();
                    let original = s.document().graph().clone();
                    let result = s.apply_graph_edit(edit());
                    if conflict {
                        assert!(matches!(
                            result,
                            Err(GraphEditError::Slot(SlotEditError::Version(
                                SlotWriteError::Revision
                            )))
                        ));
                        let g = s.document().graph();
                        assert_eq!(original.first_difference(&g, &|_| false), None);
                        assert_eq!(original.mutation_revision(), g.mutation_revision());
                        assert_eq!(s.step_costs(), costs);
                        assert_eq!(log, s.transitions().count());
                        assert_eq!(requests(&s), old);
                    } else {
                        result.unwrap();
                        assert_eq!(s.transitions().count(), log + 1);
                        assert_eq!(op(&s).effects.len(), before.effects.len() + 1);
                    }
                }
                assert_eq!(fact(&s, 17), (overwrite, 3));
                assert_eq!(fact(&s, 9), if conflict { (overwrite, 3) } else { (7, 2) });
                if !conflict {
                    let g = s.document().graph();
                    let live = op(&s).effect.unwrap();
                    assert!(is_eligible(&g, live).unwrap());
                    let pins = reference::uses(&g, live).unwrap();
                    assert_eq!(pins.len(), 2);
                    for (pin, owner) in pins.iter().zip([mention, before.target]) {
                        assert_eq!(
                            (pin.owner, Some(pin.revision)),
                            (owner, revision(&g, owner).unwrap())
                        );
                    }
                    assert_eq!(reference::target(&g, pins[0].revision).unwrap(), to);
                    if let Some(v) = before.effect {
                        assert!(!is_eligible(&g, v).unwrap());
                        assert_eq!(Some(reference::uses(&g, v).unwrap()), prior);
                    }
                }
                assert_eq!(s.replay_difference().unwrap(), None);
            }
        }
    }
}

#[test]
fn an_older_destination_can_be_corrected_then_independently_superseded() {
    use qlm_block::compose::edit_request::GraphEditRequest::{MentionRepoint, SlotSet};
    use qlm_block::cycle::{identity::reference, selection::is_eligible};
    use qlm_block::slots::SlotView;
    let m = model();
    let c = Composition::new(config(&m), data(&m), m.v1()).unwrap();
    let end = m.end() as u32;
    for moved in [2, 3] {
        let mut s = pushed(&c, &m, &[20, 7, 17, 9, end]);
        let set = |key| SlotSet {
            key,
            class: 1,
            value: 13,
        };
        s.apply_graph_edit(set(9)).unwrap();
        let fact = |s: &Session, key| {
            let f = SlotView::of(&s.document().graph())
                .slots(key)
                .unwrap()
                .unwrap()[&1];
            (f.value, f.time)
        };
        assert_eq!(fact(&s, 9), (13, 1));
        for w in [20, 7, 17, 17, end] {
            s.push(w).unwrap();
        }
        let (mention, to) = {
            let g = s.document().graph();
            (
                last_span(&g, end)[moved],
                candidates(&g, g.token_nodes()[3]).unwrap()[0].node,
            )
        };
        for w in [20, 37, 17, end] {
            s.push(w).unwrap();
        }
        s.apply_graph_edit(set(17)).unwrap();
        let edit = || MentionRepoint { mention, to };
        s.apply_graph_edit(edit()).unwrap();
        assert_eq!(fact(&s, 17), (13, 3));
        assert_eq!(fact(&s, 9), (7, 2));
        let effect = requests(&s)
            .into_iter()
            .find(|r| r.holder == mention)
            .unwrap()
            .effect
            .unwrap();
        let pins = reference::uses(&s.document().graph(), effect).unwrap();
        assert_eq!(pins[0].owner, mention);
        assert!(is_eligible(&s.document().graph(), effect).unwrap());
        s.apply_graph_edit(set(9)).unwrap();
        // A later independent assertion displaces the head. Its predecessor's
        // identity pins remain valid until the identity itself is revised.
        assert_eq!(
            qlm_block::slots::not_current(&s.document().graph(), effect),
            Some(qlm_block::slots::NotCurrentCause::Superseded)
        );
        assert_eq!(fact(&s, 9), (13, 3));
        let before = requests(&s);
        let costs = s.step_costs();
        s.apply_graph_edit(edit()).unwrap();
        assert_eq!(requests(&s), before);
        assert!(!is_eligible(&s.document().graph(), effect).unwrap());
        assert_eq!(s.step_costs().work, costs.work);
        assert_eq!(s.step_costs().applications, costs.applications);
        assert_eq!(fact(&s, 9), (13, 3));
        assert_eq!(fact(&s, 17), (13, 3));
        assert_eq!(
            reference::uses(&s.document().graph(), effect).unwrap(),
            pins
        );
        assert_eq!(s.replay_difference().unwrap(), None);
    }
}

#[test]
fn a_shared_target_reuses_only_the_unchanged_covering_scan() {
    use qlm_block::compose::edit_request::{GraphEditError, GraphEditRequest::MentionRepoint};
    use qlm_block::cycle::{identity::reference, selection::is_eligible};
    use qlm_block::slots::{is_current, SlotView};
    let m = model();
    let c = Composition::new(config(&m), data(&m), m.v1()).unwrap();
    let end = m.end() as u32;
    // Keep every old admission, including the 575 ceiling. The late
    // atomic refusal moves to one below the actual cost of the edit.
    for (n, prior) in [
        (1, [698, 828]),
        (2, [932, 1060]),
        (3, [968, 1098]),
        (4, [1004, 1136]),
        (8, [1148, 1288]),
        (12, [1148, 1288]),
    ] {
        let prior_index = if n == 1 {
            [360, 441]
        } else {
            [427, 504].map(|base| base + 23 * n as u64)
        };
        let mut words = vec![20, 7, 17, 9, end, 20, 7];
        words.extend(vec![17; n]);
        words.extend([end, 20, 37, 17, end]);
        for (redirect, before) in prior.into_iter().enumerate() {
            let polls = std::cell::Cell::new(0usize);
            let run = |limit: u64, short: bool| {
                let scorer =
                    (!c.config().top.is_empty()).then(|| Box::new(Flat) as Box<dyn ReadPolicy>);
                let bound = if limit == 602 {
                    200
                } else {
                    (limit - 2) as usize
                };
                let mut s = c
                    .session_with(m.clone(), Policy::Threshold, bound, scorer)
                    .unwrap();
                if limit != 602 {
                    let mut al = s.allowance();
                    al.nodes_per_token = 1;
                    s = s.with_allowance(al);
                }
                for (at, &w) in words.iter().enumerate() {
                    s.push(w).unwrap_or_else(|e| {
                        panic!("holder count {n}, position {at}, allowance {limit}: {e}")
                    });
                }
                let (key, to) = {
                    let g = s.document().graph();
                    let entity = |i: usize| candidates(&g, g.token_nodes()[i]).unwrap()[0].node;
                    (entity(2), entity(3))
                };
                let version = |s: &Session, t| {
                    SlotView::of(&s.document().graph())
                        .version_at(key, 1, t)
                        .unwrap()
                        .unwrap()
                };
                let (old, head) = (version(&s, 2), version(&s, 3));
                let pins = |s: &Session, v| reference::uses(&s.document().graph(), v).unwrap();
                let history = pins(&s, old);
                let source = pins(&s, head);
                assert_eq!(history[1], source[1]);
                let target = &source[1];
                let destination = if redirect == 0 {
                    target.candidates[0].node
                } else {
                    to
                };
                // Every equal word still has an independent owner. The earlier
                // observation is superseded, so editing its shared target must
                // preserve each request exactly, even the shadowed ones.
                let prior_requests = |s: &Session| {
                    requests(s)
                        .into_iter()
                        .filter(|b| b.tick == 2 && b.target == target.owner && b.class == 1)
                        .collect::<Vec<_>>()
                };
                let earlier = prior_requests(&s);
                let holders = earlier.iter().map(|b| b.holder).collect::<Vec<_>>();
                assert_eq!(holders, s.document().graph().token_nodes()[7..7 + n]);
                let snapshot = s.document().graph().clone();
                // Holding the original graph alive during replay guarantees
                // a reconstructed graph cannot occupy this address.
                let allocation = std::ptr::from_ref(&*s.document().graph());
                #[cfg(feature = "test-support")]
                let replays = s.replays_run();
                let before_cost = s.step_costs();
                let log = s.transitions().count();
                let edit = || MentionRepoint {
                    mention: target.owner,
                    to: destination,
                };
                if limit == 602 {
                    let last = polls.get();
                    for stop in [1, last / 4, last / 2, 3 * last / 4, last] {
                        let visits = std::cell::Cell::new(0);
                        let mut attempted = None;
                        let result = s.apply_graph_edit_observed(
                            edit(),
                            &|| {
                                visits.set(visits.get() + 1);
                                visits.get() == stop
                            },
                            &mut attempted,
                        );
                        if let Some(work) = attempted {
                            assert_eq!(work.writes.changes, work.writes.restored);
                        }
                        assert_eq!(allocation, std::ptr::from_ref(&*s.document().graph()));
                        #[cfg(feature = "test-support")]
                        assert_eq!(s.replays_run(), replays);
                        assert_eq!(result, Err(GraphEditError::Cancelled));
                        assert_eq!(s.transitions().count(), log);
                        assert_eq!(s.step_costs(), before_cost);
                        let g = s.document().graph();
                        assert_eq!(snapshot.first_difference(&g, &|_| false), None);
                        assert_eq!(snapshot.mutation_revision(), g.mutation_revision());
                    }
                }
                polls.set(0);
                let mut report = None;
                let result = s.apply_graph_edit_observed(
                    edit(),
                    &|| {
                        polls.set(polls.get() + 1);
                        false
                    },
                    &mut report,
                );
                let work = report.unwrap();
                assert_eq!(allocation, std::ptr::from_ref(&*s.document().graph()));
                #[cfg(feature = "test-support")]
                assert_eq!(s.replays_run(), replays);
                assert!(work.writes.changes > 0);
                assert!(work.writes.undo_values >= work.writes.changes);
                // The original preflight walked the reverse fan-in and
                // both owner histories per effect. Now the trigger uses
                // six visits and the sink check one or four. Each event
                // reads the node, relation and identity index before the
                // effect reservation, including on a one-short refusal.
                let parent = 40 + n as u64 + [72, 90][redirect];
                let events = [4, 5][redirect] + u64::from(n > 1);
                let writer = 6 + [4, 1][redirect] + 3 * events;
                assert_eq!(work.writer.nodes_read, writer);
                assert!(writer < parent - if short { 18 } else { 0 });
                assert!(work.admitted_reads >= writer);
                // #362 journal and retained-value peaks. Include the
                // last failed attempt even though no costs commit.
                let prior_peak = [183, 245][redirect] + n as u64 - if short { 27 } else { 0 };
                assert!(work.writes.peak_values <= prior_peak,
                    "{n} holders, redirect {redirect}, short {short}, measured {work:?}, parent {prior_peak}");
                if short {
                    assert!(work.admitted_reads <= limit);
                    assert_eq!(work.writes.restored, work.writes.changes);
                    assert!(matches!(result, Err(GraphEditError::Slot(_))));
                    assert_eq!(s.transitions().count(), log);
                    assert_eq!(s.step_costs(), before_cost);
                    let g = s.document().graph();
                    assert_eq!(snapshot.first_difference(&g, &|_| false), None);
                    assert_eq!(snapshot.mutation_revision(), g.mutation_revision());
                } else {
                    result.unwrap();
                    assert_eq!(work.writes.restored, 0);
                    assert_eq!(
                        work.admitted_reads,
                        s.step_costs().nodes_read_bound - before_cost.nodes_read_bound
                    );
                    let live = version(&s, 3);
                    let fresh = pins(&s, live);
                    assert_eq!(fresh[0], source[0]);
                    assert_eq!(fresh[1].owner, target.owner);
                    assert_ne!(fresh[1].revision, target.revision);
                    let g = s.document().graph();
                    assert_eq!(reference::target(&g, fresh[1].revision), Ok(destination));
                    assert!(is_current(&g, live) && is_eligible(&g, live).unwrap());
                    assert!(!is_current(&g, head) && !is_eligible(&g, head).unwrap());
                    let value = SlotView::of(&g).slots(17).unwrap().unwrap()[&1];
                    assert_eq!(
                        (value.value, value.time),
                        (if redirect == 0 { 7 } else { 9 }, 3)
                    );
                }
                assert_eq!(prior_requests(&s), earlier);
                assert_eq!(pins(&s, old), history);
                assert_eq!(pins(&s, head), source);
                assert_eq!(s.replay_difference().unwrap(), None);
                s.step_costs().nodes_read_bound - before_cost.nodes_read_bound
            };
            let paid = run(before, false);
            let exact = if n == 1 {
                [244, 307]
            } else {
                [298, 360].map(|base| base + 18 * n as u64)
            };
            // Reuse only the trigger history and the two validated
            // owners. Each additional shadowed holder still pays
            // the full 18 visits, including decoding its event.
            let saved = if n == 1 { [10, 18] } else { [15, 23] };
            assert_eq!(paid + saved[redirect], exact[redirect]);
            assert_eq!(run(exact[redirect], false), paid);
            assert_eq!(run(exact[redirect] - 1, false), paid);
            assert!(paid < prior_index[redirect] - 40);
            assert!(paid < before);
            assert!(paid <= 602);
            assert_eq!(run(602, false), paid);
            assert_eq!(run(paid, false), paid);
            assert_eq!(run(paid - 1, true), 0);
        }
    }
}

#[test]
fn overflowing_edit_allowances_refuse_before_any_identity_change() {
    use qlm_block::compose::{
        edit_request::{GraphEditError, GraphEditRequest},
        graph_edit::MentionEditError,
    };
    for scale in [u64::MAX, (u64::MAX - 2) / 200] {
        let (mut s, roles) = pending_pair();
        let old = s.allowance();
        let mut large = old;
        large.nodes_per_token = scale;
        s = s.with_allowance(large);
        let (mention, to) = roles[1];
        let graph = s.document().graph().clone();
        let costs = s.step_costs();
        let log = s.transitions().count();
        assert!(costs.nodes_read_bound > 200);
        let edit = || GraphEditRequest::MentionRepoint { mention, to };
        assert!(matches!(
            s.apply_graph_edit(edit()),
            Err(GraphEditError::Mention(MentionEditError::Budget))
        ));
        assert_eq!(s.transitions().count(), log);
        assert_eq!(s.step_costs(), costs);
        assert_eq!(
            s.document().graph().mutation_revision(),
            graph.mutation_revision()
        );
        assert_eq!(
            graph.first_difference(&s.document().graph(), &|_| false),
            None
        );
        let mut s = s.with_allowance(old);
        s.apply_graph_edit(edit()).unwrap();
        assert_eq!(s.replay_difference().unwrap(), None);
    }
}

#[test]
fn ambiguous_equal_holders_can_bind_to_distinct_entities() {
    use qlm_block::compose::edit_request::GraphEditRequest::MentionRepoint;
    use qlm_block::cycle::identity::{pending, PendingRole};
    let m = model();
    let c = composition(
        &m,
        qlm_block::compose::IdentityPolicy {
            max_assignments: 36,
            ..BESIDE
        },
    );
    let end = m.end() as u32;
    let mut s = pushed(&c, &m, &[20, 7, 17, end, 20, 7, 17, 17, end]);
    let (tokens, targets) = {
        let g = s.document().graph();
        let span = last_span(&g, end);
        let roles = [span[1], span[2], span[3]];
        let targets = [(roles[0], 0), (roles[1], 0), (roles[2], 1)]
            .map(|(n, i)| candidates(&g, n).unwrap()[i].node);
        assert_ne!(targets[1], targets[2]);
        for n in roles {
            assert!(pending(&g, n)
                .unwrap()
                .iter()
                .any(|x| x.0 == PendingRole::Binding));
        }
        (roles, targets)
    };
    let reverse = || {
        requests(&s)
            .into_iter()
            .filter(|r| r.target == tokens[0])
            .collect::<Vec<_>>()
    };
    assert_eq!(
        reverse().iter().map(|op| op.holder).collect::<Vec<_>>(),
        tokens[1..]
    );
    // Resolve each holder before the common target. Observe the independent
    // reverse dependencies even when the forward class is shared.
    for i in [1, 2, 0] {
        s.apply_graph_edit(MentionRepoint {
            mention: tokens[i],
            to: targets[i],
        })
        .unwrap();
    }
    let g = s.document().graph();
    let held = g
        .types
        .get(qlm_block::effects::state::names::STATE_OF)
        .unwrap();
    for i in [1, 2] {
        let op = requests(&s)
            .into_iter()
            .find(|op| op.holder == tokens[i])
            .unwrap();
        let version = op.effect.unwrap();
        assert_eq!(g.edges(version, held)[0].dst, targets[i]);
        assert!(qlm_block::cycle::selection::is_eligible(&g, version).unwrap());
    }
    drop(g);
    assert_eq!(s.replay_difference().unwrap(), None);
}

#[test]
fn immediate_and_resumed_bindings_pin_the_same_roles() {
    use qlm_block::compose::edit_request::GraphEditRequest::MentionRepoint;
    use qlm_block::cycle::{
        identity::revision,
        selection::{is_eligible, names::DERIVED_FROM},
    };
    let (mut live, roles) = pending_pair();
    let (mut blank, _) = pending_pair();
    // Both edits point at the same new holder. Only the live arm has a
    // target ready. No prompt token or word identity label changes.
    for s in [&mut live, &mut blank] {
        let mention = roles[1].0;
        let to = candidates(&s.document().graph(), mention).unwrap()[1].node;
        s.apply_graph_edit(MentionRepoint { mention, to }).unwrap();
    }
    let (mention, to) = roles[0];
    live.apply_graph_edit(MentionRepoint { mention, to })
        .unwrap();
    let mut effects = [0, 0];
    {
        let g = live.document().graph();
        for r in (0..g.len()).filter_map(|n| qlm_block::slots::deferred::binding(&g, n).unwrap()) {
            let Some(effect) = r.effect else { continue };
            effects[r.tick as usize - 1] += 1;
            assert!(is_eligible(&g, effect).unwrap());
            let pins = g.edges(effect, g.types.get(DERIVED_FROM).unwrap());
            for role in [r.holder, r.target] {
                let rev = revision(&g, role).unwrap().unwrap();
                assert_eq!(pins.iter().filter(|e| e.dst == rev).count(), 1);
            }
        }
    }
    assert_eq!(effects, [2, 1]);
    assert!(requests(&blank).iter().all(|r| r.effect.is_none()));
    for s in [live, blank] {
        assert_eq!(s.replay_difference().unwrap(), None);
    }
}

// The ninth observation in text() writes three supports for the same
// witnessed value. All three preflight the same directed dependencies.
// Pay the new Token and absent identity head once, the identified mention
// (node, head, identity/owner, predecessor, reverse currency) once, and
// the Event (node, revision classification, absent head) once. The
// cycle check visits the Token's single incoming position. These are
// writer costs in addition to the independent SlotStep traversal.
const SUPPORT_WRITES: u64 = (1 + 1) + (1 + 1 + 2 + 1 + 1) + (1 + 1 + 1) + 1;

#[test]
fn direct_settlement_checks_the_same_allowance_even_without_prediction() {
    let m = model();
    let mut cfg = slot_config(&m, BESIDE);
    cfg.top.clear();
    let mut inputs = data(&m);
    inputs.numeric = None;
    inputs.words = None;
    use qlm_block::cycle::Operator;
    let StageConfig::Slots(stage) = &cfg.stages[2] else {
        unreachable!()
    };
    let d = inputs.slots.as_ref().unwrap();
    let independent =
        SlotStep::new(d.slots.clone(), d.tables.clone(), stage, m.end() as u32).unwrap();
    let c = Composition::new(cfg, inputs, m.v1()).unwrap();
    let words = text(&m);
    let start = |calls: usize| {
        let mut s = c.session(m.clone(), Policy::Threshold, 200).unwrap();
        for &w in &words[..8] {
            s.push_unscored(w).unwrap();
        }
        for _ in 0..calls {
            s.next_log_probs().unwrap();
        }
        s
    };
    let mut control = start(0);
    control.push_unscored(words[8]).unwrap();
    let expected = control.next_log_probs().unwrap();
    for calls in 0..=2 {
        let mut s = start(calls);
        let original = s.allowance();
        let mut low = original;
        low.nodes_per_token = 0;
        let graph = s.document().graph().clone();
        let before = s.step_costs();
        let log = s.transitions().count();
        s = s.with_allowance(low);
        let err = s.push_unscored(words[8]).unwrap_err();
        assert!(err.contains("would read"), "{err}");
        assert!(!s.broken());
        assert_eq!(s.pushed(), 8);
        assert_eq!(s.transitions().count(), log);
        assert_eq!(s.step_costs(), before);
        assert_eq!(
            s.document().graph().mutation_revision(),
            graph.mutation_revision()
        );
        assert!(s
            .document()
            .graph()
            .first_difference(&graph, &|_| false)
            .is_none());
        s = s.with_allowance(original);
        assert!(s.replay_difference().unwrap().is_none());
        s.push_unscored(words[8]).unwrap();
        let after = s.step_costs();
        let expected_reads = graph.token_nodes().len() + graph.entity_count();
        let mut nested = 0;
        independent
            .settle_metered(&graph, graph.token_nodes()[7], words[8], &mut |n, _| {
                nested += n;
                Ok(())
            })
            .unwrap();
        assert!(nested > 0);
        assert_eq!(
            after.nodes_read_bound - before.nodes_read_bound,
            expected_reads as u64 + nested + SUPPORT_WRITES
        );
        assert_eq!(after.work, before.work);
        assert_eq!(after.applications, before.applications);
        assert_eq!(s.next_log_probs().unwrap(), expected);
        assert!(s.replay_difference().unwrap().is_none());
    }
}

#[test]
fn changing_only_the_target_reverses_the_read_with_either_edit_order() {
    use qlm_block::compose::edit_request::GraphEditRequest::MentionRepoint;
    use qlm_block::cycle::{identity::reference, selection::is_eligible};
    // Both arms write two revisions and wake the same request. Only the
    // supplied target endpoint differs. This checks preference, not top-1.
    let run = |order: [usize; 2], choice: usize| {
        let (mut s, roles) = pending_pair();
        let start = s.transitions().count();
        let holder = candidates(&s.document().graph(), roles[1].0).unwrap()[1].node;
        let target = roles[choice].1;
        for k in order {
            s.apply_graph_edit(MentionRepoint {
                mention: roles[k].0,
                to: [target, holder][k],
            })
            .unwrap();
        }
        assert_eq!(s.transitions().count(), start + 2);
        let effects: Vec<_> = requests(&s).into_iter().filter_map(|r| r.effect).collect();
        assert_eq!(effects.len(), 1);
        {
            let g = s.document().graph();
            assert!(is_eligible(&g, effects[0]).unwrap());
            let uses = reference::uses(&g, effects[0]).unwrap();
            assert_eq!(uses.len(), 2);
            for (u, (owner, endpoint)) in uses
                .iter()
                .zip([(roles[1].0, holder), (roles[0].0, target)])
            {
                assert_eq!(u.owner, owner);
                assert_eq!(reference::target(&g, u.revision).unwrap(), endpoint);
            }
        }
        let row = s.next_log_probs().unwrap();
        assert_eq!(s.replay_difference().unwrap(), None);
        row
    };
    let a = run([0, 1], 0);
    let b = run([0, 1], 2);
    assert!(a[5] > a[9] && b[9] > b[5]);
    assert!(a[5] > b[5] && b[9] > a[9]);
    assert_eq!(a, run([1, 0], 0));
    assert_eq!(b, run([1, 0], 2));
}

#[test]
fn nested_slot_walk_rejects_one_short_and_interruptions_on_both_pushes() {
    let m = model();
    let mut cfg = slot_config(&m, BESIDE);
    cfg.top.clear();
    cfg.spell = None;
    cfg.unk = None;
    cfg.stages.drain(..2);
    let mut inputs = data(&m);
    inputs.numeric = None;
    inputs.words = None;
    inputs.char_ngram = None;
    inputs.exact = None;
    inputs.evidence_mask = None;
    let c = Composition::new(cfg, inputs, m.v1()).unwrap();
    let words = text(&m);
    let start = |bound| {
        let mut s = c.session(m.clone(), Policy::Threshold, bound).unwrap();
        for &w in &words[..8] {
            s.push_unscored(w).unwrap();
        }
        s
    };
    let mut reference = start(200);
    let old = reference.step_costs();
    let row = reference.next_log_probs().unwrap();
    let read = reference.step_costs();
    let static_reads = {
        let graph = reference.document().graph();
        (graph.token_nodes().len() + graph.entity_count()) as u64
    };
    let needed = read.nodes_read_bound - old.nodes_read_bound;
    assert!(needed > static_reads);
    reference.push_unscored(words[8]).unwrap();
    let done = reference.step_costs();
    assert_eq!(reference.last_writes().pins.len(), 6);
    assert_eq!(reference.last_writes().revisions.len(), 1);
    assert_eq!(
        done.nodes_read_bound - read.nodes_read_bound,
        needed + SUPPORT_WRITES
    );
    let expected = reference.next_log_probs().unwrap();
    for scored in [false, true] {
        let run = |s: &mut Session, cancel: &dyn Fn() -> bool| {
            if scored {
                s.push_cancellable(words[8], None, cancel)
                    .map(|x| assert_eq!(x.to_bits(), row[words[8] as usize].to_bits()))
            } else {
                s.push_unscored_cancellable(words[8], None, cancel)
            }
        };
        for short in [true, false] {
            let mut s = start((needed - 2 - u64::from(short)) as usize);
            let orig = s.allowance();
            let mut budget = orig;
            budget.nodes_per_token = 1;
            let costs = s.step_costs();
            let log = s.transitions().count();
            let graph = s.document().graph().clone();
            let intact = |s: &Session| {
                assert!(!s.broken());
                assert_eq!(s.transitions().count(), log);
                assert_eq!(s.allowance(), budget);
                assert!(s.replay_difference().unwrap().is_none());
                assert_eq!(s.pushed(), 8);
                assert_eq!(s.step_costs(), costs);
                let after = s.document().graph();
                assert_eq!(graph.first_difference(&after, &|_| false), None);
                assert_eq!(after.mutation_revision(), graph.mutation_revision());
            };
            s = s.with_allowance(budget);
            if short {
                let e = run(&mut s, &|| false).unwrap_err();
                assert!(e.contains("eligibility dependency budget"), "{e}");
                intact(&s);
                s = s.with_allowance(orig);
            } else {
                // Count on an independent transaction. Include the last
                // walk callback, after a scored read has already finished.
                let polls = std::cell::Cell::new(0);
                let mut count = start((needed - 2) as usize).with_allowance(budget);
                run(&mut count, &|| {
                    polls.set(polls.get() + 1);
                    false
                })
                .unwrap();
                let end = polls.get();
                assert!(end > 3);
                for cut in [1, 2, end / 2, end] {
                    let i = std::cell::Cell::new(0);
                    let e = run(&mut s, &|| {
                        i.set(i.get() + 1);
                        i.get() == cut
                    })
                    .unwrap_err();
                    assert!(e.contains("cancelled"), "{e}");
                    intact(&s);
                }
            }
            run(&mut s, &|| false).unwrap();
            assert_eq!(
                s.step_costs().nodes_read_bound - costs.nodes_read_bound,
                needed * (1 + u64::from(scored)) + SUPPORT_WRITES
            );
            s = s.with_allowance(orig);
            assert_eq!(s.next_log_probs().unwrap(), expected);
            assert!(s.replay_difference().unwrap().is_none());
        }
    }
}

#[path = "admission_matrix.rs"]
mod admission_matrix;

/// A slot of three versions at most that holds three observations, all unpinned: spans 2, 3 and 4 each say 7 has 9,
/// and each mention of 7 is then moved to the Entity of 13. Returns those mentions and the Entities of 13 and 17.
fn full_slot() -> (Session, Vec<usize>, [usize; 2]) {
    three_versions(3)
}

/// As [`full_slot`], under a budget of `max` versions.
fn three_versions(max: u32) -> (Session, Vec<usize>, [usize; 2]) {
    three_versions_within(max, 200)
}

/// As [`three_versions`], in a session of at most `bound` tokens.
fn three_versions_within(max: u32, bound: usize) -> (Session, Vec<usize>, [usize; 2]) {
    use qlm_block::compose::edit_request::GraphEditRequest::MentionRepoint;
    let m = model();
    let mut cfg = config(&m);
    let StageConfig::Slots(stage) = &mut cfg.stages[2] else {
        unreachable!()
    };
    stage.rules.max_versions = max;
    let c = Composition::new(cfg, data(&m), m.v1()).unwrap();
    let end = m.end() as u32;
    let mut words = vec![20, 7, 13, 17, end];
    words.extend([20, 7, 9, end].repeat(3));
    let mut s = pushed_within(&c, &m, &words, bound);
    let (mentions, to) = {
        let g = s.document().graph();
        let of = |w| {
            let all = g.token_nodes().iter().copied();
            all.filter(|&t| g.token(t) == Some(w)).collect::<Vec<_>>()
        };
        let entity = |w| candidates(&g, of(w)[0]).unwrap()[0].node;
        (of(7)[1..].to_vec(), [entity(13), entity(17)])
    };
    assert_eq!(mentions.len(), 3);
    for &mention in &mentions {
        s.apply_graph_edit(MentionRepoint { mention, to: to[0] })
            .unwrap();
    }
    (s, mentions, to)
}

fn held_by(s: &Session, mention: usize) -> qlm_block::slots::deferred::BindingRequest {
    let mut all = requests(s).into_iter();
    all.find(|r| r.holder == mention).unwrap()
}

/// LI-14: saying again what a word means must not decide whether another observation can still be corrected.
#[test]
fn a_restatement_does_not_retire_another_observation() {
    use qlm_block::compose::edit_request::GraphEditRequest::MentionRepoint;
    use qlm_block::cycle::identity::history;
    use qlm_block::slots::{not_current, NotCurrentCause, SlotView};
    for restated in 0..4 {
        let (mut s, mentions, [own, to]) = full_slot();
        let [first, _, last] = mentions[..] else {
            unreachable!()
        };
        let written = held_by(&s, last).effects.len();
        for n in 1..=restated {
            let before = held_by(&s, last).effect.unwrap();
            s.apply_graph_edit(MentionRepoint {
                mention: last,
                to: own,
            })
            .unwrap();
            // the same value, yet a revision of its own: what rested on the old one is written again
            let g = s.document().graph();
            assert_eq!(history(&g, last).unwrap().len(), 2 + n);
            let now = held_by(&s, last);
            assert_eq!(now.effects.len(), written + n);
            assert_ne!(now.effect, Some(before));
            assert!(not_current(&g, before).is_some());
        }
        let old = held_by(&s, first);
        assert_eq!(
            not_current(&s.document().graph(), old.effect.unwrap()),
            Some(NotCurrentCause::Superseded)
        );
        s.apply_graph_edit(MentionRepoint { mention: first, to })
            .unwrap();
        let moved = held_by(&s, first);
        assert_eq!(moved.effects.len(), old.effects.len() + 1);
        {
            let g = s.document().graph();
            let now = SlotView::of(&g)
                .binding_at(to, moved.class, u64::MAX)
                .unwrap()
                .unwrap();
            assert_eq!(now.revision, moved.tick);
            assert_eq!(not_current(&g, moved.effect.unwrap()), None);
        }
        assert_eq!(s.replay_difference().unwrap(), None);
    }
}

/// The edit is refused with `expected`, and the graph, the log and the costs stay as they were.
fn refused_whole(
    s: &mut Session,
    (mention, to): (usize, usize),
    expected: impl Fn(&qlm_block::slots::SlotWriteError) -> bool,
) {
    use qlm_block::compose::edit_request::{GraphEditError, GraphEditRequest::MentionRepoint};
    use qlm_block::compose::slot_edit::SlotEditError;
    let before = s.document().graph().clone();
    let (log, costs, asked) = (s.transitions().count(), s.step_costs(), requests(s));
    match s.apply_graph_edit(MentionRepoint { mention, to }) {
        Err(GraphEditError::Slot(SlotEditError::Version(e))) if expected(&e) => {}
        other => panic!("{other:?}"),
    }
    {
        let g = s.document().graph();
        assert_eq!(before.first_difference(&g, &|_| false), None);
        assert_eq!(before.mutation_revision(), g.mutation_revision());
    }
    assert_eq!((s.transitions().count(), s.step_costs()), (log, costs));
    assert_eq!(requests(s), asked);
}

/// LI-14: a correction whose observation the version budget did retire is refused whole, naming the revision.
#[test]
fn a_correction_of_a_retired_observation_is_refused_and_changes_nothing() {
    use qlm_block::compose::edit_request::GraphEditRequest::{MentionRepoint, SlotSet};
    use qlm_block::slots::{not_current, NotCurrentCause, SlotWriteError};
    let (mut s, mentions, [own, to]) = full_slot();
    let lost = held_by(&s, mentions[0]);
    // a fourth distinct observation takes the oldest one's place
    s.apply_graph_edit(SlotSet {
        key: 13,
        class: lost.class,
        value: 9,
    })
    .unwrap();
    assert_eq!(
        not_current(&s.document().graph(), lost.effect.unwrap()),
        Some(NotCurrentCause::Retired)
    );
    refused_whole(
        &mut s,
        (mentions[0], to),
        |e| matches!(e, SlotWriteError::Retired { revision } if *revision == lost.tick),
    );
    // saying again what the word already means corrects nothing, so it is accepted
    s.apply_graph_edit(MentionRepoint {
        mention: mentions[0],
        to: own,
    })
    .unwrap();
    assert_eq!(held_by(&s, mentions[0]).effects, lost.effects);
    // an observation still held is corrected
    let held = held_by(&s, mentions[1]).effects.len();
    s.apply_graph_edit(MentionRepoint {
        mention: mentions[1],
        to,
    })
    .unwrap();
    assert_eq!(held_by(&s, mentions[1]).effects.len(), held + 1);
    assert_eq!(s.replay_difference().unwrap(), None);
}

/// LI-14: an experimenter's edit writes over an observation at the same revision. The observation's request still has
/// that version as its last effect, so it is not a restated version: it stays, and can be corrected.
#[test]
fn an_observation_under_an_edit_of_its_revision_is_kept_and_corrected() {
    use qlm_block::compose::edit_request::GraphEditRequest::{MentionRepoint, SlotSet};
    use qlm_block::slots::{not_current, NotCurrentCause, SlotView};
    let (mut s, mentions, [_, to]) = full_slot();
    let under = held_by(&s, mentions[2]);
    for retired in [mentions[0], mentions[1]] {
        s.apply_graph_edit(SlotSet {
            key: 13,
            class: under.class,
            value: 9,
        })
        .unwrap();
        // room is made by the oldest other observation
        let gone = held_by(&s, retired).effect.unwrap();
        let g = s.document().graph();
        assert_eq!(not_current(&g, gone), Some(NotCurrentCause::Retired));
        assert_eq!(
            not_current(&g, under.effect.unwrap()),
            Some(NotCurrentCause::Superseded)
        );
    }
    s.apply_graph_edit(MentionRepoint {
        mention: mentions[2],
        to,
    })
    .unwrap();
    let moved = held_by(&s, mentions[2]);
    assert_eq!(moved.effects.len(), under.effects.len() + 1);
    {
        let g = s.document().graph();
        let read = SlotView::of(&g).binding_at(to, moved.class, u64::MAX);
        assert_eq!(read.unwrap().unwrap().revision, moved.tick);
    }
    assert_eq!(s.replay_difference().unwrap(), None);
}

/// LARQL CONVERGE-024: a binding between two words that are both uncertain. Nothing answers it early: not a change of
/// what an earlier participant holds, not one word settled alone, and not a change of mind while the other is open.
#[test]
fn an_uncertain_binding_is_answered_only_by_its_own_words() {
    use qlm_block::compose::edit_request::GraphEditRequest::MentionRepoint;
    use qlm_block::cycle::identity::{reference, revision};
    use qlm_block::cycle::selection::is_eligible;
    use qlm_block::slots::{SlotView, Visibility};
    let (mut s, roles) = pending_pair();
    let open = |n| roles.iter().any(|r| r.0 == n);
    let asked = (requests(&s).into_iter())
        .find(|r| r.holder != r.target && open(r.holder) && open(r.target))
        .unwrap();
    let choices = |s: &Session, n| {
        let set = candidates(&s.document().graph(), n).unwrap();
        assert_eq!(set.len(), 2);
        [set[0].node, set[1].node]
    };
    // the word's Entity of the first span, and the one introduced beside it
    let [known, other] = choices(&s, asked.holder);
    let [value, _] = choices(&s, asked.target);
    let now = |s: &Session| {
        let mut all = requests(s).into_iter();
        all.find(|r| r.node == asked.node).unwrap()
    };
    let first_span = |s: &Session, e| {
        let g = s.document().graph();
        SlotView::of(&g).visibility_at(e, asked.class, 1).unwrap()
    };
    // what the earlier participant holds changes, through the word that said it
    let old = {
        let g = s.document().graph();
        let mut all =
            (0..g.len()).filter_map(|n| qlm_block::slots::deferred::binding(&g, n).unwrap());
        let is_old = |r: &qlm_block::slots::deferred::BindingRequest| {
            let of = |n| candidates(&g, n).unwrap()[0].node;
            r.tick == 1 && r.class == asked.class && of(r.holder) == known
        };
        all.find(is_old).unwrap()
    };
    let before = first_span(&s, known);
    let elsewhere = {
        let g = s.document().graph();
        let held = candidates(&g, old.target).unwrap()[0].node;
        let mut all = g.nodes_of(NodeKind::Entity).into_iter();
        all.find(|&e| e != held && e != known && e != other)
            .unwrap()
    };
    s.apply_graph_edit(MentionRepoint {
        mention: old.target,
        to: elsewhere,
    })
    .unwrap();
    let past = [first_span(&s, known), first_span(&s, other)];
    assert_ne!(past[0], before);
    assert!(matches!(past, [Visibility::Live(_), Visibility::Absent]));
    let waits = |s: &Session, what: &str| {
        assert_eq!(now(s).effect, None, "{what}");
        assert_eq!([first_span(s, known), first_span(s, other)], past, "{what}");
    };
    waits(
        &s,
        "both words are open, and the earlier participant changed",
    );

    let point = |s: &mut Session, mention, to| {
        s.apply_graph_edit(MentionRepoint { mention, to }).unwrap();
    };
    point(&mut s, asked.holder, known);
    waits(&s, "the target is open");
    point(&mut s, asked.holder, other);
    waits(&s, "the holder changed while the target is open");

    // the last word settles it, for the holder it now has
    point(&mut s, asked.target, value);
    let answer = now(&s).effect.unwrap();
    {
        let g = s.document().graph();
        assert!(is_eligible(&g, answer).unwrap());
        let read = SlotView::of(&g).binding_at(other, asked.class, u64::MAX);
        let read = read.unwrap().unwrap();
        assert_eq!((read.target, read.revision), (value, asked.tick));
        let pins = reference::uses(&g, answer).unwrap();
        for owner in [asked.holder, asked.target] {
            let pin = pins.iter().find(|p| p.owner == owner).unwrap();
            assert_eq!(Some(pin.revision), revision(&g, owner).unwrap());
        }
    }
    // the same value again, under a new revision: the old answer is no longer eligible, the new one is
    point(&mut s, asked.target, value);
    let again = now(&s).effect.unwrap();
    assert_ne!(answer, again);
    {
        let g = s.document().graph();
        assert!(!is_eligible(&g, answer).unwrap());
        assert!(is_eligible(&g, again).unwrap());
    }
    assert_eq!([first_span(&s, known), first_span(&s, other)], past);
    assert_eq!(s.replay_difference().unwrap(), None);
}

/// Two sentences about 7, the second 7 then moved to the Entity of 13: it now says that 13 has 9. Returns that
/// mention and the Entities of 13, 17 and 9.
fn moved_subject() -> (Session, usize, [usize; 3]) {
    use qlm_block::compose::edit_request::GraphEditRequest::MentionRepoint;
    let m = model();
    let c = Composition::new(slot_config(&m, IDENTITY), data(&m), m.v1()).unwrap();
    let end = m.end() as u32;
    let mut s = pushed(&c, &m, &[20, 7, 13, 17, end, 20, 7, 9, end]);
    let (mention, to) = {
        let g = s.document().graph();
        let of = |w| {
            let all = g.token_nodes().iter().copied();
            all.filter(|&t| g.token(t) == Some(w)).collect::<Vec<_>>()
        };
        let entity = |w| candidates(&g, of(w)[0]).unwrap()[0].node;
        (of(7)[1], [entity(13), entity(17), entity(9)])
    };
    s.apply_graph_edit(MentionRepoint { mention, to: to[0] })
        .unwrap();
    (s, mention, to)
}

/// LI-15: "13" said of the Entity of 13. The sentence is kept and binds nothing, every slot stays readable, and the
/// same words bind as soon as the subject means someone else.
#[test]
fn a_sentence_never_binds_an_entity_to_itself() {
    use qlm_block::compose::edit_request::GraphEditRequest::MentionRepoint;
    use qlm_block::slots::{SlotView, SlotWriteError};
    let (mut s, mention, [own, other, nine]) = moved_subject();
    let end = model().end() as u32;
    let slots = |s: &Session, entity| {
        let g = s.document().graph();
        (0..4)
            .map(|class| {
                match SlotView::of(&g).binding_at(entity, class, u64::MAX) {
                    // no sentence has used this class yet
                    Err(SlotWriteError::Undeclared { .. }) => None,
                    b => b.unwrap().map(|b| (b.target, b.revision)),
                }
            })
            .collect::<Vec<_>>()
    };
    let before = [own, other, nine].map(|e| slots(&s, e));
    assert!(before[0].iter().flatten().any(|b| b.0 == nine));
    let asked = requests(&s).len();
    for w in [20, 13, end] {
        s.push(w).unwrap();
    }
    assert_eq!([own, other, nine].map(|e| slots(&s, e)), before);
    let said: Vec<_> = requests(&s).split_off(asked);
    assert!(!said.is_empty());
    assert!(said.iter().all(|r| r.effects.is_empty()), "{said:?}");
    assert!(said.iter().all(|r| r.self_bindings == [own]), "{said:?}");
    // saying again what the subject means is accepted and still binds nothing
    s.apply_graph_edit(MentionRepoint { mention, to: own })
        .unwrap();
    let again = requests(&s).split_off(asked);
    assert!(again.iter().all(|r| r.effects.is_empty()));
    assert!(again.iter().all(|r| r.self_bindings == [own, own]));
    assert_eq!(s.replay_difference().unwrap(), None);
    // the subject is someone else after all: the sentence binds, at its own revision
    s.apply_graph_edit(MentionRepoint { mention, to: other })
        .unwrap();
    let now = requests(&s);
    let r = now[asked..].iter().find(|r| r.holder == mention).unwrap();
    assert!(r.effect.is_some());
    assert!(slots(&s, other).contains(&Some((own, r.tick))));
    assert_eq!(s.replay_difference().unwrap(), None);
    // and back, twice: the binding is taken back each time and made again each time
    for _ in 0..2 {
        s.apply_graph_edit(MentionRepoint { mention, to: own })
            .unwrap();
        // the binding is gone: what other held before it is read again, or reported retired
        let g = s.document().graph();
        for (class, was) in before[1].iter().enumerate() {
            match SlotView::of(&g).binding_at(other, class as u32, u64::MAX) {
                Err(SlotWriteError::Retired { .. }) => {}
                Err(SlotWriteError::Undeclared { .. }) => assert_eq!(*was, None),
                b => assert_eq!(b.unwrap().map(|b| (b.target, b.revision)), *was),
            }
        }
        drop(g);
        assert_eq!(
            [own, nine].map(|e| slots(&s, e)),
            [before[0].clone(), before[2].clone()]
        );
        assert_eq!(s.replay_difference().unwrap(), None);
        s.apply_graph_edit(MentionRepoint { mention, to: other })
            .unwrap();
        assert!(slots(&s, other).contains(&Some((own, r.tick))));
        assert_eq!(s.replay_difference().unwrap(), None);
    }
}

/// LI-15: "19 13" said of the Entity of 13. The refused value does not take the valid one down with it.
#[test]
fn a_refused_self_binding_keeps_the_value_said_before_it() {
    use qlm_block::slots::SlotView;
    let (mut s, _, [own, ..]) = moved_subject();
    let asked = requests(&s).len();
    for w in [20, 19, 13, model().end() as u32] {
        s.push(w).unwrap();
    }
    let said = requests(&s).split_off(asked);
    let refused = said.iter().find(|r| !r.self_bindings.is_empty()).unwrap();
    let g = s.document().graph();
    let kept = SlotView::of(&g)
        .binding_at(own, refused.class, u64::MAX)
        .unwrap()
        .unwrap();
    assert_eq!(label(&g, kept.target), Some(19));
    assert_eq!(kept.revision, refused.tick);
    drop(g);
    assert_eq!(s.replay_difference().unwrap(), None);
}

/// LI-15, "19 13" said of the Entity of 13: the later value holds wherever it can, the earlier one only where the
/// later would be of itself. Each correction moves one binding, and undoing it restores what was read before.
#[test]
fn the_later_of_two_values_holds_wherever_it_is_not_the_holder() {
    use qlm_block::compose::edit_request::GraphEditRequest::MentionRepoint;
    use qlm_block::slots::SlotView;
    let start = || {
        let (mut s, subject, to) = moved_subject();
        let asked = requests(&s).len();
        for w in [20, 19, 13, model().end() as u32] {
            s.push(w).unwrap();
        }
        let said = requests(&s).split_off(asked);
        let later = said
            .iter()
            .find(|r| r.holder == subject && r.effect.is_none());
        let later = later.unwrap().clone();
        let earlier = said.iter().find(|r| Some(r.node) == later.alternative);
        let earlier = earlier.unwrap().clone();
        assert_eq!(earlier.alternative, Some(later.node));
        (s, to, earlier, later)
    };
    // the word a holder's slot reads at the sentence's own revision
    let read = |s: &Session, holder, class, tick| {
        let g = s.document().graph();
        let v = SlotView::of(&g).visibility_at(holder, class, u64::MAX);
        match v.unwrap() {
            qlm_block::slots::Visibility::Live(b) if b.revision == tick => label(&g, b.target),
            _ => None,
        }
    };
    let edit = |s: &mut Session, mention, to| {
        s.apply_graph_edit(MentionRepoint { mention, to }).unwrap();
        assert_eq!(s.replay_difference().unwrap(), None);
    };
    // the subject means someone else, a third, and itself again, twice over
    let (mut s, [own, other, nine], earlier, later) = start();
    let (third, nineteen) = {
        let g = s.document().graph();
        let first = |w| {
            g.token_nodes()
                .iter()
                .copied()
                .find(|&t| g.token(t) == Some(w))
        };
        let entity = |w| candidates(&g, first(w).unwrap()).unwrap()[0].node;
        (entity(7), entity(19))
    };
    let (class, tick) = (later.class, later.tick);
    let at = |s: &Session| [own, other, third].map(|h| read(s, h, class, tick));
    assert_eq!(at(&s), [Some(19), None, None]);
    for _ in 0..2 {
        edit(&mut s, later.holder, other);
        assert_eq!(at(&s), [None, Some(13), None]);
        edit(&mut s, later.holder, third);
        assert_eq!(at(&s), [None, None, Some(13)]);
        edit(&mut s, later.holder, own);
        assert_eq!(at(&s), [Some(19), None, None]);
    }
    // the later value means someone else, and then the holder again, twice over
    let (mut s, _, _, _) = start();
    // each time the later value yields it records why, and only then
    let refusals = |s: &Session| {
        let r = requests(s).into_iter().find(|r| r.node == later.node);
        r.unwrap().self_bindings
    };
    let mut seen = refusals(&s).len();
    for _ in 0..2 {
        edit(&mut s, later.target, other);
        assert_eq!(at(&s), [Some(17), None, None]);
        assert_eq!(
            refusals(&s).len(),
            seen,
            "a value that binds refuses nothing"
        );
        edit(&mut s, later.target, own);
        assert_eq!(at(&s), [Some(19), None, None]);
        let now = refusals(&s);
        assert_eq!((now.len(), now.last()), (seen + 1, Some(&own)));
        seen = now.len();
    }
    // both at once: the later value follows the subject, also back to where the earlier one was withdrawn
    edit(&mut s, later.holder, other);
    edit(&mut s, later.target, nine);
    assert_eq!(at(&s), [None, Some(9), None]);
    edit(&mut s, later.holder, own);
    assert_eq!(at(&s), [Some(9), None, None]);
    // the earlier value is corrected while it holds, and is what stands when it is needed
    let (mut s, _, _, _) = start();
    edit(&mut s, earlier.target, other);
    assert_eq!(at(&s), [Some(17), None, None]);
    edit(&mut s, later.holder, third);
    edit(&mut s, earlier.target, nineteen);
    edit(&mut s, later.holder, own);
    assert_eq!(at(&s), [Some(19), None, None]);
    // neither can hold: refused whole
    refused_whole(&mut s, (earlier.target, own), |e| {
        matches!(e, qlm_block::slots::SlotWriteError::SelfBinding)
    });
}

/// LI-15: an edit that would make a stored fact say an Entity has itself is refused, and nothing changes.
#[test]
fn an_edit_never_binds_an_entity_to_itself() {
    use qlm_block::slots::SlotWriteError;
    let (mut s, mention, [_, _, nine]) = moved_subject();
    refused_whole(&mut s, (mention, nine), |e| {
        matches!(e, SlotWriteError::SelfBinding)
    });
    assert_eq!(s.replay_difference().unwrap(), None);
}

/// DB-79: a push that makes room in a full slot pays for what it reads to choose the version that goes. A slot with
/// room for one more reads none of it, so the two differ by exactly those links, and so does the least allowance
/// that admits the push.
#[test]
fn a_push_pays_for_the_links_that_choose_a_version_to_retire() {
    let m = model();
    let end = m.end() as u32;
    let mut words = vec![20, 7, 13, 17, end];
    // a new value each time, so no sentence reads the version before it
    words.extend([9, 21, 3, 15].into_iter().flat_map(|w| [20, 7, w, end]));
    let composed = |max| {
        let mut cfg = slot_config(&m, IDENTITY);
        cfg.top.clear();
        cfg.spell = None;
        cfg.unk = None;
        cfg.stages.drain(..2);
        let StageConfig::Slots(stage) = &mut cfg.stages[0] else {
            unreachable!()
        };
        stage.rules.max_versions = max;
        let mut inputs = data(&m);
        inputs.numeric = None;
        inputs.words = None;
        inputs.char_ngram = None;
        inputs.exact = None;
        inputs.evidence_mask = None;
        Composition::new(cfg, inputs, m.v1()).unwrap()
    };
    let retired = |s: &Session| {
        let g = s.document().graph();
        let t = g.types.get("retired");
        (0..g.len())
            .filter(|&n| t.is_some_and(|t| g.attr(n, t).is_some()))
            .count()
    };
    let last = words.len() - 1;
    // the reads of the last push, and the smallest bound (one node per token) that admits it
    let measured = |max| {
        let c = composed(max);
        let start = |bound| {
            let mut s = c.session(m.clone(), Policy::Threshold, bound).unwrap();
            for &w in &words[..last] {
                s.push_unscored(w).unwrap();
            }
            let mut tight = s.allowance();
            tight.nodes_per_token = 1;
            s.with_allowance(tight)
        };
        let mut s = start(400);
        let (before, gone) = (s.step_costs().nodes_read_bound, retired(&s));
        s.push_unscored(words[last]).unwrap();
        let reads = s.step_costs().nodes_read_bound - before;
        assert!(s.replay_difference().unwrap().is_none());
        let made_room = retired(&s) - gone;
        let least = (words.len()..400)
            .find(|&b| start(b).push_unscored(words[last]).is_ok())
            .unwrap();
        // one short: refused, nothing changed, and the session goes on
        let mut s = start(least - 1);
        let (graph, costs) = (s.document().graph().clone(), s.step_costs());
        let e = s.push_unscored(words[last]).unwrap_err();
        assert!(e.contains("budget"), "{e}");
        assert!(!s.broken());
        assert_eq!(s.step_costs(), costs);
        let same = graph.first_difference(&s.document().graph(), &|_| false);
        assert_eq!(same, None);
        (reads, least as u64, made_room)
    };
    let full = measured(3);
    let spare = measured(8);
    assert_eq!((full.2, spare.2), (1, 0));
    assert!(full.0 > spare.0, "{full:?} {spare:?}");
    assert_eq!(full.0 - spare.0, full.1 - spare.1);
}

/// DB-79, for an edit: restating an observation in a full slot pays for choosing what goes.
#[test]
fn an_edit_pays_for_the_links_that_choose_a_version_to_retire() {
    use qlm_block::compose::edit_request::GraphEditRequest::MentionRepoint;
    let reads = |max| {
        let (mut s, mentions, to) = three_versions(max);
        let before = s.step_costs().nodes_read_bound;
        let mention = mentions[2];
        s.apply_graph_edit(MentionRepoint { mention, to: to[0] })
            .unwrap();
        assert_eq!(s.replay_difference().unwrap(), None);
        s.step_costs().nodes_read_bound - before
    };
    assert!(reads(3) > reads(8));
    // the least bound that admits the edit at one read per token, and one read less
    let edit = |bound| {
        let (s, mentions, to) = three_versions_within(3, bound);
        let (before, costs) = (s.document().graph().clone(), s.step_costs());
        let mut allowance = s.allowance();
        allowance.nodes_per_token = 1;
        let mut s = s.with_allowance(allowance);
        let mention = mentions[2];
        let done = s.apply_graph_edit(MentionRepoint { mention, to: to[0] });
        if done.is_err() {
            assert_eq!(s.step_costs(), costs);
            let same = before.first_difference(&s.document().graph(), &|_| false);
            assert_eq!(same, None);
        }
        done.map(|_| ()).map_err(|e| e.to_string())
    };
    let least = (30..200).find(|&b| edit(b).is_ok()).unwrap();
    assert!(least > 30);
    let short = edit(least - 1).unwrap_err();
    assert!(short.to_lowercase().contains("budget"), "{short}");
}
