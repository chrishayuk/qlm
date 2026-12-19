//! Identity sets at mention time (C3, S2a), through a composed session on ordinary text, asserted on node ids:
//! - every key and value Token of a slot transition has one identity set, of one candidate, an Entity carrying the
//!   Token's word; an Entity is `Introduced` at its word's first mention and read as `Lexical` after;
//! - every Entity the memory holds is some mention's referent (none is found by its word alone);
//! - the stage's identity policy is declared data: refused when absent or invalid, and part of the operator's id;
//! - more candidates than the policy allows is a typed refusal of the write, never a pick.
use super::*;
use qlm_block::cycle::identity::{candidates, IdentityReason};
use qlm_block::cycle::ENTITY_WORD;
use qlm_wgraph::NodeKind;

type Session = ComposedSession<Arc<Model>>;

fn pushed(c: &Composition, m: &Arc<Model>, words: &[u32]) -> Session {
    let mut s = c
        .session_with(m.clone(), Policy::Threshold, 200, Some(Box::new(Flat)))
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

fn label(g: &qlm_wgraph::Graph, n: usize) -> Option<i64> {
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
    let prov = qlm_wgraph::Provenance {
        mode: qlm_wgraph::Mode::Supplied,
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
