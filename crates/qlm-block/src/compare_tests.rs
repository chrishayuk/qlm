//! The status of a question against a slot memory written by the engine's own transition.
use super::*;
use crate::cycle::apply_writes;
use crate::slots::{SlotConfig, SlotWriteError};
use crate::state::{Graph, StateBudgets};

/// One Entity per word, created at its first mention.
const IDENTITY: crate::compose::IdentityPolicy = crate::compose::IdentityPolicy {
    lexical: 1.0,
    introduced: 1.0,
    introduced_beside: 0.0,
    max_candidates: 1,
    max_assignments: 1,
};
const MAX_VERSIONS: u32 = 4;

fn config() -> SlotConfig {
    SlotConfig {
        slot_of: vec![0, 1, 0, 0, 1],
        value: vec![false, false, true, true, true],
        addressable: vec![false; 5],
        recency: 0.0,
        rho: 0.0,
        carry: false,
        consume: false,
    }
}

/// Writes one transition at clock tick `t`, as a session does.
fn commit(g: &mut Graph, subject: u32, span: &[u32], cfg: &SlotConfig, t: u64) {
    let writes = SlotView::of(g)
        .transition(subject, span, cfg, t, (MAX_VERSIONS, &IDENTITY))
        .unwrap();
    apply_writes(g, None, &writes).unwrap();
}

#[test]
fn a_question_is_compared_with_the_values_of_the_entity_it_names() {
    let emb = vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.1, 0.9, 0.2, 0.0, 1.0];
    let cmp = Comparison::new(emb, 2, true, vec![true; 5], 0.8).unwrap();
    let cfg = config();
    let mut g = Graph::new();
    g.set_state_budgets(StateBudgets {
        max_nodes: 64,
        max_edges: 16,
        max_dense_values: 0,
    });
    crate::slots::versions::declare_relations(&mut g, &[cfg.declared()]);
    commit(&mut g, 0, &[2], &cfg, 1);
    let one = g.clone();
    // The first holder supplies the answer. A later holder still has
    // to be valid, even when none of its values would be selected.
    commit(&mut g, 1, &[4], &cfg, 2);
    let status = |g: &Graph, q: &[u32]| cmp.status_words(q.iter().copied(), &SlotView::of(g));
    assert_eq!(status(&g, &[0, 2, 1]), Ok(Some(QuestionStatus::Match)));
    let late = SlotView::of(&g).referent(4).unwrap().unwrap();
    let word = g.types.get(crate::cycle::ENTITY_WORD).unwrap();
    g.set_attr(late, word, qlm_alu::Value::Bool(true)).unwrap();
    assert_eq!(status(&g, &[0, 2]), Ok(Some(QuestionStatus::Match)));
    assert_eq!(status(&g, &[0, 2, 1]), Err(SlotWriteError::NotEntity(late)));
    assert_eq!(status(&one, &[0, 2]), Ok(Some(QuestionStatus::Match)));
    assert_eq!(status(&one, &[0, 3]), Ok(Some(QuestionStatus::Mismatch)));
    assert_eq!(status(&one, &[0, 1]), Ok(Some(QuestionStatus::Unknown)));
    assert_eq!(status(&one, &[1, 2]), Ok(None));
}
