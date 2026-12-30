//! Tests of [`super`].
use super::*;

/// "0 1 END 2": the open sentence's node past them.
fn graph() -> (Graph, TokenBounds) {
    let mut g = Graph::new();
    for tok in [0, 1, 3, 2] {
        g.add(tok);
    }
    let bounds = TokenBounds {
        end: 3,
        spelled: None,
        open_from: 3,
    };
    (g, bounds)
}

#[test]
fn a_token_edit_is_checked_without_writing() {
    let (g, bounds) = graph();
    assert_eq!(token_set_checked(&g, bounds, 0, 1), Ok(0));
    assert_eq!(g.token(0), Some(0), "the check writes nothing");
}

#[test]
fn a_token_edit_refuses_end_the_open_sentence_and_non_tokens() {
    let (g, bounds) = graph();
    assert_eq!(
        token_set_checked(&g, bounds, 0, 3),
        Err(GraphEditError::End)
    );
    assert_eq!(
        token_set_checked(&g, bounds, 2, 1),
        Err(GraphEditError::End)
    );
    assert_eq!(
        token_set_checked(&g, bounds, 3, 1),
        Err(GraphEditError::OpenSentence { node: 3 })
    );
    assert_eq!(
        token_set_checked(&g, bounds, 0, 9),
        Err(GraphEditError::OutsideVocabulary { token: 9 })
    );
    assert_eq!(
        token_set_checked(&g, bounds, 9, 1),
        Err(GraphEditError::NotAToken(9))
    );
}

/// A mention edit naming a node of the graph with no logical key is refused before anything is written; a node
/// not on the graph is left to the edit's own refusal; slot edits name no node.
#[test]
fn an_unkeyed_node_is_refused_before_the_edit() {
    use super::super::reconstruct::KeyMap;
    let keys = KeyMap::default();
    let value = qlm_alu::Value::int(1);
    let mention = |mention| GraphEditRequest::MentionValue {
        mention,
        value: value.clone(),
    };
    assert_eq!(
        keyed(|n| keys.key(n).is_some(), &mention(0), 1),
        Err(GraphEditError::Unkeyed { node: 0 })
    );
    assert_eq!(keyed(|n| keys.key(n).is_some(), &mention(5), 1), Ok(()));
    let repoint = GraphEditRequest::MentionRepoint { mention: 3, to: 0 };
    assert_eq!(
        keyed(|n| keys.key(n).is_some(), &repoint, 2),
        Err(GraphEditError::Unkeyed { node: 0 })
    );
    let slot = GraphEditRequest::SlotClear { key: 0, class: 0 };
    assert_eq!(keyed(|n| keys.key(n).is_some(), &slot, 9), Ok(()));
}
