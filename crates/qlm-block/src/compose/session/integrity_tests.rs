use super::*;
use crate::compose::{reconstruct::ReconstructError, ComposeConfig, ComposeData, Composition};
use crate::{bench_data, Policy};

fn session() -> ComposedSession<Arc<Model>> {
    let model = Arc::new(bench_data::model(bench_data::Sizes::SMALL, false, 21));
    let config = ComposeConfig {
        stages: vec![],
        spell: None,
        numeric: None,
        end: model.end() as u32,
        unk: None,
    };
    let c = Composition::new(config, ComposeData::default(), model.v1()).unwrap();
    let mut s = c.session(model, Policy::Threshold, 50).unwrap();
    s.push_unscored(1).unwrap();
    s
}

#[test]
fn missing_word_start_cannot_shift_the_next_push() {
    let mut s = session();
    // Fault fixture for a previously productive WordStart which now writes no nodes.
    let start = s.transition_start();
    s.commit(
        Transition::Read(ReadKind::WordStart { refused: false }),
        start,
    );
    s.push_unscored(2).unwrap();
    let log = s.log.clone();
    assert!(matches!(
        s.replay(None),
        Err(ReconstructError::Replay { at: 1, .. })
    ));
    assert_eq!(s.log, log);
}

#[test]
fn failed_row_only_transition_restores_the_type_table() {
    let mut s = session();
    let before = s.log.clone();
    let prior = crate::compose::StepCosts {
        applications: 5,
        work: 12,
        nodes_read_bound: 13,
        held_bound_peak: 6,
    };
    s.record_costs(prior);
    let result: Result<(), &str> = s.transition(|s| {
        let mut paid = s.step_costs();
        assert!(paid.reserve(
            s.position_limits(0, 1).unwrap(),
            crate::cycle::Physical {
                nodes_read: 7,
                held: 9
            }
        ));
        paid.applications += 1;
        paid.work += 3;
        s.record_costs(paid);
        let mut g = s.doc.graph_mut();
        let token = g.token_nodes()[0];
        let ty = g.declare_dense("test.observer", 1).unwrap();
        g.set_dense(token, ty, &[1.0]).unwrap();
        Err("observer failed")
    });
    assert_eq!(result, Err("observer failed"));
    assert_eq!(s.step_costs(), prior);
    assert!(s.doc.graph().types.get("test.observer").is_none());
    assert_eq!(s.log, before);
    assert_eq!(s.replay_difference().unwrap(), None);
    assert_eq!(
        s.next_log_probs().unwrap(),
        session().next_log_probs().unwrap()
    );
}

#[test]
fn missing_observer_output_never_commits_a_read() {
    let mut s = session();
    let before = s.log.clone();
    assert!(s.occurrence_input().is_err());
    assert_eq!(s.log, before);
    assert!(s.exact_inputs().is_err());
    assert_eq!(s.log, before);
    assert_eq!(s.replay_difference().unwrap(), None);
}

#[test]
fn failed_edits_to_existing_token_restore_the_committed_prefix() {
    for kind in ["edge", "attribute"] {
        let mut s = session();
        let before = s.log.clone();
        let result: Result<(), &str> = s.transition(|s| {
            let mut g = s.doc.graph_mut();
            let n = g.token_nodes()[0];
            let ty = 0;
            match kind {
                "edge" => g.add_edge(n, ty, n, 1.0).unwrap(),
                _ => g.set_attr(n, ty, qlm_alu::Value::int(55)).unwrap(),
            }
            Err("refuse after write")
        });
        assert_eq!(result, Err("refuse after write"));
        assert_eq!(s.log, before);
        assert_eq!(s.replay_difference().unwrap(), None, "{kind}");
        assert_eq!(
            s.next_log_probs().unwrap(),
            session().next_log_probs().unwrap()
        );
    }
}

#[test]
fn failed_value_change_restores_the_actual_prediction() {
    fn change(s: &mut ComposedSession<Arc<Model>>) {
        let mut g = s.doc.graph_mut();
        let node = g.token_nodes()[0];
        let ty = g.types.get(crate::token_graph::VALUE).unwrap();
        let row = g.dense(node, ty).unwrap();
        let altered: Vec<_> = row.iter().map(|x| -x).collect();
        g.set_dense(node, ty, &altered).unwrap();
    }
    // The current position is cached. Advance once so the next query
    // reads the changed value from its earlier Token through attention.
    let predict = |s: &mut ComposedSession<Arc<Model>>| {
        s.push_unscored(2).unwrap();
        s.next_log_probs()
            .unwrap()
            .into_iter()
            .map(f64::to_bits)
            .collect::<Vec<_>>()
    };
    let expected = predict(&mut session());
    let mut control = session();
    change(&mut control);
    assert_ne!(predict(&mut control), expected);

    let mut s = session();
    let before = s.log.clone();
    let result: Result<(), &str> = s.transition(|s| {
        change(s);
        Err("refusal after changing a live row")
    });
    assert!(result.is_err());
    assert_eq!(s.log, before);
    assert_eq!(s.replay_difference().unwrap(), None);
    assert_eq!(predict(&mut s), expected);
}

#[test]
fn changed_push_anchor_refuses_before_history_adoption() {
    let mut s = session();
    s.push_unscored(2).unwrap();
    let original = s.log.clone();
    let epoch = s.epoch();
    let Transition::Push { token, .. } = &mut s.log[1].transition else {
        panic!("expected a push")
    };
    *token = Some(0);
    let faulty = s.log.clone();
    assert!(
        matches!(s.replay(None), Err(ReconstructError::Replay { at:1, message }) if message.contains("kind or anchor"))
    );
    assert_eq!(s.log, faulty);
    assert_eq!(s.epoch(), epoch);
    s.log = original;
    assert_eq!(s.replay_difference().unwrap(), None);
}

fn allow_forms(s: &mut ComposedSession<Arc<Model>>, max: usize) {
    let recipe = std::rc::Rc::get_mut(&mut s.recipe).expect("the session's own recipe");
    recipe.form_limits.max_forms = max;
}

#[test]
fn a_spent_form_limit_refuses_the_word_and_the_session_goes_on() {
    use crate::state::NodeKind;
    let mut s = session();
    assert_eq!(s.document().graph().nodes_of(NodeKind::Form).len(), 1);
    // a session's own limit always has room for its tokens, so only a planted one can be spent
    allow_forms(&mut s, 1);
    let before = s.document().graph().clone();
    let e = s.push_unscored(2).unwrap_err();
    assert!(e.contains("more than 1 lexical forms"), "{e}");
    let same = before.first_difference(&s.document().graph(), &|_| false);
    assert_eq!(same, None, "the refused word left nothing");
    s.push_unscored(1).unwrap();
    assert_eq!(s.document().graph().nodes_of(NodeKind::Form).len(), 1);
}

/// An edit builds the document again with the new word, and then keeps the form of the word it replaced. Without room
/// for that one, the edit is refused whole.
#[test]
fn an_edit_whose_replaced_form_finds_no_room_changes_nothing() {
    use crate::{compose::edit_request::GraphEditRequest, state::NodeKind};
    let mut s = session();
    let end = s.recipe.model.end() as u32;
    s.push_unscored(end).unwrap();
    let before = s.document().graph().clone();
    let forms = before.nodes_of(NodeKind::Form).len();
    allow_forms(&mut s, forms);
    let node = before.token_nodes()[0];
    let edit = GraphEditRequest::TokenSet { node, token: 2 };
    let e = s.apply_graph_edit(edit.at(s.epoch())).unwrap_err();
    let said = format!("more than {forms} lexical forms");
    assert!(e.to_string().contains(&said), "{e}");
    let same = before.first_difference(&s.document().graph(), &|_| false);
    assert_eq!(same, None);
    s.push_unscored(1).unwrap();
}
