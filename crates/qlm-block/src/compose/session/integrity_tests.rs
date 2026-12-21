use super::*;
use crate::compose::{reconstruct::ReconstructError, ComposeConfig, ComposeData, Composition};
use crate::{bench_data, Policy};

fn session() -> ComposedSession<Arc<Model>> {
    let model = Arc::new(bench_data::model(bench_data::Sizes::SMALL, false, 21));
    let config = ComposeConfig {
        stages: vec![],
        spell: None,
        top: vec![],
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
    let result: Result<(), &str> = s.transition(|s| {
        let mut g = s.doc.graph_mut();
        let token = g.token_nodes()[0];
        let ty = g.declare_dense("test.observer", 1).unwrap();
        g.set_dense(token, ty, &[1.0]).unwrap();
        Err("observer failed")
    });
    assert_eq!(result, Err("observer failed"));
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
    for kind in ["features", "edge", "attribute"] {
        let mut s = session();
        let before = s.log.clone();
        let result: Result<(), &str> = s.transition(|s| {
            let mut g = s.doc.graph_mut();
            let n = g.token_nodes()[0];
            let ty = 0;
            match kind {
                "features" => g.write(n, ty, &[(88, 1.0)].into_iter().collect()).unwrap(),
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
