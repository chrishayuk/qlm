use super::derived::{Derived, Key, Ledger};
use super::*;
use crate::compose::{ComposeConfig, ComposeData, Composition};
use crate::{bench_data, Policy};
use qlm_program::capability::Id;

fn key(pushed: usize) -> Key {
    Key::of([Id::from_bytes([7; 32])].into_iter(), pushed, 0)
}

#[test]
fn a_key_names_its_steps_in_their_order_and_the_state_it_read() {
    let (a, b) = (Id::from_bytes([1; 32]), Id::from_bytes([2; 32]));
    let of = |ids: &[Id], pushed, edits| Key::of(ids.iter().copied(), pushed, edits);
    assert_eq!(of(&[a, b], 3, 1), of(&[a, b], 3, 1));
    assert_ne!(of(&[a, b], 3, 1).steps, of(&[b, a], 3, 1).steps);
    assert_ne!(of(&[a], 3, 1).steps, of(&[a, b], 3, 1).steps);
    assert_ne!(of(&[a, b], 3, 1), of(&[a, b], 4, 1));
    assert_ne!(of(&[a, b], 3, 1), of(&[a, b], 3, 2));
}

#[test]
fn a_drop_counts_only_a_result_that_was_kept() {
    let mut l = Ledger::default();
    l.dropped(Derived::Stack);
    assert_eq!(l, Ledger::default());
    l.built(Derived::Stack, key(1));
    l.reused(Derived::Stack);
    l.dropped(Derived::Stack);
    l.dropped(Derived::Stack);
    let u = l.of(Derived::Stack);
    assert_eq!((u.built, u.reused, u.dropped, u.held), (1, 1, 1, None));
    assert_eq!(l.of(Derived::Extended), Default::default());
}

#[test]
fn a_reconstruction_drops_builds_or_rebuilds_by_what_it_keeps() {
    let mut live = Ledger::default();
    live.built(Derived::Stack, key(1));
    live.built(Derived::Extended, key(1));
    // the reconstruction keeps the stack under the same key, and the open vocabulary's under another
    let mut side = Ledger::default();
    side.built(Derived::Stack, key(1));
    side.built(Derived::Extended, key(2));
    let after = live.carried_onto(&side);
    let (stack, extended) = (after.of(Derived::Stack), after.of(Derived::Extended));
    assert_eq!((stack.built, stack.dropped, stack.rebuilt), (1, 0, 1));
    assert_eq!(stack.held, Some(key(1)));
    assert_eq!(
        (extended.built, extended.dropped, extended.rebuilt),
        (2, 1, 0)
    );
    assert_eq!(extended.held, Some(key(2)));
    // and one that keeps nothing drops both
    let none = live.carried_onto(&Ledger::default());
    for kind in Derived::ALL {
        let u = none.of(kind);
        assert_eq!((u.built, u.dropped, u.rebuilt, u.held), (1, 1, 0, None));
    }
    // nothing kept on either side: nothing counted
    assert_eq!(
        Ledger::default().carried_onto(&Ledger::default()),
        Ledger::default()
    );
}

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

/// A request that fails after writing is rolled back by a reconstruction. The ledger says what the session keeps
/// afterwards, and the next read is the read before the request, bit for bit.
#[test]
fn a_rolled_back_request_leaves_the_ledger_true_to_what_is_kept() {
    let mut s = session();
    let before = s.next_log_probs().unwrap();
    let kept = s.derived().of(Derived::Stack);
    assert_eq!((kept.built, kept.reused, kept.dropped), (1, 0, 0));
    let costs = s.step_costs();
    let result: Result<(), &str> = s.transition(|s| {
        let mut g = s.doc.graph_mut();
        let token = g.token_nodes()[0];
        let ty = g.declare_dense("test.observer", 1).unwrap();
        g.set_dense(token, ty, &[1.0]).unwrap();
        Err("refused after a write")
    });
    assert_eq!(result, Err("refused after a write"));
    assert_eq!(s.step_costs(), costs);
    // the session is the reconstruction now: its stack was made again there, from the same key
    let after = s.derived().of(Derived::Stack);
    assert!(s.cache.is_some());
    assert_eq!(after.held, kept.held);
    assert_eq!(
        (after.built, after.reused, after.dropped, after.rebuilt),
        (1, 0, 0, 1)
    );
    let again = s.next_log_probs().unwrap();
    let bits = |row: &[f64]| row.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&again), bits(&before));
    let last = s.derived().of(Derived::Stack);
    assert_eq!((last.built, last.reused, last.rebuilt), (1, 1, 1));
}
