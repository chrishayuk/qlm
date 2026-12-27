//! The ledger's account of the occurrence relation ([`Derived::Runs`]), which the graph keeps for the copy read:
//! written once for a position and found sufficient by everything that asks after, in the same session and after a
//! Token edit rebuilt it.
use super::*;
use qlm_block::compose::edit_request::GraphEditRequest;
use qlm_block::compose::{Derived, Use};

type Session = ComposedSession<Arc<Model>>;

fn runs(s: &Session) -> Use {
    s.derived().of(Derived::Runs)
}

fn bits(row: &[f64]) -> Vec<u64> {
    row.iter().map(|x| x.to_bits()).collect()
}

/// The first read of a position writes the relation for it; a second read and the push find it as it stands.
#[test]
fn the_relation_is_written_once_a_position_and_found_by_what_asks_after() {
    let m = model();
    let c = composition(&m, params(&m, 0.5));
    let mut s = session(&c, &m);
    for (i, (t, origin)) in pushes(&m).into_iter().enumerate() {
        let before = runs(&s);
        let first = bits(&s.next_log_probs().unwrap());
        let read = runs(&s);
        // nothing to project before the first Token
        let written = u64::from(i > 0);
        assert_eq!(read.built, before.built + written, "position {i}");
        if i > 0 {
            let key = read.held.unwrap();
            assert_eq!((key.pushed, key.edits), (i, 0));
        }
        assert_eq!(bits(&s.next_log_probs().unwrap()), first);
        let again = runs(&s);
        assert_eq!((again.built, again.held), (read.built, read.held));
        assert_eq!(again.reused, read.reused + written);
        s.push_from(t, origin).unwrap();
        let pushed = runs(&s);
        assert_eq!((pushed.built, pushed.held), (read.built, read.held));
        assert!(i == 0 || pushed.reused > again.reused, "the push asks too");
        assert_eq!((pushed.dropped, pushed.rebuilt), (0, 0));
    }
}

/// A Token edit rebuilds the session, and the relation with it: one rebuild, counted as that. The next read writes
/// the relation for its position under a key that names the edit, and is a cold session's read, which wrote the
/// relation as often.
#[test]
fn a_token_edit_rebuilds_the_relation_once_and_the_next_read_is_a_cold_sessions() {
    let m = model();
    let c = composition(&m, params(&m, 0.0));
    let run = |words: &[(u32, Mode)]| {
        let mut s = session(&c, &m);
        for &(t, mode) in words {
            s.next_log_probs().unwrap();
            s.push_unscored_from(t, mode).unwrap();
        }
        s
    };
    let words = pushes(&m);
    let mut edited = run(&words);
    let before = runs(&edited);
    // word 6 is no read's operand
    let (at, new) = (6, 22);
    let node = edited.document().graph().token_nodes()[at];
    edited
        .apply_graph_edit(GraphEditRequest::TokenSet { node, token: new })
        .unwrap();
    let after = runs(&edited);
    assert_eq!(
        (after.built, after.reused, after.dropped, after.held),
        (before.built, before.reused, before.dropped, before.held)
    );
    assert_eq!(after.rebuilt, before.rebuilt + 1);
    let warm = bits(&edited.next_log_probs().unwrap());
    let read = runs(&edited);
    assert_eq!(read.built, before.built + 1);
    let key = read.held.unwrap();
    assert_eq!((key.pushed, key.edits), (words.len(), 1));

    let mut other = words.clone();
    other[at].0 = new;
    let mut cold = run(&other);
    assert_eq!(bits(&cold.next_log_probs().unwrap()), warm);
    let fresh = runs(&cold);
    assert_eq!((fresh.built, fresh.rebuilt), (read.built, 0));
    assert_eq!(fresh.held.unwrap().steps, key.steps);
}
