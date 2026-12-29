use super::{ReadKind, ReconstructError, Step, Transition};
use crate::state::Mode;

#[test]
fn equal_length_replay_rejects_kind_origin_and_anchor_changes() {
    let push = |id, origin, token| Transition::Push { id, origin, token };
    let expected = push(2, Some(Mode::Observed), Some(1));
    let read = Transition::Read(ReadKind::Next);
    let refused = |before: &Transition, after: &Transition| {
        assert!(matches!(Step::Committed(before).check_alignment(3, after),
            Err(ReconstructError::Replay {at:3, message}) if message.contains("kind or anchor")));
    };
    refused(&expected, &read);
    refused(&read, &Transition::Read(ReadKind::Base));
    refused(&expected, &push(2, None, Some(1)));
    refused(&expected, &push(2, Some(Mode::Observed), Some(0)));
    refused(&expected, &push(2, Some(Mode::Observed), None));
    Step::Committed(&expected)
        .check_alignment(3, &push(4, Some(Mode::Observed), Some(1)))
        .unwrap();
}
