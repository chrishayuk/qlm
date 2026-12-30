//! A replay repeats what a read leaves on the graph and does not compute its distribution. Random histories on a
//! composition with an exact memory, slots, an open vocabulary, a numeric read and a copy read.
use super::*;
use qlm_block::compose::edit_request::GraphEditRequest;
#[path = "../common/histories.rs"]
mod histories;
use histories::{Check, Plan};

type Session = ComposedSession<Arc<Model>>;

/// Few enough that some histories fill the session.
const ROOM: usize = 32;

/// Its scores depend on how many reads it has begun, so a replay that makes them in another order differs.
struct Counting(usize);
impl ReadPolicy for Counting {
    fn initial(&self) -> Box<dyn ReadPolicy> {
        Box::new(Counting(0))
    }
    fn begin(&mut self, _: &str) -> Result<(), String> {
        self.0 += 1;
        Ok(())
    }
}
impl DerivationPolicy for Counting {
    fn identity(&self) -> qlm_block::PolicyIdentity {
        qlm_block::PolicyIdentity::Caller
    }
    fn score(
        &mut self,
        _: &QuantityState,
        _: &[Derivation],
        new: Range<usize>,
    ) -> Result<Vec<f64>, qlm_block::PolicyError> {
        Ok(new.map(|i| -((i * self.0 % 5) as f64)).collect())
    }
}

#[test]
fn an_edited_session_equals_a_new_one_given_the_edited_words() {
    let m = model();
    let c = composition(&m, params(&m, 0.0));
    let end = m.end() as u32;
    let new = || {
        let policy = Some(Box::new(Counting(0)) as _);
        (c.session_with(m.clone(), Policy::Threshold, ROOM, policy)).unwrap()
    };
    let plan = Plan {
        histories: 16,
        requests: 60,
        pushed: vec![10, 11, 12, 13, 14, 20, 5, 7, 22, UNK, end, end, end, end],
        written: vec![5, 7, 20, 22],
        end,
        unknown: Some(UNK),
        row: "block.x",
    };
    let seen = Check { plan, new: &new }.run();
    // the histories hold what the comparison is about
    assert!(seen.word_edits > 16 && seen.spelled > 0, "{seen:?}");
    assert!(
        seen.refused > 0 && seen.evidence > 0 && seen.unaffordable > 0,
        "{seen:?}"
    );
}
