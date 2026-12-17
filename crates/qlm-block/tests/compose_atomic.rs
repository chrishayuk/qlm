//! A composed session's push is atomic: an id the base story session would refuse (an open region on the
//! document graph, a spent budget) is refused before any stage, the open vocabulary, the word or the count
//! changes; so is an id without its origin under an admission policy. And a document on the graph's Token nodes accepts exactly one new Token node per push.

mod common;

use qlm_block::bench_data;
use qlm_block::compose::*;
use qlm_block::spell::SpellParams;
use qlm_block::*;
use qlm_wgraph::StateBudgets;
use std::sync::Arc;

fn model() -> Arc<Model> {
    Arc::new(bench_data::model(bench_data::Sizes::SMALL, false, 21))
}

fn ngram() -> CharNgram {
    let words: Vec<(Vec<u16>, f64)> = ["ab", "abc", "ba", "cab", "bb"]
        .iter()
        .map(|w| (w.bytes().map(|b| (b - b'a') as u16).collect(), 1.0))
        .collect();
    CharNgram::count(&words, 3, 5).unwrap()
}

fn spelled(m: &Model) -> Composition {
    let cfg = ComposeConfig {
        end: m.end() as u32,
        unk: 3,
        stages: vec![],
        spell: Some(SpellStageConfig {
            symbols: vec!['a', 'b', 'c', '?'],
            fallback: 3,
            params: SpellParams {
                lam: 0.9,
                half: 1e9,
                beta: 5.0,
                max_len: 6,
            },
            max_words: None,
        }),
        top: vec![],
    };
    let data = ComposeData {
        char_ngram: Some(Arc::new(ngram())),
        ..Default::default()
    };
    Composition::new(cfg, data, m.v1()).unwrap()
}

const REGION: StateBudgets = StateBudgets {
    max_nodes: 4,
    max_edges: 4,
    max_dense_values: 0,
};

/// (ids pushed, document tokens, base tokens, words, spelling)
fn state<M: std::ops::Deref<Target = Model> + Clone>(
    s: &ComposedSession<M>,
) -> (usize, usize, usize, usize, bool) {
    (
        s.pushed(),
        s.document().len(),
        s.base().state().tokens(),
        s.words().len(),
        s.spelling(),
    )
}

#[test]
fn a_push_the_base_refuses_changes_nothing() {
    let m = model();
    let cfg = ComposeConfig {
        stages: vec![],
        spell: None,
        top: vec![],
        end: m.end() as u32,
        unk: 3,
    };
    let c = Composition::new(cfg, ComposeData::default(), m.v1()).unwrap();
    let mut s = c.session(m.clone(), Policy::Threshold, 50).unwrap();
    s.push_unscored(1).unwrap();
    let before = state(&s);
    let lp = s.next_log_probs().unwrap();
    let region = s.document().graph_mut().open_region(REGION).unwrap();
    let e = s.push_unscored(2).unwrap_err();
    assert!(e.contains("region"), "{e}");
    assert_eq!(state(&s), before);
    // the scored push is refused the same way
    assert!(s.push(2).is_err());
    assert_eq!(state(&s), before);
    s.document().graph_mut().discard_region(&region).unwrap();
    assert_eq!(s.next_log_probs().unwrap(), lp);
    s.push_unscored(2).unwrap();
    assert_eq!(s.pushed(), 2);
    assert_eq!(s.pushed(), s.document().len());
}

#[test]
fn a_spelled_word_the_base_refuses_keeps_its_spelling() {
    let m = model();
    let c = spelled(&m);
    let v = c.vocab().unwrap().clone();
    let mut s = c.session(m.clone(), Policy::Threshold, 50).unwrap();
    s.push_unscored(5).unwrap();
    s.push_unscored(v.spell_id()).unwrap();
    s.push_unscored(v.first_char_id()).unwrap();
    let before = state(&s);
    let lp = s.next_log_probs().unwrap();
    let region = s.document().graph_mut().open_region(REGION).unwrap();
    // characters do not reach the base; the end of the word does, and is refused whole
    assert!(s.push_unscored(v.eow_id()).is_err());
    assert_eq!(state(&s), before);
    assert!(s.spelling());
    s.document().graph_mut().discard_region(&region).unwrap();
    assert_eq!(s.next_log_probs().unwrap(), lp);
    s.push_unscored(v.eow_id()).unwrap();
    assert!(!s.spelling());
    assert_eq!(s.base().state().tokens(), 2);
    assert_eq!(s.pushed(), 4);
}

#[test]
fn a_document_on_token_nodes_accepts_one_new_node_per_push() {
    let sg = qlm_wgraph::shared_graph(StateBudgets {
        max_nodes: 10,
        max_edges: 4,
        max_dense_values: 0,
    });
    sg.borrow_mut().add(5);
    // the node already there is the document's: a push finds no new one
    let mut d = Document::with_token_nodes(sg.clone());
    assert_eq!(d.len(), 1);
    let e = d.push(5).unwrap_err();
    assert!(e.contains("one new Token node"), "{e}");
    sg.borrow_mut().add(5);
    d.push(5).unwrap();
    // the same node twice is refused, nothing changed
    assert!(d.push(5).is_err());
    assert_eq!(d.len(), 2);
    // two new nodes at once are refused too
    sg.borrow_mut().add(6);
    sg.borrow_mut().add(7);
    assert!(d.push(7).is_err());
}

fn c_free(m: &Arc<Model>) -> ComposedSession<Arc<Model>> {
    (spelled(m).session(m.clone(), Policy::Threshold, 50)).unwrap()
}

/// A composed session under an admission policy is its base story session under it: the origins
/// reach the base, a spelled word is observed only if all its ids were, and an id without an
/// origin changes nothing, inside a word too.
#[test]
fn admission_and_origins_reach_the_base_session() {
    use qlm_wgraph::{Admission, Admit, Mode};
    use Mode::{Observed, Statistical};
    // with a story memory, so that what is admitted changes what is predicted
    let mut m = bench_data::model(bench_data::Sizes::SMALL, false, 21);
    m.story = Some(common::memory(m.v1(), common::PARAMS, 7));
    let m = Arc::new(m);
    let end = m.end() as u32;
    let mut free = c_free(&m);
    let mut differs = false;
    let c = spelled(&m);
    let v = c.vocab().unwrap().clone();
    let (a, eow) = (v.first_char_id(), v.eow_id());
    let prompt = Admission::new(vec![(Observed, Admit::All)]).unwrap();
    let policy = StoryAdmission {
        story_read: Some(prompt.clone()),
        memory: Some(prompt),
    };
    let mut s = (c.session(m.clone(), Policy::Threshold, 50).unwrap())
        .with_admission(policy.clone())
        .unwrap();
    let mut base = StorySession::new(m.clone(), Policy::Threshold, StoryLimits { max_tokens: 50 })
        .unwrap()
        .with_admission(policy);
    let ids = [
        (1, Observed, Some((1, Observed))),
        (end, Observed, Some((end, Observed))),
        // a word given but for one sampled character
        (v.spell_id(), Observed, None),
        (a, Statistical, None),
        (a, Observed, None),
        (eow, Observed, Some((v.unk, Statistical))),
        (end, Observed, Some((end, Observed))),
        (v.spell_id(), Observed, None),
        (a, Observed, None),
        (eow, Observed, Some((v.unk, Observed))),
        (end, Observed, Some((end, Observed))),
        (2, Statistical, Some((2, Statistical))),
    ];
    for (id, origin, to_base) in ids {
        free.push_unscored(id).unwrap();
        let before = (state(&s), s.next_log_probs().unwrap());
        assert!(s.push(id).is_err() && s.push_unscored(id).is_err());
        assert_eq!((state(&s), s.next_log_probs().unwrap()), before);
        assert_eq!(s.push_from(id, origin).unwrap(), before.1[id as usize]);
        if let Some((t, o)) = to_base {
            base.push_unscored_from(t as usize, o).unwrap();
            assert_eq!(s.base().memory_state(), base.memory_state());
            assert_eq!(s.base_log_probs().unwrap(), base.next_log_probs());
            differs |= s.base_log_probs().unwrap() != free.base_log_probs().unwrap();
        }
    }
    assert!(differs, "the policy changes a prediction (not vacuous)");
    let seen = s.base().memory_state().story_words().to_vec();
    assert_eq!(
        seen,
        vec![1, v.unk as usize],
        "the sentence with a sampled word is not admitted"
    );
    assert_eq!(s.base().memory_state().sentences(), 2);
}

/// A step whose settlement fails after the word is on the graph (it names a node that is not there), or panics,
/// at one token of the document, and whose read fails at another.
struct Faulty {
    push_at: usize,
    read_at: usize,
    panics: bool,
}

impl qlm_block::cycle::Operator for Faulty {
    fn content(&self) -> qlm_program::capability::Id {
        qlm_program::template::ContentHasher::new("test/faulty").finish()
    }
    fn apply(
        &self,
        g: &qlm_wgraph::Graph,
        _: usize,
        _: usize,
        row: &[f64],
    ) -> Result<qlm_block::cycle::Output, String> {
        match g.token_nodes().len() == self.read_at {
            true if self.panics => panic!("the read panicked"),
            true => Err("the read failed".into()),
            false => Ok(qlm_block::cycle::Output {
                row: row.to_vec(),
                work: 0,
                counted: Default::default(),
            }),
        }
    }
    fn work(&self) -> u64 {
        1
    }
    fn physical(&self, _: &qlm_wgraph::Graph) -> qlm_block::cycle::Physical {
        Default::default()
    }
    fn settle(
        &self,
        g: &qlm_wgraph::Graph,
        _: usize,
        _: u32,
    ) -> Result<Option<qlm_block::cycle::Settlement>, String> {
        // the word is not on the graph yet: it will be Token number `len + 1`
        if g.token_nodes().len() + 1 != self.push_at {
            return Ok(None);
        }
        assert!(!self.panics, "the step panicked");
        use qlm_block::cycle::{GraphWrite, Place};
        Ok(Some(qlm_block::cycle::Settlement {
            rows: Vec::new(),
            writes: vec![GraphWrite::Edge {
                from: Place::Token,
                relation: "test.fault".into(),
                to: Place::Node(usize::MAX),
                weight: 1.0,
                replace: false,
            }],
        }))
    }
    fn token_room(&self) -> (usize, usize) {
        (0, 1)
    }
}

fn faulty(push_at: usize, read_at: usize, panics: bool) -> ComposedSession<Arc<Model>> {
    let m = model();
    let op = Faulty {
        push_at,
        read_at,
        panics,
    };
    let step = qlm_block::compose::PlacedStep {
        rows: false,
        reads: Vec::new(),
        name: "faulty".into(),
        from: "prediction/faulty/below".into(),
        to: "prediction/faulty".into(),
        op: qlm_block::compose::StepOperator::Other(Arc::new(op)),
    };
    let config = ComposeConfig {
        end: m.end() as u32,
        unk: 0,
        stages: vec![],
        spell: None,
        top: vec![],
    };
    let data = ComposeData {
        order: order_of(0, [(Some(0), step)]).unwrap(),
        ..Default::default()
    };
    let c = Composition::new(config, data, m.v1()).unwrap();
    c.session_with(m, Policy::Threshold, 16, None).unwrap()
}

/// A push that fails after it began to write is rolled back to the session's committed transitions (replayed): it
/// is refused with nothing changed, and the session goes on, as after a refusal by the checks.
#[test]
fn a_push_that_fails_part_way_is_rolled_back() {
    let never = usize::MAX;
    let mut s = faulty(3, never, false);
    s.push(4).unwrap();
    s.push_unscored(5).unwrap();
    // refused by the checks: nothing changed, the session goes on
    assert!(s.push(u32::MAX).is_err() && !s.broken());
    let before = s.next_log_probs().unwrap();
    let state = |s: &ComposedSession<Arc<Model>>| {
        (
            s.words(),
            s.pushed(),
            s.transitions().count(),
            s.document().graph().len(),
        )
    };
    let was = state(&s);
    let replays = s.replays_run();
    let e = s.push(4).unwrap_err();
    assert_eq!(
        s.replays_run(),
        replays + 1,
        "one roll-back for the scored push (its read and push are one request)"
    );
    assert!(e.contains("graph writes refused: no node"), "{e}");
    assert!(
        !s.broken(),
        "the failed push is rolled back, not the session ended"
    );
    assert_eq!(state(&s), was, "nothing of the failed push is left");
    assert_eq!(
        s.next_log_probs().unwrap(),
        before,
        "the same prediction as before it"
    );
    assert!(
        s.replay_difference().unwrap().is_none(),
        "the session is its log's"
    );
    // the step fails at that position again: refused again, the same way
    assert!(s
        .push_unscored(4)
        .unwrap_err()
        .contains("graph writes refused"));
    assert!(!s.broken());
}

/// An admission policy is part of how the whole log is read: given after the first push, it is refused, typed.
#[test]
fn admission_after_the_first_push_is_refused() {
    use qlm_block::compose::AdmissionAfterPush;
    let mut s = faulty(usize::MAX, usize::MAX, false);
    s.push_unscored(4).unwrap();
    match s.with_admission(StoryAdmission::default()) {
        Err(e) => assert_eq!(e, AdmissionAfterPush { pushed: 1 }),
        Ok(_) => panic!("an admission policy after a push is refused"),
    }
}

/// A step that panics mid-push (an engine fault, never a valid input's: the panic a caller catches, as the Python
/// binding does) cannot be rolled back from inside the push: the session ends, and says so.
#[test]
fn a_step_that_panics_ends_the_session() {
    let mut s = faulty(1, usize::MAX, true);
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| s.push_unscored(4)));
    assert!(caught.is_err() && s.broken());
    let says = |e: String| assert!(e.contains("start a new session"), "{e}");
    says(s.next_log_probs().unwrap_err());
    says(s.push(4).unwrap_err());
    use qlm_block::compose::edit_request::{GraphEditError, GraphEditRequest as R};
    use qlm_block::compose::edit_route::EditRouteError::SessionEnded;
    let e = (s.apply_graph_edit(R::SlotSet {
        key: 0,
        class: 0,
        value: 1,
    }))
    .unwrap_err();
    assert_eq!(e, GraphEditError::Route(SessionEnded));
}

/// A step that panics during a READ (no push in progress) is caught at the request boundary as a push's is: the
/// session ends and says so, rather than unwinding with nothing marked.
#[test]
fn a_step_that_panics_in_a_read_ends_the_session() {
    let mut s = faulty(usize::MAX, 1, true);
    s.push_unscored(4).unwrap();
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| s.next_log_probs()));
    assert!(caught.is_err() && s.broken());
    assert!(s
        .next_log_probs()
        .unwrap_err()
        .contains("start a new session"));
    assert!(s
        .push_unscored(5)
        .unwrap_err()
        .contains("start a new session"));
}

/// A failed read changes nothing: the document can go on without it.
#[test]
fn a_failed_read_does_not_end_the_session() {
    let mut s = faulty(usize::MAX, 1, false);
    s.push(4).unwrap();
    assert!(s.next_log_probs().unwrap_err().contains("the read failed"));
    assert!(s.push(5).unwrap_err().contains("the read failed"));
    assert!(!s.broken() && s.pushed() == 1);
    s.push_unscored(5).unwrap();
    s.next_log_probs().unwrap();
}
