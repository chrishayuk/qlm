//! The lexical form of every Token of a composed session ([`qlm_block::lexical`]).
use super::*;
use qlm_block::lexical::{
    cause, end_name, form_of, retirement, row_name, same_form, word_name, FormLimits,
    FormlessCause, Unresolved,
};
use qlm_block::state::NodeId;
use qlm_block::state::NodeKind;

const KNOWN: u32 = 20;
/// The base id of the word "3".
const THREE: u32 = 12;

/// The composition a checkpoint gives.
fn composition(m: &Arc<Model>) -> Composition {
    let c = Composition::new(config(m), data(m), m.v1()).unwrap();
    let s = c.to_sections(&vocab(m), "sentences/1").unwrap();
    Composition::from_sections(s, &vocab(m)).unwrap()
}

fn session(c: &Composition, m: &Arc<Model>) -> ComposedSession<Arc<Model>> {
    c.session_with(m.clone(), Policy::Threshold, 200, Some(Box::new(Flat)))
        .unwrap()
}

fn say(s: &mut ComposedSession<Arc<Model>>, word: &str) -> Result<NodeId, String> {
    let ids = s.spell().unwrap().vocab().spell(word).unwrap();
    ids.into_iter().try_for_each(|id| s.push_unscored(id))?;
    Ok(newest(s))
}

fn newest(s: &ComposedSession<Arc<Model>>) -> NodeId {
    s.document().graph().current().unwrap()
}

#[test]
fn every_resolved_token_has_one_form_and_replay_makes_the_same() {
    let m = model();
    let mut s = session(&composition(&m), &m);
    let id = |s: &mut ComposedSession<_>, t| {
        s.push_unscored(t).unwrap();
        newest(s)
    };
    let known = id(&mut s, KNOWN);
    let twelve = say(&mut s, "12").unwrap();
    let other = say(&mut s, "45").unwrap();
    let again = say(&mut s, "12").unwrap();
    let spelled_entry = say(&mut s, "3").unwrap();
    let entry = id(&mut s, THREE);
    let unknown = id(&mut s, UNK);
    let end = id(&mut s, m.end() as u32);
    {
        let g = s.document().graph();
        let entry_of = |n| g.model_ref(form_of(&g, n).unwrap());
        assert_eq!(g.token(twelve), g.token(other), "one shared unknown id");
        assert_eq!(same_form(&g, twelve, again), Ok(true));
        assert_eq!(same_form(&g, twelve, other), Ok(false));
        assert_eq!(g.surface(form_of(&g, twelve).unwrap()), Some("12"));
        assert_eq!(entry_of(known), Some(word_name("x20")));
        assert_eq!(entry_of(end), Some(end_name()));
        assert_eq!(same_form(&g, spelled_entry, entry), Ok(true));
        assert_eq!(form_of(&g, unknown), Err(Unresolved::NoForm(unknown)));
        assert_eq!(cause(&g, unknown), Some(FormlessCause::SharedUnknown));
        assert_eq!(cause(&g, twelve), None);
        let reason = g.types.get(qlm_block::lexical::CAUSE).unwrap();
        for &n in g.token_nodes() {
            // A form would mask a spurious cause in cause(). Inspect
            // the underlying record directly as well.
            assert_eq!(g.attr(n, reason).is_some(), n == unknown);
        }
        assert_eq!(g.nodes_of(NodeKind::Form).len(), 5);
    }
    assert_eq!(s.replay_difference().unwrap(), None);
}

#[test]
fn a_spent_form_limit_refuses_the_word_and_the_session_goes_on() {
    let m = model();
    let c = composition(&m).with_form_limits(FormLimits {
        max_forms: 1,
        max_surface_bytes: 64,
    });
    let mut s = session(&c, &m);
    s.push_unscored(KNOWN).unwrap();
    let before = s.document().graph().clone();
    let e = s.push_unscored(KNOWN + 5).unwrap_err();
    assert!(e.contains("more than 1 lexical forms"), "{e}");
    let same = before.first_difference(&s.document().graph(), &|_| false);
    assert_eq!(same, None, "the refused word left nothing");
    s.push_unscored(KNOWN).unwrap();
    assert_eq!(s.document().graph().nodes_of(NodeKind::Form).len(), 1);
}

#[test]
fn a_composition_without_a_vocabulary_leaves_a_spelled_word_unresolved() {
    let m = model();
    let c = Composition::new(config(&m), data(&m), m.v1()).unwrap();
    let mut s = session(&c, &m);
    s.push_unscored(KNOWN).unwrap();
    let known = newest(&s);
    let spelled = say(&mut s, "12").unwrap();
    let g = s.document().graph();
    assert_eq!(
        g.model_ref(form_of(&g, known).unwrap()),
        Some(row_name(KNOWN))
    );
    assert_eq!(form_of(&g, spelled), Err(Unresolved::NoForm(spelled)));
    assert_eq!(cause(&g, spelled), Some(FormlessCause::NoTextPolicy));
}

/// Closed sentence `x20 3 x20`: a sentence is edited once it is closed.
fn sentence(c: &Composition, m: &Arc<Model>) -> ComposedSession<Arc<Model>> {
    let mut s = session(c, m);
    for t in [KNOWN, THREE, KNOWN, m.end() as u32] {
        s.push_unscored(t).unwrap();
    }
    s
}

/// Token `at` set to `word` through the logged edit route.
fn set(s: &mut ComposedSession<Arc<Model>>, at: usize, word: u32) -> Result<(), String> {
    use qlm_block::compose::edit_request::GraphEditRequest;
    let node = s.document().graph().token_nodes()[at];
    let edit = GraphEditRequest::TokenSet { node, token: word };
    s.apply_graph_edit(edit.at(s.epoch()))
        .map(drop)
        .map_err(|e| e.to_string())
}

/// Whether `word` has a form, and is it in use.
fn in_use(s: &ComposedSession<Arc<Model>>, word: &str) -> Option<bool> {
    let g = s.document().graph();
    let forms = g.nodes_of(NodeKind::Form);
    let form = (forms.into_iter()).find(|&n| g.surface(n) == Some(word))?;
    Some(retirement(&g, form).is_none())
}

fn prediction(s: &mut ComposedSession<Arc<Model>>) -> Vec<u64> {
    let lp = s.next_log_probs().unwrap();
    lp.iter().map(|x| x.to_bits()).collect()
}

/// The word of row `KNOWN + 5` is said nowhere before the edit, and "3" nowhere after it.
#[test]
fn an_edit_creates_a_form_and_retires_the_one_it_orphans_and_is_undone_and_replayed() {
    let (m, new) = (model(), KNOWN + 5);
    let c = composition(&m);
    // a read holds every Token: the prediction is taken on another session, and last on the edited one
    let before = prediction(&mut sentence(&c, &m));
    let mut s = sentence(&c, &m);
    assert_eq!((in_use(&s, "x25"), in_use(&s, "3")), (None, Some(true)));
    set(&mut s, 1, new).unwrap();
    {
        let g = s.document().graph();
        let form = form_of(&g, g.token_nodes()[1]).unwrap();
        assert_eq!(g.surface(form), Some("x25"), "created and linked");
    }
    assert_eq!(in_use(&s, "3"), Some(false), "retired, still readable");
    assert_eq!(in_use(&s, "x20"), Some(true), "said elsewhere");
    assert_eq!(s.replay_difference().unwrap(), None);
    // undone: "3" is said again, and the word the edit brought is the retired one
    set(&mut s, 1, THREE).unwrap();
    assert_eq!(in_use(&s, "x25"), Some(false));
    assert_eq!(in_use(&s, "3"), Some(true));
    assert_eq!(s.replay_difference().unwrap(), None);
    assert_eq!(prediction(&mut s), before);
}

#[test]
fn a_retired_form_said_again_is_in_use_again_and_replays() {
    let m = model();
    let mut s = sentence(&composition(&m), &m);
    set(&mut s, 1, KNOWN).unwrap();
    assert_eq!(in_use(&s, "3"), Some(false));
    s.push_unscored(THREE).unwrap();
    assert_eq!(in_use(&s, "3"), Some(true));
    assert_eq!(s.replay_difference().unwrap(), None);
}

/// Room for "x20", "3" and END, and for no replaced word: the edit is refused whole.
#[test]
fn an_edit_whose_replaced_form_finds_no_room_changes_nothing() {
    let m = model();
    let c = composition(&m).with_form_limits(FormLimits {
        max_forms: 3,
        max_surface_bytes: 64,
    });
    let mut s = sentence(&c, &m);
    let before = s.document().graph().clone();
    let e = set(&mut s, 1, KNOWN + 5).unwrap_err();
    assert!(e.contains("more than 3 lexical forms"), "{e}");
    let same = before.first_difference(&s.document().graph(), &|_| false);
    assert_eq!(same, None);
    s.push_unscored(KNOWN).unwrap();
}

#[test]
fn a_checkpoint_whose_unknown_id_and_vocabulary_disagree_does_not_load() {
    let m = model();
    let mut v = vocab(&m);
    v[UNK as usize] = "x3".into();
    let mut words = v.clone();
    words.push("\n".into());
    let d = ComposeData {
        words: Some(Arc::new(words)),
        ..data(&m)
    };
    let c = Composition::new(config(&m), d, m.v1()).unwrap();
    let s = c.to_sections(&v, "sentences/1").unwrap();
    let e = Composition::from_sections(s, &v).unwrap_err();
    assert!(
        e.contains("configured unknown id is 3") && e.contains("names no shared unknown row"),
        "{e}"
    );
}

/// An alphabet with a symbol the text policy never produces: a word spelled with it is a fault, not an unknown word.
#[test]
fn a_spelled_surface_the_text_policy_cannot_produce_is_refused_and_rolled_back() {
    let m = model();
    let mut cfg = config(&m);
    let spell = cfg.spell.as_mut().unwrap();
    *spell.symbols.last_mut().unwrap() = 'A';
    let c = Composition::new(cfg, data(&m), m.v1()).unwrap();
    let s = c.to_sections(&vocab(&m), "sentences/1").unwrap();
    let c = Composition::from_sections(s, &vocab(&m)).unwrap();
    let mut s = session(&c, &m);
    say(&mut s, "12").unwrap();
    let ids = s.spell().unwrap().vocab().spell("1A").unwrap();
    let (end, word) = ids.split_last().unwrap();
    for &id in word {
        s.push_unscored(id).unwrap();
    }
    let before = s.document().graph().clone();
    let e = s.push_unscored(*end).unwrap_err();
    assert!(
        e.contains("\"1A\" is not a surface of the text policy"),
        "{e}"
    );
    let same = before.first_difference(&s.document().graph(), &|_| false);
    assert_eq!(same, None, "nothing of the refused word's end is left");
    assert!(s.spelling());
}
