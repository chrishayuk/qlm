//! The lexical form of every Token of a composed session ([`qlm_block::lexical`]).
use super::*;
use qlm_block::lexical::{
    cause, form_of, same_form, vocabulary_entry, FormLimits, FormlessCause, Unresolved,
};
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::NodeKind;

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
        assert_eq!(entry_of(known), Some(vocabulary_entry(KNOWN)));
        assert_eq!(entry_of(end), Some(vocabulary_entry(m.end() as u32)));
        assert_eq!(same_form(&g, spelled_entry, entry), Ok(true));
        assert_eq!(form_of(&g, unknown), Err(Unresolved::NoForm(unknown)));
        assert_eq!(cause(&g, unknown), Some(FormlessCause::SharedUnknown));
        assert_eq!(cause(&g, twelve), None);
        assert_eq!(g.nodes_of(NodeKind::Form).len(), 5);
    }
    assert_eq!(s.replay_difference().unwrap(), None);
}

#[test]
fn a_spent_form_limit_refuses_the_word_and_the_session_goes_on() {
    let m = model();
    let c = composition(&m).with_form_limits(FormLimits {
        max_forms: 1,
        max_surface_bytes: 0,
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
        Some(vocabulary_entry(KNOWN))
    );
    assert_eq!(form_of(&g, spelled), Err(Unresolved::NoForm(spelled)));
    assert_eq!(cause(&g, spelled), Some(FormlessCause::NoTextPolicy));
}

#[test]
fn a_word_edit_moves_the_edge_through_the_same_writer() {
    use qlm_block::compose::edit_request::GraphEditRequest;
    let m = model();
    let mut s = session(&composition(&m), &m);
    // a sentence is edited once it is closed
    for t in [KNOWN, THREE, KNOWN, m.end() as u32] {
        s.push_unscored(t).unwrap();
    }
    let node = s.document().graph().token_nodes()[1];
    let word = KNOWN + 5;
    s.apply_graph_edit(GraphEditRequest::TokenSet { node, token: word })
        .unwrap();
    {
        let g = s.document().graph();
        let n = g.token_nodes()[1];
        let form = form_of(&g, n).unwrap();
        assert_eq!(g.model_ref(form), Some(vocabulary_entry(word)));
    }
    assert_eq!(s.replay_difference().unwrap(), None);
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
