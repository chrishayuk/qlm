//! The occurrence-to-form edge: one identity per surface, one writer, one resolver.
use super::*;
use crate::spell::{SpellVocab, TextLayer, SENTENCES_1};
use qlm_wgraph::{Graph, NodeKind, Predict, StateBudgets};

const LIMITS: FormLimits = FormLimits {
    max_forms: 8,
    max_surface_bytes: 64,
};
const UNK: u32 = 2;

fn vocab() -> Vec<String> {
    ["cat", "ran", "<unk>"].map(String::from).to_vec()
}
fn closed() -> TextLayer {
    TextLayer::closed(vocab()).unwrap()
}
fn document() -> TextLayer {
    TextLayer::closed_named(vocab(), TextLayer::DOCUMENT_1).unwrap()
}
fn open() -> TextLayer {
    let symbols: Vec<char> = "abcdefghijklmnopqrstuvwxyz".chars().collect();
    TextLayer::open(
        vocab(),
        SpellVocab::new(4, UNK, symbols, 0).unwrap(),
        SENTENCES_1,
    )
    .unwrap()
}
fn graph(max_nodes: usize, max_edges: usize) -> Graph {
    let mut g = Graph::new(&[], vec![], vec![], 3, true, Predict::Final);
    g.set_state_budgets(StateBudgets {
        max_nodes,
        max_edges,
        max_dense_values: 0,
    });
    g
}
/// One Token holding the shared unknown id, whatever the surface: only the form tells them apart.
fn occurrence(g: &mut Graph) -> NodeId {
    g.add(UNK.into());
    g.current().unwrap()
}
fn write(g: &mut Graph, layer: &TextLayer, word: &str) -> (NodeId, NodeId) {
    let n = occurrence(g);
    let identity = layer.lexical(word).unwrap();
    (n, write_occurrence(g, n, &identity, LIMITS).unwrap())
}

/// Whole texts whose names no vocabulary has: which words are one form under each policy.
#[test]
fn the_words_of_a_text_share_forms_as_its_policy_segments_them() {
    let cases: serde_json::Value =
        serde_json::from_str(include_str!("../tests/fixtures/lexical_identity.json")).unwrap();
    let limits = FormLimits::for_document(64, 0);
    for case in cases.as_array().unwrap() {
        for (policy, layer) in [(TextLayer::DOCUMENT_1, document()), (SENTENCES_1, closed())] {
            let what = format!("{} under {policy}", case["id"]);
            let words = layer.tokens(case["raw"].as_str().unwrap());
            assert_eq!(serde_json::json!(words), case[policy]["surfaces"], "{what}");
            let mut g = graph(128, 1);
            let mut uses: Vec<(NodeId, Vec<usize>)> = vec![];
            for (i, word) in words.iter().enumerate() {
                let n = occurrence(&mut g);
                let form =
                    write_occurrence(&mut g, n, &layer.lexical(word).unwrap(), limits).unwrap();
                match uses.iter_mut().find(|(f, _)| *f == form) {
                    Some((_, at)) => at.push(i),
                    None => uses.push((form, vec![i])),
                }
            }
            let shared: Vec<_> = (uses.into_iter())
                .map(|(_, at)| at)
                .filter(|at| at.len() > 1)
                .collect();
            assert_eq!(serde_json::json!(shared), case[policy]["same"], "{what}");
        }
    }
}

#[test]
fn a_repeated_unknown_surface_shares_one_form_and_another_does_not() {
    let (mut g, t) = (graph(8, 1), closed());
    let (a, form) = write(&mut g, &t, "marla");
    let (b, again) = write(&mut g, &t, "marla");
    let (c, other) = write(&mut g, &t, "zorvik");
    assert_eq!(form, again);
    assert_ne!(form, other);
    assert_eq!(g.token(a), g.token(c), "the shared unknown id is equal");
    assert_eq!(form_of(&g, a), Ok(form));
    assert_eq!(form_of(&g, b), Ok(form));
    assert_eq!(form_of(&g, c), Ok(other));
    assert_eq!(g.kind(form), Some(NodeKind::Form));
    assert_eq!(g.surface(form), Some("marla"));
    assert_eq!(g.model_ref(form), Some(word_name("marla")));
    assert_eq!(g.nodes_of(NodeKind::Form), [form, other]);
}

#[test]
fn a_word_of_the_vocabulary_has_a_form_like_any_other() {
    let (mut g, t) = (graph(8, 1), closed());
    let (_, cat) = write(&mut g, &t, "cat");
    let (_, again) = write(&mut g, &t, "cat");
    let (_, ran) = write(&mut g, &t, "ran");
    assert_eq!(cat, again);
    assert_ne!(cat, ran);
    assert_eq!(g.model_ref(cat), Some(word_name("cat")));
    assert_eq!(g.model_ref(ran), Some(word_name("ran")));
    assert_eq!(g.surface(cat), Some("cat"));
}

/// Row 0 is "cat" in one vocabulary and "ran" in the other.
#[test]
fn a_name_binds_to_the_word_and_not_to_its_row() {
    let words = ["ran", "cat", "<unk>"].map(String::from).to_vec();
    let (a, b) = (closed(), TextLayer::closed(words).unwrap());
    assert_ne!(a.lexical_of_ids(&[0]), b.lexical_of_ids(&[0]));
    assert_eq!(a.lexical_of_ids(&[0]), b.lexical_of_ids(&[1]));
    // a word with a row in one and none in the other
    let short = TextLayer::closed(["ran", "<unk>"].map(String::from).to_vec()).unwrap();
    assert_eq!(short.id("cat"), None);
    assert_eq!(a.lexical("cat"), short.lexical("cat"));
    // the sentence end and a bare row are no word, whatever they are called
    let names = [word_name("0"), word_name("\n"), end_name(), row_name(0)];
    let distinct: std::collections::BTreeSet<_> = names.iter().collect();
    assert_eq!(distinct.len(), names.len());
}

#[test]
fn every_route_to_one_surface_gives_one_identity() {
    let t = open();
    for word in ["marla", "cat"] {
        let spelled = t.spell_vocab().unwrap().spell(word).unwrap();
        assert_eq!(t.lexical_of_ids(&spelled), t.lexical(word), "{word}");
    }
    assert_eq!(t.lexical_of_ids(&[0]), t.lexical("cat"));
    assert_eq!(t.lexical_of_ids(&[t.end()]), Ok(LexicalIdentity::end()));
}

#[test]
fn the_shared_unknown_row_is_unresolved_and_takes_no_edge() {
    for t in [closed(), open()] {
        assert_eq!(t.lexical_of_ids(&[UNK]), Err(Unresolved::SharedUnknown));
        assert_eq!(t.lexical("<unk>"), Err(Unresolved::SharedUnknown));
    }
    let mut g = graph(4, 1);
    let (a, b) = (occurrence(&mut g), occurrence(&mut g));
    assert_eq!(form_of(&g, a), Err(Unresolved::NoForm(a)));
    assert_eq!(same_form(&g, a, b), Err(Unresolved::NoForm(a)));
}

#[test]
fn the_checkpoint_policy_decides_whether_case_separates_forms() {
    let word = |t: &TextLayer, s: &str| t.lexical(&t.tokens(s)[0]).unwrap();
    assert_eq!(word(&closed(), "Marla"), word(&closed(), "marla"));
    assert_ne!(word(&document(), "Marla"), word(&document(), "marla"));
    // a surface the policy did not produce is refused, never folded here
    let refused = |s: &str| Err(Unresolved::NotCanonical(s.into()));
    for s in ["Marla", "mar la", "", " "] {
        assert_eq!(closed().lexical(s), refused(s));
    }
}

#[test]
fn a_moved_occurrence_retires_the_form_it_leaves_empty() {
    let (mut g, t) = (graph(8, 1), closed());
    let (a, marla) = write(&mut g, &t, "marla");
    let (b, _) = write(&mut g, &t, "marla");
    let cat = t.lexical("cat").unwrap();
    let form = write_occurrence(&mut g, a, &cat, LIMITS).unwrap();
    assert_eq!(form_of(&g, a), Ok(form));
    assert_eq!(retirement(&g, marla), None, "one occurrence remains");
    write_occurrence(&mut g, b, &cat, LIMITS).unwrap();
    assert_eq!(
        retirement(&g, marla),
        Some(FormRetirement::NoOccurrence),
        "none remains"
    );
    assert_eq!(g.surface(marla), Some("marla"), "still readable");
    // a later occurrence of the surface finds the same node, in use again
    let (_, back) = write(&mut g, &t, "marla");
    assert_eq!(back, marla);
    assert_eq!(retirement(&g, marla), None);
}

#[test]
fn writing_the_same_identity_again_changes_nothing() {
    let (mut g, t) = (graph(8, 1), closed());
    let (a, form) = write(&mut g, &t, "marla");
    let before = g.mutation_revision();
    let identity = t.lexical("marla").unwrap();
    assert_eq!(write_occurrence(&mut g, a, &identity, LIMITS), Ok(form));
    assert_eq!(g.mutation_revision(), before);
}

#[test]
fn each_caller_supplied_limit_refuses_by_name_and_writes_nothing() {
    let t = closed();
    let refused = |nodes, edges, limits: FormLimits| {
        let mut g = graph(nodes, edges);
        let n = occurrence(&mut g);
        let before = g.clone();
        let e = write_occurrence(&mut g, n, &t.lexical("marla").unwrap(), limits).unwrap_err();
        assert_eq!(before.first_difference(&g, &|_| false), None);
        e
    };
    let with = |max_forms, max_surface_bytes| FormLimits {
        max_forms,
        max_surface_bytes,
    };
    assert_eq!(refused(8, 1, with(0, 64)), FormRefusal::Forms { limit: 0 });
    assert_eq!(
        refused(8, 1, with(8, 4)),
        FormRefusal::SurfaceBytes { limit: 4 }
    );
    assert_eq!(
        refused(0, 1, LIMITS),
        FormRefusal::Write(WriteRefusal::Budget("max_nodes"))
    );
    assert_eq!(
        refused(8, 0, LIMITS),
        FormRefusal::Write(WriteRefusal::Budget("max_edges"))
    );
    // a form already on the graph takes no room
    let mut g = graph(1, 1);
    write(&mut g, &t, "marla");
    let n = occurrence(&mut g);
    let identity = t.lexical("marla").unwrap();
    assert!(write_occurrence(&mut g, n, &identity, with(1, 5)).is_ok());
}

#[test]
fn only_a_token_has_an_occurrence_edge() {
    let (mut g, t) = (graph(8, 1), closed());
    let (_, form) = write(&mut g, &t, "marla");
    let identity = t.lexical("cat").unwrap();
    assert_eq!(
        write_occurrence(&mut g, form, &identity, LIMITS),
        Err(FormRefusal::NotAnOccurrence(form))
    );
    assert_eq!(form_of(&g, form), Err(Unresolved::NotAnOccurrence(form)));
}

#[test]
fn an_operator_can_neither_add_a_form_nor_touch_the_edge() {
    use crate::cycle::apply_writes;
    let (mut g, t) = (graph(8, 2), closed());
    let (n, form) = write(&mut g, &t, "marla");
    let identity = t.lexical("cat").unwrap();
    let lists = [
        GraphWrite::Form(identity),
        GraphWrite::Edge {
            from: Place::Node(n),
            relation: FORM.into(),
            to: Place::Node(form),
            weight: 1.0,
        },
        GraphWrite::RemoveEdges {
            from: Place::Node(n),
            relation: FORM.into(),
        },
        GraphWrite::Attr {
            at: Place::Node(form),
            name: FORM_STATE.into(),
            value: qlm_alu::Value::int(1u64),
        },
    ];
    for w in lists {
        assert_eq!(
            apply_writes(&mut g, None, std::slice::from_ref(&w)),
            Err(WriteRefusal::ReservedLexical),
            "{w:?}"
        );
    }
    let bare = GraphWrite::Node {
        kind: NodeKind::Form,
        provenance: provenance(),
    };
    assert_eq!(
        apply_writes(&mut g, None, &[bare]),
        Err(WriteRefusal::Kind(NodeKind::Form)),
        "a form without an identity"
    );
}

/// Two people called Marla: one form, two mentions. A form is never what a mention is.
#[test]
fn two_people_with_one_name_share_a_form_and_stay_two_mentions() {
    use crate::cycle::{apply_writes, IdentityReason, IdentityRefusal};
    let (mut g, t) = (graph(8, 4), closed());
    let (a, form) = write(&mut g, &t, "marla");
    let (b, _) = write(&mut g, &t, "marla");
    let person = || GraphWrite::Node {
        kind: NodeKind::Entity,
        provenance: provenance(),
    };
    let people = apply_writes(&mut g, None, &[person(), person()]).unwrap();
    let (one, two) = (people.nodes[0].1, people.nodes[1].1);
    let is = |mention, candidate| GraphWrite::Identity {
        mention: Place::Node(mention),
        candidates: vec![(Place::Node(candidate), 1.0, IdentityReason::ALL[0])],
    };
    apply_writes(&mut g, None, &[is(a, one), is(b, two)]).unwrap();
    let who = |g: &Graph, n| crate::cycle::identity::targets(g, n);
    assert_eq!(same_form(&g, a, b), Ok(true));
    assert_ne!(who(&g, a), who(&g, b));
    assert_eq!(
        apply_writes(&mut g, None, &[is(a, form)]),
        Err(WriteRefusal::Identity(IdentityRefusal::Kind(
            NodeKind::Form
        )))
    );
}

/// The nodes made in another order: other ids, the same matches.
#[test]
fn matching_does_not_depend_on_node_ids() {
    let t = closed();
    let matches = |padding: usize| {
        let mut g = graph(16, 1);
        for _ in 0..padding {
            g.add_node(NodeKind::Goal, provenance()).unwrap();
        }
        let ns: Vec<_> = ["marla", "cat", "zorvik", "marla", "cat"]
            .map(|w| write(&mut g, &t, w).0)
            .to_vec();
        let pair = |a: &NodeId| ns.iter().map(|b| same_form(&g, *a, *b)).collect::<Vec<_>>();
        ns.iter().map(pair).collect::<Vec<_>>()
    };
    assert_eq!(matches(0), matches(5));
}

/// The sections of a checkpoint whose spell section says the unknown row is `configured`.
fn sections(configured: u32) -> Sections {
    let symbols: Vec<char> = "abc".chars().collect();
    let vocab = SpellVocab::new(4, configured, symbols, 0).unwrap();
    let ngram = crate::spell::CharNgram::count(&[(vec![0, 1], 1.0)], 2, 4).unwrap();
    Sections {
        spell: Some(crate::sections::SpellSection {
            vocab,
            ngram: Arc::new(ngram),
            params: crate::spell::SpellParams {
                lam: 0.9,
                half: 1e9,
                beta: 5.0,
                max_len: 6,
            },
            max_words: None,
            text: SENTENCES_1.into(),
        }),
        ..Default::default()
    }
}

#[test]
fn a_configured_unknown_id_the_vocabulary_disagrees_with_is_refused_at_load() {
    assert!(Lexicon::for_sections(&vocab(), &sections(UNK)).is_ok());
    let refused = |vocab: &[String], configured, vocabulary| {
        assert_eq!(
            Lexicon::for_sections(vocab, &sections(configured)).unwrap_err(),
            LexiconError::UnknownRow {
                configured,
                vocabulary
            }
        );
    };
    // another row than the one the vocabulary shares
    refused(&vocab(), 0, Some(UNK));
    // the unknown row under another name: the vocabulary names none
    let renamed = ["cat", "ran", "unknown"].map(String::from);
    refused(&renamed, UNK, None);
}

#[test]
fn only_an_unknown_word_or_a_missing_vocabulary_leaves_a_token_without_a_form() {
    let formless = |e: Unresolved| FormlessCause::try_from(e);
    assert_eq!(
        formless(Unresolved::SharedUnknown),
        Ok(FormlessCause::SharedUnknown)
    );
    assert_eq!(
        formless(Unresolved::NoTextPolicy),
        Ok(FormlessCause::NoTextPolicy)
    );
    for fault in [Unresolved::NotCanonical("A".into()), Unresolved::NotOneWord] {
        assert_eq!(formless(fault.clone()), Err(fault));
    }
}

#[test]
fn the_layer_alone_says_which_row_is_unknown() {
    // no row is shared here: the third word is a word like another
    let renamed = ["cat", "ran", "unknown"].map(String::from).to_vec();
    let t = TextLayer::closed(renamed).unwrap();
    assert_eq!(t.shared_unknown(), None);
    assert_eq!(
        t.lexical_of_ids(&[UNK]),
        Ok(LexicalIdentity::word("unknown"))
    );
    // without a vocabulary the configured id says it, whatever the row is called
    let ids = Lexicon::Rows { unknown: Some(UNK) };
    assert_eq!(ids.of_id(UNK), Err(Unresolved::SharedUnknown));
    assert_eq!(ids.of_id(0), Ok(LexicalIdentity::row(0)));
}

#[test]
fn detach_and_restore_track_the_last_live_occurrence() {
    let (mut g, t) = (graph(8, 1), closed());
    let (a, form) = write(&mut g, &t, "marla");
    let (b, _) = write(&mut g, &t, "marla");
    for (token, attached, expected) in [
        (a, false, None),
        (b, false, Some(FormRetirement::NoOccurrence)),
        (a, true, None),
        (b, true, None),
    ] {
        let writes = link_writes(&g, token, attached).unwrap();
        write_occurrence_lists(&mut g, &[writes]).unwrap();
        assert_eq!(retirement(&g, form), expected);
    }
}

#[test]
fn a_match_stops_at_the_first_unresolved_link_or_bound() {
    let symbols = [Some(0), Some(1), None, Some(0), Some(1)];
    let compare = |a: usize, b: usize| {
        (symbols[a].is_some() && symbols[a] == symbols[b]).then_some(symbols[a] == Some(0))
    };
    assert_eq!(preceding_run(2, 5, 2, compare), (2, true));
    assert_eq!(preceding_run(2, 5, 1, compare), (1, false));
    assert_eq!(preceding_run(3, 3, 3, compare), (0, false));
    assert_eq!(preceding_run(2, 5, 0, compare), (0, false));
}
