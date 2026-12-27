//! The copy read matches words by lexical form, never by the shared unknown id.
use super::operator::CopyRead;
use super::{CopyParams, Reading};
use crate::lexical::{form_of, write_occurrence, FormLimits, FORM};
use crate::spell::TextLayer;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Graph, Mode, NodeKind, Predict, Provenance, StateBudgets};
use std::sync::Arc;

const UNK: u32 = 2;
const WORDS: usize = 5;
const LIMITS: FormLimits = FormLimits {
    max_forms: 8,
    max_surface_bytes: 64,
};
/// The feature holding the weight of the places whose last two words are the present two.
const MATCHED: usize = 3;
/// A document whose last two words are those of place 1 when both unknown words are the same.
const REPEATED: [&str; 5] = ["cat", "marla", "ran", "cat", "marla"];
const DIFFERENT: [&str; 5] = ["cat", "zorvik", "ran", "cat", "marla"];

fn layer() -> TextLayer {
    TextLayer::closed(["cat", "ran", "<unk>", "."].map(String::from).to_vec()).unwrap()
}

fn read() -> CopyRead {
    CopyRead::new(Arc::new(CopyParams {
        words: WORDS,
        unknown: UNK,
        sources: vec![Mode::Observed],
        state: 1,
        mean: vec![0.0],
        projection: vec![1.0],
        k: 1,
        address: vec![1.0, 0.0],
        a: 1,
        feature_mean: vec![0.0; 5],
        feature_scale: vec![1.0; 5],
        gate: vec![0.0, 0.1, 0.1, 0.1, 0.5, 0.1],
        logit_clip: 30.0,
        threshold: 0.5,
        rates: vec![0.5],
        delta_clip: 10.0,
        copy_floor: 1e-4,
        entropy_floor: -700.0,
        tiny: 1e-300,
        max_words: 16,
        state_row: "block.x".into(),
        evidence_row: "prediction/below".into(),
        label: "copy".into(),
        fitted_under: super::COPY_READ_SEMANTICS.into(),
    }))
    .unwrap()
}

fn said(op: &str) -> Provenance {
    Provenance {
        mode: Mode::Observed,
        by: None,
        op: op.into(),
    }
}

/// The document on a graph, `padding` further nodes before each form; its Tokens and position node.
fn document(words: &[&str], padding: usize) -> (Graph, Vec<NodeId>, NodeId) {
    document_with_extension(words, padding, None)
}
fn document_with_extension(
    words: &[&str],
    padding: usize,
    extended: Option<usize>,
) -> (Graph, Vec<NodeId>, NodeId) {
    let mut g = Graph::new(&[], vec![], vec![], 4, true, Predict::Final);
    g.set_state_budgets(StateBudgets {
        max_nodes: 64,
        max_edges: 10,
        max_dense_values: 64,
    });
    let (t, address) = (layer(), g.declare_dense("copy.address", 1).unwrap());
    let mut tokens: Vec<NodeId> = vec![];
    for (i, w) in words.iter().enumerate() {
        let (word, identity) = if *w == "<END>" {
            (t.end(), crate::lexical::LexicalIdentity::end())
        } else {
            (t.id(w).unwrap_or(UNK), t.lexical(w).unwrap())
        };
        g.add(if extended == Some(i) {
            WORDS as _
        } else {
            word.into()
        });
        let n = g.current().unwrap();
        g.set_provenance(n, said("word")).unwrap();
        g.set_dense(n, address, &[i as f64 / 8.0]).unwrap();
        crate::cycle::write_sequence(&mut g, n, tokens.last().copied(), None).unwrap();
        for _ in 0..padding {
            g.add_node(NodeKind::Goal, said("padding")).unwrap();
        }
        write_occurrence(&mut g, n, &identity, LIMITS).unwrap();
        tokens.push(n);
    }
    let position = g.add_node(NodeKind::Goal, said("position")).unwrap();
    let row = g.declare_dense("prediction/below", WORDS).unwrap();
    g.set_dense(position, row, &[-(WORDS as f64).ln(); WORDS])
        .unwrap();
    prepare(&mut g);
    (g, tokens, position)
}

#[test]
fn copy_accepts_an_extended_input_id_without_moving_end() {
    let (g, t, at) = document_with_extension(&REPEATED, 0, Some(4));
    assert_eq!(g.token(t[4]), Some(WORDS as _));
    let (ordinary, _, position) = document(&REPEATED, 0);
    let expected = reading(&ordinary, position);
    let actual = reading(&g, at);
    // The normal unknown successor is excluded. Its extended id is
    // addressable, so it must receive its own share of the denominator.
    assert_eq!(expected.places, [1, 2]);
    assert_eq!(actual.places, [1, 2, 3]);
    assert_eq!(actual.copy[2], (WORDS as u32, actual.weights[2]));
    assert_eq!(actual.features[MATCHED], actual.weights[0]);
    assert!(actual.features[MATCHED] > 0. && actual.weights[0] < expected.weights[0]);
    let (g, _, at) = document_with_extension(&REPEATED, 0, Some(0));
    let first = reading(&g, at);
    assert_eq!(addressed(&first), addressed(&expected));
    assert_eq!(first.features[MATCHED], expected.features[MATCHED]);
}

fn prepare(g: &mut Graph) {
    use crate::cycle::Operator;
    g.prepare_runs(FORM, read().occurrences().unwrap()).unwrap();
}

fn reading(g: &Graph, position: NodeId) -> Reading {
    read().reading(g, position).unwrap().unwrap()
}

#[test]
fn two_different_unknown_words_do_not_match_and_a_repeated_one_does() {
    let (g, _, at) = document(&REPEATED, 0);
    let repeated = reading(&g, at);
    assert_eq!(repeated.features[MATCHED], repeated.weights[0]);
    let (g, _, at) = document(&DIFFERENT, 0);
    assert_eq!(reading(&g, at).features[MATCHED], 0.0);
}

/// Everything a reading holds but the match, the gate it moves and the report, by bits.
fn addressed(r: &Reading) -> (Vec<usize>, Vec<u64>, Vec<(u32, u64)>, Vec<u64>) {
    let bits = |x: &[f64]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let others = [&r.features[..MATCHED], &r.features[MATCHED + 1..]].concat();
    let copy = r.copy.iter().map(|c| (c.0, c.1.to_bits())).collect();
    (r.places.clone(), bits(&r.weights), copy, bits(&others))
}

#[test]
fn a_removed_edge_changes_only_the_match_that_needed_it_and_is_reported() {
    let (mut g, tokens, at) = document(&REPEATED, 0);
    let before = reading(&g, at);
    assert!(before.features[MATCHED] > 0.0 && before.unresolved.is_empty());
    // the sham: an edge between the same two nodes, in a relation no reader takes identity from
    let (sham, form) = (g.types.id("sham"), form_of(&g, tokens[1]).unwrap());
    g.add_edge(tokens[1], sham, form, 1.0).unwrap();
    assert_eq!(reading(&g, at), before);
    g.remove_edges(tokens[1], sham).unwrap();
    assert_eq!(reading(&g, at), before);
    // the edge itself: the two words' ids are still equal, and nothing falls back to them
    let rel = g.types.get(FORM).unwrap();
    g.remove_edges(tokens[1], rel).unwrap();
    assert_eq!(
        read().reading(&g, at).unwrap_err(),
        crate::occurrence::ReadError::Graph(qlm_wgraph::StateError::OccurrenceNotPrepared)
    );
    prepare(&mut g);
    let after = reading(&g, at);
    assert_eq!(g.token(tokens[1]), g.token(tokens[4]));
    assert_eq!(after.features[MATCHED], 0.0);
    assert_eq!(after.unresolved, [1]);
    assert_ne!(after.gate, before.gate);
    assert_eq!(addressed(&after), addressed(&before));
    // written again by the writer: the reading it had
    let marla = layer().lexical("marla").unwrap();
    write_occurrence(&mut g, tokens[1], &marla, LIMITS).unwrap();
    prepare(&mut g);
    assert_eq!(reading(&g, at), before);
}

/// The match does not need the third word: without its form nothing changes.
#[test]
fn removing_the_edge_of_a_word_no_match_needed_leaves_the_match() {
    let (mut g, tokens, at) = document(&REPEATED, 0);
    let before = reading(&g, at);
    let rel = g.types.get(FORM).unwrap();
    g.remove_edges(tokens[2], rel).unwrap();
    assert_eq!(
        read().reading(&g, at).unwrap_err(),
        crate::occurrence::ReadError::Graph(qlm_wgraph::StateError::OccurrenceNotPrepared)
    );
    prepare(&mut g);
    let after = reading(&g, at);
    assert_eq!(after.features, before.features);
    assert_eq!(after.gate, before.gate);
}

#[test]
fn the_reading_does_not_depend_on_node_ids() {
    for words in [REPEATED, DIFFERENT] {
        let ((a, _, at), (b, _, bt)) = (document(&words, 0), document(&words, 3));
        assert_ne!(at, bt);
        assert_eq!(reading(&a, at), reading(&b, bt));
    }
}

#[test]
fn inspection_refuses_missing_and_malformed_preparation_without_a_write() {
    let (mut g, _, at) = document(&REPEATED, 0);
    let check = |g: &Graph, message: Option<&str>| {
        let before = g.clone();
        let e = read().reading(g, at).unwrap_err();
        if let Some(message) = message {
            assert!(e.to_string().contains(message), "{e}");
        } else {
            assert_eq!(
                e,
                crate::occurrence::ReadError::Graph(qlm_wgraph::StateError::OccurrenceNotPrepared)
            );
        }
        assert_eq!(g.mutation_revision(), before.mutation_revision());
        assert_eq!(g.first_difference(&before, &|_| false), None);
    };
    // A newly appended Token is the query. It is never a candidate.
    let previous = g.current();
    g.add(0);
    let n = g.current().unwrap();
    crate::cycle::write_sequence(&mut g, n, previous, None).unwrap();
    check(&g, Some("no origin"));
    g.set_provenance(n, said("word")).unwrap();
    check(&g, Some("missing address row"));
    let address = g.types.get("copy.address").unwrap();
    g.set_dense(n, address, &[1.0]).unwrap();
    let running = g.declare_dense("copy.running", 2).unwrap();
    g.set_dense(n, running, &[0., 0.]).unwrap();
    check(&g, None);
    prepare(&mut g);
    check(&g, Some("incorrect evidence or running row width"));
}

fn run_reader() -> crate::occurrence::Reuse {
    use crate::occurrence::gate::Input;
    use crate::occurrence::reuse::{Path, Reuse, Weighted, VERSION};
    let reuse = Reuse {
        version: VERSION,
        text: crate::spell::SENTENCES_1.into(),
        width: WORDS,
        unknown: Some(UNK),
        max_tokens: 16,
        rarity_floor: 0.01,
        gate: vec![Weighted {
            evidence: Input::NativeOdds,
            weight: 1.0,
            scale: 1.0,
        }],
        fitted_words: 2,
        paths: vec![Weighted {
            evidence: Path::CopyRun,
            weight: 1.0,
            scale: 1.0,
        }],
        run_limit: Some(2),
        declared: None,
        rarity: vec![1.0; WORDS],
        rows: crate::lexical::closed_rows(["cat", "ran", "<unk>", "."].map(String::from).to_vec()),
    };
    reuse.check(WORDS).unwrap();
    reuse
}

/// Cross the follower's provenance and its form link on the very same
/// prepared graph. The two edits affect different uses of this occurrence.
#[test]
fn successor_admission_and_form_evidence_vary_independently() {
    use crate::compose::form_edit::link_form;
    let reuse = run_reader();
    let words = ["cat", "ran", "ran", "cat", "ran"];
    let (mut g, tokens, at) = document(&words, 0);
    let follower = tokens[2];
    let base = [-(WORDS as f64).ln(); WORDS];
    let observe = |g: &Graph, at| {
        let row = reuse.predict(g, &base).unwrap();
        let bits = row.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let c = reading(g, at);
        let copy = super::mix(read().params(), Some(&c), &base).unwrap();
        (
            c,
            reuse.read(g, &base).unwrap(),
            bits,
            copy.into_iter().map(f64::to_bits).collect::<Vec<_>>(),
        )
    };
    let before = observe(&g, at);
    assert_eq!(before.0.places, [1, 2, 3]);
    assert_eq!(before.1.candidates[1].run.witness, Some(follower));
    let mut edited = said("word");
    edited.mode = Mode::Intervention;
    g.set_provenance(follower, edited).unwrap();
    let origin = observe(&g, at);
    assert_eq!(origin.0.places, [2, 3]);
    assert_eq!(origin.1, before.1);
    assert_eq!(origin.2, before.2);
    assert!(f64::from_bits(origin.3[1]) < f64::from_bits(before.3[1]));

    link_form(&mut g, follower, false).unwrap();
    prepare(&mut g);
    let both = observe(&g, at);
    assert_eq!(addressed(&both.0), addressed(&origin.0));
    assert_eq!(both.1.unresolved, [follower]);
    assert_eq!(both.1.candidates[1].run.witness, None);
    assert_eq!(both.3, origin.3);
    assert_eq!(both.1.candidates[1].witnesses, [tokens[1], tokens[4]]);
    assert!(f64::from_bits(both.2[1]) < f64::from_bits(before.2[1]));

    g.set_provenance(follower, said("word")).unwrap();
    let detached = observe(&g, at);
    assert_eq!(addressed(&detached.0), addressed(&before.0));
    assert_eq!(detached.1, both.1);
    assert_eq!(detached.2, both.2);
    assert_eq!(detached.3, before.3);
    link_form(&mut g, follower, true).unwrap();
    prepare(&mut g);
    assert_eq!(observe(&g, at), before);
    let (cold, _, position) = document(&words, 0);
    assert_eq!(observe(&cold, position), before);
}

/// Both readers address the same span. Copy needs two attached forms,
/// while reuse can cross a structural END even when its form is detached.
#[test]
fn detaching_a_boundary_separates_form_match_from_structural_run() {
    use crate::compose::form_edit::link_form;
    let words = ["<END>", "cat", "ran", "<END>", "cat"];
    let reuse = run_reader();
    let mut params = read().params().clone();
    params.gate[0] = 4.0;
    let copy = CopyRead::new(Arc::new(params)).unwrap();
    let base = [-(WORDS as f64).ln(); WORDS];
    let observe = |g: &Graph, at| {
        let c = copy.reading(g, at).unwrap().unwrap();
        let bits = |row: Vec<f64>| row.into_iter().map(f64::to_bits).collect::<Vec<_>>();
        let z = bits(super::mix(copy.params(), Some(&c), &base).unwrap());
        (
            c,
            z,
            reuse.read(g, &base).unwrap(),
            bits(reuse.predict(g, &base).unwrap()),
        )
    };
    let (mut g, tokens, at) = document(&words, 1);
    let before = observe(&g, at);
    assert_eq!(before.0.features[MATCHED], before.0.weights[0]);
    assert!(before.0.features[MATCHED] > 0.);
    let run = before.2.candidates[1].run;
    assert_eq!(run.witness, Some(tokens[2]));
    assert!(run.crosses_end && run.length == 2);
    for i in [0, 3] {
        link_form(&mut g, tokens[i], false).unwrap();
        prepare(&mut g);
        let after = observe(&g, at);
        assert_eq!(addressed(&after.0), addressed(&before.0));
        assert_eq!(after.0.unresolved, [i]);
        assert_eq!(after.0.features[MATCHED], 0.);
        assert_ne!(after.1, before.1);
        assert_eq!(after.2, before.2);
        assert_eq!(after.3, before.3);
        link_form(&mut g, tokens[i], true).unwrap();
        prepare(&mut g);
        assert_eq!(observe(&g, at), before);
    }
    let (cold, _, position) = document(&words, 1);
    assert_eq!(observe(&cold, position), before);
}
