//! The two forms of the occurrence read that name words and programs, from the engine's own checkpoints: the same
//! probabilities after reopening, and one changed use in the saved graph changes what the model says.
use super::tools::{edited, open, repoint, revision, stored, Whole, MOST_WORDS};
use knotrail::{Id, Pin};
use qlm_block::{
    compose::Composition,
    saved::{
        revision::Revision,
        schema::{role, MODEL_ID},
    },
    state::Mode,
    Model, Policy, Sections, TextLayer,
};
use qlm_format::Checkpoint;
use std::{path::Path, sync::Arc};

pub const RULES: &str = "../../apps/workbench/testmodel";
pub const PROGRAM: &str = "../qlm-cli/tests/fixtures/program_read/sentences";
/// A question of the program's own fixture, and its answer.
pub const QUESTION: &str =
    "WrenDQ has the jade key. The jade key opens the mill. WrenDQ routes WrenAQ WrenDQ. \
    WrenAQ routes WrenBQ WrenDQ. The gold key opens the tower. WrenCQ routes WrenDQ WrenBQ. \
    WrenBQ routes WrenBQ WrenAQ. WrenCQ has the gold key. The diamond is in the tower. | \
    WrenCQ gave the key to WrenDQ who passed it on";

pub fn frozen(path: &str) -> Whole {
    let ck = Checkpoint::open(Path::new(env!("CARGO_MANIFEST_DIR")).join(path)).unwrap();
    Whole {
        model: Model::from_checkpoint_base_only(&ck).unwrap(),
        sections: Sections::from_checkpoint(&ck).unwrap(),
        words: ck.vocab.clone(),
    }
}
/// The bits of every probability while the model reads a text and then goes on by itself, always with the likeliest
/// outcome. The names of the text get rows of their own first, as every reader of a text does it.
pub fn said(w: &Whole, texts: &[&str]) -> Vec<Vec<Vec<u64>>> {
    const GOES_ON: usize = 6;
    let one = |text: &&str| {
        let layer = TextLayer::for_sections(w.words.clone(), &w.sections).unwrap();
        let model = Arc::new(w.model.clone());
        let read = w.sections.occurrences.as_ref().unwrap();
        let bound = read.bind_prefix(&model, &layer, text).unwrap();
        let (c, model, layer) = match bound {
            Some(b) => (b.composition, Arc::new(b.model), b.text),
            None => {
                let c = Composition::from_sections(w.sections.clone(), &w.words).unwrap();
                (c, model, layer)
            }
        };
        let mut s = c.session(model, Policy::Threshold, MOST_WORDS).unwrap();
        let given = layer.encode(text).unwrap();
        let mut all = vec![];
        for at in 0..given.len() + GOES_ON {
            let p = s.next_log_probs().unwrap();
            let best = (0..p.len()).max_by(|a, b| p[*a].total_cmp(&p[*b])).unwrap();
            let (word, by) = match given.get(at) {
                Some(word) => (*word, Mode::Observed),
                None => (best as u32, Mode::Statistical),
            };
            s.push_from(word, by).unwrap();
            all.push(p.into_iter().map(f64::to_bits).collect());
        }
        all
    };
    texts.iter().map(one).collect()
}
fn reopened(store: &knotrail::ordered2::Store<'_>, at: Pin) -> Whole {
    open(store, at).unwrap().into()
}
/// The node of the occurrence read, in a model whose one stage it is.
pub fn the_read(s: &Revision<'_>) -> Id {
    s.one(s.one(MODEL_ID, role::STAGE).unwrap(), "content")
        .unwrap()
}
/// The node of each word, in the vocabulary's order.
fn words_of(s: &Revision<'_>) -> Vec<Id> {
    let vocabulary = s.one(MODEL_ID, role::VOCABULARY).unwrap();
    s.uses(vocabulary, role::WORD).unwrap()
}

#[test]
fn rules_answer_alike_after_reopening_and_follow_the_word_they_point_at() {
    let texts = [
        "Ben ate cake. After",
        "Lily gave Max an",
        "Kate ate plum pie. Jane gave",
        "Max gave Lily banana cake. After Max",
        "Ben ate. Ben",
    ];
    let was = frozen(RULES);
    let (mut store, at) = stored(&was.model, &was.sections, &was.words);
    let now = reopened(&store, at);
    assert!(now.sections == was.sections);
    let before = said(&was, &texts);
    assert_eq!(said(&now, &texts), before);

    // each rule that waits for a word waits for another one instead
    let edits: Vec<_> = {
        let s = revision(&store, at);
        let words = words_of(&s);
        let rules = s.uses(the_read(&s), "rule").unwrap().into_iter();
        let waiting = rules.filter_map(|r| Some((r, s.maybe_noted(r, "when", "back").unwrap()?.0)));
        waiting
            .map(|(rule, word)| {
                let other = *words.iter().find(|w| **w != word).unwrap();
                repoint(&s, rule, "when", 0, other)
            })
            .collect()
    };
    assert_eq!(edits.len(), 8);
    let mut changed = 0;
    for edit in edits {
        let next = edited(&mut store, at, &[edit]);
        changed += usize::from(said(&reopened(&store, next), &texts) != before);
    }
    assert!(changed > 0, "a rule acts on the word it points at");
    assert_eq!(said(&reopened(&store, at), &texts), before);
}

#[test]
fn a_program_answers_alike_after_reopening_and_says_the_words_it_points_at() {
    let was = frozen(PROGRAM);
    let (mut store, at) = stored(&was.model, &was.sections, &was.words);
    let now = reopened(&store, at);
    assert!(now.sections == was.sections);
    let before = said(&was, &[QUESTION]);
    assert_eq!(said(&now, &[QUESTION]), before);

    // the program's words for "gave" and "passed" change places
    let edits = {
        let s = revision(&store, at);
        let nodes = words_of(&s);
        let named = s.uses(the_read(&s), "symbol").unwrap();
        let of = |word: &str| {
            let node = nodes[was.words.iter().position(|w| w.trim() == word).unwrap()];
            (named.iter().position(|n| *n == node).unwrap(), node)
        };
        let (gave, passed) = (of("gave"), of("passed"));
        [(gave.0, passed.1), (passed.0, gave.1)]
            .map(|(place, to)| repoint(&s, the_read(&s), "symbol", place, to))
    };
    let next = edited(&mut store, at, &edits);
    assert_ne!(said(&reopened(&store, next), &[QUESTION]), before);
    assert_eq!(said(&reopened(&store, at), &[QUESTION]), before);
}
