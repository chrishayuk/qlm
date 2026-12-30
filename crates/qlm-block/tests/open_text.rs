//! The open text layer against the research code it was made from (fixtures/open_text.json, whose generator runs no
//! part of the engine): the words of a text, their ids with unknown words spelled, and the text of any ids.

use qlm_block::spell::SENTENCES_1;
use qlm_block::{SpellVocab, TextLayer, TextWord};
use serde::Deserialize;

#[derive(Deserialize)]
struct Recorded {
    alphabet: String,
    fallback: usize,
    vocabularies: Vec<Vocabulary>,
}
#[derive(Deserialize)]
struct Vocabulary {
    name: String,
    vocab: Vec<String>,
    unk: u32,
    texts: Vec<Text>,
    ids: Vec<Ids>,
}
/// `ids` is none where a word has a character that cannot be spelled.
#[derive(Deserialize)]
struct Text {
    text: String,
    words: Vec<Option<String>>,
    ids: Option<Vec<u32>>,
    back: Option<String>,
}
/// `text` is none where an id names nothing.
#[derive(Deserialize)]
struct Ids {
    ids: Vec<u32>,
    text: Option<String>,
}

fn layer(r: &Recorded, v: &Vocabulary) -> TextLayer {
    let base = v.vocab.len() + 1;
    let symbols = r.alphabet.chars().collect();
    let spell = SpellVocab::new(base, v.unk, symbols, r.fallback).unwrap();
    TextLayer::open(v.vocab.clone(), spell, SENTENCES_1).unwrap()
}

#[test]
fn the_open_text_layer_is_the_research_codes() {
    let r: Recorded = serde_json::from_str(include_str!("fixtures/open_text.json")).unwrap();
    let (mut spelled, mut refused) = (0, 0);
    for v in &r.vocabularies {
        let layer = layer(&r, v);
        for t in &v.texts {
            let words = layer.words(&t.text).into_iter().map(|w| match w {
                TextWord::Word(w) => Some(w),
                TextWord::End => None,
            });
            assert_eq!(
                words.collect::<Vec<_>>(),
                t.words,
                "{}: {:?}",
                v.name,
                t.text
            );
            let ids = layer.encode(&t.text).ok();
            assert_eq!(ids, t.ids, "{}: {:?}", v.name, t.text);
            match ids {
                Some(ids) => {
                    spelled += usize::from(ids.iter().any(|i| *i as usize > v.vocab.len()));
                    assert_eq!(layer.decode(&ids).ok(), t.back, "{}: {:?}", v.name, t.text);
                }
                None => refused += 1,
            }
        }
        for i in &v.ids {
            assert_eq!(layer.decode(&i.ids).ok(), i.text, "{}: {:?}", v.name, i.ids);
            refused += usize::from(i.text.is_none());
        }
    }
    assert!(
        spelled > 40 && refused > 30,
        "{spelled} spelled, {refused} refused"
    );
}
