//! The base model's commands: what they print is the same each time, and adds up.
mod common;

use common::{base, qlm, text, Tmp};

const WORDS: [&str; 4] = ["the", "dog", "ran", "."];
const SENTENCE: &str = "the dog ran .";
const REFUSED: i32 = 2;

fn said(args: &[&str]) -> String {
    let out = qlm(args);
    assert!(out.status.success(), "{args:?}: {}", text(&out.stderr));
    text(&out.stdout)
}

fn small(name: &str) -> (Tmp, String) {
    let (t, place) = base(name, &WORDS);
    let place = place.to_str().unwrap().to_string();
    (t, place)
}

#[test]
fn a_seed_repeats_its_samples_and_another_seed_does_not() {
    let (_t, model) = small("seeds");
    let sampled = |seed: &str| {
        said(&[
            "block",
            "generate",
            &model,
            "--seed",
            seed,
            "--samples",
            "8",
        ])
    };
    assert_eq!(sampled("7"), sampled("7"));
    assert_ne!(sampled("7"), sampled("8"));
}

/// Each token's cost in bits, as a command writes them.
fn costs(t: &Tmp, args: &[&str]) -> Vec<f64> {
    let out = t.0.join("costs");
    said(&[args, &["--tokens", out.to_str().unwrap()]].concat());
    let written = std::fs::read_to_string(out).unwrap();
    written.lines().map(|l| l.parse().unwrap()).collect()
}

#[test]
fn a_sentence_costs_the_same_whole_and_token_by_token() {
    let (t, model) = small("costs");
    let file = t.0.join("text");
    std::fs::write(&file, format!("{SENTENCE}\n")).unwrap();
    let file = file.to_str().unwrap();
    let whole = costs(&t, &["block", "score", &model, file]);
    let steps = costs(&t, &["story", "score", &model, file, "--max-tokens", "9"]);
    assert_eq!(
        whole.len(),
        WORDS.len() + 1,
        "one cost per word and one for the end"
    );
    assert_eq!(whole, steps);
    let mean = whole.iter().sum::<f64>() / whole.len() as f64;
    let traced = said(&["block", "trace", &model, SENTENCE]);
    assert!(
        traced.contains(&format!("{mean:.3} bits per word")),
        "{traced}"
    );
}

#[test]
fn the_name_of_the_unknown_word_is_one_token() {
    let (_t, place) = base("unknown", &["the", "<unk>", "ran"]);
    let model = place.to_str().unwrap();
    // each token has a row, and so have the end and the mean
    let rows = |sentence| said(&["block", "trace", model, sentence]).lines().count();
    assert_eq!(rows("the <unk> ran"), rows("the ran ran"));
    // a word the model does not have is that token too
    assert_eq!(rows("the zebra ran"), rows("the ran ran"));
}

#[test]
fn a_file_without_sentences_is_refused() {
    let (t, model) = small("empty");
    let file = t.0.join("text");
    std::fs::write(&file, "\n \n").unwrap();
    let out = qlm(&["block", "score", &model, file.to_str().unwrap()]);
    assert_eq!(out.status.code(), Some(REFUSED));
    assert!(text(&out.stderr).contains("no sentences"));
}
