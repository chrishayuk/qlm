//! The frame's words, split one by one, place its tokens or refuse the frame (T1.2c-b).

use super::frame_state::{split_words, FrameRefusal, SPLIT_REFUSED};

fn s(x: &[&str]) -> Vec<String> {
    x.iter().map(|w| w.to_string()).collect()
}

/// A splitter that separates a trailing "." from a word.
fn split(w: &str) -> Vec<String> {
    match w.strip_suffix('.') {
        Some(head) if !head.is_empty() => vec![head.to_string(), ".".to_string()],
        _ => vec![w.to_string()],
    }
}

#[test]
fn words_that_split_into_the_tokens_place_each_token() {
    let words = s(&["tom", "had", "3.", "END", "how"]);
    let tokens = s(&["tom", "had", "3", ".", "how"]);
    let at = split_words(&words, 0..5, "END", &tokens, split).unwrap();
    assert_eq!(at.len(), 5);
}

#[test]
fn a_frame_whose_words_do_not_split_into_its_tokens_is_refused() {
    let words = s(&["tom", "had", "3."]);
    // the whole text tokenised differently (one token "3." where the words give "3", ".")
    let tokens = s(&["tom", "had", "3."]);
    let r = split_words(&words, 0..3, "END", &tokens, split).unwrap_err();
    assert_eq!(
        r,
        FrameRefusal::Split {
            at: 2,
            placed: 2,
            tokens: 3
        }
    );
    assert!(String::from(r).starts_with(SPLIT_REFUSED));
}

#[test]
fn too_few_or_too_many_tokens_are_refused() {
    let words = s(&["tom", "had"]);
    assert!(split_words(&words, 0..2, "END", &s(&["tom"]), split).is_err());
    assert!(split_words(&words, 0..2, "END", &s(&["tom", "had", "3"]), split).is_err());
    // an empty frame places nothing and is not refused
    assert_eq!(
        split_words(&words, 0..0, "END", &[], split).unwrap(),
        vec![]
    );
}
