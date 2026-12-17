//! Quantity mentions (T3): a segment parsed once, and a frame's records assembled from its segments. Contract, limits
//! and parity with the whole-frame parse.

use qlm_alu::{Alu, Limits};
use qlm_block::quantity::mention::{
    frame_records, parse_segment, question, sentences, FrameSegment,
};
use qlm_block::quantity::{NumeralTokens, QuantityLexicon};

fn lex() -> QuantityLexicon {
    QuantityLexicon {
        number_words: [("three", "3"), ("twice", "2"), ("half", "1/2")]
            .map(|(a, b)| (a.to_string(), b.parse().unwrap()))
            .into(),
        max_chars: 40,
        prefixes: vec!["$".into()],
        scale_after: [("%".to_string(), "1/100".parse().unwrap())].into(),
        sentence_end: [".", "?", "!"].map(String::from).into(),
        question_end: ["?".to_string()].into(),
        not_in_question: ["twice", "half"].map(String::from).into(),
        frame_labels: ["question".to_string()].into(),
        label_sep: ":".into(),
        frame_window: 200,
    }
}

fn toks(s: &str) -> Vec<String> {
    NumeralTokens {
        prefixes: vec!["$".into()],
        group_sep: Some(','),
        group_len: 3,
        decimal_sep: Some('.'),
    }
    .split(s)
}

fn alu() -> Alu {
    Alu::new(Limits::bounded(4096, 1 << 16))
}

#[test]
fn a_segment_gives_its_mentions_with_their_lexicon_facts() {
    let m = parse_segment(
        &toks("tom has $5 , three apples and 20 % of twice that ."),
        &lex(),
        &alu(),
    )
    .unwrap();
    let got: Vec<(String, usize, bool, bool)> = (m.iter())
        .map(|x| (x.value.to_string(), x.position, x.word, x.skip_in_question))
        .collect();
    assert_eq!(
        got,
        [
            ("5", 2, false, false),
            ("3", 4, true, false),
            ("1/5", 7, false, false),
            ("2", 10, true, true)
        ]
        .map(|(v, p, w, s)| (v.to_string(), p, w, s))
    );
    assert!(parse_segment(&Vec::<String>::new(), &lex(), &alu())
        .unwrap()
        .is_empty());
    assert!(parse_segment(&toks("no numbers here ."), &lex(), &alu())
        .unwrap()
        .is_empty());
}

#[test]
fn a_scale_the_alu_refuses_drops_the_mention() {
    // 10^30 % needs a product past 64 result bits: refused, so not a mention (as the whole-frame parse)
    let tight = Alu::new(Limits::bounded(64, 1 << 16));
    let t = toks("1000000000000000000000000000000 % .");
    assert!(parse_segment(&t, &lex(), &tight).unwrap().is_empty());
    assert_eq!(
        qlm_block::transitional::quantity_state(&t, &lex(), &tight)
            .unwrap()
            .records
            .len(),
        0
    );
    assert_eq!(parse_segment(&t, &lex(), &alu()).unwrap().len(), 1);
}

#[test]
fn the_question_filter_applies_to_the_frames_question_only() {
    let segs: Vec<Vec<String>> = vec![toks("half of 8 ."), toks("twice 3 ?"), toks("half 4")];
    let mentions: Vec<_> = segs
        .iter()
        .map(|s| parse_segment(s, &lex(), &alu()).unwrap())
        .collect();
    let view = |k: usize| -> Vec<FrameSegment> {
        (segs.iter().zip(&mentions).take(k))
            .map(|(t, m)| FrameSegment {
                tokens: t,
                mentions: m,
            })
            .collect()
    };
    // the question is the last segment ending in "?" (segment 1), even with a later unterminated one
    assert_eq!(question(&view(3), &lex()), Some(1));
    let vals = |k| -> Vec<String> {
        frame_records(&view(k), &lex())
            .iter()
            .map(|r| r.record.value.to_string())
            .collect()
    };
    assert_eq!(vals(3), ["1/2", "8", "3", "1/2", "4"]);
    // without a question token the last segment is the question
    assert_eq!(question(&view(1), &lex()), Some(0));
    assert_eq!(vals(1), ["8"]);
    assert_eq!(question(&[], &lex()), None);
    assert!(frame_records(&[], &lex()).is_empty());
}

#[test]
fn sentences_split_as_the_whole_parse_does() {
    let t = toks("a 1 . b 2 ? c 3");
    assert_eq!(sentences(&t, &lex()), vec![0..3, 3..6, 6..8]);
    assert_eq!(
        sentences(&Vec::<String>::new(), &lex()),
        Vec::<std::ops::Range<usize>>::new()
    );
}

/// Parity on every prefix of a few texts: segments parsed once and assembled equal the whole parse.
#[test]
fn assembled_records_equal_the_whole_parse_on_every_prefix() {
    for text in [
        "tom has 3 apples . he gets twice 4 more ? half of them are 20 % red .",
        "$1,200 and three . half ? twice",
        "no numbers at all . none ?",
    ] {
        let all = toks(text);
        for n in 0..=all.len() {
            let t = &all[..n];
            let whole = qlm_block::transitional::quantity_state(t, &lex(), &alu()).unwrap();
            let ranges = sentences(t, &lex());
            let mentions: Vec<_> = ranges
                .iter()
                .map(|r| parse_segment(&t[r.clone()], &lex(), &alu()).unwrap())
                .collect();
            let segs: Vec<FrameSegment> = (ranges.iter().zip(&mentions))
                .map(|(r, m)| FrameSegment {
                    tokens: &t[r.clone()],
                    mentions: m,
                })
                .collect();
            let got: Vec<_> = frame_records(&segs, &lex())
                .into_iter()
                .map(|r| r.record)
                .collect();
            assert_eq!(got, whole.records, "{text:?} to {n}");
            assert_eq!(question(&segs, &lex()), whole.question);
        }
    }
}
