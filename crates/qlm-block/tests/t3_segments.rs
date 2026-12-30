//! T3 design check, run by hand (`--ignored`; it fails, not passes, without QLM_T3_MANIFEST and QLM_T3_TEXTS): on
//! every word prefix of the texts, the frame's records, sentences and question assembled from segments parsed once
//! equal quantity::quantity_state of the whole frame. A closed segment is cached by its END token only, as the engine
//! marks it, and a later segment with the same end reads the cached mentions inside its own range. Frames whose words
//! do not split into the frame's tokens one by one are skipped (the engine parses those whole) and counted.
//!
//! The engine's own FrameState is checked against the same exact path at every read in debug builds
//! (frame_state.rs `same_structure`), so the suite and a debug-assertion build run over the gate texts exercise it.

use qlm_alu::{Alu, Limits};
use qlm_block::quantity::mention::{
    frame_records, parse_segment, question, sentences, FrameSegment, Mention,
};
use qlm_block::quantity::{frame, NumeralTokens, QuantityLexicon};
use std::collections::HashMap;

fn lex_from(v: &serde_json::Value) -> QuantityLexicon {
    let list = |k: &str| -> Vec<String> {
        (v[k].as_array().unwrap().iter())
            .map(|x| x.as_str().unwrap().to_string())
            .collect()
    };
    let set = |k: &str| -> std::collections::HashSet<String> { list(k).into_iter().collect() };
    let map = |k: &str| -> HashMap<String, qlm_alu::Value> {
        (v[k].as_object().unwrap().iter())
            .map(|(a, b)| (a.clone(), b.as_str().unwrap().parse().unwrap()))
            .collect()
    };
    QuantityLexicon {
        number_words: map("number_words"),
        max_chars: v["max_chars"].as_u64().unwrap() as usize,
        prefixes: list("prefixes"),
        scale_after: map("scale_after"),
        sentence_end: set("sentence_end"),
        question_end: set("question_end"),
        not_in_question: set("not_in_question"),
        frame_labels: set("frame_labels"),
        label_sep: v["label_sep"].as_str().unwrap().to_string(),
        frame_window: v["frame_window"].as_u64().unwrap() as usize,
    }
}

#[test]
#[ignore = "needs the manifest of an archived model with a numeric read, and numeric texts"]
fn frame_records_from_segments_equal_the_frame_parse() {
    let (Ok(man), Ok(texts)) = (
        std::env::var("QLM_T3_MANIFEST"),
        std::env::var("QLM_T3_TEXTS"),
    ) else {
        panic!("set QLM_T3_MANIFEST (the manifest of an archived model with a numeric read) and QLM_T3_TEXTS (jsonl paths)");
    };
    let m: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(man).unwrap()).unwrap();
    let lex = lex_from(&m["config"]["numeric_read"]["lexicon"]);
    let read = &m["config"]["numeric_read"]["read"];
    let end_word = read["end_word"].as_str().unwrap().to_string();
    let tokens = NumeralTokens {
        prefixes: lex.prefixes.clone(),
        group_sep: read["group_sep"].as_str().and_then(|s| s.chars().next()),
        group_len: read["group_len"].as_u64().unwrap() as usize,
        decimal_sep: read["decimal_sep"].as_str().and_then(|s| s.chars().next()),
    };
    let alu = Alu::new(Limits::bounded(4096, 1 << 16));
    let (
        mut prefixes,
        mut equal,
        mut differ,
        mut split_differs,
        mut fresh_tokens,
        mut cached_tokens,
    ) = (0, 0, 0, 0, 0usize, 0usize);
    let mut shown = 0;
    for path in texts.split(',') {
        for line in std::fs::read_to_string(path).unwrap().lines() {
            let j: serde_json::Value = serde_json::from_str(line).unwrap();
            let text = j["prompt"].as_str().or(j["text"].as_str()).unwrap_or("");
            let words: Vec<String> = qlm_block::spell::tokenize(text);
            // the document's tokens, each with its word; segment starts (token indices)
            let mut toks: Vec<String> = Vec::new();
            let mut first_tok: Vec<usize> = Vec::new(); // first token of each word
            for w in &words {
                first_tok.push(toks.len());
                if *w != end_word {
                    toks.extend(tokens.split(w));
                }
            }
            first_tok.push(toks.len());
            let mut starts = vec![0usize];
            for (i, t) in toks.iter().enumerate() {
                if lex.sentence_end.contains(t) {
                    starts.push(i + 1);
                }
            }
            for i in 0..words.len().saturating_sub(1) {
                if lex.frame_labels.contains(&words[i])
                    && words[i + 1] == lex.label_sep
                    && i + 2 <= words.len()
                {
                    starts.push(first_tok[i + 2]);
                }
            }
            starts.sort_unstable();
            starts.dedup();
            // closed segments, parsed once
            // keyed by the segment's end token: (its start, its mentions with positions from that start)
            let mut cache: HashMap<usize, (usize, Vec<Mention>)> = HashMap::new();
            for n in 1..=words.len() {
                let w = &words[..n];
                let r = frame(w, &lex);
                let fr: Vec<&str> = (w[r.clone()].iter())
                    .filter(|x| **x != end_word)
                    .map(|x| x.as_str())
                    .collect();
                let whole = tokens.split(&fr.join(" "));
                let want = qlm_block::quantity::quantity_state(&whole, &lex, &alu).unwrap();
                prefixes += 1;
                let (a, b) = (first_tok[r.start], first_tok[r.end]);
                if toks[a..b] != whole[..] {
                    split_differs += 1;
                    continue;
                }
                // the frame's sentences as segments: within [a, b), cut at segment starts and sentence ends
                let local = sentences(&toks[a..b], &lex);
                let mut segs: Vec<(usize, usize)> = Vec::new();
                for s in local {
                    segs.push((a + s.start, a + s.end));
                }
                let mut mentions: Vec<Vec<Mention>> = Vec::new();
                for &(s, e) in &segs {
                    // closed: starts on a segment start and ends at a sentence end within the prefix
                    let closed =
                        starts.binary_search(&s).is_ok() && lex.sentence_end.contains(&toks[e - 1]);
                    let ms = if closed {
                        cached_tokens += e - s;
                        let (s0, ms) = cache
                            .entry(e)
                            .or_insert_with(|| (s, parse_segment(&toks[s..e], &lex, &alu).unwrap()))
                            .clone();
                        // the mentions inside this segment's own range, placed from its start
                        (ms.into_iter())
                            .filter(|m| s0 + m.position >= s)
                            .map(|m| Mention {
                                position: s0 + m.position - s,
                                ..m
                            })
                            .collect()
                    } else {
                        fresh_tokens += e - s;
                        parse_segment(&toks[s..e], &lex, &alu).unwrap()
                    };
                    mentions.push(ms);
                }
                let fs: Vec<FrameSegment> = (segs.iter().zip(&mentions))
                    .map(|(&(s, e), m)| FrameSegment {
                        tokens: &toks[s..e],
                        mentions: m,
                    })
                    .collect();
                let got: Vec<_> = frame_records(&fs, &lex)
                    .into_iter()
                    .map(|r| r.record)
                    .collect();
                let got_sentences: Vec<_> = segs.iter().map(|&(s, e)| s - a..e - a).collect();
                if got == want.records
                    && got_sentences == want.sentences
                    && question(&fs, &lex) == want.question
                {
                    equal += 1;
                } else {
                    differ += 1;
                    if shown < 5 {
                        shown += 1;
                        eprintln!(
                            "DIFFER {:?}\n want {:?}\n got {:?}",
                            fr.join(" "),
                            want.records,
                            got
                        );
                    }
                }
            }
        }
    }
    eprintln!("prefixes {prefixes} equal {equal} differ {differ} split_differs {split_differs}; tokens parsed fresh {fresh_tokens}, from closed segments {cached_tokens}");
    assert_eq!(differ, 0);
    assert_eq!(
        prefixes,
        equal + split_differs,
        "every prefix compared or counted as skipped"
    );
}
