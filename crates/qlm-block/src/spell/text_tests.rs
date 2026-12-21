use super::*;

fn vocab(ws: &[&str]) -> Vec<String> {
    ws.iter().map(|w| w.to_string()).collect()
}

/// the dog ran . , ! ? " ( ) $ % ' s <unk>   (V = 16, END = 16)
fn words() -> Vec<String> {
    vocab(&[
        "the", "dog", "ran", ".", ",", "!", "?", "\"", "(", ")", "$", "%", "'", "s", "<unk>", "a",
    ])
}

fn closed() -> TextLayer {
    TextLayer::closed(words()).unwrap()
}

fn open() -> TextLayer {
    let sv = SpellVocab::new(
        17,
        14,
        "abcdefghijklmnopqrstuvwxyz0123456789?".chars().collect(),
        36,
    )
    .unwrap();
    TextLayer::open(words(), sv, SENTENCES_1).unwrap()
}

fn ends(text: &str) -> Vec<Option<String>> {
    sentence_words(text)
        .into_iter()
        .map(|w| match w {
            TextWord::Word(w) => Some(w),
            TextWord::End => None,
        })
        .collect()
}

fn s(w: &str) -> Option<String> {
    Some(w.to_string())
}

#[test]
fn sentence_ends_follow_terminals_and_closing_quotes() {
    assert_eq!(
        ends("The dog ran. A dog"),
        [s("the"), s("dog"), s("ran"), s("."), None, s("a"), s("dog")]
    );
    // no end at the end of the text, nor between a terminal and its closing quote
    assert_eq!(ends("ran."), [s("ran"), s(".")]);
    assert_eq!(
        ends("\"Ran!\" The"),
        [s("\""), s("ran"), s("!"), s("\""), None, s("the")]
    );
    assert_eq!(ends("ran!\""), [s("ran"), s("!"), s("\"")]);
    // a quote not after a terminal is no end; repeated terminals each end a sentence
    assert_eq!(ends("a\" b"), [s("a"), s("\""), s("b")]);
    assert_eq!(ends("a?! b"), [s("a"), s("?"), None, s("!"), None, s("b")]);
    assert!(ends("").is_empty());
    assert!(ends(" \n\t ").is_empty());
}

#[test]
fn closed_encode_maps_unknown_words_to_unk() {
    let t = closed();
    assert_eq!(t.end(), 16);
    assert_eq!(t.n_ids(), 17);
    assert_eq!(
        t.encode("The dog ran. A cat!").unwrap(),
        [0, 1, 2, 3, 16, 15, 14, 5]
    );
    assert_eq!(t.ids(&["dog", "cat"]).unwrap(), [1, 14]);
    assert_eq!(t.encode("").unwrap(), Vec::<u32>::new());
}

#[test]
fn closed_without_unk_refuses_unknown_words() {
    let t = TextLayer::closed(vocab(&["a", "."])).unwrap();
    assert_eq!(t.unk(), None);
    assert!(t
        .encode("a b")
        .unwrap_err()
        .to_string()
        .contains("\"b\" is not in the vocabulary"));
    assert!(t.ids(&["b"]).is_err());
    assert_eq!(t.encode("a. a").unwrap(), [0, 1, 2, 0]);
}

#[test]
fn decode_joins_words_and_drops_spaces_around_punctuation() {
    let t = closed();
    let d = |ids: &[u32]| t.decode(ids).unwrap();
    assert_eq!(d(&[0, 1, 2, 3, 16, 15, 1]), "the dog ran.\na dog");
    assert_eq!(d(&[0, 4, 1, 5, 6, 9, 11, 12, 13]), "the, dog!?)%' s");
    assert_eq!(d(&[8, 0, 10, 1]), "(the $dog");
    assert_eq!(d(&[8, 8, 0]), "((the");
    assert_eq!(d(&[16, 16, 0, 16]), "\n\nthe\n");
    assert_eq!(d(&[]), "");
}

#[test]
fn closed_decode_refuses_ids_past_end() {
    let e = closed().decode(&[0, 17, 99]).unwrap_err();
    assert!(e.contains("[17, 99]") && e.contains("END = 16"), "{e}");
}

#[test]
fn open_encode_spells_unknown_words_and_the_literal_unk() {
    let t = open();
    assert_eq!(t.n_ids(), 17 + 2 + 37);
    let (sp, eow, c0) = (17, 18, 19);
    assert_eq!(
        t.encode("the cat.").unwrap(),
        [0, sp, c0 + 2, c0, c0 + 19, eow, 3]
    );
    assert_eq!(
        t.encode("<unk>"),
        Err(EncodeError::UnsupportedCharacter('<'))
    );
    let mut prefix = vec![0];
    assert_eq!(
        t.append_word("abé", &mut prefix),
        Err(EncodeError::UnsupportedCharacter('é'))
    );
    assert_eq!(prefix, [0]);
    assert_eq!(
        t.encode("the cat æ"),
        Err(EncodeError::UnsupportedCharacter('æ'))
    );
}

#[test]
fn open_decode_reassembles_spelled_words() {
    let t = open();
    let ids = t.encode("The cat ran. A zebra! 42 dogs").unwrap();
    assert_eq!(t.decode(&ids).unwrap(), "the cat ran.\na zebra!\n42 dogs");
    // an unfinished spelled word is kept; SPELL restarts a word; in-range controls outside a spelling are skipped
    let (sp, eow, c0) = (17, 18, 19);
    assert_eq!(t.decode(&[0, sp, c0, c0 + 1]).unwrap(), "the ab");
    assert_eq!(t.decode(&[sp, c0, sp, c0 + 1, eow]).unwrap(), "b");
    assert_eq!(t.decode(&[eow, c0, 0]).unwrap(), "the");
    // a base id inside a spelled word is passed through; the word goes on
    assert_eq!(t.decode(&[sp, c0, 1, c0 + 1, eow]).unwrap(), "dog ab");
    // an empty spelled word decodes to nothing; an unfinished empty one is dropped
    assert_eq!(t.decode(&[0, sp, eow, 1]).unwrap(), "the  dog");
    assert_eq!(t.decode(&[0, sp]).unwrap(), "the");
}

#[test]
fn open_decode_keeps_base_unk_and_falls_back_when_counts_disagree() {
    let t = open();
    let (sp, eow, c0) = (17, 18, 19);
    assert_eq!(t.decode(&[14, sp, c0, eow]).unwrap(), "<unk> a");
    let mut ids = vec![sp, c0 + 23, eow, 14];
    ids.extend(t.spell_vocab().unwrap().spell("y").unwrap());
    assert_eq!(t.decode(&ids).unwrap(), "x <unk> y");
    // a vocabulary word containing "<unk>" makes the counts disagree: the base text is kept
    let v = vocab(&["a<unk>b", "<unk>"]);
    let sv = SpellVocab::new(3, 1, "ab".chars().collect(), 1).unwrap();
    let t2 = TextLayer::open(v, sv, SENTENCES_1).unwrap();
    assert_eq!(t2.decode(&[0, 3, 5, 4]).unwrap(), "a<unk>b <unk>");
}

#[test]
fn open_refuses_inconsistent_spell_sections() {
    let alpha: Vec<char> = "ab".chars().collect();
    let sv = |base, unk| SpellVocab::new(base, unk, alpha.clone(), 1).unwrap();
    let e = TextLayer::open(words(), sv(17, 14), "sentences/2").unwrap_err();
    assert!(e.contains("sentences/2"), "{e}");
    assert!(TextLayer::open(words(), sv(16, 14), SENTENCES_1)
        .unwrap_err()
        .contains("spell base 16"));
    assert!(TextLayer::open(words(), sv(17, 0), SENTENCES_1)
        .unwrap_err()
        .contains("unknown token 0"));
    assert!(TextLayer::open(vocab(&["a"]), sv(2, 0), SENTENCES_1).is_err());
}

#[test]
fn unicode_and_whitespace_runs_are_tokenised_like_ts_prep() {
    let t = open();
    let input = "Café  naïve\t\tdog\u{2029}é 3.5%";
    assert_eq!(
        t.tokens(input),
        ["caf", "é", "na", "ï", "ve", "dog", "é", "3", ".", "5", "%"]
    );
    assert_eq!(t.encode(input), Err(EncodeError::UnsupportedCharacter('é')));
    let ids = t.encode("cat\t\tdog\u{2029}3.5%").unwrap();
    assert_eq!(t.decode(&ids).unwrap(), "cat dog 3.\n5%");
    assert_eq!(closed().encode("ÉÉ").unwrap(), [14, 14]);
}

#[test]
fn document_prefix_and_training_differ_only_by_final_end() {
    let words = vocab(&["Tom", "tom", ".", "?", "+", "π", "!", "<unk>"]);
    let layer = TextLayer::closed_named(words, TextLayer::DOCUMENT_1).unwrap();
    let input = "Tom.\t tom?\nπ++!";
    assert_eq!(
        layer.tokens(input),
        ["Tom", ".", "tom", "?", "π", "+", "+", "!"]
    );
    let prefix = layer.encode(input).unwrap();
    assert_eq!(prefix, [0, 2, 1, 3, 5, 4, 4, 6]);
    assert_eq!(layer.ids(&layer.tokens(input)).unwrap(), prefix);
    assert_eq!(
        layer.encode_document(input).unwrap(),
        [0, 2, 1, 3, 5, 4, 4, 6, 8]
    );
    assert!(layer.encode("TOM").is_err());
    assert!(TextLayer::closed_named(vec![], "document/2").is_err());
}

#[test]
fn document_policy_preserves_every_ascii_punctuation_and_non_ascii_surface() {
    let layer = TextLayer::closed_named(vec![], TextLayer::DOCUMENT_1).unwrap();
    let marks: String = (0u8..=127)
        .filter(u8::is_ascii_punctuation)
        .map(char::from)
        .collect();
    assert_eq!(
        layer.tokens(&marks),
        marks.chars().map(|c| c.to_string()).collect::<Vec<_>>()
    );
    assert_eq!(layer.tokens("a−π\u{a0}b"), ["a−π\u{a0}b"]);
}

#[test]
fn duplicate_vocabulary_is_rejected() {
    for word in ["a", "<unk>", "π"] {
        assert!(TextLayer::closed(vocab(&[word, "b", word])).is_err());
        assert!(TextLayer::closed_named(vocab(&[word, word]), TextLayer::DOCUMENT_1).is_err());
    }
    assert!(TextLayer::closed(vocab(&["A", "a", "é", "e\u{301}"])).is_ok());
}
#[test]
fn invalid_open_ids_refuse_even_inside_spelling() {
    let layer = open();
    for id in [layer.n_ids() as u32, 9999, u32::MAX] {
        assert!(layer.decode(&[0, id, 1]).is_err());
        assert!(layer.decode(&[17, 19, id, 18]).is_err());
    }
}
