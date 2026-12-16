//! The segmentation section (qlm_block::sections::segmentation) on a checkpoint: written and replaced as data, read by
//! the text layer, accepted by the base model loader; a checkpoint without it is segmented as `text/1`.

use qlm_block::sections::{self, segmentation::TEXT_1, Sections, SegmentationSection};
use qlm_block::spell::TextLayer;
use qlm_block::Model;
use qlm_format::text::{text_1, Fold, Letters, List, Segmentation, SegmentationError};
use qlm_format::{Array, Checkpoint};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

const SECTION: &str = "segmentation";
const FEATURE: &str = "segmentation/1";

struct Tmp(PathBuf);
impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn tmp(tag: &str) -> Tmp {
    let d = std::env::temp_dir().join(format!("qlm-segmentation-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    Tmp(d)
}

/// A base the base model loader cannot run (no model arrays): enough for the section's read and write.
fn base(t: &Tmp) -> Checkpoint {
    let p = t.0.join("base");
    let vocab: Vec<String> = ["café", "caf", "é", "the", "<unk>"]
        .map(String::from)
        .to_vec();
    let arrays = BTreeMap::from([("w".to_string(), Array::new(vec![2], vec![0.5, -1.0]))]);
    qlm_format::write(
        &p,
        &arrays,
        &vocab,
        json!({"d": 2, "requires": []}),
        json!({}),
        json!({}),
        "then",
    )
    .unwrap();
    Checkpoint::open(&p).unwrap()
}

/// Letters and a fold as a writer declares them (here from std's tables below U+3000; the engine consults none), with
/// Arabic-Indic digits, the combining diacritics and the Devanagari signs as marks, and ZWNJ/ZWJ.
fn text_2() -> SegmentationSection {
    let cps = || (0u32..0x3000).filter_map(char::from_u32);
    let mut letters: Vec<(char, char)> = Vec::new();
    for c in cps().filter(|c| c.is_alphabetic() && !c.is_numeric()) {
        match letters.last_mut() {
            Some((_, hi)) if *hi as u32 + 1 == c as u32 => *hi = c,
            _ => letters.push((c, c)),
        }
    }
    let fold = cps()
        .map(|c| (c, c.to_lowercase().collect::<String>()))
        .filter(|(c, l)| *l != c.to_string())
        .collect();
    SegmentationSection {
        name: "text/2".into(),
        segmentation: Segmentation {
            fold: Fold::Declared(fold),
            letters: Letters::Declared(letters),
            digit_zeros: vec!['0', '\u{660}'],
            marks: vec![
                ('\u{300}', '\u{36f}'),
                ('\u{900}', '\u{903}'),
                ('\u{93a}', '\u{94f}'),
            ],
            joiners: vec!['\u{200c}', '\u{200d}'],
            unicode: Some("written-by-test".into()),
        },
    }
}

fn with(s: SegmentationSection) -> Sections {
    Sections {
        segmentation: Some(s),
        ..Sections::default()
    }
}

fn provenance() -> BTreeMap<String, Value> {
    BTreeMap::from([(
        SECTION.to_string(),
        json!({"writer": "tests/segmentation.rs", "sources": []}),
    )])
}

fn layer(ck: &Checkpoint) -> TextLayer {
    let s = Sections::from_checkpoint(ck).unwrap();
    TextLayer::of_checkpoint(ck.vocab.clone(), s.spell.as_ref(), s.segmentation.as_ref()).unwrap()
}

#[test]
fn a_checkpoint_without_the_section_is_text_1() {
    let t = tmp("none");
    let b = base(&t);
    let l = layer(&b);
    assert_eq!(l.segmentation(), &SegmentationSection::text_1());
    assert_eq!(l.segmentation().name, TEXT_1);
    assert_eq!(l.tokens("Café"), vec!["caf", "é"]);
    assert_eq!(l.encode("Café").unwrap(), vec![1, 2]);
}

#[test]
fn the_section_is_written_replaced_and_read_by_the_text_layer() {
    let t = tmp("write");
    let b = base(&t);
    let out = t.0.join("text2");
    let id = sections::write(&b, &out, &with(text_2()), &provenance(), &[], "now").unwrap();
    let ck = Checkpoint::open(&out).unwrap();
    assert_eq!(ck.id, id);
    assert!(ck.requires().unwrap().contains(&FEATURE.to_string()));
    let l = layer(&ck);
    assert_eq!(l.segmentation(), &text_2());
    assert_eq!(l.tokens("Café"), vec!["café"]);
    assert_eq!(l.encode("Café the").unwrap(), vec![0, 3]);
    // declared marks continue their word: decomposed é, a virama, İstanbul's dot
    let decomposed = "cafe\u{301}";
    assert_eq!(l.tokens(decomposed), vec![decomposed]);
    let hindi = "\u{928}\u{92e}\u{938}\u{94d}\u{924}\u{947}";
    assert_eq!(l.tokens(hindi), vec![hindi]);
    assert_eq!(l.tokens("İstanbul"), vec!["i\u{307}stanbul"]);
    // ASCII is cut as before
    assert_eq!(
        l.tokens("The cat, 22 times!"),
        b_tokens("The cat, 22 times!")
    );

    // replaced by text/1 as data: the parent's section gone, the new one read
    let back = t.0.join("back");
    sections::replace(
        &ck,
        &back,
        &with(SegmentationSection::text_1()),
        &provenance(),
        Some("t1"),
        "now",
    )
    .unwrap();
    let back = Checkpoint::open(&back).unwrap();
    assert_eq!(layer(&back).tokens("Café"), vec!["caf", "é"]);
    assert_eq!(back.config(SECTION).unwrap()["name"], json!(TEXT_1));
    let parents = &back.provenance()["parents"];
    assert_eq!(parents[0]["replaced"], json!([SECTION]));
}

fn b_tokens(s: &str) -> Vec<String> {
    qlm_format::text::tokenize_with(&text_1(), s)
}

/// The section is text data: the base model loader accepts a checkpoint carrying it (it refuses composition sections).
#[test]
fn the_base_model_loader_accepts_the_section() {
    let t = tmp("model");
    let b = base(&t);
    let out = t.0.join("text2");
    sections::write(&b, &out, &with(text_2()), &provenance(), &[], "now").unwrap();
    let e = Model::from_checkpoint(&Checkpoint::open(&out).unwrap())
        .unwrap_err()
        .to_string();
    assert!(!e.contains(qlm_block::model::COMPOSED_REFUSED), "{e}");
    assert!(
        qlm_block::model::composition_features(&Checkpoint::open(&out).unwrap())
            .unwrap()
            .is_empty()
    );
}

/// The recorded Unicode version is provenance: a section recording another version loads and cuts text the same.
#[test]
fn another_recorded_unicode_version_loads() {
    let t = tmp("unicode");
    let b = base(&t);
    let out = t.0.join("text2");
    sections::write(&b, &out, &with(text_2()), &provenance(), &[], "now").unwrap();
    let mut ck = Checkpoint::open(&out).unwrap();
    let cfg = ck.manifest["config"].as_object_mut().unwrap();
    cfg.get_mut(SECTION).unwrap()["unicode"] = json!("1.0.0");
    let s = Sections::from_checkpoint(&ck).unwrap();
    let l = TextLayer::of_checkpoint(ck.vocab.clone(), s.spell.as_ref(), s.segmentation.as_ref())
        .unwrap();
    assert_eq!(l.tokens("Café"), vec!["café"]);
}

#[test]
fn the_text_layer_refuses_a_malformed_segmentation() {
    let mut s = text_2();
    s.segmentation.joiners = vec!['b', 'a'];
    let e = TextLayer::closed(vec!["a".into()])
        .unwrap()
        .with_segmentation(s)
        .unwrap_err();
    assert_eq!(
        e,
        SegmentationError::Order {
            list: List::Joiners,
            at: 'a'
        }
    );
}

/// A checkpoint that has the section cannot be given a second one by `write`: changing it is a `replace`.
#[test]
fn a_second_write_of_the_section_is_refused() {
    let t = tmp("twice");
    let b = base(&t);
    let once = t.0.join("once");
    sections::write(&b, &once, &with(text_2()), &provenance(), &[], "now").unwrap();
    let once = Checkpoint::open(&once).unwrap();
    let twice = t.0.join("twice");
    let r = sections::write(&once, &twice, &with(text_2()), &provenance(), &[], "now");
    assert!(r.is_err(), "a second write was accepted");
    assert!(!twice.exists() || Checkpoint::open(&twice).is_err());
}
