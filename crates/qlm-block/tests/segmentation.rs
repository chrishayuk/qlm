//! The segmentation section (qlm_block::sections::segmentation) on a checkpoint: written and replaced as data, read by
//! the text layer, accepted by the base model loader; a checkpoint without it is segmented as `text/1`.

use qlm_block::sections::{self, segmentation::TEXT_1, Sections, SegmentationSection};
use qlm_block::spell::TextLayer;
use qlm_block::Model;
use qlm_format::text::{text_1, unicode_version, Letters, Segmentation};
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

fn text_2() -> SegmentationSection {
    SegmentationSection {
        name: "text/2".into(),
        segmentation: Segmentation {
            fold_case: true,
            letters: Letters::Alphabetic,
            digit_zeros: vec!['0', '\u{660}'],
            unicode: Some(unicode_version()),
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

/// A section written under another Unicode version is refused at load, naming both versions.
#[test]
fn another_unicode_version_is_refused_at_load() {
    let t = tmp("unicode");
    let b = base(&t);
    let out = t.0.join("text2");
    sections::write(&b, &out, &with(text_2()), &provenance(), &[], "now").unwrap();
    let mut ck = Checkpoint::open(&out).unwrap();
    let cfg = ck.manifest["config"].as_object_mut().unwrap();
    cfg.get_mut(SECTION).unwrap()["unicode"] = json!("1.0.0");
    let e = Sections::from_checkpoint(&ck).unwrap_err().to_string();
    assert!(
        e.contains("segmented under Unicode 1.0.0") && e.contains(&unicode_version()),
        "{e}"
    );
}

#[test]
fn the_text_layer_refuses_a_malformed_segmentation() {
    let mut s = text_2();
    s.segmentation.unicode = None;
    let e = TextLayer::closed(vec!["a".into()])
        .unwrap()
        .with_segmentation(s)
        .unwrap_err();
    assert!(e.contains("without the Unicode version"), "{e}");
}
