//! `qlm block` and `qlm story` run the base model only, so a checkpoint with composition sections
//! is refused (not run without its composition), unless `--base-only` asks for its base model
//! alone and says so. Synthetic checkpoints: no data needed.
mod common;

use common::{base, qlm, text, Tmp};
use qlm_block::sections::{self, CompositionStage};
use qlm_block::*;
use qlm_format::Checkpoint;
use serde_json::json;
use std::path::PathBuf;

/// A synthetic base model checkpoint and the same with a slot composition written onto it.
fn checkpoints(tag: &str) -> (Tmp, PathBuf, PathBuf) {
    let (t, base, v, v1) = base(tag, &[]);
    let mask = |f: &dyn Fn(usize) -> bool| (0..v1).map(f).collect::<Vec<bool>>();
    let s = Sections {
        slots: Some(sections::SlotSection {
            config: SlotConfig {
                slot_of: (0..v1 as u32).map(|w| w % 3).collect(),
                value: mask(&|w| w % 2 == 1 && w < v),
                addressable: mask(&|w| w == 2 || w == 4),
                recency: 0.5,
                rho: 0.5,
                carry: true,
                consume: false,
            },
            end: v as u32,
            read: sections::SlotRead::Boost { gamma: 2.0 },
        }),
        composition: vec![CompositionStage::Slots],
        ..Default::default()
    };
    let prov = ["slots", "composition"]
        .iter()
        .map(|n| (n.to_string(), json!({"writer": "test", "sources": []})))
        .collect();
    let composed = t.0.join("composed");
    let bk = Checkpoint::open(&base).unwrap();
    sections::write(
        &bk,
        &composed,
        &s,
        &prov,
        &[],
        qlm_block::sections::EntryPoint::PythonBinding,
        "now",
    )
    .unwrap();
    (t, base, composed)
}

#[test]
fn a_base_checkpoint_runs() {
    let (_t, base, _) = checkpoints("base");
    let b = base.to_str().unwrap();
    let out = qlm(&["block", "inspect", b]);
    assert!(out.status.success(), "{}", text(&out.stderr));
    assert!(text(&out.stdout).contains("arm         F1"));
    let out = qlm(&["block", "predict", b, "wb wc wd"]);
    assert!(out.status.success(), "{}", text(&out.stderr));
    assert!(text(&out.stderr).is_empty(), "{}", text(&out.stderr));
}

#[test]
fn a_composed_checkpoint_is_refused_not_run_without_its_composition() {
    let (_t, _, composed) = checkpoints("refused");
    let c = composed.to_str().unwrap();
    for args in [
        vec!["block", "inspect", c],
        vec!["block", "predict", c, "wb wc wd"],
        vec!["story", "generate", c, "--max-tokens", "20"],
    ] {
        let out = qlm(&args);
        assert_eq!(out.status.code(), Some(2), "{args:?}");
        let e = text(&out.stderr);
        assert!(
            e.contains(model::COMPOSED_REFUSED)
                && e.contains("slots/1")
                && e.contains("composition/1")
                && e.contains("--base-only"),
            "{args:?}: {e}"
        );
        assert!(out.stdout.is_empty(), "{args:?}");
    }
}

#[test]
fn base_only_runs_the_base_model_and_says_so() {
    let (_t, base, composed) = checkpoints("base-only");
    let c = composed.to_str().unwrap();
    let out = qlm(&["block", "predict", c, "wb wc wd", "--base-only"]);
    assert!(out.status.success(), "{}", text(&out.stderr));
    let e = text(&out.stderr);
    assert!(
        e.contains("--base-only") && e.contains("is not run") && e.contains("slots/1"),
        "{e}"
    );
    // exactly the base checkpoint's prediction
    let want = qlm(&["block", "predict", base.to_str().unwrap(), "wb wc wd"]);
    assert_eq!(out.stdout, want.stdout);
}
