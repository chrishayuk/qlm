//! `qlm block` and `qlm story` run the base model only, so a model with parts above its base is refused (not run without
//! them), unless `--base-only` asks for its base alone and says so. Synthetic models: no data needed.
mod common;

use common::{folder, model, qlm, save, text, with, Tmp};
use qlm_block::sections::{self, CompositionStage};
use qlm_block::*;
use serde_json::json;
use std::path::PathBuf;

/// A synthetic base model, and the same with slots.
fn models(tag: &str) -> (Tmp, PathBuf, PathBuf) {
    let t = folder(tag);
    let made = model(&[]);
    let (v, v1) = (made.model.v, made.model.v1());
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
    let (base, composed) = (t.0.join("base"), t.0.join("composed"));
    save(&made, &base);
    save(&with(made, s, &json!({})), &composed);
    (t, base, composed)
}

#[test]
fn a_base_model_runs() {
    let (_t, base, _) = models("base");
    let b = base.to_str().unwrap();
    let out = qlm(&["block", "inspect", b]);
    assert!(out.status.success(), "{}", text(&out.stderr));
    assert!(text(&out.stdout).contains("arm         F1"));
    let out = qlm(&["block", "predict", b, "wb wc wd"]);
    assert!(out.status.success(), "{}", text(&out.stderr));
    assert!(text(&out.stderr).is_empty(), "{}", text(&out.stderr));
}

#[test]
fn a_composed_model_is_refused_not_run_without_its_parts() {
    let (_t, _, composed) = models("refused");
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
            e.contains("runs only a base model")
                && e.contains("slots")
                && e.contains("--base-only"),
            "{args:?}: {e}"
        );
        assert!(out.stdout.is_empty(), "{args:?}");
    }
}

#[test]
fn base_only_runs_the_base_model_and_says_so() {
    let (_t, base, composed) = models("base-only");
    let c = composed.to_str().unwrap();
    let out = qlm(&["block", "predict", c, "wb wc wd", "--base-only"]);
    assert!(out.status.success(), "{}", text(&out.stderr));
    let e = text(&out.stderr);
    assert!(
        e.contains("--base-only") && e.contains("not run") && e.contains("slots"),
        "{e}"
    );
    // exactly the base model's prediction
    let want = qlm(&["block", "predict", base.to_str().unwrap(), "wb wc wd"]);
    assert_eq!(out.stdout, want.stdout);
}
