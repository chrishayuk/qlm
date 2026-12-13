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

/// A synthetic base model checkpoint and the same with a span copy composition written onto it.
fn checkpoints(tag: &str) -> (Tmp, PathBuf, PathBuf) {
    let (t, base, v, v1) = base(tag, &[]);
    let mask = |f: &dyn Fn(usize) -> bool| (0..v1).map(f).collect::<Vec<bool>>();
    let s = Sections {
        span_copy: Some(SpanCopyConfig {
            salience: (0..v1).map(|w| 0.1 + w as f64 / 3.0).collect(),
            query: mask(&|w| w < v),
            skip: mask(&|w| w == 6),
            end: v as u32,
            read: SpanReadConfig {
                hops: 2,
                rho: 0.5,
                recency: 0.0,
                gate: FirstGate::Sharpness {
                    single: 1.0,
                    later: LaterReads::Scaled,
                },
            },
            gamma: 2.0,
            gamma_hi: Some(3.5),
            exclude_prefix: true,
            carry: false,
            apply: Apply::ZeroSum,
        }),
        composition: vec![CompositionStage::SpanCopy],
        ..Default::default()
    };
    let prov = ["span_copy", "composition"]
        .iter()
        .map(|n| (n.to_string(), json!({"writer": "test", "sources": []})))
        .collect();
    let composed = t.0.join("composed");
    let bk = Checkpoint::open(&base).unwrap();
    sections::write(&bk, &composed, &s, &prov, &[], "now").unwrap();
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
                && e.contains("span-copy/1")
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
        e.contains("--base-only") && e.contains("is not run") && e.contains("span-copy/1"),
        "{e}"
    );
    // exactly the base checkpoint's prediction
    let want = qlm(&["block", "predict", base.to_str().unwrap(), "wb wc wd"]);
    assert_eq!(out.stdout, want.stdout);
}
