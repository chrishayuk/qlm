//! `qlm block` and `qlm story` run the base model only, so a checkpoint with composition sections
//! is refused (not run without its composition), unless `--base-only` asks for its base model
//! alone and says so. Synthetic checkpoints: no data needed.
use qlm_block::bench_data::{self, Sizes};
use qlm_block::sections::{self, CompositionStage};
use qlm_block::*;
use qlm_format::{Array, Checkpoint};
use serde_json::json;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::{Command, Output};

struct Tmp(PathBuf);
impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A synthetic base model checkpoint and the same with a span copy composition written onto it.
fn checkpoints(tag: &str) -> (Tmp, PathBuf, PathBuf) {
    let t = Tmp(std::env::temp_dir().join(format!("qlm-cli-{tag}-{}", std::process::id())));
    let _ = std::fs::remove_dir_all(&t.0);
    std::fs::create_dir_all(&t.0).unwrap();
    let m = bench_data::model(Sizes::SMALL, false, 3);
    let Embeddings::Dense { data, .. } = &m.embed else {
        unreachable!()
    };
    let (v, d, q1, v1) = (m.v, m.d(), m.address.q1, m.v1());
    let arrays = BTreeMap::from([
        ("ein".to_string(), Array::new(vec![v + 2, d], data.clone())),
        (
            "eq1".to_string(),
            Array::new(vec![v + 2, q1], m.address.eq1.clone()),
        ),
        (
            "m".to_string(),
            Array::new(vec![q1, q1], m.relevance.m.clone()),
        ),
        (
            "bb".to_string(),
            Array::new(vec![4], m.relevance.bb.to_vec()),
        ),
        (
            "w".to_string(),
            Array::new(vec![m.width() + 1, v1], m.readout.w.clone()),
        ),
    ]);
    let b = m.address.bands;
    let cfg = json!({"arm": "F1", "d": d, "dq": q1 - 1, "top": m.top, "bands": [b[0], b[1], b[2]],
        "use_att": true, "use_memory": false, "requires": []});
    // words the CLI's tokeniser keeps whole (runs of letters)
    let vocab: Vec<String> = (0..v)
        .map(|i| format!("w{}", char::from(b'a' + (i % 26) as u8)).repeat(1 + i / 26))
        .collect();
    let base = t.0.join("base");
    qlm_format::write(&base, &arrays, &vocab, cfg, json!({}), json!({}), "then").unwrap();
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

fn qlm(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_qlm"))
        .args(args)
        .output()
        .unwrap()
}

fn text(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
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
