//! `qlm block` on the learned-attention checkpoint ATTENTION-SCALE-001 BC-100k
//! (`q-lm/ckpt/fblock-F1-100k-att-learnBC`, id 43e608f2…). The checkpoint lives in the research
//! repository, so these tests run only when `QLM_BC_CKPT` points at it:
//!
//! ```text
//! QLM_BC_CKPT=../q-lm/ckpt/fblock-F1-100k-att-learnBC cargo test -p qlm-cli --test block_bc
//! ```
//!
//! The pinned numbers are the ones quoted in the attention video and its notebook.
use std::process::Command;

fn ckpt() -> Option<String> {
    let p = std::env::var("QLM_BC_CKPT").ok()?;
    if std::path::Path::new(&p).is_dir() {
        Some(p)
    } else {
        None
    }
}

fn qlm(args: &[&str]) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_qlm"))
        .args(args)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

macro_rules! need_ckpt {
    () => {
        match ckpt() {
            Some(c) => c,
            None => {
                eprintln!("QLM_BC_CKPT not set: skipped");
                return;
            }
        }
    };
}

#[test]
fn inspect_names_the_checkpoint() {
    let ck = need_ckpt!();
    let out = qlm(&["block", "inspect", &ck]);
    assert!(
        out.contains(
            "checkpoint  43e608f26fb8dba14f4854527d7e773914ae6860378212b7e4fcf02abe24157c"
        ),
        "{out}"
    );
    assert!(out.contains("\"weighting\":\"softmax\""), "{out}");
}

#[test]
fn removing_the_read_moves_park() {
    let ck = need_ckpt!();
    let out = qlm(&[
        "block",
        "explain",
        &ck,
        "the dog wanted to play with the cat , so the dog ran to the",
        "--top",
        "3",
    ]);
    assert!(
        out.contains("park           9.88%   +12.310   +5.679  -16.024         0.07%"),
        "{out}"
    );
    assert!(
        out.contains("closest words to the blend (cosine): ran 0.61, hopped 0.59"),
        "{out}"
    );
    assert!(
        out.contains("(state recomputed with r = 0): little 8.39%"),
        "{out}"
    );
    // the learned distance preference (BC keeps it in qb's constant component)
    assert!(
        out.contains(
            "   14  to              1     1    -1.009    +0.714    +1.408   +1.112    31.0%"
        ),
        "{out}"
    );
}

#[test]
fn lily_rises_with_every_name() {
    let ck = need_ckpt!();
    let out = qlm(&[
        "block",
        "explain",
        &ck,
        "the girl named lily had a red ball , and every day the girl named",
        "--top",
        "2",
    ]);
    assert!(
        out.contains(
            "    4  lily           11    8+    -0.171    -1.162    +0.097   -1.236     5.4%"
        ),
        "{out}"
    );
    assert!(
        out.contains("lily          24.93%   +12.341   +2.594  -13.833        11.19%"),
        "{out}"
    );
    assert!(
        out.contains("tim           10.03%   +11.193   +2.601  -13.602         4.47%"),
        "{out}"
    );
}

#[test]
fn generation_is_reproducible() {
    let ck = need_ckpt!();
    let args = [
        "block",
        "generate",
        &ck,
        "--prompt",
        "once upon a time",
        "--samples",
        "3",
        "--seed",
        "1",
    ];
    let a = qlm(&args);
    assert_eq!(a, qlm(&args));
    assert_eq!(
        a.lines().nth(1),
        Some("once upon a time , there was a small bird .")
    );
}

#[test]
fn prepared_text_keeps_unk_as_one_token() {
    let ck = need_ckpt!();
    // ts_prep writes <unk> for unknown words; it must stay one token, as in scoring
    let out = qlm(&["block", "trace", &ck, "the <unk> ran ."]);
    assert!(out.contains("over 5 tokens"), "{out}");
}

#[test]
fn score_matches_trace() {
    let ck = need_ckpt!();
    let dir = std::env::temp_dir().join(format!("qlm-score-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (file, toks) = (dir.join("s.txt"), dir.join("t.txt"));
    std::fs::write(
        &file,
        "he thanked his friends for helping him .\nthe <unk> ran .\n",
    )
    .unwrap();
    let out = qlm(&[
        "block",
        "score",
        &ck,
        file.to_str().unwrap(),
        "--tokens",
        toks.to_str().unwrap(),
    ]);
    // 9 + 5 tokens, END included; <unk> stays one token
    assert!(
        out.starts_with("2 sentences, 14 tokens (END included): "),
        "{out}"
    );
    let per: Vec<f64> = std::fs::read_to_string(&toks)
        .unwrap()
        .lines()
        .map(|l| l.parse().unwrap())
        .collect();
    assert_eq!(per.len(), 14);
    // the first sentence's mean cost equals trace's, to trace's printed precision
    let tr = qlm(&[
        "block",
        "trace",
        &ck,
        "he thanked his friends for helping him .",
    ]);
    let mean: f64 = tr
        .lines()
        .last()
        .unwrap()
        .split_whitespace()
        .next()
        .unwrap()
        .parse()
        .unwrap();
    assert!(
        (per[..9].iter().sum::<f64>() / 9.0 - mean).abs() < 5e-4,
        "{tr}"
    );
    // a file with no sentences is refused, not scored as NaN
    let empty = dir.join("e.txt");
    std::fs::write(&empty, "\n\n").unwrap();
    let st = Command::new(env!("CARGO_BIN_EXE_qlm"))
        .args(["block", "score", &ck, empty.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!st.status.success());
    std::fs::remove_dir_all(&dir).ok();
}
