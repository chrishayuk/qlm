//! `qlm block` (generate, trace, score, probe) on a learned-attention checkpoint given by path.
//! The checkpoint these tests were written on is ATTENTION-SCALE-001 BC-100k (id 43e608f2…), a
//! historical format 1 model (`archive/model/bc`) that is not in this repository, so
//! they run only when `QLM_BC_CKPT` points at a copy of it:
//!
//! ```text
//! QLM_BC_CKPT=PATH cargo test -p qlm-cli --test block_bc
//! ```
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

#[test]
fn probe_arms_keep_their_contracts() {
    let ck = need_ckpt!();
    let text = "the girl named lily had a red ball , and every day the girl named";
    let row = |out: &str, w: &str| -> Vec<f64> {
        out.lines()
            .find(|l| l.split('\t').next() == Some(w))
            .unwrap()
            .split('\t')
            .skip(1)
            .map(|x| x.parse().unwrap())
            .collect()
    };
    // A0 is the model as fitted: the same parts as explain
    let a0 = qlm(&["block", "probe", &ck, text, "--arm", "A0", "--node", "3"]);
    let lily = row(&a0, "lily");
    assert!(
        (lily[2] - 2.594).abs() < 5e-4 && (lily[0] - 0.2493).abs() < 5e-5,
        "{lily:?}"
    );
    assert!(
        a0.starts_with("# arm A0; node 3; weight on node 0.05"),
        "{}",
        &a0[..80]
    );
    // A2 (forced route through the engine's read) equals A3a (the value row) exactly
    let a2 = qlm(&["block", "probe", &ck, text, "--arm", "A2", "--node", "3"]);
    let a3a = qlm(&["block", "probe", &ck, text, "--arm", "A3a", "--node", "3"]);
    let body = |s: &str| s.split_once('\n').unwrap().1.to_string();
    assert_eq!(body(&a2), body(&a3a));
    // A1 changes only where it looks: the current-word and bias parts are unchanged
    let a1 = qlm(&["block", "probe", &ck, text, "--arm", "A1", "--node", "3"]);
    let (r0, r1) = (row(&a0, "tim"), row(&a1, "tim"));
    assert_eq!((r0[1], r0[3]), (r1[1], r1[3]));
    assert_ne!(r0[2], r1[2]);
    // A2 without --node is refused
    let st = Command::new(env!("CARGO_BIN_EXE_qlm"))
        .args(["block", "probe", &ck, text, "--arm", "A2"])
        .output()
        .unwrap();
    assert!(!st.status.success());
}
