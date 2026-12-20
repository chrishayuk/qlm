use std::io::Write;
use std::process::{Command, Output, Stdio};

fn check(input: &[u8], limit: usize) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_qlm"))
        .args(["source-check", &limit.to_string()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(input).unwrap();
    child.wait_with_output().unwrap()
}

#[test]
fn exact_source_without_added_newline() {
    let input = "\0\tZorvik + Elmina − π\r\nC++  ".as_bytes();
    let out = check(input, input.len());
    assert!(out.status.success(), "{:?}", out.stderr);
    assert_eq!(out.stdout, input);
}

#[test]
fn invalid_or_over_budget_refuses_without_partial_output() {
    for (input, limit, reason) in [(&b"a\xff"[..], 2, "InvalidUtf8"), (b"abc", 2, "Limit")] {
        let out = check(input, limit);
        assert!(!out.status.success());
        assert!(out.stdout.is_empty());
        assert!(String::from_utf8_lossy(&out.stderr).contains(reason));
    }
}
