//! Every command says so when it is given an option that it does not take. Those that it takes still work.
mod common;

use common::{base, qlm, text};

const REFUSED: i32 = 2;

#[test]
fn every_command_refuses_an_option_it_does_not_declare() {
    let (t, ckpt, ..) = base("undeclared", &["<unk>"]);
    let (ckpt, file) = (ckpt.to_str().unwrap(), t.0.join("text"));
    std::fs::write(&file, "a b\n").unwrap();
    let file = file.to_str().unwrap();
    let commands: &[&[&str]] = &[
        &["block", "inspect", ckpt],
        &["block", "predict", ckpt, "a"],
        &["block", "explain", ckpt, "a"],
        &["block", "probe", ckpt, "a"],
        &["block", "trace", ckpt, "a"],
        &["block", "generate", ckpt],
        &["block", "score", ckpt, file],
        &["block", "bench", ckpt],
        &["story", "score", ckpt, file, "--max-tokens", "9"],
        &["story", "generate", ckpt, "--max-tokens", "9"],
        &["run", ckpt, file],
        &["pull", "name"],
    ];
    for command in commands {
        let args = [command, &["--sesion"][..]].concat();
        let out = qlm(&args);
        let said = text(&out.stderr);
        assert_eq!(out.status.code(), Some(REFUSED), "{args:?}: {said}");
        assert!(said.contains("unknown option --sesion"), "{args:?}: {said}");
        assert!(out.stdout.is_empty(), "{args:?} ran before it refused");
    }
    // removed with the second way to score a story; it was then ignored in silence
    let out = qlm(&[
        "story",
        "score",
        ckpt,
        file,
        "--max-tokens",
        "9",
        "--session",
    ]);
    assert_eq!(out.status.code(), Some(REFUSED));
}

#[test]
fn declared_options_act_before_or_after_the_checkpoint() {
    let (_t, ckpt, ..) = base("declared", &["<unk>"]);
    let ckpt = ckpt.to_str().unwrap();
    let said = |args: &[&str]| {
        let out = qlm(args);
        assert!(out.status.success(), "{args:?}: {}", text(&out.stderr));
        text(&out.stdout)
    };
    let after = said(&["block", "generate", ckpt, "--seed", "7", "--samples", "3"]);
    let before = said(&["block", "generate", "--samples", "3", "--seed", "7", ckpt]);
    assert_eq!(after.lines().count(), 3);
    assert_eq!(after, before);
    let story = [
        "story",
        "generate",
        ckpt,
        "--max-tokens",
        "30",
        "--samples",
        "2",
    ];
    assert_eq!(said(&story).lines().count(), 2);
    let out = qlm(&["story", "generate", ckpt]);
    assert!(text(&out.stderr).contains("give --max-tokens"));
}
