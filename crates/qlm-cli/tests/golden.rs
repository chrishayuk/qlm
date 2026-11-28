//! `qlm trace` reproduces the published golden trace exactly (traces/golden-find-not-read.json).
use std::process::Command;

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

#[test]
fn trace_matches_the_golden_trace() {
    let golden: serde_json::Value =
        serde_json::from_str(include_str!("../../../traces/golden-find-not-read.json")).unwrap();
    let text = golden["input"]["text"].as_str().unwrap();
    for (cfg, read, value) in [(0, "word", "named"), (1, "after", "lily")] {
        let g = &golden["configs"][cfg]["trace"];
        let out = qlm(&["trace", text, "--read", read]);
        let lift = g["matches"][0]["lift"].as_f64().unwrap();
        let score = g["matches"][0]["score"].as_f64().unwrap();
        let strength = g["strength"].as_f64().unwrap();
        assert!(
            out.contains(&format!(
                "node 2 named      lift {lift:.3}  score {score:.3}"
            )),
            "{out}"
        );
        assert!(out.contains(&format!("= {strength:.3}")), "{out}");
        assert!(out.contains(&format!("reads     {value:<10}")), "{out}");
        let p = golden["configs"][cfg]["decoders"]["id"]["top"][0]["p"]
            .as_f64()
            .unwrap();
        assert!(
            out.contains(&format!("predicts  {value} {:.1}%", 100.0 * p)),
            "{out}"
        );
    }
}

#[test]
fn lift_lookup() {
    let out = qlm(&["lift", ".", "named"]);
    assert!(out.starts_with("lift(END, named) = 9.294"), "{out}");
    assert!(qlm(&["lift", "the", "zebra"]).contains("not in the table"));
}
