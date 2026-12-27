//! Two supplied programs in one occurrence read, their weights fitted in Rust (`qlm_block::fit::programs`), saved, and
//! run cold through ordinary `qlm run`. The programs are supplied; only the weights are fitted.
use qlm_block::fit::programs::{Limits, Parent, Score};
use qlm_block::model_library::ModelLibrary;
use qlm_block::occurrence::program::{Member, Policy, Program, Weights, MAX_LIMITS};
use qlm_block::occurrence::Form;
use qlm_block::sections::{write_native, EntryPoint, NativeModel, Sections};
use qlm_format::Checkpoint;
use qlm_program::capability::Library;
use qlm_program::graph::Operation;
use qlm_program::lower::{lower, Exit, Frame};
use qlm_program::parse_rules;
use qlm_step::ParseLimits;
use qlm_store::Reg;
use serde_json::{json, Value};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/program_read")
        .join(name)
}

/// The answers of one cold `qlm run` over `model`, in order.
fn run(model: &Path, requests: &[Value]) -> Vec<Value> {
    let mut child = Command::new(env!("CARGO_BIN_EXE_qlm"))
        .env_clear()
        .arg("run")
        .arg(model)
        .args(["--max-tokens", "512"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = child.stdin.take().unwrap();
    let lines: String = requests.iter().map(|r| format!("{r}\n")).collect();
    let writer = std::thread::spawn(move || input.write_all(lines.as_bytes()));
    let out = child.wait_with_output().unwrap();
    writer.join().unwrap().unwrap();
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(out.status.success(), "{text}");
    let rows = text.lines().map(|l| serde_json::from_str(l).unwrap());
    rows.skip(1).collect()
}

/// The word after the first earlier use of the last one, or the end when there is none.
const FOLLOWER: &str = "\
IF start THEN APPLY SUB r2 r0 #1 GOTO last
IF last THEN READ r3 r2 GOTO begin
IF begin THEN WRITE r4 #0 GOTO at
IF at [r4 < r2] THEN READ r5 r4 GOTO same
IF at [r4 = r2] THEN HALT GOTO none
IF same [r5 < r3] THEN APPLY ADD r4 r4 #1 GOTO at
IF same [r5 = r3] THEN APPLY ADD r4 r4 #1 GOTO found
IF same [r5 > r3] THEN APPLY ADD r4 r4 #1 GOTO at
IF found THEN READ r1 r4 GOTO done
IF done THEN HALT GOTO answer
";
/// Reads the last Token and declines.
const DECLINER: &str = "\
IF start THEN APPLY SUB r2 r0 #1 GOTO last
IF last THEN READ r3 r2 GOTO begin
IF begin THEN WRITE r1 #0 GOTO done
IF done THEN HALT GOTO abstain
";

fn operation(rules: &str) -> Operation {
    let limits = ParseLimits {
        max_literal_chars: 8,
    };
    let frame = Frame {
        registers: 6,
        inputs: &[Reg(0)],
        outputs: &[Reg(1)],
        steps: 1000,
    };
    let exits =
        [("none", 0), ("answer", 1), ("abstain", 2)].map(|(label, code)| Exit { label, code });
    lower(&parse_rules(rules, limits).unwrap(), "start", frame, &exits).unwrap()
}

/// What a member of the written read is.
enum Kind {
    /// The `sentences` checkpoint's own program.
    Sentences,
    Rules(&'static str, Vec<&'static str>),
}

/// A copy of the `sentences` checkpoint whose read holds `members` with `weights`.
fn write(out: &Path, members: &[Kind], weights: Weights) {
    let ck = Checkpoint::open(fixture("sentences")).unwrap();
    let mut sections = Sections::from_checkpoint(&ck).unwrap();
    let Some(Form::Program(old)) = &sections.occurrences else {
        panic!("not a program read");
    };
    let old = old.policy().unwrap();
    let mut library: Library = sections.capabilities.as_ref().unwrap().library().clone();
    let members = (members.iter())
        .map(|k| match k {
            Kind::Sentences => old.members[0].clone(),
            Kind::Rules(rules, symbols) => Member {
                capability: library.insert(&operation(rules)).unwrap(),
                symbols: symbols.iter().map(|s| s.to_string()).collect(),
                limits: MAX_LIMITS,
            },
        })
        .collect();
    let read = Program::new(Policy {
        members,
        weights,
        ..old
    });
    sections.occurrences = Some(read.unwrap().into());
    sections.capabilities = Some(ModelLibrary::new(library).unwrap());
    let config = ck.manifest["config"].as_object().unwrap();
    let set = [
        "requires",
        "policies",
        "occurrence_read",
        "composition",
        "capabilities",
    ];
    let model = NativeModel {
        vocab: ck.vocab.clone(),
        arrays: ck.arrays.clone(),
        ints: ck.ints.clone(),
        config: (config.iter())
            .filter(|(k, _)| !set.contains(&k.as_str()))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect(),
        provenance: ck.provenance()["model"].clone(),
    };
    let source = json!({"writer": "test", "weights": "supplied",
        "sources": [{"path": "sentences", "sha256": "0".repeat(64)}]});
    let provenance = ["occurrence_read", "capabilities", "composition"]
        .map(|k| (k.to_string(), source.clone()))
        .into();
    let hashes = qlm_format::native::NativeHashes {
        engine: "0".repeat(64),
        population: "0".repeat(64),
    };
    write_native(
        &model,
        &sections,
        config["policies"].clone(),
        &provenance,
        &[],
        &hashes,
        EntryPoint::ProgramExample,
        out,
        "2026-12-27T00:00:00Z",
    )
    .unwrap();
}

/// The frozen sentence cases as whole documents: the prompt, then its recorded words. Every third is a check document.
fn documents() -> (Vec<String>, Vec<String>, Vec<String>) {
    let text = std::fs::read_to_string(fixture("sentences.jsonl")).unwrap();
    let (mut fit, mut check, mut prompts) = (vec![], vec![], vec![]);
    for (i, line) in text.lines().enumerate() {
        let case: Value = serde_json::from_str(line).unwrap();
        let prompt = case["prompt"].as_str().unwrap();
        let words: Vec<&str> = (case["words"].as_array().unwrap().iter())
            .map(|w| w.as_str().unwrap())
            .collect();
        let doc = format!("{prompt} {}", words.join(" "));
        if i % 3 == 0 {
            check.push(doc);
            prompts.push(prompt.to_string());
        } else {
            fit.push(doc);
        }
    }
    (fit, check, prompts)
}

const LIMITS: Limits = Limits {
    positions: 100_000,
    iterations: 1_000,
    tolerance: 1e-12,
};

fn fitted_score(parent: &Path, fit: &[String], check: &[String]) -> (Weights, Score, Score) {
    let parent = Parent::open(parent).unwrap();
    let f = parent.fit(fit, check, LIMITS, &|| false, &|_| ()).unwrap();
    (f.estimate.weights.clone(), f.fit, f.check)
}

fn probabilities(row: &Value) -> Vec<f64> {
    (row.as_array().unwrap().iter())
        .map(|x| x.as_f64().unwrap().exp())
        .collect()
}

#[test]
fn fitted_weights_mix_two_supplied_programs_through_qlm_run() {
    let dir = std::env::temp_dir().join(format!("qlm-program-mixture-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir(&dir).unwrap();
    let start = |n: usize| Weights {
        lambda: 0.5,
        shares: vec![1.0 / n as f64; n],
    };
    let follower = || Kind::Rules(FOLLOWER, vec![]);
    let (both, alone) = (dir.join("both"), dir.join("follower"));
    write(&both, &[Kind::Sentences, follower()], start(2));
    write(&alone, &[follower()], start(1));
    let (fit, check, prompts) = documents();

    let parent = Parent::open(&both).unwrap();
    let fitted = parent
        .fit(&fit, &check, LIMITS, &|| false, &|_| ())
        .unwrap();
    let w = fitted.estimate.weights.clone();
    assert!(w.valid(2), "{w:?}");
    let trace = &fitted.estimate.trace;
    assert!(trace.windows(2).all(|p| p[1] >= p[0] - 1e-12), "{trace:?}");
    // the likelihood is concave in the members' weights, so the fit is at least the read switched off
    assert!(fitted.fit.log_likelihood >= fitted.fit.control);
    let model = dir.join("fitted");
    fitted
        .save(&model, "0".repeat(64), "2026-12-27T00:00:00Z")
        .unwrap();
    let ck = Checkpoint::open(&model).unwrap();
    assert_eq!(ck.provenance()["entry_point"], "qlm_block::fit::programs");
    let recorded = &ck.provenance()["sections"]["occurrence_read"];
    assert_eq!(
        (recorded["members"].as_str(), recorded["weights"].as_str()),
        (Some("supplied"), Some("fitted"))
    );
    let Some(Form::Program(read)) = Sections::from_checkpoint(&ck).unwrap().occurrences else {
        panic!("no program read");
    };
    assert_eq!(read.weights(), &w);

    // the single programs and the base alone, on the same documents
    let (ws, s_fit, s_check) = fitted_score(&fixture("sentences"), &fit, &check);
    let (wf, f_fit, f_check) = fitted_score(&alone, &fit, &check);
    let bits = |s: &Score| (s.bits(), s.control_bits(), s.decided, s.positions);
    println!(
        "{}",
        json!({"both": {"weights": w, "fit": bits(&fitted.fit), "check": bits(&fitted.check),
            "criterion": fitted.estimate.criterion, "iterations": fitted.estimate.iterations},
            "sentences": {"weights": ws, "fit": bits(&s_fit), "check": bits(&s_check)},
            "follower": {"weights": wf, "fit": bits(&f_fit), "check": bits(&f_check)}})
    );

    // two cold loads answer identically
    let ask = |p: &String| json!({"prompt": p, "max_tokens": 24, "distribution": true});
    let requests: Vec<Value> = prompts.iter().map(ask).collect();
    let first = run(&model, &requests);
    assert_eq!(first, run(&model, &requests));

    // the follower redirected to a program that declines: only its share moves, back to the row below
    let decliner = |symbols| Kind::Rules(DECLINER, symbols);
    let (redirected, off) = (dir.join("redirected"), dir.join("off"));
    write(&redirected, &[Kind::Sentences, decliner(vec![])], w.clone());
    write(&off, &[decliner(vec![]), decliner(vec!["."])], w.clone());
    let (a, b) = (run(&redirected, &requests), run(&off, &requests));
    let mut moved = 0;
    for ((f, a), b) in first.iter().zip(&a).zip(&b) {
        let (f, a, b) = (&f["distribution"], &a["distribution"], &b["distribution"]);
        let terms = |d: &Value| d["evidence"]["decisions"][0]["terms"].clone();
        let (tf, ta, tb) = (terms(f), terms(a), terms(b));
        // a member that abstains leaves the row below: with every member declining, the evidence says so
        assert_eq!(tb["decided"], 0.0);
        let decided = |t: &Value, i: usize| t["members"][i]["word"].as_u64();
        assert_eq!(decided(&tf, 0), decided(&ta, 0));
        let (pf, pa, pb) = (
            probabilities(&f["log_probs"]),
            probabilities(&a["log_probs"]),
            probabilities(&b["log_probs"]),
        );
        for word in 0..pb.len() {
            let at = |d: Option<u64>| f64::from(u8::from(d == Some(word as u64)));
            let mine = |i: usize, t: &Value| {
                let d = decided(t, i);
                d.map_or(0.0, |_| w.lambda * w.shares[i] * (at(d) - pb[word]))
            };
            // the redirected read is the row below with the sentences program's share alone
            assert!((pa[word] - pb[word] - mine(0, &ta)).abs() < 1e-12, "{word}");
            // and the fitted read differs from it by the follower's share alone
            assert!((pf[word] - pa[word] - mine(1, &tf)).abs() < 1e-12, "{word}");
        }
        moved += usize::from(decided(&tf, 1).is_some() && pf != pa);
    }
    assert!(moved > 0);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn the_fit_refuses_what_it_cannot_do() {
    let (fit, check, _) = documents();
    let parent = Parent::open(&fixture("sentences")).unwrap();
    let go = |fit: &[String], check: &[String], limits: Limits| {
        parent.fit(fit, check, limits, &|| false, &|_| ()).err()
    };
    use qlm_block::fit::programs::Refusal;
    let few = Limits {
        positions: 10,
        ..LIMITS
    };
    assert!(matches!(
        go(&fit, &check, few),
        Some(Refusal::Limit("positions"))
    ));
    assert!(matches!(
        go(&fit, &fit[..1], LIMITS),
        Some(Refusal::Overlap(0))
    ));
    assert!(matches!(go(&[], &check, LIMITS), Some(Refusal::Empty)));
    let none = Limits {
        iterations: 0,
        ..LIMITS
    };
    assert!(matches!(
        go(&fit, &check, none),
        Some(Refusal::InvalidSettings)
    ));
    let stopped = parent.fit(&fit, &check, LIMITS, &|| true, &|_| ());
    assert!(matches!(stopped.err(), Some(Refusal::Cancelled)));
    // a parent whose read is not a program read
    assert!(Parent::open(&fixture("missing")).is_err());
}
