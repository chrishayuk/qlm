//! A supplied program in the checkpoint's capability library decides words through ordinary `qlm run`. The binary knows
//! no program: another capability is another checkpoint (fixtures/program_read/README.md).
use qlm_block::model_library::ModelLibrary;
use qlm_block::occurrence::program::{Member, Policy, Program, MAX_LIMITS};
use qlm_block::sections::{write_native, EntryPoint, NativeModel, Sections};
use qlm_format::{Checkpoint, Error, NativeRefusal};
use qlm_program::capability::Library;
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

/// The answers of one `qlm run` over `model`, in order.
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
    // a refused request is an answer too, and a failing exit
    let refused = text.contains("\"error\":");
    assert_eq!(out.status.success(), !refused, "{text}");
    let rows = text.lines().map(|l| serde_json::from_str(l).unwrap());
    rows.skip(1).collect()
}

/// The words of `text` as `document/1` writes them.
fn words(text: &str) -> Vec<String> {
    let mut out: Vec<String> = vec![];
    for part in text.split_ascii_whitespace() {
        let mut open = false;
        for c in part.chars() {
            match (c.is_ascii_punctuation(), open) {
                (false, true) => out.last_mut().unwrap().push(c),
                (mark, _) => {
                    out.push(c.into());
                    open = !mark;
                }
            }
        }
    }
    out
}

fn frozen(name: &str, count: usize) {
    let cases = std::fs::read_to_string(fixture(&format!("{name}.jsonl"))).unwrap();
    let cases: Vec<Value> = (cases.lines())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(cases.len(), count);
    let plain = |c: &Value| json!({"prompt": c["prompt"], "max_tokens": c["max_tokens"]});
    let requests: Vec<Value> = cases.iter().map(plain).collect();
    let answers = run(&fixture(name), &requests);
    assert_eq!(answers.len(), count);
    for (case, answer) in cases.iter().zip(&answers) {
        assert!(answer.get("error").is_none(), "{answer}");
        assert_eq!(
            json!(words(answer["text"].as_str().unwrap())),
            case["words"],
            "{case}"
        );
    }
}

#[test]
fn a_program_writes_every_frozen_sentence_and_ends_it() {
    frozen("sentences", 78);
}

#[test]
fn a_program_finds_every_frozen_participant() {
    frozen("roles", 256);
}

/// Names the document's words by occurrence: gives the word after the first earlier use of the last one.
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
const PROMPT: &str = "Zorvik saw Elmina. Zorvik";

/// A copy of the `sentences` checkpoint that differs in its capability alone.
fn with_follower(out: &Path) -> Sections {
    let ck = Checkpoint::open(fixture("sentences")).unwrap();
    let mut sections = Sections::from_checkpoint(&ck).unwrap();
    let Some(qlm_block::occurrence::Form::Program(old)) = &sections.occurrences else {
        panic!("not a program read");
    };
    let limits = ParseLimits {
        max_literal_chars: 8,
    };
    let frame = Frame {
        registers: 6,
        inputs: &[Reg(0)],
        outputs: &[Reg(1)],
        steps: 1000,
    };
    let exits = [("none", 0), ("answer", 1)].map(|(label, code)| Exit { label, code });
    let op = lower(
        &parse_rules(FOLLOWER, limits).unwrap(),
        "start",
        frame,
        &exits,
    )
    .unwrap();
    let mut library = Library::new();
    let capability = library.insert(&op).unwrap();
    let old = old.policy().unwrap();
    let member = Member {
        capability,
        limits: MAX_LIMITS,
        ..old.members[0].clone()
    };
    let read = Program::new(Policy {
        members: vec![member],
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
    let source =
        json!({"writer": "test", "sources": [{"path": "sentences", "sha256": "0".repeat(64)}]});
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
        "2026-12-26T00:00:00Z",
    )
    .unwrap();
    sections
}

/// One binary, one base model and one vocabulary: what the model can do changes with the graph it carries.
#[test]
fn another_capability_is_another_ability_of_the_same_binary() {
    let dir = std::env::temp_dir().join(format!("qlm-program-read-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir(&dir).unwrap();
    let model = dir.join("model");
    let sections = with_follower(&model);
    let read = Sections::from_checkpoint(&Checkpoint::open(&model).unwrap()).unwrap();
    assert_eq!(read.capabilities, sections.capabilities);

    let ask = |edits: Value| json!({"prompt": PROMPT, "max_tokens": 3, "distribution": true, "edits": edits});
    let answers = run(&model, &[ask(json!([]))]);
    // each word after the first is a word this prompt introduced
    assert_eq!(answers[0]["text"].as_str().unwrap().trim(), "saw Elmina.");
    let shown = &answers[0]["distribution"];
    assert_eq!(shown["replay_equal"], true);
    let terms = &shown["evidence"]["decisions"][0]["terms"]["members"][0];
    let vocab = shown["vocab"].as_array().unwrap();
    assert_eq!(vocab[terms["word"].as_u64().unwrap() as usize], "saw");
    // the last Token, then the first (the same word), then the one after it
    assert_eq!(terms["reads"], json!([4, 0, 1]));
    let refused = run(
        &fixture("sentences"),
        &[json!({"prompt": PROMPT, "max_tokens": 3})],
    );
    assert_eq!(
        refused[0]["text"].as_str().unwrap().trim(),
        "",
        "{refused:?}"
    );

    // the identity edges decide: with the first use detached there is no earlier use, and the member that demands it
    // abstains, leaving the row below
    let tokens = shown["evidence"]["tokens"].as_array().unwrap();
    let edit =
        |place: usize, attached: bool| json!({"token": tokens[place][0], "attached": attached});
    let unread = run(&model, &[ask(json!([edit(2, false), edit(2, true)]))]);
    let variants = unread[0]["interventions"].as_array().unwrap();
    for v in variants {
        assert_eq!(v["log_probs"], shown["log_probs"]);
    }
    let demanded = run(&model, &[ask(json!([edit(0, false)]))]);
    let abstained = &demanded[0]["interventions"][0];
    let terms = &abstained["evidence"]["decisions"][0]["terms"];
    assert_eq!(terms["decided"], 0.0, "{demanded:?}");
    assert_eq!(
        terms["members"][0]["abstention"]["unresolved"],
        tokens[0][0]
    );
    assert_ne!(abstained["log_probs"], shown["log_probs"]);
    std::fs::remove_dir_all(dir).unwrap();
}

/// Nothing falls back: a checkpoint that does not state a runnable program is not loaded.
#[test]
fn a_checkpoint_without_its_program_is_refused() {
    let whole = Checkpoint::open(fixture("sentences")).unwrap();
    assert!(Sections::from_checkpoint(&whole).is_ok());
    let refused = |change: &dyn Fn(&mut Value)| {
        let mut ck = whole.clone();
        change(&mut ck.manifest["config"]);
        Sections::from_checkpoint(&ck).unwrap_err()
    };
    let drop = |config: &mut Value, key: &str, feature: &str| {
        config.as_object_mut().unwrap().remove(key);
        let requires = config["requires"].as_array_mut().unwrap();
        requires.retain(|f| f != feature);
    };
    // the read without its library, and the library without its read
    let missing = refused(&|c| drop(c, "capabilities", "capabilities/1"));
    assert!(
        missing
            .to_string()
            .contains("not in the capabilities section"),
        "{missing}"
    );
    let unused = refused(&|c| {
        drop(c, "occurrence_read", "occurrence-read/1");
        drop(c, "composition", "composition/1");
    });
    let unwired = Error::Native(NativeRefusal::UnwiredRead("capabilities"));
    assert_eq!(unused.to_string(), unwired.to_string());
    // a feature that is not declared, another program under this one's id, the research version
    refused(&|c| {
        let requires = c["requires"].as_array_mut().unwrap();
        requires.retain(|f| f != "capabilities/1");
    });
    refused(&|c| {
        let library = c["capabilities"]["capabilities"].as_object_mut().unwrap();
        let entry = library.values_mut().next().unwrap();
        entry["interface"]["steps"]["max"] = json!(7);
    });
    // the research version and the single-program form are refused: there is no compatibility path
    for version in [25, 4] {
        refused(&|c| c["occurrence_read"]["version"] = json!(version));
    }
    refused(&|c| c["occurrence_read"]["members"][0]["capability"] = json!("0".repeat(64)));
    // a member listed twice is one computation
    refused(&|c| {
        let read = &mut c["occurrence_read"];
        let one = read["members"][0].clone();
        read["members"] = json!([one.clone(), one]);
        read["weights"]["shares"] = json!(["0.5", "0.5"]);
    });
    refused(&|c| c["occurrence_read"]["program"] = json!({}));
}
