//! A supplied program in the model's library decides words through ordinary `qlm run`. The binary knows no program:
//! another program is another model (fixtures/program_read/README.md).
#[path = "../../qlm-block/tests/common/plain.rs"]
#[allow(dead_code)] // each test program compiles its own copy, and this one opens what it saved
mod plain;

use qlm_block::model_library::ModelLibrary;
use qlm_block::occurrence::program::{Policy, Program, MAX_LIMITS};
use qlm_block::saved::{self, Made};
use qlm_block::Sections;
use qlm_program::capability::Library;
use qlm_program::lower::{lower, Exit, Frame};
use qlm_program::parse_rules;
use qlm_program::step::ParseLimits;
use qlm_program::store::Reg;
use serde_json::{json, Value};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

fn fixture(name: &str) -> String {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/program_read");
    std::fs::read_to_string(folder.join(name)).unwrap()
}
/// The model of a fixture's plain data.
fn made(name: &str) -> Made {
    plain::reading(&serde_json::from_str(&fixture(&format!("{name}.json"))).unwrap())
}

/// A folder of its own for the models of one test.
struct Folder(PathBuf);
impl Folder {
    fn new(tag: &str) -> Self {
        let name = format!("qlm-program-read-{tag}-{}", std::process::id());
        let dir = std::env::temp_dir().join(name);
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir(&dir).unwrap();
        Folder(dir)
    }
    /// Saves a model here, and says where.
    fn save(&self, name: &str, made: &Made) -> PathBuf {
        let to = self.0.join(name);
        made.save(&to, plain::MAKER).unwrap();
        to
    }
}
impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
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
    let cases = fixture(&format!("{name}.jsonl"));
    let cases: Vec<Value> = (cases.lines())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(cases.len(), count);
    let plain = |c: &Value| json!({"prompt": c["prompt"], "max_tokens": c["max_tokens"]});
    let requests: Vec<Value> = cases.iter().map(plain).collect();
    let dir = Folder::new(name);
    let answers = run(&dir.save(name, &made(name)), &requests);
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

/// The `sentences` model with another program, and no other difference.
fn with_follower() -> Made {
    let mut made = made("sentences");
    let Some(qlm_block::occurrence::Form::Program(old)) = &made.sections.occurrences else {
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
    let read = Program::new(Policy {
        capability,
        limits: MAX_LIMITS,
        ..old.policy().unwrap()
    });
    made.sections.occurrences = Some(read.unwrap().into());
    made.sections.capabilities = Some(ModelLibrary::new(library).unwrap());
    made
}

/// One binary, one base model and one vocabulary: what the model can do changes with the graph it carries.
#[test]
fn another_capability_is_another_ability_of_the_same_binary() {
    let dir = Folder::new("follower");
    let follower = with_follower();
    let model = dir.save("follower", &follower);
    let read = saved::find(model.to_str().unwrap()).unwrap().sections;
    assert_eq!(read.capabilities, follower.sections.capabilities);

    let ask = |edits: Value| json!({"prompt": PROMPT, "max_tokens": 3, "distribution": true, "edits": edits});
    let answers = run(&model, &[ask(json!([]))]);
    // each word after the first is a word this prompt introduced
    assert_eq!(answers[0]["text"].as_str().unwrap().trim(), "saw Elmina.");
    let shown = &answers[0]["distribution"];
    assert_eq!(shown["replay_equal"], true);
    let terms = &shown["evidence"]["decisions"][0]["terms"];
    let vocab = shown["vocab"].as_array().unwrap();
    assert_eq!(vocab[terms["word"].as_u64().unwrap() as usize], "saw");
    // the last Token, then the first (the same word), then the one after it
    assert_eq!(terms["reads"], json!([4, 0, 1]));
    let refused = run(
        &dir.save("sentences", &made("sentences")),
        &[json!({"prompt": PROMPT, "max_tokens": 3})],
    );
    assert_eq!(
        refused[0]["text"].as_str().unwrap().trim(),
        "",
        "{refused:?}"
    );

    // the identity edges decide: with the first use detached there is no earlier use, and the demand is refused
    let tokens = shown["evidence"]["tokens"].as_array().unwrap();
    let edit =
        |place: usize, attached: bool| json!({"token": tokens[place][0], "attached": attached});
    let unread = run(&model, &[ask(json!([edit(2, false), edit(2, true)]))]);
    let variants = unread[0]["interventions"].as_array().unwrap();
    for v in variants {
        assert_eq!(v["log_probs"], shown["log_probs"]);
    }
    let demanded = run(&model, &[ask(json!([edit(0, false)]))]);
    assert!(
        demanded[0]["error"]
            .as_str()
            .unwrap()
            .contains("Unresolved"),
        "{demanded:?}"
    );
}

/// Nothing falls back: sections that do not state a runnable program make no model. What an edit of a saved model can
/// break is in `crates/qlm-block/tests/saved` (`programs`, `leftovers`).
#[test]
fn a_read_without_its_program_is_refused() {
    let whole = made("sentences").sections;
    assert!(whole.check().is_ok());
    let without = Sections {
        capabilities: None,
        ..whole.clone()
    };
    let said = without.check().unwrap_err().to_string();
    assert!(said.contains("not in the capabilities section"), "{said}");
    // a library that has another program only
    let other = Sections {
        capabilities: with_follower().sections.capabilities,
        ..whole
    };
    let said = other.check().unwrap_err().to_string();
    assert!(said.contains("not in the capabilities section"), "{said}");
    // a policy that names a program by no id, or one of another version, is no policy
    let data: Value = serde_json::from_str(&fixture("sentences.json")).unwrap();
    for (key, value) in [
        ("version", json!(25)),
        ("capability", json!("0".repeat(64))),
        ("program", json!({})),
    ] {
        let mut read = data["read"].clone();
        read[key] = value;
        let refused = match serde_json::from_value::<Program>(read) {
            Err(_) => true,
            Ok(p) => {
                let sections = Sections {
                    occurrences: Some(p.into()),
                    ..made("sentences").sections
                };
                sections.check().is_err()
            }
        };
        assert!(refused, "{key}");
    }
}
