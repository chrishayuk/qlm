//! Every capability that no command fits yet, saved by one process and answered by others: each revision is opened in a
//! process of its own, with nothing but the repository and the revision's name. One edit changes what the model finds
//! likeliest, and another edit undoes it.
use super::{
    common::evidence,
    composed::{said, spelling as spelling_last, spelt, stage as stage_named, unsaved},
    programs::{joined, last, winner, TEXTS},
    small::{model, words},
    steps::{copy_step, evidence_step, stage, TEXT},
    tools::{provenance, revision, run, with_property, Dir, Whole},
};
use knotrail::{
    ordered2::{commit, Value},
    Id, Pin,
};
use qlm_block::{
    saved::{
        self,
        revision::{open_to_edit, Revision},
        schema::{role, MAIN, MODEL_ID},
        Opened, Parts,
    },
    sections::StepSection,
    Sections,
};
use std::{env, fs, path::Path, process::Command};

/// The test below that a child process runs, and what it is told: how to ask, the repository, the revision, and where
/// to write.
const CHILD: &str = "cold::a_child_answers_from_one_revision";
const TOLD: [&str; 4] = [
    "QLM_COLD_ASK",
    "QLM_COLD_AT",
    "QLM_COLD_NAME",
    "QLM_COLD_TO",
];

pub type Answers = Vec<Vec<u64>>;
pub fn answers(ask: &str, o: Opened) -> Answers {
    match ask {
        "stages" => said(o),
        "spelling" => spelt(o),
        "steps" => run(o.into(), &TEXT),
        "calls" => (TEXTS.iter())
            .map(|(text, _)| last(o.clone().into(), text).unwrap())
            .collect(),
        _ => panic!("nobody asks {ask}"),
    }
}

#[test]
#[ignore = "run by the tests below, each time in a process of its own"]
fn a_child_answers_from_one_revision() {
    let [ask, at, name, to] = TOLD.map(|k| env::var(k).unwrap());
    let opened = saved::open(Path::new(&at), saved::pin_of(&name).unwrap()).unwrap();
    fs::write(to, serde_json::to_vec(&answers(&ask, opened)).unwrap()).unwrap();
}
fn cold(ask: &str, dir: &Dir, pin: Pin) -> Answers {
    let to = dir.0.join("answers");
    let told = [
        ask.into(),
        dir.file(),
        saved::name_of(&pin).into(),
        to.clone(),
    ];
    let child = Command::new(env::current_exe().unwrap())
        .args(["--exact", CHILD, "--ignored"])
        .envs(TOLD.into_iter().zip(&told))
        .output()
        .unwrap();
    assert!(child.status.success(), "{child:?}");
    let all = serde_json::from_slice(&fs::read(&to).unwrap()).unwrap();
    fs::remove_file(to).unwrap();
    all
}

/// Where the number is that an edit changes.
type Way = fn(&Revision<'_>) -> Id;
fn lives(ask: &str, was: Opened, way: Way, property: &str, [is, other]: [Value<'_>; 2]) {
    let dir = Dir::new(&format!("cold-{:?}", std::thread::current().id()));
    let parts = Parts {
        model: &was.model,
        sections: &was.sections,
        words: &was.words,
        provenance: &was.provenance,
    };
    let first = saved::save(parts, &dir.file()).unwrap();
    let before = answers(ask, was);
    assert_eq!(
        cold(ask, &dir, first),
        before,
        "{property}: saved and reopened"
    );

    let put = |from: Pin, value: Value<'_>| {
        let (mut to, store) = open_to_edit(&dir.file()).unwrap();
        let next = {
            let s = revision(&store, from);
            let id = way(&s);
            let node = s.graph.get(id).unwrap();
            let held = if from == first { is } else { other };
            assert_eq!(node.record.get(property), Some(held));
            commit(&store, &[from], &[with_property(&s, id, property, value)]).unwrap()
        };
        to.publish(MAIN, &next, &[]).unwrap()
    };
    let edited = put(first, other);
    let after = cold(ask, &dir, edited);
    let likeliest = |all: &Answers| all.iter().map(|p| winner(p)).collect::<Vec<_>>();
    assert_ne!(likeliest(&after), likeliest(&before), "{property} decides");
    let undone = put(edited, is);
    assert_eq!(cold(ask, &dir, undone), before, "{property}: undone");
    assert_eq!(
        cold(ask, &dir, first),
        before,
        "{property}: the first one stays"
    );
}
fn within(s: &Revision<'_>, kind: &str, path: &[&'static str]) -> Id {
    (path.iter()).fold(stage_named(s, kind), |id, r| s.one(id, r).unwrap())
}
pub fn with_steps(steps: Vec<StepSection>) -> Opened {
    let sections = Sections { steps, ..stage() };
    Opened {
        model: model(),
        words: words(),
        provenance: provenance(&sections),
        sections,
    }
}
fn the_step(s: &Revision<'_>) -> Id {
    let step = s.one(MODEL_ID, role::STEP).unwrap();
    s.one(step, role::SETTINGS).unwrap()
}

#[test]
fn slots() {
    let way: Way = |s| within(s, "slots", &["content", "read"]);
    lives(
        "stages",
        unsaved(),
        way,
        "b",
        [Value::Float(4.0), Value::Float(1e-6)],
    );
}
#[test]
fn spelling() {
    let way: Way = |s| within(s, "spell", &["content"]);
    lives(
        "spelling",
        spelling_last(),
        way,
        "copy",
        [Value::Float(0.9), Value::Float(0.)],
    );
}
#[test]
fn the_numeric_read() {
    let way: Way = |s| within(s, "numeric_read", &["content", "value_gate"]);
    lives(
        "stages",
        unsaved(),
        way,
        "b",
        [Value::Float(3.0), Value::Float(1e6)],
    );
}
#[test]
fn a_copy_step_alone() {
    let numbers = [Value::Float(0.5), Value::Float(1.0)];
    lives(
        "steps",
        with_steps(vec![copy_step()]),
        the_step,
        "threshold",
        numbers,
    );
}
#[test]
fn an_evidence_step_alone() {
    let p = evidence::read_params(&model(), false);
    let numbers = [Value::Float(p.scale), Value::Float(-40.)];
    lives(
        "steps",
        with_steps(vec![evidence_step(p)]),
        the_step,
        "scale",
        numbers,
    );
}
pub fn calling() -> Opened {
    let Whole {
        model,
        sections,
        words,
    } = joined();
    Opened {
        model,
        words,
        provenance: provenance(&sections),
        sections,
    }
}
#[test]
fn graph_calls() {
    let way: Way = |s| {
        let calls = s.one(MODEL_ID, role::GRAPH_CALLS).unwrap();
        s.one(s.one(calls, role::SETTINGS).unwrap(), "wiring")
            .unwrap()
    };
    lives(
        "calls",
        calling(),
        way,
        "gain_per_mille",
        [Value::Uint(500), Value::Uint(1)],
    );
}
