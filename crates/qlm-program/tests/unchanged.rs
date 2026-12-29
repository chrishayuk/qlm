//! What existed before several results and windows is exactly what it was: operations with one
//! output and calls without a window keep their ids (so their canonical bytes), their stored
//! form, their results, their steps, their work and their traces. The values pinned here were
//! produced by the engine BEFORE the interface was extended (commit 7826a17).

mod ops;

use ops::{apply, call, compare, count, get, int, machine, then, STEPS};
use qlm_alu::AluOp;
use qlm_program::capability::{canonical, id, Library, SEMANTICS};
use qlm_program::exec::{self, Work};
use qlm_program::graph::{Memory, Next, Operation, ProgramGraph, StepBound};
use qlm_program::store::Reg;

/// r0 += r1 * r2 by repeated addition; registers 3 and 4 hold 0 and 1.
fn mul() -> Operation {
    Operation {
        graph: ProgramGraph::new(vec![
            compare(
                apply(AluOp::Sub, 1, 1, 4),
                1,
                3,
                [Next::Halt, Next::Node(1), Next::Node(1)],
            ),
            compare(
                apply(AluOp::Add, 0, 0, 2),
                1,
                3,
                [Next::Node(0), Next::Halt, Next::Node(0)],
            ),
        ]),
        data: 3,
        constants: vec![int(0), int(1)],
        inputs: vec![Reg(1), Reg(2)],
        outputs: vec![Reg(0)],
        steps: StepBound {
            base: 4,
            per_unit: 3,
            max: 1 << 20,
        },
        memory: Memory::None,
    }
}

/// `(v, n) -> count(v, n)` by calling the walk, which reads the caller's whole memory.
fn relay() -> Operation {
    Operation {
        graph: ProgramGraph {
            nodes: vec![then(call(0, &[2], &[0, 1], None), Next::Halt)],
            operations: vec![count(Memory::ReadOnly)],
        },
        data: 3,
        constants: vec![int(0), int(2)],
        inputs: vec![Reg(0), Reg(1)],
        outputs: vec![Reg(2)],
        steps: STEPS,
        memory: Memory::ReadOnly,
    }
}

const PINNED: [(&str, &str); 4] = [
    (
        "mul",
        "abc5dc057aa2926c130e30ac6bf63d60b016911554610065dae0a419b18cd7b1",
    ),
    (
        "count",
        "9e2ddc4717801b422397828e086140fb83dad7a73118a90ddabeed075d06d459",
    ),
    (
        "get",
        "081884a950687428d49d39ea0ddb8bde203557d216929d8dffbd73597f213e75",
    ),
    (
        "relay",
        "23dc641523a96cdc13ea0f4bcb22d6a9bffc12e1a55fad93e6e76d1f9b0b273d",
    ),
];

const TRACE: &str =
    "0 | WRITE r0 #6 |  | r0:=6 | ok\n1 | WRITE r0 #2 |  | r0:=2 | ok\n2 | HALT |  |  | ok";

fn all() -> Vec<(&'static str, Operation)> {
    vec![
        ("mul", mul()),
        ("count", count(Memory::ReadOnly)),
        ("get", get(Memory::ReadOnly)),
        ("relay", relay()),
    ]
}

#[test]
fn the_semantics_version_is_unchanged() {
    assert_eq!(SEMANTICS, "qlm-program/1");
}

#[test]
fn existing_operations_keep_their_ids() {
    for ((name, op), (pinned_name, pinned)) in all().into_iter().zip(PINNED) {
        assert_eq!(name, pinned_name);
        let got = id(&op).unwrap().to_string();
        assert_eq!(got, pinned, "{name}");
        // and the canonical form is still a one-output operation without windows
        let c = canonical(&op).unwrap();
        assert_eq!(c.outputs.len(), 1);
        assert_eq!(id(&c).unwrap().to_string(), pinned);
    }
    // a library of them is closed (the relay's walk is its dependency) and merges as before
    let mut l = Library::new();
    for (_, op) in all() {
        l.insert(&op).unwrap();
    }
    assert_eq!(l.len(), 4);
}

#[test]
fn an_existing_call_has_the_trace_steps_and_work_it_had() {
    // r0 := mul(r1, r2), then r0 := relay(r0, r1) on memory, then halt
    let g = ProgramGraph {
        nodes: vec![
            then(call(0, &[0], &[1, 2], None), Next::Node(1)),
            then(call(1, &[0], &[0, 1], None), Next::Halt),
        ],
        operations: vec![mul(), relay()],
    };
    let mut m = machine(&[0, 3, 2, 0, 1], &[3, 4], &[6, 1, 6, 6], 100);
    let mut work = Work::new(10_000);
    exec::run(&mut m, &g, &mut work).unwrap();
    let text: Vec<String> = m.trace().iter().map(ToString::to_string).collect();
    let text = text.join("\n");
    assert_eq!(text, TRACE);
    assert_eq!((m.steps_used(), work.used), (3, 18));
}
