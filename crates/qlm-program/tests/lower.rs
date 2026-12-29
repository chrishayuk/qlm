//! A rule set and the operation made from it take the same decisions over the same memory, and a rule set a graph
//! cannot state is refused.
use qlm_alu::{Alu, Limits, Value};
use qlm_program::capability::json::{capabilities, capabilities_json};
use qlm_program::capability::Library;
use qlm_program::exec::{BitLimits, Failure, Projection, Work};
use qlm_program::graph::{Memory, Operation};
use qlm_program::lower::{lower, Exit, Frame, LowerError};
use qlm_program::step::{Budget, Instr, Machine, Operand, ParseLimits};
use qlm_program::store::{Address, Capacity, Location, Reg, Store, Write};
use qlm_program::{parse_rules, rules::run, Rule};
use serde_json::json;

/// Finds the first cell equal to the last one, and gives its follower. Halts at `none` when there is none.
const FOLLOWER: &str = "\
IF start THEN APPLY SUB r2 r0 #1 GOTO last
IF last THEN READ r3 r2 GOTO begin
IF begin THEN WRITE r4 #0 GOTO at
IF at [r4 < r2] THEN READ r5 r4 GOTO same
IF at [r4 = r2] THEN WRITE r1 #0 GOTO missed
IF same [r5 < r3] THEN APPLY ADD r4 r4 #1 GOTO at
IF same [r5 = r3] THEN APPLY ADD r4 r4 #1 GOTO found
IF same [r5 > r3] THEN APPLY ADD r4 r4 #1 GOTO at
IF found THEN READ r1 r4 GOTO small
IF small [r1 < #3] THEN WRITE r6 #1 GOTO done
IF small [r1 = #3] THEN WRITE r6 #2 GOTO done
IF small [r1 > #3] THEN WRITE r6 #3 GOTO done
IF done THEN HALT GOTO answer
IF missed THEN HALT GOTO none
";
const EXITS: [Exit; 2] = [
    Exit {
        label: "none",
        code: 0,
    },
    Exit {
        label: "answer",
        code: 1,
    },
];
const LIMITS: BitLimits = BitLimits {
    result_bits: 64,
    work_bits: 128,
    store_bits: 4096,
};

fn rules(text: &str) -> Vec<Rule> {
    parse_rules(
        text,
        ParseLimits {
            max_literal_chars: 8,
        },
    )
    .unwrap()
}
fn frame(steps: u64) -> Frame<'static> {
    Frame {
        registers: 7,
        inputs: &[Reg(0)],
        outputs: &[Reg(1), Reg(6)],
        steps,
    }
}
fn lowered(text: &str) -> Result<Operation, LowerError> {
    lower(&rules(text), "start", frame(100), &EXITS)
}

/// The rule executor's halting label, results and steps.
fn by_rules(cells: &[i64], steps: u64) -> Option<(String, Vec<Value>, u64)> {
    let mut regs = vec![Value::int(0); 7];
    regs[0] = Value::int(cells.len());
    let mut store = Store::new(
        regs,
        Capacity {
            cells: 16,
            bits: 4096,
        },
    )
    .unwrap();
    let writes: Vec<_> = (cells.iter().enumerate())
        .map(|(i, &v)| Write {
            to: Location::Mem(Address::Index(i.into())),
            value: Value::int(v),
        })
        .collect();
    store.commit(&writes).unwrap();
    let mut m = Machine::new(
        store,
        Alu::new(Limits::bounded(64, 128)),
        Budget {
            steps,
            trace_bits: 1 << 20,
        },
    );
    let mut log = vec![];
    let label = run(&mut m, &rules(FOLLOWER), "start", &mut log).ok()?;
    let out = [1, 6].map(|r| m.store().reg(Reg(r)).unwrap().clone());
    Some((label, out.to_vec(), m.trace().len() as u64))
}
fn by_graph(op: &Operation, cells: &[i64]) -> (Result<Vec<Value>, Failure>, u64) {
    let mut work = Work::new(1000);
    let read = |a: &Address| match a {
        Address::Index(i) => usize::try_from(i)
            .ok()
            .and_then(|i| cells.get(i))
            .map(|&v| Value::int(v)),
        Address::Node(_) => None,
    };
    let call = Projection {
        limits: LIMITS,
        trace_bits: 1 << 20,
    };
    let args = [Value::int(cells.len())];
    let done = call.call(op, &args, &mut work, read, &|| false).unwrap();
    (done.outcome, done.trace.len() as u64)
}

#[test]
fn both_forms_decide_alike_on_every_short_memory() {
    let op = lowered(FOLLOWER).unwrap();
    assert_eq!(op.memory, Memory::ReadOnly);
    // the stored form reads back as the same program
    let mut library = Library::new();
    let id = library.insert(&op).unwrap();
    let stored =
        capabilities(&json!({"capabilities": capabilities_json(&library).unwrap()})).unwrap();
    let op = stored.get(id).unwrap();
    let mut seen = [0; 2];
    for n in 1..=5u32 {
        for code in 0..4i64.pow(n) {
            let cells: Vec<i64> = (0..n).map(|i| 1 + code / 4i64.pow(i) % 4).collect();
            let (label, mut out, steps) = by_rules(&cells, 100).unwrap();
            let exit = EXITS.iter().find(|e| e.label == label).unwrap().code;
            seen[exit as usize] += 1;
            out.insert(0, Value::int(exit));
            let (graph, used) = by_graph(&op, &cells);
            assert_eq!((graph.unwrap(), used), (out, steps + 1), "{cells:?}");
        }
    }
    assert!(seen.iter().all(|&n| n > 0), "{seen:?}");
}

/// The exit's write is paid for by one more step, so a run is admitted in one form exactly when it is in the other.
#[test]
fn the_step_allowance_admits_the_same_runs() {
    let cells = [1, 2, 3, 1];
    let (_, _, exact) = by_rules(&cells, 100).unwrap();
    for (steps, fits) in [(exact, true), (exact - 1, false)] {
        let op = lower(&rules(FOLLOWER), "start", frame(steps), &EXITS).unwrap();
        assert_eq!(by_rules(&cells, steps).is_some(), fits);
        assert_eq!(by_graph(&op, &cells).0.is_ok(), fits);
    }
}

/// An outcome no rule covers stays an error in the graph.
#[test]
fn an_uncovered_outcome_is_still_an_error() {
    let partial = FOLLOWER.replace("IF small [r1 > #3] THEN WRITE r6 #3 GOTO done\n", "");
    let op = lowered(&partial).unwrap();
    assert!(by_graph(&op, &[1, 3, 1]).0.is_ok());
    assert!(by_graph(&op, &[1, 4, 1]).0.is_err());
}

#[test]
fn rules_a_graph_cannot_state_are_refused() {
    let control = |l: &str| LowerError::Control(l.into());
    let cases = [
        // two comparisons at one label, an outcome twice, a tested rule beside an untested one, two tests
        ("[r1 = #3]", "[r2 = #3]", control("small")),
        ("[r1 > #3]", "[r1 = #3]", control("small")),
        ("IF small [r1 = #3]", "IF small", control("small")),
        ("[r1 = #3]", "[r1 = #3] [r2 = #3]", control("small")),
        ("[r1 < #3] THEN", "[r9 < #3] THEN", control("small")),
        ("GOTO none", "GOTO nowhere", LowerError::Exit(13)),
        // r7 is the exit code's register
        ("WRITE r6 #1", "WRITE r7 #1", LowerError::Register(9)),
        ("WRITE r6 #1", "WRITE [#0] #1", LowerError::Operation),
        (
            "IF start THEN",
            "IF start [r0 > #1] THEN",
            LowerError::Entry,
        ),
    ];
    for (from, to, want) in cases {
        assert_eq!(lowered(&FOLLOWER.replacen(from, to, 1)), Err(want), "{to}");
    }
    let twice = [
        EXITS[0],
        Exit {
            label: "answer",
            code: 0,
        },
    ];
    assert_eq!(
        lower(&rules(FOLLOWER), "start", frame(9), &twice),
        Err(LowerError::Exits)
    );
    assert_eq!(
        lower(&rules(FOLLOWER), "start", frame(u64::MAX), &EXITS),
        Err(LowerError::Steps)
    );
}

/// Built by hand, a rule can name any register: it is refused, never computed with.
#[test]
fn registers_outside_the_frame_are_refused_at_the_largest_number() {
    for outside in [7, 8, usize::MAX - 1, usize::MAX].map(Reg) {
        let mut changed = rules(FOLLOWER);
        let at = changed.iter().position(|r| !r.tests.is_empty()).unwrap();
        let label = changed[at].label.clone();
        for r in changed.iter_mut().filter(|r| r.label == label) {
            r.tests[0].a = Operand::Reg(outside);
        }
        let refused = lower(&changed, "start", frame(9), &EXITS);
        assert_eq!(refused, Err(LowerError::Register(at)), "{outside:?}");
        let mut changed = rules(FOLLOWER);
        changed[0].instr = Instr::Read {
            dst: Reg(1),
            addr: Operand::Reg(outside),
        };
        let refused = lower(&changed, "start", frame(9), &EXITS);
        assert_eq!(refused, Err(LowerError::Register(0)), "{outside:?}");
    }
    for registers in [isize::MAX as usize, usize::MAX - 1, usize::MAX] {
        let wide = Frame {
            registers,
            ..frame(9)
        };
        let refused = lower(&rules(FOLLOWER), "start", wide, &EXITS);
        assert_eq!(refused, Err(LowerError::Operation));
    }
}
