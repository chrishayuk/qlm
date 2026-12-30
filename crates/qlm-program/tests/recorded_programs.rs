//! Programs that earlier Python engines acquired, on the problems those engines solved with them. The executor must give
//! every recorded outcome (the answer and step count of a run that halts, the kind and step of one that fails) and
//! every state between: the register file after each action, compared by checksum. Nothing is learned again or corrected.
//!
//! The fixtures are as q-lm exported them (`mid/export_rust_parity.py`, `mid/export_rust_c004.py`). They write a program
//! as one line for each way out of a state, `IF state [a rel b] THEN action GOTO state`, where a state is named by the
//! action that led to it. So a state is a node, and its lines are the node's control.

use qlm_alu::{Alu, AluOp, BigInt, Limits, Value};
use qlm_program::exec::{self, ExecError, Work};
use qlm_program::graph::{Action, Control, GraphNode, Next, ProgramGraph};
use qlm_program::step::{replay, Budget, Instr, Machine, Operand, StepError};
use qlm_program::store::{Address, Capacity, Location, Reg, Store, Write};
use std::collections::{BTreeMap, HashMap};

const HALT: &str = "halt";
const RELATIONS: [&str; 3] = ["<", "=", ">"];
/// Bounds that no recorded run meets: the largest value, 100!, has 525 bits.
fn values() -> Limits {
    Limits::bounded(4096, 8192)
}
const MEMORY_BITS: u64 = 1 << 24;
const TRACE_BITS: u64 = 1 << 40;
const WORK: u64 = 1 << 40;

fn register(text: &str) -> Reg {
    Reg(text.strip_prefix('r').unwrap().parse().unwrap())
}
fn instruction(text: &str) -> Instr {
    let parts: Vec<&str> = text.split(' ').collect();
    let read = |r: &&str| Operand::Reg(register(r));
    match parts.as_slice() {
        ["READ", dst, addr] => Instr::Read {
            dst: register(dst),
            addr: read(addr),
        },
        ["APPLY", op, dst, args @ ..] => Instr::Apply {
            op: op.parse::<AluOp>().unwrap(),
            dst: register(dst),
            args: args.iter().map(read).collect(),
        },
        _ => panic!("{text}"),
    }
}

/// One way out of a state: under a comparison or always, to another state by its action.
struct Way<'a> {
    test: Option<[&'a str; 3]>,
    action: &'a str,
    to: &'a str,
}
fn ways<'a>(lines: &[&'a str]) -> HashMap<&'a str, Vec<Way<'a>>> {
    let mut out: HashMap<_, Vec<_>> = HashMap::new();
    for line in lines {
        let (from, then) = line.split_once(" THEN ").unwrap();
        let (action, to) = then.split_once(" GOTO ").unwrap();
        let from = from.strip_prefix("IF ").unwrap();
        let (state, test) = from.split_once(' ').map_or((from, None), |(state, test)| {
            let test = test.strip_prefix('[').unwrap().strip_suffix(']').unwrap();
            let parts: Vec<&str> = test.split(' ').collect();
            (state, Some(parts.try_into().unwrap()))
        });
        out.entry(state).or_default().push(Way { test, action, to });
    }
    out
}
/// The program of these lines that begins at `start`.
fn program(lines: &[&str], start: &str) -> ProgramGraph {
    let ways = ways(lines);
    let [first] = ways[start].as_slice() else {
        panic!("one way out of {start}")
    };
    let mut states = vec![(first.to, first.action)];
    let mut nodes = Vec::new();
    while let Some(&(state, action)) = states.get(nodes.len()) {
        let control = match ways.get(state).map_or(&[][..], Vec::as_slice) {
            [] => Control::Always(None),
            [way] if way.test.is_none() => Control::Always(next(&mut states, way)),
            compared => {
                let [a, _, b] = compared[0].test.unwrap();
                let mut cells = [None; 3];
                for way in compared {
                    let [x, relation, y] = way.test.unwrap();
                    assert_eq!((x, y), (a, b), "{state} compares one pair");
                    let cell = RELATIONS.iter().position(|r| *r == relation).unwrap();
                    assert!(cells[cell].is_none(), "{state} {relation} has one way");
                    cells[cell] = next(&mut states, way);
                }
                Control::Compare {
                    a: register(a),
                    b: register(b),
                    cells,
                }
            }
        };
        nodes.push(GraphNode {
            action: Action::Instr(instruction(action)),
            control,
        });
    }
    ProgramGraph::new(nodes)
}
/// Where a way leads: to the end, or to the node of its state, which is a new one the first time.
fn next<'a>(states: &mut Vec<(&'a str, &'a str)>, way: &Way<'a>) -> Option<Next> {
    if way.to == HALT {
        return Some(Next::Halt);
    }
    let known = states.iter().position(|(s, _)| *s == way.to);
    Some(Next::Node(known.unwrap_or_else(|| {
        states.push((way.to, way.action));
        states.len() - 1
    })))
}

fn integers(text: &str) -> Vec<BigInt> {
    match text {
        "-" => vec![],
        text => text.split(',').map(|x| x.parse().unwrap()).collect(),
    }
}
fn store(registers: &str, constants: [usize; 2], memory: &str) -> Store {
    let cells = integers(memory);
    let capacity = Capacity {
        cells: cells.len(),
        bits: MEMORY_BITS,
    };
    let registers = integers(registers).into_iter().map(Value::Int).collect();
    let mut store = Store::new(registers, capacity).unwrap();
    for r in constants {
        store.protect(Reg(r)).unwrap();
    }
    let cells = cells.into_iter().enumerate().map(|(i, v)| Write {
        to: Location::Mem(Address::Index(i.into())),
        value: Value::Int(v),
    });
    store.commit(&cells.collect::<Vec<_>>()).unwrap();
    store
}
/// FNV-1a over 64 bits, the exporters' checksum.
fn checksum(text: &str) -> String {
    let step = |h: u64, b: u8| (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01B3);
    format!("{:016x}", text.bytes().fold(0xCBF2_9CE4_8422_2325, step))
}

/// What a run gives, in the words of the fixtures.
#[derive(Debug, PartialEq)]
struct Ran {
    outcome: String,
    actions: usize,
    states: String,
}
fn run(program: &ProgramGraph, store: Store, steps: u64) -> Ran {
    let budget = Budget {
        steps,
        trace_bits: TRACE_BITS,
    };
    let (initial, alu) = (store.clone(), Alu::new(values()));
    let mut m = Machine::new(store, alu, budget);
    let result = exec::run(&mut m, program, &mut Work::new(WORK));
    let used = m.steps_used();
    let outcome = match result {
        Ok(()) => format!("ok {} {used}", m.store().reg(Reg(0)).unwrap()),
        // the exporters count the step that was not found
        Err(ExecError::NoRule { .. }) => format!("norule {}", used + 1),
        Err(ExecError::Step(StepError::BudgetExhausted { .. })) => format!("budget {used}"),
        Err(e) => panic!("{e:?}"),
    };
    assert_eq!(&replay(initial.clone(), alu, m.trace()).unwrap(), m.store());
    let mut registers = initial.register_values().to_vec();
    let mut states = String::new();
    for record in m.trace() {
        for write in &record.writes {
            if let Location::Reg(r) = &write.to {
                registers[r.0] = write.value.clone();
            }
        }
        let row: Vec<String> = registers.iter().map(Value::to_string).collect();
        states.push_str(&row.join(","));
        states.push('\n');
    }
    Ran {
        outcome,
        actions: m.trace().len(),
        states: checksum(&states),
    }
}

/// A fixture's programs, each with the words after its keyword, and its problems.
type Fixture<'a> = (Vec<(Vec<&'a str>, Vec<&'a str>)>, Vec<Vec<&'a str>>);
fn fixture<'a>(text: &'a str, keyword: &str) -> Fixture<'a> {
    let (mut programs, mut problems) = (vec![], vec![]);
    let mut lines = (text.lines()).filter(|l| !l.is_empty() && !l.starts_with("--"));
    while let Some(line) = lines.next() {
        let mut words = line.split(' ');
        match words.next().unwrap() {
            "PROBLEM" => problems.push(words.collect()),
            word if word == keyword => {
                let body = lines.by_ref().take_while(|l| *l != "END");
                programs.push((words.collect(), body.collect()));
            }
            _ => panic!("{line}"),
        }
    }
    (programs, problems)
}

/// Acquired from traces (q-lm MID-COMPUTE-001). The list maximum lacks cells that its problems reach.
#[test]
fn programs_acquired_from_traces_give_every_recorded_outcome() {
    let (sets, problems) = fixture(include_str!("fixtures/mid_compute_001.txt"), "RULES");
    let mut kinds = BTreeMap::new();
    let mut actions = 0;
    for p in &problems {
        let [set, task, _, _, steps, registers, memory, states, count, outcome @ ..] = p.as_slice()
        else {
            panic!("{p:?}")
        };
        let set = &sets[set.parse::<usize>().unwrap()].1;
        let start = format!("{task}:start");
        let ran = run(
            &program(set, &start),
            store(registers, [6, 7], memory),
            steps.parse().unwrap(),
        );
        let recorded = Ran {
            outcome: outcome.join(" "),
            actions: count.parse().unwrap(),
            states: states.to_string(),
        };
        assert_eq!(ran, recorded, "{p:?}");
        *kinds.entry(outcome[0]).or_insert(0) += 1;
        actions += ran.actions;
    }
    assert_eq!(kinds, BTreeMap::from([("ok", 648), ("norule", 72)]));
    assert_eq!(actions, 94_452);
}

/// Acquired from inputs and outputs alone (q-lm MID-COMPUTE-004 and -007): products from sums, list sum and maximum,
/// pointer chasing, greatest common divisor and others, up to inputs of 10^12 and values of 2^200.
#[test]
fn programs_acquired_from_examples_give_every_recorded_answer() {
    let (programs, problems) = fixture(include_str!("fixtures/mid_compute_004.txt"), "PROGRAM");
    let programs: HashMap<_, _> = (programs.iter())
        .map(|(words, body)| {
            let [name, _, zero, one] = words.as_slice() else {
                panic!("{words:?}")
            };
            let constants = [zero, one].map(|r| r.parse().unwrap());
            (*name, (program(body, "start"), constants))
        })
        .collect();
    let (mut correct, mut actions) = (0, 0);
    for p in &problems {
        let [name, _, _, steps, registers, memory, states, count, answer, outcome @ ..] =
            p.as_slice()
        else {
            panic!("{p:?}")
        };
        let (program, constants) = &programs[name];
        let ran = run(
            program,
            store(registers, *constants, memory),
            steps.parse().unwrap(),
        );
        let recorded = Ran {
            outcome: outcome.join(" "),
            actions: count.parse().unwrap(),
            states: states.to_string(),
        };
        assert_eq!(ran, recorded, "{p:?}");
        correct += usize::from(ran.outcome.starts_with(&format!("ok {answer} ")));
        actions += ran.actions;
    }
    // the one other is the divisor at 10^12, which spends its steps
    assert_eq!((programs.len(), problems.len(), correct), (29, 1640, 1639));
    assert_eq!(actions, 597_329);
}
