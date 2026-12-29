//! Identity is structural and stable; the canonical form executes identically; libraries merge without
//! loss, without rebinding, and store equal structures once.

use qlm_alu::{Alu, AluOp, BigInt, Limits, Value};
use qlm_program::capability::{canonical, id, Capability, CapabilityError, Id, Library};
use qlm_program::exec::{self, Work};
use qlm_program::graph::{
    Action, Call, Control, GraphNode, Memory, Next, Operation, ProgramGraph, StepBound,
};
use qlm_program::step::{Instr, Operand};
use qlm_program::store::Reg;

struct Gen(u64);
impl Gen {
    fn n(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) % n as u64) as usize
    }
    fn shuffle(&mut self, n: usize) -> Vec<usize> {
        let mut v: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            v.swap(i, self.n(i + 1));
        }
        v
    }
}

fn int(v: i64) -> Value {
    Value::Int(BigInt::from(v))
}

fn apply(op: AluOp, dst: usize, a: usize, b: usize) -> Action {
    Action::Instr(Instr::Apply {
        op,
        dst: Reg(dst),
        args: vec![Operand::Reg(Reg(a)), Operand::Reg(Reg(b))],
    })
}

/// A random operation over 3 data registers and the constants 0, 1, 2, calling `inner`.
fn random(g: &mut Gen, inner: Vec<Operation>) -> Operation {
    let k = 1 + g.n(4);
    let nodes = (0..k)
        .map(|_| {
            let action = if !inner.is_empty() && g.n(2) == 0 {
                Action::Call(Call {
                    operation: g.n(inner.len()),
                    dsts: vec![Reg(g.n(3))],
                    args: vec![Reg(g.n(6)), Reg(g.n(6))],
                    window: None,
                })
            } else {
                let op = [AluOp::Add, AluOp::Sub, AluOp::Mul][g.n(3)];
                apply(op, g.n(3), g.n(6), g.n(6))
            };
            let mut cell = || match g.n(k + 2) {
                t if t < k => Some(Next::Node(t)),
                t if t == k => Some(Next::Halt),
                _ => None,
            };
            let cells = [cell(), cell(), cell()];
            let control = match g.n(4) {
                0 => Control::Always(cells[0]),
                _ => Control::Compare {
                    a: Reg(g.n(6)),
                    b: Reg(g.n(6)),
                    cells,
                },
            };
            GraphNode { action, control }
        })
        .collect();
    Operation {
        graph: ProgramGraph {
            nodes,
            operations: inner,
        },
        data: 3,
        constants: vec![int(0), int(1), int(2)],
        inputs: vec![Reg(1), Reg(2)],
        outputs: vec![Reg(g.n(3))],
        steps: StepBound {
            base: 1 + g.n(30) as u64,
            per_unit: g.n(3) as u64,
            max: 60,
        },
        memory: Memory::None,
    }
}

fn nested(g: &mut Gen) -> Operation {
    let a = random(g, vec![]);
    let b = random(g, vec![]);
    let c = random(g, vec![a.clone(), b]);
    random(g, vec![c, a])
}

/// The same program written differently: nodes, data registers, constants and operations permuted,
/// with an unreachable node, an unused register, constant and operation added.
fn disguise(g: &mut Gen, op: &Operation) -> Operation {
    let k = op.graph.nodes.len();
    let mut node_at: Vec<usize> = vec![0];
    node_at.extend(g.shuffle(k - 1).into_iter().map(|i| i + 1)); // node 0 stays first
    let data = g.shuffle(op.data + 1); // one unused data register
    let consts = g.shuffle(op.constants.len());
    let n = op.graph.operations.len();
    let ops_at = g.shuffle(n);
    let reg = |r: Reg| {
        Reg(if r.0 < op.data {
            data[r.0]
        } else {
            op.data + 1 + consts[r.0 - op.data]
        })
    };
    let next = |t: Option<Next>| {
        t.map(|t| match t {
            Next::Node(j) => Next::Node(node_at[j]),
            Next::Halt => Next::Halt,
        })
    };
    let mut nodes = vec![None; k];
    for (i, node) in op.graph.nodes.iter().enumerate() {
        let action = match qlm_program::compose::rename_action(&node.action, &reg) {
            Action::Call(c) => Action::Call(Call {
                operation: ops_at[c.operation],
                ..c
            }),
            a => a,
        };
        let control = match &node.control {
            Control::Always(t) => Control::Always(next(*t)),
            Control::Compare { a, b, cells } => Control::Compare {
                a: reg(*a),
                b: reg(*b),
                cells: cells.map(next),
            },
        };
        nodes[node_at[i]] = Some(GraphNode { action, control });
    }
    let mut nodes: Vec<GraphNode> = nodes.into_iter().flatten().collect();
    nodes.push(GraphNode {
        action: apply(AluOp::Mul, 0, 0, 0),
        control: Control::Always(Some(Next::Halt)),
    });
    let mut constants = vec![int(0); op.constants.len()];
    for (i, c) in op.constants.iter().enumerate() {
        constants[consts[i]] = c.clone();
    }
    constants.push(int(77));
    let mut operations = vec![None; n];
    for (i, o) in op.graph.operations.iter().enumerate() {
        operations[ops_at[i]] = Some(disguise(g, o));
    }
    let mut operations: Vec<Operation> = operations.into_iter().flatten().collect();
    operations.push(random(g, vec![]));
    Operation {
        graph: ProgramGraph { nodes, operations },
        data: op.data + 1,
        constants,
        inputs: op.inputs.iter().map(|r| reg(*r)).collect(),
        outputs: op.outputs.iter().map(|r| reg(*r)).collect(),
        steps: op.steps,
        memory: op.memory,
    }
}

fn run(op: &Operation, x: i64, y: i64, limit: u64) -> (Option<Value>, u64) {
    let alu = Alu::new(Limits::bounded(4096, 8192));
    let mut w = Work::new(limit);
    let r = exec::call_one(op, &[int(x), int(y)], &alu, 1 << 24, None, &mut w).ok();
    (r, w.used)
}

#[test]
fn the_same_program_written_differently_has_the_same_id_and_the_same_canonical_form() {
    let mut g = Gen(1);
    for _ in 0..2000 {
        let op = nested(&mut g);
        let other = disguise(&mut g, &op);
        assert!(other.is_valid());
        assert_eq!(id(&op), id(&other), "{op:?}");
        assert_eq!(canonical(&op), canonical(&other));
        let c = canonical(&op).unwrap();
        assert_eq!(canonical(&c).as_ref(), Ok(&c), "idempotent");
        assert_eq!(id(&c), id(&op));
    }
}

#[test]
fn the_canonical_form_executes_identically() {
    let mut g = Gen(2);
    let (mut some, mut none) = (0, 0);
    for _ in 0..3000 {
        let op = nested(&mut g);
        let c = canonical(&op).unwrap();
        for _ in 0..4 {
            let (x, y) = (g.n(19) as i64 - 9, g.n(19) as i64 - 9);
            let limit = 1 + g.n(200) as u64;
            let r = run(&op, x, y, limit);
            assert_eq!(r, run(&c, x, y, limit), "{op:?} {x} {y} {limit}");
            if r.0.is_some() {
                some += 1;
            } else {
                none += 1;
            }
        }
    }
    assert!(some > 500 && none > 500, "{some} {none}");
}

fn leaf() -> Operation {
    let cmp = |cells| Control::Compare {
        a: Reg(1),
        b: Reg(3),
        cells,
    };
    Operation {
        graph: ProgramGraph::new(vec![
            GraphNode {
                action: apply(AluOp::Sub, 1, 1, 4),
                control: cmp([Some(Next::Halt), Some(Next::Node(1)), Some(Next::Node(1))]),
            },
            GraphNode {
                action: apply(AluOp::Add, 0, 0, 2),
                control: cmp([Some(Next::Node(0)), Some(Next::Halt), Some(Next::Node(0))]),
            },
        ]),
        data: 3,
        constants: vec![int(0), int(1)],
        inputs: vec![Reg(1), Reg(2)],
        outputs: vec![Reg(0)],
        steps: StepBound {
            base: 6,
            per_unit: 4,
            max: 1000,
        },
        memory: Memory::None,
    }
}

/// One node calling `inner`.
fn over(inner: Operation, args: [usize; 2]) -> Operation {
    let c = Call {
        operation: 0,
        dsts: vec![Reg(0)],
        args: args.map(Reg).to_vec(),
        window: None,
    };
    Operation {
        graph: ProgramGraph {
            nodes: vec![GraphNode {
                action: Action::Call(c),
                control: Control::Always(Some(Next::Halt)),
            }],
            operations: vec![inner],
        },
        ..leaf()
    }
}

#[test]
fn every_part_of_an_operation_is_in_its_id() {
    let base = over(leaf(), [1, 2]);
    let mut variants: Vec<(&str, Operation)> = vec![("base", base.clone())];
    let mut add = |what, f: &dyn Fn(&mut Operation)| {
        let mut o = base.clone();
        f(&mut o);
        assert!(o.is_valid(), "{what}");
        variants.push((what, o));
    };
    add("base steps", &|o| o.steps.base += 1);
    add("per unit", &|o| o.steps.per_unit += 1);
    add("max", &|o| o.steps.max += 1);
    add("memory", &|o| o.memory = Memory::ReadOnly);
    add("output", &|o| o.outputs = vec![Reg(1)]);
    add("argument order", &|o| o.inputs.reverse());
    add("argument count", &|o| o.inputs.truncate(1));
    // (not [2, 1]: that IS the argument order reversed, and has its id)
    add("call arguments", &|o| *o = over(leaf(), [1, 1]));
    add("a constant's value", &|o| {
        o.graph.operations[0].constants[1] = int(2)
    });
    add("a dependency's allowance", &|o| {
        o.graph.operations[0].steps.max += 1
    });
    add("a dependency's program", &|o| {
        o.graph.operations[0].graph.nodes[1].action = apply(AluOp::Sub, 0, 0, 2)
    });
    add("an operand's order", &|o| {
        o.graph.operations[0].graph.nodes[1].action = apply(AluOp::Add, 0, 2, 0)
    });
    add("an empty cell", &|o| {
        o.graph.nodes[0].control = Control::Always(None)
    });
    let ids: std::collections::BTreeMap<Id, &str> =
        variants.iter().map(|(w, o)| (id(o).unwrap(), *w)).collect();
    assert_eq!(ids.len(), variants.len(), "{ids:?}");
}

#[test]
fn an_id_reads_back_from_its_text() {
    let i = id(&leaf()).unwrap();
    assert_eq!(i.to_string().parse::<Id>(), Ok(i));
    for bad in ["", "xyz", &"0".repeat(63), &"G".repeat(64), &"é".repeat(32)] {
        assert!(bad.parse::<Id>().is_err(), "{bad}");
    }
}

/// M1 and M2 on random independent libraries.
#[test]
fn libraries_merge_without_loss_in_any_order_and_store_each_structure_once() {
    let mut g = Gen(3);
    for _ in 0..100 {
        let shared = random(&mut g, vec![]);
        let build = |g: &mut Gen| {
            let mut ops: Vec<Operation> = (0..4).map(|_| nested(g)).collect();
            // both libraries hold the same structure, written differently, alone and as a dependency
            ops.push(disguise(g, &shared));
            let d = disguise(g, &shared);
            ops.push(random(g, vec![d]));
            let mut l = Library::new();
            let ids: Vec<Id> = ops.iter().map(|o| l.insert(o).unwrap()).collect();
            (ops, l, ids)
        };
        let (oa, a, ia) = build(&mut g);
        let (ob, b, ib) = build(&mut g);
        let (mut ab, mut ba) = (a.clone(), b.clone());
        ab.merge(&b).unwrap();
        ba.merge(&a).unwrap();
        assert_eq!(ab, ba, "order does not matter");
        let once = ab.clone();
        ab.merge(&b).unwrap();
        ab.merge(&a).unwrap();
        ab.merge(&once).unwrap();
        assert_eq!(ab, once, "merging again changes nothing");
        assert!(ab.len() < a.len() + b.len(), "the shared structure is one");
        let both = a
            .entries()
            .filter(|(i, _)| b.entries().any(|(j, _)| j == *i));
        assert_eq!(ab.len(), a.len() + b.len() - both.count());
        // every capability of both, the same results and work, from the merged library
        for (op, i) in oa.iter().zip(&ia).chain(ob.iter().zip(&ib)) {
            let m = ab.get(*i).unwrap();
            for _ in 0..3 {
                let (x, y) = (g.n(19) as i64 - 9, g.n(19) as i64 - 9);
                let limit = 1 + g.n(200) as u64;
                assert_eq!(run(op, x, y, limit), run(&m, x, y, limit));
            }
        }
        // stored and read back
        let back = Library::from_entries(ab.entries().map(|(i, c)| (i, c.clone()))).unwrap();
        assert_eq!(back, ab);
    }
}

/// Two libraries whose programs both call their own operation 0.
#[test]
fn merging_never_rebinds_a_call() {
    let mut other = leaf();
    other.graph.nodes[1].action = apply(AluOp::Sub, 0, 0, 2);
    let (p, q) = (over(leaf(), [1, 2]), over(other, [1, 2]));
    for flip in [false, true] {
        let (first, second) = if flip { (&q, &p) } else { (&p, &q) };
        let (mut l, mut r) = (Library::new(), Library::new());
        l.insert(first).unwrap();
        r.insert(second).unwrap();
        l.merge(&r).unwrap();
        let p2 = l.get(id(&p).unwrap()).unwrap();
        let q2 = l.get(id(&q).unwrap()).unwrap();
        assert_eq!(run(&p2, 3, 5, 1000).0, Some(int(15)));
        assert_eq!(run(&q2, 3, 5, 1000).0, Some(int(-15)));
    }
}

#[test]
fn distinct_programs_stay_distinct_even_where_they_agree() {
    // x * y by adding y, x times; and by adding x, y times
    let (a, b) = (over(leaf(), [1, 2]), over(leaf(), [2, 1]));
    let mut l = Library::new();
    l.insert(&a).unwrap();
    l.insert(&b).unwrap();
    assert_eq!(l.len(), 3, "two programs over one shared multiplication");
}

#[test]
fn a_library_that_is_not_whole_is_refused() {
    let mut l = Library::new();
    let top = l.insert(&over(leaf(), [1, 2])).unwrap();
    let dep = id(&leaf()).unwrap();
    let all: Vec<(Id, Capability)> = l.entries().map(|(i, c)| (i, c.clone())).collect();
    assert!(Library::from_entries(all.clone()).is_ok());
    let without: Vec<_> = all.iter().filter(|(i, _)| *i != dep).cloned().collect();
    assert_eq!(
        Library::from_entries(without),
        Err(CapabilityError::Unresolved(dep))
    );
    // changed content under an unchanged id
    let mut tampered = all.clone();
    let e = tampered.iter_mut().find(|(i, _)| *i == dep).unwrap();
    e.1.constants[1] = int(5);
    assert!(matches!(
        Library::from_entries(tampered),
        Err(CapabilityError::Mismatch { .. })
    ));
    // content with its own id, but not a well-formed program: wrong argument count for its dependency
    let mut c = all.iter().find(|(i, _)| *i == top).unwrap().1.clone();
    if let Action::Call(call) = &mut c.nodes[0].action {
        call.args.pop();
    }
    let bad = vec![
        (c.id(), c),
        all.iter().find(|(i, _)| *i == dep).unwrap().clone(),
    ];
    assert!(Library::from_entries(bad).is_err());
    // an unused dependency, and a non-canonical program
    let mut c = all.iter().find(|(i, _)| *i == dep).unwrap().1.clone();
    c.dependencies.push(top);
    let mut extra = all.clone();
    extra.push((c.id(), c));
    assert!(Library::from_entries(extra).is_err());
    let mut c = all.iter().find(|(i, _)| *i == dep).unwrap().1.clone();
    c.data += 1; // shifts nothing it names into place
    let mut extra = all;
    extra.push((c.id(), c));
    assert!(Library::from_entries(extra).is_err());
    assert!(l.get(id(&random(&mut Gen(9), vec![])).unwrap()).is_err());
}

/// A chain shared at every level: 2^10 copies of the leaf if embedded, 11 entries here.
#[test]
fn shared_dependencies_are_stored_once() {
    let twice = |o: &Operation| {
        let call = |operation| {
            Action::Call(Call {
                operation,
                dsts: vec![Reg(0)],
                args: vec![Reg(1), Reg(2)],
                window: None,
            })
        };
        Operation {
            graph: ProgramGraph {
                nodes: vec![
                    GraphNode {
                        action: call(0),
                        control: Control::Always(Some(Next::Node(1))),
                    },
                    GraphNode {
                        action: call(1),
                        control: Control::Always(Some(Next::Halt)),
                    },
                ],
                operations: vec![o.clone(), o.clone()],
            },
            ..leaf()
        }
    };
    let mut l = Library::new();
    let mut top = leaf();
    for _ in 0..10 {
        top = twice(&top); // the embedded form doubles: 2^10 leaves
        l.insert(&top).unwrap();
    }
    assert_eq!(l.len(), 11);
    l.validate().unwrap();
}

#[test]
fn reversing_the_arguments_and_reversing_the_call_are_one_program() {
    let mut a = over(leaf(), [1, 2]);
    a.inputs.reverse();
    assert_eq!(id(&a), id(&over(leaf(), [2, 1])));
}
