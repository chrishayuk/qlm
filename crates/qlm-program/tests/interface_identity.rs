//! Identity, storage and merging with several results and windows: the order of outputs, the
//! destinations of calls and the registers of windows are part of what an operation is; register
//! names are not; libraries carry all of it.

mod ops;

use ops::{apply, call, count, get, int, quot_mod, then, window, STEPS};
use qlm_alu::{AluOp, Value};
use qlm_program::capability::{canonical, id, Capability, CapabilityError, Id, Library};
use qlm_program::compose::rename_action;
use qlm_program::exec::{self, ExecError, Work};
use qlm_program::graph::{GraphNode, Memory, Next, Operation, ProgramGraph};
use qlm_program::store::{Reg, Store, Window};

/// `(a, b) -> (q + r, q - r)` of `(q, r) := quot_mod(a, b)`, received in `dsts`.
fn sum_and_difference(dsts: [usize; 2]) -> Operation {
    Operation {
        graph: ProgramGraph {
            nodes: vec![
                then(call(0, &dsts, &[0, 1], None), Next::Node(1)),
                then(apply(AluOp::Add, 4, 2, 3), Next::Node(2)),
                then(apply(AluOp::Sub, 5, 2, 3), Next::Halt),
            ],
            operations: vec![quot_mod()],
        },
        data: 6,
        constants: vec![],
        inputs: vec![Reg(0), Reg(1)],
        outputs: vec![Reg(4), Reg(5)],
        steps: STEPS,
        memory: Memory::None,
    }
}

/// `(v, n, base) -> count(v, n)` through the window `(base, 2, n)`; the constant 2 in r4.
fn column(window_regs: [usize; 3], memory: Memory) -> Operation {
    let [b, s, l] = window_regs;
    Operation {
        graph: ProgramGraph {
            nodes: vec![then(call(0, &[3], &[0, 1], window(b, s, l)), Next::Halt)],
            operations: vec![count(Memory::ReadOnly)],
        },
        data: 4,
        constants: vec![int(2)],
        inputs: vec![Reg(0), Reg(1), Reg(2)],
        outputs: vec![Reg(3)],
        steps: STEPS,
        memory,
    }
}

/// `op` with its data registers permuted by `to` (constants keep their places).
fn renamed(op: &Operation, to: &[usize]) -> Operation {
    let map = |r: Reg| if r.0 < op.data { Reg(to[r.0]) } else { r };
    let nodes = (op.graph.nodes.iter())
        .map(|n| GraphNode {
            action: rename_action(&n.action, &map),
            control: n.control.clone(),
        })
        .collect();
    Operation {
        graph: ProgramGraph {
            nodes,
            operations: op.graph.operations.clone(),
        },
        inputs: op.inputs.iter().map(|r| map(*r)).collect(),
        outputs: op.outputs.iter().map(|r| map(*r)).collect(),
        ..op.clone()
    }
}

fn ids(ops: &[Operation]) -> Vec<Id> {
    ops.iter().map(|o| id(o).unwrap()).collect()
}

fn all_distinct(ids: &[Id]) -> bool {
    (1..ids.len()).all(|i| !ids[..i].contains(&ids[i]))
}

#[test]
fn the_outputs_and_their_order_are_in_the_identity() {
    let with = |outputs: &[usize]| Operation {
        outputs: outputs.iter().map(|r| Reg(*r)).collect(),
        ..quot_mod()
    };
    let all = ids(&[
        with(&[2, 3]),
        with(&[3, 2]),
        with(&[2]),
        with(&[3]),
        with(&[2, 3, 0]),
        with(&[2, 0, 3]),
    ]);
    assert!(all_distinct(&all));
    // and which result of a callee goes where
    let all = ids(&[sum_and_difference([2, 3]), sum_and_difference([3, 2])]);
    assert!(all_distinct(&all));
}

#[test]
fn register_names_are_not_in_the_identity() {
    let a = sum_and_difference([2, 3]);
    let b = renamed(&a, &[3, 5, 0, 4, 2, 1]);
    assert_ne!(a, b);
    assert_eq!(id(&a), id(&b));
    assert_eq!(canonical(&a), canonical(&b));
    // outputs are numbered after the arguments, in declared order
    let c = canonical(&a).unwrap();
    assert_eq!(
        (&c.inputs, &c.outputs),
        (&vec![Reg(0), Reg(1)], &vec![Reg(2), Reg(3)])
    );
    // the canonical operation is the same program: same results, same work
    let run = |op: &Operation| {
        let mut work = Work::new(1000);
        let r = exec::call(
            op,
            &[int(17), int(5)],
            &ops::alu(),
            1 << 16,
            None,
            &mut work,
        );
        (r, work.used)
    };
    assert_eq!(run(&a), (Ok(vec![int(5), int(1)]), 6));
    assert_eq!(run(&c), run(&a));
    assert_eq!(run(&b), run(&a));
}

#[test]
fn a_window_and_its_registers_are_in_the_identity() {
    let mut no_window = column([2, 4, 1], Memory::ReadOnly);
    if let qlm_program::graph::Action::Call(c) = &mut no_window.graph.nodes[0].action {
        c.window = None;
    }
    let all = ids(&[
        no_window,
        column([2, 4, 1], Memory::ReadOnly),
        column([2, 4, 1], Memory::Window),
        column([4, 2, 1], Memory::ReadOnly),
        column([2, 1, 4], Memory::ReadOnly),
        column([1, 4, 1], Memory::ReadOnly),
        column([2, 4, 0], Memory::ReadOnly),
    ]);
    assert!(all_distinct(&all));
    // the declaration of the callee is in the identity of the caller too
    let mut other = column([2, 4, 1], Memory::ReadOnly);
    other.graph.operations[0] = count(Memory::Window);
    assert_ne!(id(&other), id(&column([2, 4, 1], Memory::ReadOnly)));
    assert_ne!(id(&get(Memory::Window)), id(&get(Memory::ReadOnly)));
}

fn in_window(op: &Operation, args: &[i64]) -> (Result<Value, ExecError>, u64) {
    let owner = ops::store(&[], &[], &[3, 7, 5, 9, 3, 7, 8, 7, 0, 7]);
    let w = Window {
        base: 0.into(),
        stride: 1.into(),
        len: 10.into(),
    };
    let view = Store::viewing_window(&owner, w, vec![], 1 << 16).unwrap();
    let args: Vec<Value> = args.iter().map(|v| int(*v)).collect();
    let mut work = Work::new(1000);
    let r = exec::call_one(op, &args, &ops::alu(), 1 << 16, Some(&view), &mut work);
    (r, work.used)
}

#[test]
fn window_registers_are_renamed_like_any_other() {
    let a = column([2, 4, 1], Memory::Window);
    let b = renamed(&a, &[3, 0, 1, 2]);
    assert_ne!(a, b);
    assert_eq!(id(&a), id(&b));
    let c = canonical(&a).unwrap();
    assert_eq!(canonical(&b).unwrap(), c);
    // the value column of four pairs (base 1), then the key column (base 0)
    assert_eq!(in_window(&a, &[7, 4, 1]).0, Ok(int(3)));
    assert_eq!(in_window(&a, &[7, 4, 0]).0, Ok(int(0)));
    for args in [[7, 4, 1], [3, 4, 0], [7, 5, 1], [7, 6, 1]] {
        assert_eq!(in_window(&c, &args), in_window(&a, &args));
        assert_eq!(in_window(&b, &args), in_window(&a, &args));
    }
    // (the last walks one cell outside the outer window: the same refusal from each)
    assert!(in_window(&a, &[7, 6, 1]).0.is_err());
}

#[test]
fn libraries_store_and_merge_operations_with_several_results_and_windows() {
    let (two, col) = (
        sum_and_difference([3, 2]),
        column([2, 4, 1], Memory::Window),
    );
    let (mut a, mut b) = (Library::new(), Library::new());
    let two_id = a.insert(&two).unwrap();
    let col_id = b.insert(&col).unwrap();
    // each with its dependency, named by id
    assert_eq!((a.len(), b.len()), (2, 2));
    let quot_mod_id = id(&quot_mod()).unwrap();
    let stored = a.entries().find(|(i, _)| *i == two_id).unwrap().1.clone();
    assert_eq!(stored.dependencies, vec![quot_mod_id]);
    assert_eq!(stored.outputs.len(), 2);
    // what comes back is the canonical operation, dependencies resolved
    assert_eq!(a.get(two_id), canonical(&two));
    assert_eq!(b.get(col_id), canonical(&col));
    assert_eq!(a.get(quot_mod_id).unwrap().outputs.len(), 2);
    // merging, either way round, loses nothing and rewrites nothing
    let (mut ab, mut ba) = (a.clone(), b.clone());
    ab.merge(&b).unwrap();
    ba.merge(&a).unwrap();
    assert_eq!(ab, ba);
    assert_eq!(ab.len(), 4);
    assert_eq!(ab.get(two_id), a.get(two_id));
    assert_eq!(ab.get(col_id), b.get(col_id));
    // read back from its entries, whole
    let again = Library::from_entries(ab.entries().map(|(i, c)| (i, c.clone()))).unwrap();
    assert_eq!(again, ab);
    // inserting the same operation written with other register names adds nothing
    let before = ab.len();
    assert_eq!(ab.insert(&renamed(&two, &[1, 0, 5, 4, 3, 2])), Ok(two_id));
    assert_eq!(ab.len(), before);
}

#[test]
fn a_stored_entry_must_fit_its_dependencies() {
    let mut l = Library::new();
    let two_id = l.insert(&sum_and_difference([2, 3])).unwrap();
    let entries: Vec<(Id, Capability)> = l.entries().map(|(i, c)| (i, c.clone())).collect();
    let tamper = |change: &dyn Fn(&mut Capability)| {
        let mut e = entries.clone();
        let at = e.iter().position(|(i, _)| *i == two_id).unwrap();
        change(&mut e[at].1);
        // stored under the id of the changed content, so only its fit is in question
        e[at].0 = e[at].1.id();
        Library::from_entries(e)
    };
    assert!(tamper(&|_| {}).is_ok());
    let call_of = |c: &mut Capability, change: &dyn Fn(&mut qlm_program::graph::Call)| {
        if let qlm_program::graph::Action::Call(call) = &mut c.nodes[0].action {
            change(call);
        }
    };
    // one destination, or none, for a dependency with two results
    for keep in [1, 0] {
        assert_eq!(
            tamper(&|c| call_of(c, &|call| call.dsts.truncate(keep))).err(),
            Some(CapabilityError::Invalid)
        );
    }
    // a window for a dependency that declares no memory
    assert_eq!(
        tamper(&|c| call_of(c, &|call| call.window = window(0, 1, 1))).err(),
        Some(CapabilityError::Invalid)
    );
    // no output, and the same output twice
    assert_eq!(
        tamper(&|c| c.outputs.clear()).err(),
        Some(CapabilityError::Invalid)
    );
    assert_eq!(
        tamper(&|c| c.outputs = vec![Reg(2), Reg(2)]).err(),
        Some(CapabilityError::Invalid)
    );
    // outputs not numbered canonically (exchanged): not the canonical form of anything
    assert!(matches!(
        tamper(&|c| c.outputs.swap(0, 1)).err(),
        Some(CapabilityError::Dependencies(_))
    ));
}
