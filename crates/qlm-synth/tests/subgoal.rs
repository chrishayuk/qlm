//! Sub-goals: what a hypothesised last step leaves for its unknown argument, read off behaviour
//! rows; refutation when an example allows nothing; every hypothesis counted and charged.

use qlm_alu::AluOp;
use qlm_program::graph::{
    Action, Control, GraphNode, Memory, Next, Operation, ProgramGraph, StepBound,
};
use qlm_step::{Instr, Operand};
use qlm_store::Reg;
use qlm_synth::budget::{Meter, Spent};
use qlm_synth::rows::{Domain, RowError, RowPlan, Rows};
use qlm_synth::subgoal::{hypotheses, refuted, spent, subgoal, target, Allowed, Known, Survival};
use qlm_synth::term::Operator;

const ADD: Operator = Operator::Alu(AluOp::Add);
const SUB: Operator = Operator::Alu(AluOp::Sub);
const MOD: Operator = Operator::Alu(AluOp::Mod);

fn rows(operations: &[Operation], lo: i64, hi: i64) -> Rows<'_> {
    let plan = RowPlan {
        domain: Domain { lo, hi },
        executions_per_expansion: 8,
        max_rows: 1 << 10,
    };
    Rows::new(operations, plan).unwrap()
}

/// a + b + c: three arguments.
fn sum3() -> Operation {
    let add = |dst, a, b, next| GraphNode {
        action: Action::Instr(Instr::Apply {
            op: AluOp::Add,
            dst: Reg(dst),
            args: vec![Operand::Reg(Reg(a)), Operand::Reg(Reg(b))],
        }),
        control: Control::Always(Some(next)),
    };
    Operation {
        graph: ProgramGraph::new(vec![add(0, 1, 2, Next::Node(1)), add(0, 0, 3, Next::Halt)]),
        data: 4,
        constants: vec![],
        inputs: vec![Reg(1), Reg(2), Reg(3)],
        outputs: vec![Reg(0)],
        steps: StepBound {
            base: 8,
            per_unit: 0,
            max: 8,
        },
        memory: Memory::None,
    }
}

const NONE: [&[i64]; 2] = [&[], &[]];

#[test]
fn a_subgoal_is_read_off_the_rows() {
    let mut r = rows(&[], -4, 12);
    let mut m = Meter::new(1 << 20, 1 << 20);
    // the program gives 10 and 7; if its last step is 3 + ?, the unknown must be 7 and 4
    let goal = target(&[10, 7]);
    let sub = subgoal(&mut r, ADD, 1, &[&[3, 3]], &goal, &NONE, &mut m).unwrap();
    assert_eq!(sub, Some(vec![Allowed::One(7), Allowed::One(4)]));
    // ? - known, the known differing per example
    let sub = subgoal(&mut r, SUB, 0, &[&[1, -2]], &goal, &NONE, &mut m).unwrap();
    assert_eq!(sub, Some(vec![Allowed::One(11), Allowed::One(5)]));
    // an operator that loses information leaves several values, ascending
    let goal = target(&[1, 0]);
    let sub = subgoal(&mut r, MOD, 0, &[&[4, 5]], &goal, &NONE, &mut m)
        .unwrap()
        .unwrap();
    assert_eq!(sub[0], Allowed::Any(vec![-3, 1, 5, 9]));
    assert_eq!(sub[1], Allowed::Any(vec![0, 5, 10]));
    // a sub-goal is a goal: one step further back, the sets are carried through the next row
    let deeper = subgoal(&mut r, ADD, 0, &[&[1, 1]], &sub, &NONE, &mut m)
        .unwrap()
        .unwrap();
    assert_eq!(deeper[0], Allowed::Any(vec![-4, 0, 4, 8]));
    assert_eq!(deeper[1], Allowed::Any(vec![-1, 4, 9]));
    assert!(deeper[0].allows(4) && !deeper[0].allows(5));
}

#[test]
fn an_example_that_allows_nothing_refutes() {
    let mut r = rows(&[], 0, 9);
    let mut m = Meter::new(1 << 20, 1 << 20);
    // ? mod 4 is never 5
    let goal = target(&[1, 5]);
    assert_eq!(
        subgoal(&mut r, MOD, 0, &[&[4, 4]], &goal, &NONE, &mut m),
        Ok(None)
    );
    assert_eq!(
        refuted(&mut r, MOD, 0, &[&[4, 4]], &goal, &NONE, &mut m),
        Ok(true)
    );
    assert_eq!(
        refuted(&mut r, ADD, 0, &[&[1, 1]], &goal, &NONE, &mut m),
        Ok(false)
    );
    // refutation stops at the first such example: the second example's row was never built
    let before = r.stats().rows;
    let goal = target(&[5, 1]);
    assert_eq!(
        refuted(&mut r, MOD, 0, &[&[3, 7]], &goal, &NONE, &mut m),
        Ok(true)
    );
    assert_eq!(r.stats().rows, before + 1);
    // a refutation is about the domain: 3 + 97 = 100, and 97 is outside 0..=9
    let goal = target(&[100, 100]);
    assert_eq!(
        refuted(&mut r, ADD, 1, &[&[3, 3]], &goal, &NONE, &mut m),
        Ok(true)
    );
}

#[test]
fn every_hypothesis_is_made_counted_and_charged() {
    let ops = [sum3()];
    let mut r = rows(&ops, 0, 9);
    let mut m = Meter::new(1 << 20, 1 << 20);
    // two leaves (x, and the constant 1) and one derived vector; target x + 2
    let values = vec![vec![3, 5], vec![1, 1], vec![4, 6]];
    let known = Known {
        values: &values,
        leaves: 2,
    };
    let operators = [(ADD, 2), (MOD, 2), (Operator::Call(0), 3)];
    let goal = target(&[5, 7]);
    let (found, survival) = hypotheses(&mut r, &operators, known, &goal, &NONE, &mut m).unwrap();
    // two-argument operators: each position with each of the 3 known vectors
    assert_eq!(
        survival[0],
        Survival {
            hypotheses: 6,
            survivors: 6
        }
    );
    // ? mod k is never 5 or 7 for these k; k mod ? is, for 5 mod 6..9 (only when k is 5 and 7: no)
    assert_eq!(
        survival[1],
        Survival {
            hypotheses: 6,
            survivors: 0
        }
    );
    // three arguments: each position with the 2 * 2 pairs of LEAVES; x + x + ? would need -1
    let want = Survival {
        hypotheses: 12,
        survivors: 9,
    };
    assert_eq!(survival[2], want);
    assert_eq!(found.len(), 15);
    // a fixed order: operator, position, known arguments (last varying fastest)
    assert_eq!((found[0].op, found[0].position), (ADD, 0));
    assert_eq!(found[0].known, vec![0]);
    assert_eq!(found[0].subgoal, vec![Allowed::One(2), Allowed::One(2)]);
    assert_eq!(found[5].known, vec![2]);
    assert_eq!(found[5].subgoal, vec![Allowed::One(1), Allowed::One(1)]);
    let call: Vec<_> = found[6..9].iter().map(|h| h.known.clone()).collect();
    assert_eq!(call, [vec![0, 1], vec![1, 0], vec![1, 1]]);
    assert!(found[6..].iter().all(|h| h.op == Operator::Call(0)));
    // 1 + 1 + ? = 5 and 7
    assert_eq!(found[8].subgoal, vec![Allowed::One(3), Allowed::One(5)]);
    // one expansion per hypothesis, beside the rows'
    assert_eq!(m.expansions, 24 + r.stats().expansions);
    assert_eq!(m.work.used, r.stats().steps);

    // the same again costs only the hypotheses: every row is kept
    let rows_before = r.stats();
    let again = hypotheses(&mut r, &operators, known, &goal, &NONE, &mut m).unwrap();
    assert_eq!(again.0, found);
    assert_eq!(r.stats(), rows_before);
}

#[test]
fn budgets_and_malformed_calls_are_refused() {
    let ops = [sum3()];
    let mut r = rows(&ops, 0, 9);
    let values = vec![vec![3, 5], vec![1, 1]];
    let known = Known {
        values: &values,
        leaves: 2,
    };
    let goal = target(&[5, 7]);
    // the meter runs out among the hypotheses, or inside a row
    let mut m = Meter::new(3, 1 << 20);
    let e = hypotheses(&mut r, &[(ADD, 2)], known, &goal, &NONE, &mut m).unwrap_err();
    assert_eq!(
        (e, spent(e)),
        (RowError::Spent(Spent::Expansions), Some(Spent::Expansions))
    );
    let mut m = Meter::new(1 << 20, 5);
    let e = hypotheses(&mut r, &[(SUB, 2)], known, &goal, &NONE, &mut m).unwrap_err();
    assert_eq!(e, RowError::Spent(Spent::Steps));

    let mut m = Meter::new(1 << 20, 1 << 20);
    let bad = Known {
        values: &values,
        leaves: 3,
    };
    let e = hypotheses(&mut r, &[(ADD, 2)], bad, &goal, &NONE, &mut m).unwrap_err();
    assert_eq!((e, spent(e)), (RowError::Arguments, None));
    let e = hypotheses(&mut r, &[(ADD, 0)], known, &goal, &NONE, &mut m).unwrap_err();
    assert_eq!(e, RowError::Arguments);
    // an arity that is not the operator's; vectors or memories of another length than the goal
    let e = hypotheses(&mut r, &[(ADD, 3)], known, &goal, &NONE, &mut m).unwrap_err();
    assert_eq!(e, RowError::Arguments);
    let short = subgoal(&mut r, ADD, 0, &[&[1]], &goal, &NONE, &mut m);
    assert_eq!(short, Err(RowError::Arguments));
    let short = subgoal(&mut r, ADD, 0, &[&[1, 1]], &goal, &NONE[..1], &mut m);
    assert_eq!(short, Err(RowError::Arguments));
    // no known vectors at all: operators with a known argument make no hypothesis
    let empty = Known {
        values: &[],
        leaves: 0,
    };
    let (found, survival) = hypotheses(&mut r, &[(ADD, 2)], empty, &goal, &NONE, &mut m).unwrap();
    assert_eq!((found.len(), survival[0].hypotheses), (0, 0));
    // values in any order and with repeats make one sorted set; none makes no goal
    assert_eq!(Allowed::of(vec![3, 1, 3]), Some(Allowed::Any(vec![1, 3])));
    assert_eq!(Allowed::of(vec![2, 2]), Some(Allowed::One(2)));
    assert_eq!(Allowed::of(vec![]), None);
}
