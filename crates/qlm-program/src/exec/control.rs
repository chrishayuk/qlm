//! One bounded traversal of complete program graphs for exact execution
//! and evaluation during search.
use super::ExecError;
use crate::graph::{Action, Control, GraphError, Next, ProgramGraph};
use crate::step::StepError;
use crate::store::Reg;
use std::cmp::Ordering;

/// Follow the control edges from node zero. Each action is admitted
/// before calling `apply`. Only a comparison can ask the caller to read
/// registers, after the action. The caller cannot choose a successor.
///
/// `used` and `limit` count machine steps in this frame. The final HALT
/// must fit too. On success the caller records it if it maintains a trace.
/// The caller implements instruction checks, nested calls, aggregate
/// work and any cancellation inside the callbacks. A refusal stops
/// immediately without undoing preceding actions.
///
/// This primitive checks the traversed control path only. Use
/// [`super::run`] to validate a graph and execute it on the exact machine.
pub fn traverse_program<M: ?Sized>(
    graph: &ProgramGraph,
    mut used: u64,
    limit: u64,
    state: &mut M,
    mut apply: impl FnMut(&mut M, usize, &Action) -> Result<(), ExecError>,
    mut compare: impl FnMut(&M, usize, Reg, Reg) -> Result<Ordering, ExecError>,
) -> Result<(), ExecError> {
    let exhausted = || ExecError::Step(StepError::BudgetExhausted { steps: limit });
    let mut at = 0;
    let mut node = graph
        .nodes
        .first()
        .ok_or(ExecError::Graph(GraphError::Empty))?;
    loop {
        let cost = node.action.steps();
        if cost == 0 {
            return Err(ExecError::Graph(GraphError::BadCall(at)));
        }
        used = used
            .checked_add(cost)
            .filter(|&n| n <= limit)
            .ok_or_else(exhausted)?;
        apply(state, at, &node.action)?;
        let next = match &node.control {
            Control::Always(next) => *next,
            Control::Compare { a, b, cells } => {
                cells[match compare(state, at, *a, *b)? {
                    Ordering::Less => 0,
                    Ordering::Equal => 1,
                    Ordering::Greater => 2,
                }]
            }
        };
        match next.ok_or(ExecError::NoRule { node: at })? {
            Next::Halt => return (used < limit).then_some(()).ok_or_else(exhausted),
            Next::Node(target) => {
                node = graph.nodes.get(target).ok_or(ExecError::Graph(
                    GraphError::DanglingTarget { node: at, target },
                ))?;
                at = target;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{Call, GraphNode};
    use crate::step::{Instr, Operand};
    use qlm_alu::AluOp;

    fn graph(next: Option<Next>) -> ProgramGraph {
        ProgramGraph::new(vec![GraphNode {
            action: Action::Instr(Instr::Apply {
                op: AluOp::Add,
                dst: Reg(0),
                args: vec![Operand::Reg(Reg(0)); 2],
            }),
            control: Control::Always(next),
        }])
    }

    #[test]
    fn malformed_or_spent_paths_are_bounded_even_for_an_unchecked_caller() {
        let run = |g: &ProgramGraph, start, limit| {
            let mut count = 0;
            let result = traverse_program(
                g,
                start,
                limit,
                &mut count,
                |n, _, _| {
                    *n += 1;
                    Ok(())
                },
                |_, _, _, _| panic!("unconditional edge asked for a comparison"),
            );
            (count, result)
        };
        let spent = |steps| Err(ExecError::Step(StepError::BudgetExhausted { steps }));
        let halt = graph(Some(Next::Halt));
        assert_eq!(run(&halt, 0, 2), (1, Ok(())));
        assert_eq!(run(&halt, 1, 2), (1, spent(2)));
        assert_eq!(run(&halt, u64::MAX, u64::MAX), (0, spent(u64::MAX)));
        assert_eq!(run(&graph(Some(Next::Node(0))), 0, 3), (3, spent(3)));
        assert_eq!(
            run(&graph(None), 0, 2),
            (1, Err(ExecError::NoRule { node: 0 }))
        );
        assert_eq!(
            run(&ProgramGraph::new(vec![]), 0, 2),
            (0, Err(ExecError::Graph(GraphError::Empty)))
        );
        assert_eq!(
            run(&graph(Some(Next::Node(1))), 0, 2),
            (
                1,
                Err(ExecError::Graph(GraphError::DanglingTarget {
                    node: 0,
                    target: 1
                }))
            )
        );
        let mut broken = graph(Some(Next::Node(0)));
        broken.nodes[0].action = Action::Call(Call {
            operation: 0,
            dsts: vec![],
            args: vec![],
            window: None,
        });
        assert_eq!(
            run(&broken, 0, 2),
            (0, Err(ExecError::Graph(GraphError::BadCall(0))))
        );
    }
}
