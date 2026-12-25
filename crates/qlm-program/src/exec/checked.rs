//! Checked execution: the same executor, with every call held to an execution contract
//! ([`crate::contract`]), nested calls included.
//!
//! - **Before a call's first step** its arguments are checked against its contract: each an integer
//!   ([`ExecError::NotInteger`]) inside its bounds ([`ExecError::OutsideDomain`]). A refused call runs nothing
//!   and writes nothing; a refused nested call refuses its caller, with the path to it
//!   ([`ExecError::Call`]).
//! - **Which contract:** for a nested call, the one the caller's contract names for that program
//!   ([`Plan`]); for the top call, the plan given. Never "whichever accepts".
//! - **Limits in force** at a call are the smaller of its contract's and its caller's, for each limit.
//!   `total_steps` is one budget shared by the whole computation ([`Work`]): a call may spend at most its
//!   contract's `total_steps` of what remains. The bit limits bound single operations and one call's store.
//! - **Results** must be of the declared type ([`ExecError::ResultType`]).
//! - **Remembered results** ([`Remembered`]) are keyed by contract, actual execution tree and arguments.
//!   Only successes are remembered ("exhausted" depends on the caller's limits). One is reused only if (a)
//!   each bit limit it succeeded under was no larger than the one now in force (a looser limit cannot make a
//!   deterministic success fail; otherwise the call is run again), and (b) the steps it took, nested calls
//!   included, fit in what remains of the budget; they are then spent from it, so a later call sees the
//!   budget a run without reuse would have left. If they do not fit, the call is exhausted, as it would be
//!   if run.
//! - **Two costs:** logical steps are what the computation costs, the same with or without reuse, and are
//!   what limits apply to ([`Work::used`]); executed steps are what was actually run
//!   ([`Remembered::executed`]).
//!
//! A program that reads its caller's memory cannot be planned ([`crate::contract::ContractError::ReadsMemory`]),
//! so a checked call's results depend on its arguments alone, which is what makes reuse sound.
//! A spent `total_steps` is [`ExecError::Work`] with no path: the budget belongs to the whole computation.

use super::{call_valid, ExecError, Seen, Work};
use crate::capability::Id;
use crate::contract::{ContractId, Limits, Outcome, Plan};
use crate::graph::Operation;
use qlm_alu::{Alu, Value};
use std::collections::HashMap;

struct Entry {
    results: Vec<Value>,
    /// Logical steps the call took, nested calls included.
    steps: u64,
    /// The bit limits in force when it succeeded.
    result_bits: u64,
    work_bits: u64,
    store_bits: u64,
}

/// Successful checked calls, by contract, execution tree and arguments, at most `capacity` of them (the caller's bound: once
/// full, nothing more is remembered and every further call is run), and the count of steps actually executed.
pub struct Remembered {
    entries: HashMap<(ContractId, Id, Vec<Value>), Entry>,
    capacity: usize,
    /// Steps actually executed by checked calls made with this memory (the physical cost).
    pub executed: u64,
    /// Calls answered from memory, nested ones included.
    pub reused: u64,
}

impl Remembered {
    pub fn new(capacity: usize) -> Remembered {
        Remembered {
            entries: HashMap::new(),
            capacity,
            executed: 0,
            reused: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// What a running checked call carries: its plan and the memory of results.
pub(super) struct Guard<'a> {
    plan: &'a Plan,
    memory: &'a mut Remembered,
}

impl Guard<'_> {
    pub(super) fn executed(&mut self, steps: u64) {
        self.memory.executed = self.memory.executed.saturating_add(steps);
    }

    /// The call of this program's operation number `k`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn nested(
        &mut self,
        k: usize,
        op: &Operation,
        args: &[Value],
        alu: &Alu,
        bits: u64,
        seen: Seen,
        work: &mut Work,
    ) -> Result<Vec<Value>, ExecError> {
        let l = alu.limits();
        let caller = (
            l.result_bits().unwrap_or(u64::MAX),
            l.work_bits().unwrap_or(u64::MAX),
            bits,
        );
        let plan = &self.plan.nested[k];
        held(plan, self.memory, op, args, caller, seen, work).map(|r| r.0)
    }
}

/// One call held to `plan`, under the smaller of its contract's limits and `caller`'s (result, work and store
/// bits) and within `work`: its results and whether they were remembered.
fn held(
    plan: &Plan,
    memory: &mut Remembered,
    op: &Operation,
    args: &[Value],
    caller: (u64, u64, u64),
    seen: Seen,
    work: &mut Work,
) -> Result<(Vec<Value>, bool), ExecError> {
    let (contract, c) = (plan.id, &plan.contract);
    match c.admit(args) {
        Ok(()) => {}
        Err(Outcome::OutsideDomain { argument }) => {
            return Err(ExecError::OutsideDomain { contract, argument })
        }
        Err(Outcome::Malformed(crate::contract::Malformed::NotInteger { argument })) => {
            return Err(ExecError::NotInteger { contract, argument })
        }
        Err(_) => {
            return Err(ExecError::Arity {
                expected: c.inputs.len(),
                given: args.len(),
            })
        }
    }
    let force = in_force(&c.limits, caller, work);
    // The canonical contract can cover two distinct physical frames.
    // Even a difference deep inside a callee can exhaust the store.
    let key = if memory.capacity == 0 {
        None
    } else {
        Some((
            contract,
            crate::capability::execution_id(op).map_err(|_| ExecError::Operation)?,
            args.to_vec(),
        ))
    };
    if let Some(e) = key.as_ref().and_then(|k| memory.entries.get(k)) {
        let looser = e.result_bits <= force.result_bits
            && e.work_bits <= force.work_bits
            && e.store_bits <= force.store_bits;
        if looser {
            // the steps it took are spent as if it had run; if they do not fit, it would have been exhausted
            if e.steps > force.total_steps {
                work.steps(force.total_steps);
                return Err(ExecError::Work);
            }
            work.steps(e.steps);
            memory.reused += 1;
            return Ok((e.results.clone(), true));
        }
    }
    let alu = Alu::new(qlm_alu::Limits::bounded(force.result_bits, force.work_bits));
    let mut own = Work::new(force.total_steps);
    let mut guard = Guard {
        plan,
        memory: &mut *memory,
    };
    let run = call_valid(
        op,
        args,
        &alu,
        force.store_bits,
        seen,
        &mut own,
        Some(&mut guard),
    );
    // `own.used` is at most `force.total_steps`, which is at most what remains
    work.steps(own.used);
    let results = run?;
    if let Some(output) = results.iter().position(|v| !matches!(v, Value::Int(_))) {
        return Err(ExecError::ResultType { contract, output });
    }
    if let Some(key) =
        key.filter(|key| memory.entries.len() < memory.capacity || memory.entries.contains_key(key))
    {
        let entry = Entry {
            results: results.clone(),
            steps: own.used,
            result_bits: force.result_bits,
            work_bits: force.work_bits,
            store_bits: force.store_bits,
        };
        memory.entries.insert(key, entry);
    }
    Ok((results, false))
}

/// The smaller, for each limit, of the contract's and the caller's; for steps, of the contract's and what
/// remains of the shared budget.
fn in_force(contract: &Limits, caller: (u64, u64, u64), work: &Work) -> Limits {
    Limits {
        total_steps: contract
            .total_steps
            .min(work.limit.saturating_sub(work.used)),
        result_bits: contract.result_bits.min(caller.0),
        work_bits: contract.work_bits.min(caller.1),
        store_bits: contract.store_bits.min(caller.2),
    }
}

/// The account of one checked call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Receipt {
    pub program: Id,
    pub contract: ContractId,
    /// The arguments as the executor saw them.
    pub args: Vec<Value>,
    pub outcome: Outcome,
    /// For a refusal that came from a nested call: the calling nodes, outermost first.
    pub path: Vec<usize>,
    /// The limits in force for the call: the smaller of its contract's and the caller's.
    pub limits: Limits,
    /// What the call cost, nested calls included, the same with or without reuse. Limits apply to this.
    pub logical_steps: u64,
    /// What was actually executed for it.
    pub executed_steps: u64,
    /// The result was a remembered one (nothing was executed).
    pub remembered: bool,
}

/// Bit limits a caller already runs under (`u64::MAX`: none of its own).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BitLimits {
    pub result_bits: u64,
    pub work_bits: u64,
    pub store_bits: u64,
}

impl BitLimits {
    /// No limits of the caller's own: the contract's apply.
    pub const NONE: BitLimits = BitLimits {
        result_bits: u64::MAX,
        work_bits: u64::MAX,
        store_bits: u64::MAX,
    };
}

/// Calls `op` on `args` held to `plan` (made for `op`: [`Plan::new`]), with every nested call held to the
/// contract its caller names, within what remains of `work`, reusing and adding to `memory`. There is no other
/// way to a value: a call the contract does not cover has none.
pub fn call_checked(
    op: &Operation,
    plan: &Plan,
    args: &[Value],
    memory: &mut Remembered,
    work: &mut Work,
) -> Receipt {
    call_checked_under(op, plan, args, BitLimits::NONE, memory, work)
}

/// [`call_checked`] for a caller that has bit limits of its own: the limits in force are the smaller of the
/// contract's and `caller`'s, as for a nested call.
pub fn call_checked_under(
    op: &Operation,
    plan: &Plan,
    args: &[Value],
    caller: BitLimits,
    memory: &mut Remembered,
    work: &mut Work,
) -> Receipt {
    let c = &plan.contract;
    let caller = (caller.result_bits, caller.work_bits, caller.store_bits);
    let limits = in_force(&c.limits, caller, work);
    let (logical, executed) = (work.used, memory.executed);
    // Validate before the first lookup, including a warm remembered result.
    let run = if plan.matches(op) {
        held(plan, memory, op, args, caller, Seen::Nothing, work)
    } else {
        Err(ExecError::Operation)
    };
    let (outcome, path, remembered) = match run {
        Ok((values, remembered)) => (Outcome::Success(values), Vec::new(), remembered),
        Err(e) => (Outcome::of_error(&e), Outcome::path(&e), false),
    };
    Receipt {
        program: c.program,
        contract: plan.id,
        args: args.to_vec(),
        outcome,
        path,
        limits,
        logical_steps: work.used - logical,
        executed_steps: memory.executed - executed,
        remembered,
    }
}
