//! `qlm-step`: executes one instruction at a time over a [`qlm_store::Store`], atomically, within
//! a caller-supplied budget, recording a replayable trace.
//!
//! # Instructions
//! The vocabulary is deliberately minimal ([`Instr`]):
//! - `READ dst addr`: register `dst` := memory cell at the address `addr` denotes;
//! - `WRITE target src`: a register, or the memory cell at an address, := `src`;
//! - `APPLY op dst args…`: register `dst` := the ALU applied to `args`;
//! - `HALT`.
//!
//! Operands are registers or literal values. There is no jump, branch or loop: *which* instruction
//! runs next is decided outside this crate (by acquired rules, in a separate component).
//!
//! # Guarantees
//! - **Atomic:** a step reads everything it needs, computes, then commits all its writes in one
//!   store batch. If any part fails (ALU error, unset cell, read-only register, capacity), the
//!   store is unchanged.
//! - **Budgeted:** every step that is executed, successful or not, consumes one unit of the
//!   caller's step budget ([`Budget`]) and is recorded. A step refused because the budget is spent
//!   ([`StepError::BudgetExhausted`]) or the machine has halted ([`StepError::Halted`]) is not
//!   executed: it reads nothing, uses no budget and is not recorded.
//! - **Trace memory:** every executed step stores its reads and writes, so the trace grows with
//!   the step budget times the size of the values touched. It is not bounded by the store's
//!   [`qlm_store::Capacity`] or the ALU's limits; size the budget accordingly, or drain it with
//!   [`Machine::take_trace`].
//! - **Deterministic:** the same initial state and instructions give the same trace, and the trace
//!   has a canonical text form ([`StepRecord`]'s `Display`).
//! - **Replayable:** [`replay`] re-executes a trace from its initial state and checks every
//!   recorded read, write and outcome.
//!
//! # Text form
//! Registers `r0`, `r1`, …; literal values `#` + the `qlm-alu` canonical value (`#-7/3`, `#@5`);
//! memory targets `[r1]` or `[#12]`. A state snapshot ([`snapshot`]) lists registers then
//! written memory cells in address order. Versioned by [`TEXT_FORMAT`].

mod text;

use std::fmt;

use qlm_alu::{Alu, AluError, AluOp, Value};
use qlm_store::{Address, Location, Reg, Store, StoreError, Write};

pub use text::{parse_instr, parse_operand, snapshot, ParseError, ParseLimits};

/// Version of the instruction, trace and snapshot text forms (includes the ALU's value form).
pub const TEXT_FORMAT: &str = "qlm-step/1 (qlm-alu/1)";

/// A register or a literal value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Operand {
    Reg(Reg),
    Lit(Value),
}

/// Where a `WRITE` puts its value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Target {
    Reg(Reg),
    /// The memory cell at the address the operand denotes.
    Mem(Operand),
}

/// One instruction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Instr {
    Read {
        dst: Reg,
        addr: Operand,
    },
    Write {
        target: Target,
        src: Operand,
    },
    Apply {
        op: AluOp,
        dst: Reg,
        args: Vec<Operand>,
    },
    Halt,
}

/// A step budget, supplied by the caller (no default).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Budget {
    pub steps: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StepError {
    Alu(AluError),
    Store(StoreError),
    /// An operand used as an address is not an integer or node reference.
    NotAnAddress(Value),
    /// The step budget is spent.
    BudgetExhausted {
        steps: u64,
    },
    /// The machine has halted; no further steps run.
    Halted,
}

impl fmt::Display for StepError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StepError::Alu(e) => write!(f, "alu: {e}"),
            StepError::Store(e) => write!(f, "store: {e}"),
            StepError::NotAnAddress(v) => write!(f, "{v} cannot be used as an address"),
            StepError::BudgetExhausted { steps } => write!(f, "step budget of {steps} spent"),
            StepError::Halted => write!(f, "machine has halted"),
        }
    }
}

impl std::error::Error for StepError {}

impl From<AluError> for StepError {
    fn from(e: AluError) -> StepError {
        StepError::Alu(e)
    }
}

impl From<StoreError> for StepError {
    fn from(e: StoreError) -> StepError {
        StepError::Store(e)
    }
}

/// What a step read: a register, or a memory cell.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Site {
    Reg(Reg),
    Mem(Address),
}

/// One executed (or failed) step, as recorded in a trace.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepRecord {
    /// 0-based index of the step (counting failed steps).
    pub index: u64,
    pub instr: Instr,
    /// Every value read, in the order read.
    pub reads: Vec<(Site, Value)>,
    /// The writes committed (empty if the step failed or halted).
    pub writes: Vec<Write>,
    /// `None` if the step succeeded, else the error.
    pub error: Option<StepError>,
}

/// A store, an ALU, a budget, and the trace so far.
#[derive(Clone, Debug)]
pub struct Machine {
    store: Store,
    alu: Alu,
    budget: Budget,
    used: u64,
    halted: bool,
    trace: Vec<StepRecord>,
}

impl Machine {
    pub fn new(store: Store, alu: Alu, budget: Budget) -> Machine {
        Machine {
            store,
            alu,
            budget,
            used: 0,
            halted: false,
            trace: Vec::new(),
        }
    }

    pub fn store(&self) -> &Store {
        &self.store
    }

    pub fn halted(&self) -> bool {
        self.halted
    }

    /// Steps attempted so far (including failed steps).
    pub fn steps_used(&self) -> u64 {
        self.used
    }

    pub fn trace(&self) -> &[StepRecord] {
        &self.trace
    }

    /// Removes and returns the trace recorded so far (step indices keep counting).
    pub fn take_trace(&mut self) -> Vec<StepRecord> {
        std::mem::take(&mut self.trace)
    }

    /// The ALU this machine applies (and that anything deciding its next instruction should use).
    pub fn alu(&self) -> &Alu {
        &self.alu
    }

    /// Executes one instruction atomically. Returns `Ok(())` on success (including `HALT`).
    pub fn step(&mut self, instr: &Instr) -> Result<(), StepError> {
        if self.halted {
            return Err(StepError::Halted);
        }
        if self.used >= self.budget.steps {
            return Err(StepError::BudgetExhausted {
                steps: self.budget.steps,
            });
        }
        let index = self.used;
        self.used += 1;
        let mut reads = Vec::new();
        let planned = self.plan(instr, &mut reads);
        let result = planned.and_then(|writes| {
            self.store.commit(&writes)?;
            Ok(writes)
        });
        let (writes, error) = match result {
            Ok(w) => (w, None),
            Err(e) => (Vec::new(), Some(e)),
        };
        if error.is_none() && *instr == Instr::Halt {
            self.halted = true;
        }
        self.trace.push(StepRecord {
            index,
            instr: instr.clone(),
            reads,
            writes,
            error: error.clone(),
        });
        match error {
            None => Ok(()),
            Some(e) => Err(e),
        }
    }

    fn operand(&self, o: &Operand, reads: &mut Vec<(Site, Value)>) -> Result<Value, StepError> {
        match o {
            Operand::Lit(v) => Ok(v.clone()),
            Operand::Reg(r) => {
                let v = self.store.reg(*r)?.clone();
                reads.push((Site::Reg(*r), v.clone()));
                Ok(v)
            }
        }
    }

    fn address(&self, o: &Operand, reads: &mut Vec<(Site, Value)>) -> Result<Address, StepError> {
        let v = self.operand(o, reads)?;
        Address::from_value(&v).ok_or(StepError::NotAnAddress(v))
    }

    /// Reads and computes, returning the writes to commit. Touches nothing.
    fn plan(&self, instr: &Instr, reads: &mut Vec<(Site, Value)>) -> Result<Vec<Write>, StepError> {
        Ok(match instr {
            Instr::Halt => Vec::new(),
            Instr::Read { dst, addr } => {
                let a = self.address(addr, reads)?;
                let v = self.store.load(&a)?.clone();
                reads.push((Site::Mem(a), v.clone()));
                vec![Write {
                    to: Location::Reg(*dst),
                    value: v,
                }]
            }
            Instr::Write { target, src } => {
                let to = match target {
                    Target::Reg(r) => Location::Reg(*r),
                    Target::Mem(a) => Location::Mem(self.address(a, reads)?),
                };
                vec![Write {
                    to,
                    value: self.operand(src, reads)?,
                }]
            }
            Instr::Apply { op, dst, args } => {
                let vals = args
                    .iter()
                    .map(|a| self.operand(a, reads))
                    .collect::<Result<Vec<_>, _>>()?;
                vec![Write {
                    to: Location::Reg(*dst),
                    value: self.alu.apply(*op, &vals)?,
                }]
            }
        })
    }
}

/// Mismatch found by [`replay`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplayMismatch {
    pub index: u64,
    pub expected: String,
    pub got: String,
}

/// Re-executes `trace` from `initial` (with the given ALU and a budget of the trace's length) and
/// checks that every step reads, writes and fails exactly as recorded. Returns the final store.
pub fn replay(initial: Store, alu: Alu, trace: &[StepRecord]) -> Result<Store, ReplayMismatch> {
    let mut m = Machine::new(
        initial,
        alu,
        Budget {
            steps: trace.len() as u64,
        },
    );
    for rec in trace {
        let _ = m.step(&rec.instr);
        let got = m.trace.last().expect("a step was recorded");
        if got != rec {
            return Err(ReplayMismatch {
                index: rec.index,
                expected: rec.to_string(),
                got: got.to_string(),
            });
        }
    }
    Ok(m.store)
}
