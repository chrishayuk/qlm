//! What the caller supplies: the register frame, the vocabulary of instructions, the output
//! register (or registers), and examples. Nothing here is specific to any task; every value comes
//! from the caller.
//!
//! A task may have SEVERAL outputs: `output`, then `further`. An example then gives one answer per
//! output, and a program is right on it only if EVERY output register holds its answer when the
//! program halts ([`Task::answered`]).

use qlm_alu::{AluOp, Limits};

/// The register file: `data` writable registers (`r0 .. r<data-1>`), followed by read-only
/// registers holding the given constant values.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame {
    pub data: usize,
    pub constants: Vec<i64>,
}

impl Frame {
    pub fn registers(&self) -> usize {
        self.data + self.constants.len()
    }

    /// The value of register `r` if it is a constant register.
    pub fn constant(&self, r: usize) -> Option<i64> {
        r.checked_sub(self.data)
            .and_then(|i| self.constants.get(i).copied())
    }
}

/// The instructions a program may use: these ALU operations (each `dst := op(a, b)` over any two
/// registers, written to a data register) and, if `read`, memory reads `dst := M[a]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Vocabulary {
    pub ops: Vec<AluOp>,
    pub read: bool,
}

/// The interface of the program to acquire.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Task {
    pub frame: Frame,
    pub vocabulary: Vocabulary,
    /// The register holding the answer when the program halts.
    pub output: usize,
    /// The output registers after the first, in order (empty: one output).
    pub further: Vec<usize>,
}

/// The largest frame accepted (a limit of the engine, far beyond what can be searched).
pub const MAX_REGISTERS: usize = 1024;

/// The bits of a search value (a machine integer), and of a product of two.
pub const MIN_RESULT_BITS: u64 = 64;
pub const MIN_WORK_BITS: u64 = 128;

/// Why a task or an example is refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InputError {
    /// No data register, or more than [`MAX_REGISTERS`] registers.
    FrameSize,
    /// The output register is not a data register.
    OutputNotData(usize),
    /// The same register is named as an output twice.
    OutputTwice(usize),
    /// An example does not give one answer per output.
    Answers { outputs: usize, given: usize },
    /// The task has several outputs, and this stage computes one value (terms, selection).
    SeveralOutputs,
    /// An example's input register is not a data register (it would be out of range, or overwrite
    /// a constant).
    InputNotData(usize),
    /// An example gives the same register twice.
    InputTwice(usize),
    /// An example's step budget is 0, or too large to count `HALT`.
    Budget(u64),
    /// ALU limits below what the search's 64-bit arithmetic forms ([`MIN_RESULT_BITS`],
    /// [`MIN_WORK_BITS`]): it would find programs that exact acceptance must refuse.
    Limits,
    /// No example to search from.
    NoExamples,
}

/// Whether exact arithmetic under `limits` covers everything the search can compute.
pub fn check_limits(limits: Limits) -> Result<(), InputError> {
    let below = |have: Option<u64>, need| have.is_some_and(|h| h < need);
    if below(limits.result_bits(), MIN_RESULT_BITS) || below(limits.work_bits(), MIN_WORK_BITS) {
        return Err(InputError::Limits);
    }
    Ok(())
}

impl Task {
    /// Checks the frame and the output register.
    pub fn validate(&self) -> Result<(), InputError> {
        let n = self.frame.data.saturating_add(self.frame.constants.len());
        if self.frame.data == 0 || n > MAX_REGISTERS {
            return Err(InputError::FrameSize);
        }
        let outputs = || std::iter::once(&self.output).chain(&self.further);
        for (i, &r) in outputs().enumerate() {
            if r >= self.frame.data {
                return Err(InputError::OutputNotData(r));
            }
            if outputs().take(i).any(|&q| q == r) {
                return Err(InputError::OutputTwice(r));
            }
        }
        Ok(())
    }

    /// Whether `regs` hold every answer of `e` (an example that [`Task::check`] accepts).
    pub fn answered(&self, e: &Example, regs: &[i64]) -> bool {
        regs[self.output] == e.output
            && (self.further.iter().zip(&e.further)).all(|(r, v)| regs[*r] == *v)
    }

    /// Refuses a task with several outputs, for a stage that computes one value.
    pub fn one_output(&self) -> Result<(), InputError> {
        if self.further.is_empty() {
            Ok(())
        } else {
            Err(InputError::SeveralOutputs)
        }
    }

    /// Checks one example against the frame.
    pub fn check(&self, e: &Example) -> Result<(), InputError> {
        for (i, &(r, _)) in e.inputs.iter().enumerate() {
            if r >= self.frame.data {
                return Err(InputError::InputNotData(r));
            }
            if e.inputs[..i].iter().any(|&(q, _)| q == r) {
                return Err(InputError::InputTwice(r));
            }
        }
        if e.further.len() != self.further.len() {
            return Err(InputError::Answers {
                outputs: 1 + self.further.len(),
                given: 1 + e.further.len(),
            });
        }
        if e.budget == 0 || e.budget == u64::MAX {
            return Err(InputError::Budget(e.budget));
        }
        Ok(())
    }

    /// Checks the task and every example: what `search` and `acquire` require.
    pub fn check_all<'a>(
        &self,
        initial: &'a [Example],
        more: &'a [Example],
    ) -> Result<(), InputError> {
        self.validate()?;
        if initial.is_empty() {
            return Err(InputError::NoExamples);
        }
        initial.iter().chain(more).try_for_each(|e| self.check(e))
    }
}

/// One observation: initial data registers (others start at 0), memory contents, the correct
/// answer (and in `further` the answers of the task's further outputs, in their order), the step budget for this input (instructions executed, `HALT` not counted), and a
/// size used only to order counterexamples (smallest first). All supplied by the caller.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Example {
    pub inputs: Vec<(usize, i64)>,
    pub memory: Vec<i64>,
    pub output: i64,
    pub further: Vec<i64>,
    pub budget: u64,
    pub size: u64,
}

impl Example {
    /// The initial register file under `frame`, for an example that [`Task::check`] accepts.
    pub fn registers(&self, frame: &Frame) -> Vec<i64> {
        let mut regs = vec![0; frame.data];
        regs.extend_from_slice(&frame.constants);
        for &(r, v) in &self.inputs {
            regs[r] = v;
        }
        regs
    }
}
