//! Demand reads from a caller-owned immutable view. A stopped attempt is
//! evidence, never authority to install registers or choose a successor.
use super::*;
use qlm_alu::Limits;

/// Per-attempt ceilings for a flat operation over a caller's read-only view.
/// The operation's intrinsic steps and the caller's aggregate [`Work`] apply too.
#[derive(Clone, Copy, Debug)]
pub struct Projection {
    pub limits: BitLimits,
    pub trace_bits: u64,
}

/// An attempt can fail before its first instruction or after a partial trace.
#[derive(Debug, PartialEq, Eq)]
pub enum Failure {
    Execution(ExecError),
    Cancelled,
    /// A register result, including an unmodified LOAD, exceeded the cap.
    ResultBits {
        output: usize,
        bits: u64,
        limit: u64,
    },
}

impl From<ExecError> for Failure {
    fn from(e: ExecError) -> Self {
        Self::Execution(e)
    }
}

/// Instruction witnesses in program order, including repeated reads, a
/// recorded failing step and the final HALT when taken. A trace refusal
/// costs work even though the refused record itself cannot be retained.
#[derive(Debug)]
pub struct Attempt {
    pub outcome: Result<Vec<Value>, Failure>,
    pub trace: Vec<StepRecord>,
    pub trace_bits: u64,
}

pub(super) struct Source<'a> {
    read: &'a mut dyn FnMut(&Address) -> Option<Value>,
    cancel: &'a dyn Fn() -> bool,
    stopped: bool,
}
impl Source<'_> {
    pub(super) fn load(&mut self, a: &Address) -> Result<Value, StoreError> {
        (self.read)(a).ok_or_else(|| StoreError::Unset { address: a.clone() })
    }

    pub(super) fn cancelled(&mut self) -> bool {
        self.stopped = (self.cancel)();
        self.stopped
    }
}

impl Projection {
    /// Run the ordinary executor with a projection in place of caller cells.
    /// Only flat [`Memory::ReadOnly`] operations are admitted. Windows and
    /// nested calls require an explicit visibility policy and are refused.
    /// The caller must supply a stable, bounded view and charge its physical
    /// reads. Returning None reports [`StoreError::Unset`] at the actual
    /// address. It does not authorise a wait. A retry starts at entry and
    /// must draw on the same aggregate work budget.
    ///
    /// Cancellation is checked before each action and before returning
    /// a value or failure. Already attempted instructions stay charged.
    /// Setup errors return before execution. Once admitted, inspect
    /// [`Attempt::outcome`] even when the trace is empty.
    pub fn call(
        self,
        op: &Operation,
        args: &[Value],
        work: &mut Work,
        read: impl FnMut(&Address) -> Option<Value>,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Attempt, ExecError> {
        if op.memory != Memory::ReadOnly {
            return Err(ExecError::Operation);
        }
        self.flat(op, args, work, read, cancel)
    }

    /// Apply the same typed result limit, trace and cancellation policy
    /// to a flat operation without exposing any caller memory.
    pub fn call_pure(
        self,
        op: &Operation,
        args: &[Value],
        work: &mut Work,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Attempt, ExecError> {
        if op.memory != Memory::None {
            return Err(ExecError::Operation);
        }
        self.flat(op, args, work, |_| None, cancel)
    }

    fn flat(
        self,
        op: &Operation,
        args: &[Value],
        work: &mut Work,
        mut read: impl FnMut(&Address) -> Option<Value>,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Attempt, ExecError> {
        if !op.graph.operations.is_empty() {
            return Err(ExecError::Operation);
        }
        validate_arguments(op, args)?;
        let BitLimits {
            result_bits,
            work_bits,
            store_bits,
        } = self.limits;
        // Validate the frame size before allocating. Every argument
        // replaces a distinct zero and each remaining zero costs one bit.
        let cells = op
            .data
            .checked_add(op.constants.len())
            .ok_or(ExecError::Operation)?;
        if cells > isize::MAX as usize / std::mem::size_of::<Value>() {
            return Err(ExecError::Operation);
        }
        let bits = args
            .iter()
            .chain(&op.constants)
            .try_fold((op.data - args.len()) as u64, |bits, value| {
                bits.checked_add(crate::store::size_bits(value))
            })
            .ok_or(ExecError::Operation)?;
        if bits > store_bits {
            return Err(ExecError::Read(StoreError::SizeExceeded {
                bits,
                capacity: store_bits,
            }));
        }
        let alu = Alu::new(Limits::bounded(result_bits, work_bits));
        let mut machine = machine(op, args, &alu, store_bits, Seen::Nothing, self.trace_bits)?;
        let mut source = Source {
            read: &mut read,
            cancel,
            stopped: false,
        };
        let run = run_valid(&mut machine, &op.graph, work, None, None, Some(&mut source));
        let outcome = if source.stopped || cancel() {
            Err(Failure::Cancelled)
        } else {
            run.and_then(|()| results(&machine, op))
                .map_err(Failure::from)
                .and_then(|values| {
                    for (output, v) in values.iter().enumerate() {
                        if v.bits() > result_bits {
                            return Err(Failure::ResultBits {
                                output,
                                bits: v.bits(),
                                limit: result_bits,
                            });
                        }
                    }
                    Ok(values)
                })
        };
        Ok(Attempt {
            outcome,
            trace_bits: machine.trace_bits_used(),
            trace: machine.take_trace(),
        })
    }
}
