//! What the caller supplies: the register frame, the vocabulary of instructions, the output
//! register, and examples. Nothing here is specific to any task; every value comes from the caller.

use qlm_alu::AluOp;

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
}

/// One observation: initial data registers (others start at 0), memory contents, the correct
/// answer, the step budget for this input (instructions executed, `HALT` not counted), and a
/// size used only to order counterexamples (smallest first). All supplied by the caller.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Example {
    pub inputs: Vec<(usize, i64)>,
    pub memory: Vec<i64>,
    pub output: i64,
    pub budget: u64,
    pub size: u64,
}

impl Example {
    /// The initial register file under `frame`.
    pub fn registers(&self, frame: &Frame) -> Vec<i64> {
        let mut regs = vec![0; frame.data];
        regs.extend_from_slice(&frame.constants);
        for &(r, v) in &self.inputs {
            regs[r] = v;
        }
        regs
    }
}
