//! Promotion of a cycle derivation into an acquired capability (engine requirement R12): an invoke-only
//! [`Template`] is compiled into ONE program graph, verified by executing it on the caller's cases, and admitted to
//! the library under its content identity, with its provenance ([`from_template`]).
//!
//! **Compile.** The program's arguments are the template's inputs (`Ref::Input(k)`, in order; as many as the
//! highest `k` read, plus one), its constants are the caller's constant values (`Ref::Constant(c)`; a constant
//! register is known by its value, so unused ones do not change the identity), and it has one `Call` node per step,
//! calling the step's capability, taken from the library BY CONTENT ID, on the registers of the step's operands. The
//! result is the last step's. The graph is built by the term stage's own lowering ([`crate::term::lower`]): a step
//! is a term applying a call to earlier terms, so there is no second code generator. Steps are put in a canonical
//! order first (ready steps by content id, ties by first use from the result). Reordering independent
//! steps with their references intact gives one program and one capability id. The program's own step allowance is
//! structural: one step per call and its `HALT` (each callee runs under its own allowance and the caller's work
//! bound).
//!
//! **Refused, with the reason named** ([`Refusal`]): an Effect or Dense step (not executable as a program yet); a
//! reference to a missing or later step, to an output other than 0 (a capability has one result), to a missing
//! constant, or to an entity's state; a step whose result nothing reads (a dead branch); an unknown capability id;
//! a capability with several results or memory access; a step whose operand count is not its capability's arity;
//! a **wrapper**: one step that reads no constant and passes the inputs unchanged, in order, to its callee
//! ([`Refusal::Wrapper`]): it would be a new id with the callee's behaviour. A one-step template that reads a
//! constant (`add(x, 1)`), or reorders or repeats its inputs (`multiply(x, x)`), is a new function and is promoted.
//!
//! **Verify.** The compiled program (its canonical form: what is stored) is executed by [`qlm_program::exec::call`]
//! on every case of the caller's [`VerifyPlan`], each call within `work` steps and `store_bits`, all of them drawing
//! on the caller's [`Meter`]. Every case must give its expected output. The cases are the CALLER's: fresh,
//! domain-correct inputs and the outputs its own reference gives for them. The engine never makes cases from
//! evaluation items. This is a **functional test** ([`VerificationKind::FunctionalTest`]): evidence on those cases,
//! not a proof. The engine has no formal or exhaustive verification mode; formal proofs are research-layer work
//! (Lean), recorded separately, and would be a separate kind here, never this one.
//!
//! **Admit.** The program is inserted into the library (its dependencies are the step capabilities, so the library
//! stays closed; it is validated before the insertion is kept). An identical program already there is not
//! duplicated: its id is returned with `new: false`. On any refusal or failed case the library is unchanged.
//! Provenance ([`Provenance`]: mode Acquired, composed from the step ids, the template id, the hash of the
//! constant values ([`constants_id`]) and the [`VerificationRecord`]) is returned with the id. A template id is
//! RELATIVE to its constants (`qlm_program::template` hashes `Ref::Constant(c)` by index), so `add(x, c0)` over
//! constants `[1]` and `[2]` share a template id. Repeated steps can also share a content id while different
//! consumers reference them. Retain the ordered operands for edits and use the emitted capability id for lookup.
//! Like an import's names and sources ([`crate::import`]), provenance is
//! kept BESIDE the library and is never part of an identity.
//!
//! Nothing here knows any capability or task: which template, constants and cases are the caller's data.

mod admission;
pub mod json;
pub use admission::{from_program, Acquisition, ProgramPromotion};

use crate::budget::Meter;
use crate::task::{Frame, Task, Vocabulary};
use crate::term::{lower, Arena, LowerError, Operator, Term, TermId};
use qlm_alu::{Alu, Value};
use qlm_program::capability::{self, CapabilityError, Id, Library};
use qlm_program::exec::{call, Work};
use qlm_program::graph::{Memory, Operation, StepBound};
use qlm_program::modes::Mode;
use qlm_program::store::Reg;
use qlm_program::template::{ContentHasher, Kind, Ref, Template};
use std::fmt;

/// The version of what a case-set hash means.
pub const CASE_SET_SEMANTICS: &str = "qlm-synth/verify-cases/1";

/// The version of what a constants hash means ([`constants_id`]).
pub const CONSTANTS_SEMANTICS: &str = "qlm-synth/template-constants/1";

/// One case: arguments (the template's inputs, in order) and the output the caller's reference gives for them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Case {
    pub inputs: Vec<Value>,
    pub output: Value,
}

/// The caller's verification plan: its cases and its statement of the input domain they are drawn from (recorded,
/// not checked: the statement is the caller's).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifyPlan {
    pub cases: Vec<Case>,
    pub domain: String,
}

/// Per-call bounds of verification: steps one execution may use (nested calls included) and the store's bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CallBounds {
    pub work: u64,
    pub store_bits: u64,
}

/// What kind of evidence a verification is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VerificationKind {
    /// Execution on the caller's cases, every one matching: a functional test, not a proof.
    FunctionalTest,
}

impl VerificationKind {
    pub fn label(self) -> &'static str {
        match self {
            VerificationKind::FunctionalTest => "functional test (caller cases)",
        }
    }
}

/// What verification established.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerificationRecord {
    pub kind: VerificationKind,
    /// Cases executed (all matched).
    pub cases: usize,
    /// The caller's statement of the input domain.
    pub domain: String,
    /// SHA-256 over [`CASE_SET_SEMANTICS`] and the cases (order-free).
    pub case_set: Id,
    /// Steps the cases used together.
    pub work: u64,
}

/// Where a promoted capability came from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Provenance {
    /// [`Mode::Acquired`]: composed by the engine from acquired capabilities.
    pub mode: Mode,
    /// The step capabilities' ids, in the program's (canonical) step order.
    pub composed_from: Vec<Id>,
    /// The template's id (as the cycle driver reports it). Relative to the constants: see `constants`.
    pub template: Id,
    /// The hash of the ordered constant values ([`constants_id`]). The template and constants
    /// describe the computation. Use [`Promotion::id`] to identify the emitted program.
    pub constants: Id,
    pub verification: VerificationRecord,
}

/// A promoted capability.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Promotion {
    pub id: Id,
    /// False when the identical program was already in the library.
    pub new: bool,
    /// The stored (canonical) operation, its dependencies included.
    pub operation: Operation,
    pub provenance: Provenance,
}

/// A template compiled into a program, before verification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Compiled {
    pub operation: Operation,
    /// The step capabilities' ids, in the program's step order.
    pub composed_from: Vec<Id>,
    pub template: Id,
}

/// Why a template is not promoted. Nothing is inserted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// Acquisition history was incomplete or outside the stated budget.
    Acquisition,
    /// The template has no step.
    Empty,
    /// One step reading no constant, passing the inputs unchanged to `callee`: a wrapper with its behaviour.
    Wrapper { callee: Id },
    /// The template reads no input (an operation takes at least one argument).
    NoInput,
    /// An Effect or Dense step: not executable as a program yet.
    NotExecutable { step: usize, kind: Kind },
    /// A reference that does not resolve to a program operand.
    BadRef {
        step: usize,
        operand: usize,
        reason: String,
    },
    /// A step whose result no later step reads.
    DeadStep(usize),
    /// A capability id the library does not hold.
    UnknownCapability { step: usize, id: Id },
    /// A capability that is not callable as one value of its arguments (several results, or memory access).
    Interface { step: usize, id: Id },
    /// A step with the wrong number of operands for its capability.
    Arity {
        step: usize,
        expected: usize,
        given: usize,
    },
    /// A constant value that the program frame cannot hold (a 64-bit integer is required).
    Constant(usize),
    /// The graph could not be built (named).
    Graph(String),
    /// The plan has no case.
    NoCases,
    /// A case with the wrong number of inputs.
    CaseArity {
        case: usize,
        expected: usize,
        given: usize,
    },
    /// A case did not give its expected output (`got`: the output, or why there is none).
    Failed {
        case: usize,
        expected: Box<Value>,
        got: Box<Result<Value, String>>,
    },
    /// The caller's meter ran out before every case was executed.
    Spent { cases_done: usize },
    /// The library refused the program or is not closed (named).
    Library(String),
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Refusal::Acquisition => write!(f,"incomplete acquisition record or invalid budget"),
            Refusal::Empty => write!(f, "an empty template"),
            Refusal::Wrapper { callee } => write!(
                f,
                "a one-step template with no constant passes its inputs unchanged to {callee}: a wrapper with that \
                 capability's behaviour, not a new capability"
            ),
            Refusal::NoInput => write!(f, "a template that reads no input"),
            Refusal::NotExecutable { step, kind } => write!(
                f,
                "step {step}: a {} step is not executable as a program yet",
                kind.name()
            ),
            Refusal::BadRef {
                step,
                operand,
                reason,
            } => write!(f, "step {step}, operand {operand}: {reason}"),
            Refusal::DeadStep(s) => write!(f, "step {s}: its result is never read (a dead branch)"),
            Refusal::UnknownCapability { step, id } => {
                write!(f, "step {step}: unknown capability {id}")
            }
            Refusal::Interface { step, id } => write!(
                f,
                "step {step}: capability {id} has several results or reads memory"
            ),
            Refusal::Arity {
                step,
                expected,
                given,
            } => write!(
                f,
                "step {step}: {given} operands, its capability takes {expected}"
            ),
            Refusal::Constant(c) => write!(f, "constant {c} is not a 64-bit integer"),
            Refusal::Graph(e) => write!(f, "the program graph is malformed: {e}"),
            Refusal::NoCases => write!(f, "no verification case"),
            Refusal::CaseArity {
                case,
                expected,
                given,
            } => write!(
                f,
                "case {case}: {given} inputs, the program takes {expected}"
            ),
            Refusal::Failed {
                case,
                expected,
                got,
            } => match &**got {
                Ok(v) => write!(f, "case {case}: expected {expected}, got {v}"),
                Err(e) => write!(f, "case {case}: expected {expected}, the call failed: {e}"),
            },
            Refusal::Spent { cases_done } => {
                write!(f, "the meter ran out after {cases_done} cases")
            }
            Refusal::Library(e) => write!(f, "the library refused the program: {e}"),
        }
    }
}

/// The steps in canonical order: repeatedly the ready step (every step it reads already placed) with the smallest
/// content id. Break ties by the first use in a breadth-first walk from the result in operand order.
/// Validation requires each non-final step to feed a later step, so the final step
/// reaches every producer. Physical indices are only used to follow references.
fn canonical_order(t: &Template, ids: &[Id]) -> Vec<usize> {
    let n = t.steps.len();
    let mut first_use = vec![usize::MAX; n];
    let mut order = Vec::with_capacity(n);
    first_use[n - 1] = 0;
    order.push(n - 1);
    for pos in 0..n {
        let step = &t.steps[order[pos]];
        for producer in step.operands.iter().filter_map(Ref::step) {
            if first_use[producer] == usize::MAX {
                first_use[producer] = order.len();
                order.push(producer);
            }
        }
    }
    order.clear();
    let mut placed = vec![false; n];
    while order.len() < n {
        let next = (0..n)
            .filter(|&i| !placed[i])
            .filter(|&i| {
                (t.steps[i].operands.iter())
                    .filter_map(Ref::step)
                    .all(|j| placed[j])
            })
            .min_by_key(|&i| (ids[i], first_use[i]))
            .expect("references point backwards, so some step is ready");
        placed[next] = true;
        order.push(next);
    }
    order
}

/// Checks every step and reference (see the module documentation); the step capabilities, per step.
fn check(t: &Template, constants: usize, library: &Library) -> Result<Vec<Operation>, Refusal> {
    if t.steps.is_empty() {
        return Err(Refusal::Empty);
    }
    let n = t.steps.len();
    let mut read = vec![false; n];
    let mut ops = Vec::with_capacity(n);
    for (i, s) in t.steps.iter().enumerate() {
        if s.kind != Kind::Invoke {
            return Err(Refusal::NotExecutable {
                step: i,
                kind: s.kind,
            });
        }
        for (k, r) in s.operands.iter().enumerate() {
            let bad = |reason: String| Refusal::BadRef {
                step: i,
                operand: k,
                reason,
            };
            match *r {
                Ref::Input(_) => {}
                Ref::Constant(c) if c < constants => {}
                Ref::Constant(c) => {
                    return Err(bad(format!("constant {c} of {constants}")));
                }
                Ref::Step { step, output } if step < i && output == 0 => read[step] = true,
                Ref::Step { step, output: 0 } => {
                    return Err(bad(format!("step {step} is not an earlier step")));
                }
                Ref::Step { output, .. } => {
                    return Err(bad(format!("output {output}: a capability has one result")));
                }
                Ref::State { .. } => {
                    return Err(bad("an entity's state is not a program operand".into()));
                }
            }
        }
        let op =
            (library.get(s.op)).map_err(|_| Refusal::UnknownCapability { step: i, id: s.op })?;
        if op.outputs.len() != 1 || op.memory != Memory::None || op.inputs.is_empty() {
            return Err(Refusal::Interface { step: i, id: s.op });
        }
        if op.inputs.len() != s.operands.len() {
            return Err(Refusal::Arity {
                step: i,
                expected: op.inputs.len(),
                given: s.operands.len(),
            });
        }
        ops.push(op);
    }
    if let Some(dead) = (0..n - 1).find(|&i| !read[i]) {
        return Err(Refusal::DeadStep(dead));
    }
    Ok(ops)
}

/// Compiles an invoke-only template into one program (see the module documentation). Nothing is inserted.
pub fn compile(
    template: &Template,
    constants: &[Value],
    library: &Library,
) -> Result<Compiled, Refusal> {
    let ops = check(template, constants.len(), library)?;
    if let [only] = template.steps.as_slice() {
        let unchanged = (only.operands.iter().enumerate()).all(|(k, r)| *r == Ref::Input(k));
        if unchanged {
            return Err(Refusal::Wrapper { callee: only.op });
        }
    }
    let step_ids = (template.step_ids()).map_err(|e| Refusal::Graph(e.to_string()))?;
    let template_id = qlm_program::template::template_id(&step_ids);
    let inputs = (template.steps.iter())
        .flat_map(|s| &s.operands)
        .filter_map(|r| match r {
            Ref::Input(k) => Some(k + 1),
            _ => None,
        })
        .max()
        .ok_or(Refusal::NoInput)?;
    let ints: Vec<i64> = (constants.iter().enumerate())
        .map(|(c, v)| match v {
            Value::Int(i) => i64::try_from(i.clone()).map_err(|_| Refusal::Constant(c)),
            _ => Err(Refusal::Constant(c)),
        })
        .collect::<Result<_, _>>()?;
    // the task frame of the lowering: the inputs, then one register for the result
    let task = Task {
        frame: Frame {
            data: inputs + 1,
            constants: ints,
        },
        vocabulary: Vocabulary {
            ops: Vec::new(),
            read: false,
        },
        output: inputs,
        further: Vec::new(),
    };
    let order = canonical_order(template, &step_ids);
    let mut operations: Vec<Operation> = Vec::new();
    let mut callee: Vec<Id> = Vec::new();
    let mut arena = Arena::default();
    let mut term: Vec<Option<TermId>> = vec![None; template.steps.len()];
    for &i in &order {
        let s = &template.steps[i];
        let args: Vec<TermId> = (s.operands.iter())
            .map(|r| match *r {
                Ref::Input(k) => arena.leaf(Term::Input(k)),
                Ref::Constant(c) => arena.leaf(Term::Constant(c)),
                Ref::Step { step, .. } => term[step].expect("an earlier step, placed first"),
                Ref::State { .. } => unreachable!("refused by check"),
            })
            .collect();
        let j = callee.iter().position(|c| *c == s.op).unwrap_or_else(|| {
            callee.push(s.op);
            operations.push(ops[i].clone());
            callee.len() - 1
        });
        term[i] = Some(arena.apply(Operator::Call(j), &args));
    }
    let root = term[*order.last().expect("a step")].expect("placed");
    let lowered = lower(&task, &arena, &operations, root).map_err(|e| match e {
        LowerError::Leaf => Refusal::Empty,
        LowerError::Graph(g) => Refusal::Graph(format!("{g:?}")),
    })?;
    // one machine step per call (its one result) and the HALT
    let own = template.steps.len() as u64 + 1;
    let operation = Operation {
        graph: lowered.graph,
        data: lowered.frame.data,
        constants: constants.to_vec(),
        inputs: (0..inputs).map(Reg).collect(),
        outputs: vec![Reg(inputs)],
        steps: StepBound {
            base: own,
            per_unit: 0,
            max: own,
        },
        memory: Memory::None,
    };
    if !operation.is_valid() {
        return Err(Refusal::Graph("the compiled operation is not valid".into()));
    }
    Ok(Compiled {
        operation,
        composed_from: order.iter().map(|&i| template.steps[i].op).collect(),
        template: template_id,
    })
}

/// The hash of a template's constant values, in order (index `c` is `Ref::Constant(c)`): what the template id is
/// relative to.
pub fn constants_id(constants: &[Value]) -> Id {
    let mut h = ContentHasher::new(CONSTANTS_SEMANTICS);
    h.n(constants.len() as u64);
    constants.iter().for_each(|v| h.text(&v.to_string()));
    h.finish()
}

/// The order-free hash of a case set.
pub fn case_set_id(cases: &[Case]) -> Id {
    let mut texts: Vec<String> = (cases.iter())
        .map(|c| {
            let inputs: Vec<String> = c.inputs.iter().map(ToString::to_string).collect();
            format!("{}|{}", inputs.join(","), c.output)
        })
        .collect();
    texts.sort();
    let mut h = ContentHasher::new(CASE_SET_SEMANTICS);
    h.n(texts.len() as u64);
    texts.iter().for_each(|t| h.text(t));
    h.finish()
}

/// Executes `op` on every case (see the module documentation): the record, or the first case that fails.
pub fn verify(
    op: &Operation,
    plan: &VerifyPlan,
    alu: &Alu,
    bounds: CallBounds,
    meter: &mut Meter,
) -> Result<VerificationRecord, Refusal> {
    if plan.cases.is_empty() {
        return Err(Refusal::NoCases);
    }
    let mut used = 0u64;
    for (k, c) in plan.cases.iter().enumerate() {
        if c.inputs.len() != op.inputs.len() {
            return Err(Refusal::CaseArity {
                case: k,
                expected: op.inputs.len(),
                given: c.inputs.len(),
            });
        }
        let left = meter.steps_left();
        if left == 0 {
            return Err(Refusal::Spent { cases_done: k });
        }
        let mut w = Work::new(bounds.work.min(left));
        let out = call(op, &c.inputs, alu, bounds.store_bits, None, &mut w);
        meter.charge(0, w.used);
        used = used.saturating_add(w.used);
        let got = match out {
            Ok(v) => Ok(v.into_iter().next().expect("one result")),
            // the work bound was the meter's, not the call's: the meter ran out (at any depth of the call)
            Err(_) if left < bounds.work && w.used >= w.limit => {
                return Err(Refusal::Spent { cases_done: k })
            }
            Err(e) => Err(format!("{e:?}")),
        };
        if got.as_ref() != Ok(&c.output) {
            return Err(Refusal::Failed {
                case: k,
                expected: Box::new(c.output.clone()),
                got: Box::new(got),
            });
        }
    }
    Ok(VerificationRecord {
        kind: VerificationKind::FunctionalTest,
        cases: plan.cases.len(),
        domain: plan.domain.clone(),
        case_set: case_set_id(&plan.cases),
        work: used,
    })
}

/// Compiles, verifies and admits an invoke-only template (see the module documentation). On any refusal the
/// library is unchanged.
pub fn from_template(
    template: &Template,
    constants: &[Value],
    library: &mut Library,
    plan: &VerifyPlan,
    alu: &Alu,
    bounds: CallBounds,
    meter: &mut Meter,
) -> Result<Promotion, Refusal> {
    let c = compile(template, constants, library)?;
    let admitted = admission::admit(&c.operation, library, plan, alu, bounds, meter)?;
    Ok(Promotion {
        id: admitted.id,
        new: admitted.new,
        operation: admitted.operation,
        provenance: Provenance {
            mode: Mode::Acquired,
            composed_from: c.composed_from,
            template: c.template,
            constants: constants_id(constants),
            verification: admitted.verification,
        },
    })
}
