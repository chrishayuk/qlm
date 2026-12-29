//! Effects: capabilities whose output is a change of state, not a value.
//!
//! An [`Effect`] binds `arity` roles (positions `0..arity`) and has, per role, one [`Update`]:
//! - [`Update::Keep`]: the role's state is not changed;
//! - [`Update::Unknown`]: the role's state becomes unknown (a state with no value);
//! - [`Update::Set`]: the role's state becomes the result of a program.
//!
//! or, for a read-only effect, a `query` program whose result is an answer (every update `Keep`).
//!
//! **Programs.** Every program is an [`Operation`] executed exactly by [`crate::exec`] under the
//! caller's bounds; nothing here evaluates anything itself. Its arguments are, in order, the event's
//! number `n` (input 0) and the roles' values (input `1 + i` for role `i`); it has one result. A
//! straight-line [`Term`] over these inputs compiles to such a program in the layout of the term
//! stage of acquisition (`qlm_synth::term::lower`): one node per distinct application, data
//! registers inputs first, then the output, then one per other application.
//!
//! **One snapshot.** [`Effect::evaluate`] reads every role's value once, before any update, and
//! every program reads only that snapshot: the order in which updates are listed or run cannot change
//! the outcome. A role with no value (absent or unknown) enters as `Value::Unknown` (symbol
//! `1 + role`); a program that reads it is refused by the ALU ([`Refusal::Unread`]), and one that
//! does not read it is unaffected. An event without a number ([`Effect::evaluate_on`] with `None`)
//! passes `n` the same way (symbol 0): a program that reads it is refused ([`Refusal::NoNumber`]).
//!
//! **Domain.** This contract's states are counts: whole numbers, never negative. A result that is
//! not an integer, or is negative, is refused. Refusals are never a value: an answer never treats
//! unknown or absent as zero.
//!
//! **Identity** ([`Effect::id`]): the SHA-256 of [`SEMANTICS`], the arity, each update's tag and its
//! program's capability [`Id`] (`crate::capability`), and the query's. Programs are stored as
//! capabilities ([`Effect::insert_into`]); the effect refers to them by id ([`json`]).

pub mod json;

use crate::capability::{self, CapabilityError, Id, Library};
use crate::exec::{call_one, ExecError, Work};
use crate::graph::{Action, Control, GraphNode, Memory, Next, Operation, ProgramGraph, StepBound};
use crate::step::{Instr, Operand, StepError, Target};
use crate::store::Reg;
use qlm_alu::{Alu, AluError, AluOp, BigInt, ErrorClass, SymbolId, Value};
use sha2::{Digest, Sha256};

/// The version of what applying an effect means. Part of every effect id, and distinct from the
/// operations' `capability::SEMANTICS`, so an effect's id is never an operation's.
pub const SEMANTICS: &str = "qlm-program/effect/1 counts";

/// The most roles an effect binds (a limit of the engine).
pub const MAX_ROLES: usize = 8;

/// What an event does to one role's state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Update {
    Keep,
    Unknown,
    /// The program's result over `(n, role values...)`.
    Set(Operation),
}

/// An effect (see the module documentation).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Effect {
    pub arity: usize,
    /// One per role, in role order.
    pub updates: Vec<Update>,
    /// A read-only effect's answer program (then every update is `Keep`).
    pub query: Option<Operation>,
}

/// Why an effect is not well formed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EffectError {
    /// No role, or more than [`MAX_ROLES`].
    Arity(usize),
    /// Not one update per role.
    Updates {
        arity: usize,
        given: usize,
    },
    /// A query that also updates state.
    QueryUpdates,
    /// Neither a query nor any update other than `Keep`.
    NoChange,
    /// A program (update `Some(role)`, or the query `None`) that is not a valid operation of one
    /// result over `1 + arity` arguments without memory, whose constants (its callees' included) are
    /// all integers.
    Program(Option<usize>),
    /// A term naming a role the effect does not have.
    Role(usize),
    Capability(CapabilityError),
}

/// A straight-line term over the event's number and the roles' values.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Term {
    /// The event's number `n`.
    Number,
    /// Role `i`'s value.
    Role(usize),
    /// A binary ALU operation.
    Apply(AluOp, Box<Term>, Box<Term>),
}

/// The register of the event's number and of role `i`'s value in an effect program.
fn input(i: Option<usize>) -> Reg {
    Reg(i.map_or(0, |i| i + 1))
}

impl Term {
    /// The program computing this term for an effect of `arity` roles, with step allowance `steps`
    /// (a term of `k` applications takes `k + 1` steps, its `HALT` included; a bare input, 2).
    pub fn compile(&self, arity: usize, steps: StepBound) -> Result<Operation, EffectError> {
        if arity == 0 || arity > MAX_ROLES {
            return Err(EffectError::Arity(arity));
        }
        let output = Reg(arity + 1);
        let mut apps: Vec<&Term> = Vec::new();
        self.applications(arity, &mut apps)?;
        let first_other = arity + 2;
        let reg = |t: &Term| -> Reg {
            match t {
                Term::Number => input(None),
                Term::Role(i) => input(Some(*i)),
                Term::Apply(..) if t == self => output,
                Term::Apply(..) => {
                    let others = apps.iter().filter(|a| **a != self);
                    Reg(first_other + others.take_while(|a| **a != t).count())
                }
            }
        };
        let nodes: Vec<GraphNode> = if apps.is_empty() {
            vec![GraphNode {
                action: Action::Instr(Instr::Write {
                    target: Target::Reg(output),
                    src: Operand::Reg(reg(self)),
                }),
                control: Control::Always(Some(Next::Halt)),
            }]
        } else {
            (apps.iter().enumerate())
                .map(|(i, t)| {
                    let Term::Apply(op, a, b) = t else {
                        unreachable!("only applications are listed")
                    };
                    let next = if i + 1 == apps.len() {
                        Next::Halt
                    } else {
                        Next::Node(i + 1)
                    };
                    GraphNode {
                        action: Action::Instr(Instr::Apply {
                            op: *op,
                            dst: reg(t),
                            args: vec![Operand::Reg(reg(a)), Operand::Reg(reg(b))],
                        }),
                        control: Control::Always(Some(next)),
                    }
                })
                .collect()
        };
        let op = Operation {
            graph: ProgramGraph::new(nodes),
            data: first_other + apps.len().saturating_sub(1),
            constants: Vec::new(),
            inputs: (0..=arity).map(Reg).collect(),
            outputs: vec![output],
            steps,
            memory: Memory::None,
        };
        debug_assert!(op.is_valid());
        Ok(op)
    }

    /// The distinct applications, arguments before what uses them (left first), this term last.
    fn applications<'a>(
        &'a self,
        arity: usize,
        out: &mut Vec<&'a Term>,
    ) -> Result<(), EffectError> {
        match self {
            Term::Number => Ok(()),
            Term::Role(i) if *i < arity => Ok(()),
            Term::Role(i) => Err(EffectError::Role(*i)),
            Term::Apply(op, a, b) => {
                if op.arity() != 2 {
                    return Err(EffectError::Program(None));
                }
                a.applications(arity, out)?;
                b.applications(arity, out)?;
                if !out.contains(&self) {
                    out.push(self);
                }
                Ok(())
            }
        }
    }
}

/// What one role's update wrote.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Written {
    Keep,
    Unknown,
    Value(BigInt),
}

/// A defined outcome.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// One per role, in role order.
    Update(Vec<Written>),
    Answer(BigInt),
}

/// Why an effect has no outcome on a snapshot. `role` is `None` for the query.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// The effect is not well formed, or the snapshot does not have one value slot per role.
    Malformed(EffectError),
    /// A program read role `role`'s value, and it has none (absent or unknown).
    Unread { role: usize },
    /// A program read the event's number, and the event has none.
    NoNumber,
    /// A result below zero (counts are never negative).
    Negative { role: Option<usize> },
    /// A result that is not an integer.
    NotInteger { role: Option<usize> },
    /// A caller-supplied bound was reached (aggregate work, a call's allowance, the ALU's limits).
    Budget(ExecError),
    /// Execution failed otherwise.
    Failed(ExecError),
}

impl Effect {
    /// Checks the effect's form (see [`EffectError`]).
    pub fn check(&self) -> Result<(), EffectError> {
        if self.arity == 0 || self.arity > MAX_ROLES {
            return Err(EffectError::Arity(self.arity));
        }
        if self.updates.len() != self.arity {
            return Err(EffectError::Updates {
                arity: self.arity,
                given: self.updates.len(),
            });
        }
        let changes = self.updates.iter().any(|u| *u != Update::Keep);
        match (&self.query, changes) {
            (Some(_), true) => return Err(EffectError::QueryUpdates),
            (None, false) => return Err(EffectError::NoChange),
            _ => {}
        }
        // an unknown constant would be read as the number or a role (by its symbol): integers only
        fn integers(op: &Operation) -> bool {
            op.constants.iter().all(|c| matches!(c, Value::Int(_)))
                && op.graph.operations.iter().all(integers)
        }
        let fits = |op: &Operation| {
            op.is_valid()
                && op.inputs.len() == self.arity + 1
                && op.outputs.len() == 1
                && op.memory == Memory::None
                && integers(op)
        };
        for (i, u) in self.updates.iter().enumerate() {
            if matches!(u, Update::Set(op) if !fits(op)) {
                return Err(EffectError::Program(Some(i)));
            }
        }
        match &self.query {
            Some(q) if !fits(q) => Err(EffectError::Program(None)),
            _ => Ok(()),
        }
    }

    /// The effect's content identity (see the module documentation).
    pub fn id(&self) -> Result<Id, EffectError> {
        self.check()?;
        let cap = |op: &Operation| capability::id(op).map_err(EffectError::Capability);
        let mut h = Sha256::new();
        let n = |h: &mut Sha256, n: usize| h.update((n as u64).to_le_bytes());
        let text = |h: &mut Sha256, s: &str| {
            n(h, s.len());
            h.update(s.as_bytes());
        };
        text(&mut h, SEMANTICS);
        n(&mut h, self.arity);
        for u in &self.updates {
            match u {
                Update::Keep => text(&mut h, "keep"),
                Update::Unknown => text(&mut h, "unknown"),
                Update::Set(op) => {
                    text(&mut h, "set");
                    h.update(cap(op)?.bytes());
                }
            }
        }
        match &self.query {
            None => text(&mut h, "no query"),
            Some(q) => {
                text(&mut h, "query");
                h.update(cap(q)?.bytes());
            }
        }
        Ok(Id::from_digest(h.finalize().into()))
    }

    /// Adds the effect's programs to `library` (as capabilities); the effect's id.
    pub fn insert_into(&self, library: &mut Library) -> Result<Id, EffectError> {
        let id = self.id()?;
        let sets = self.updates.iter().filter_map(|u| match u {
            Update::Set(op) => Some(op),
            _ => None,
        });
        for op in sets.chain(&self.query) {
            library.insert(op).map_err(EffectError::Capability)?;
        }
        Ok(id)
    }

    /// The outcome on one pre-event snapshot: `n`, and each role's value (`None`: absent or
    /// unknown). Every program runs on `alu`, in a store of at most `store_bits` bits, and all of
    /// them together within `work`. Updates run in role order; each reads only the snapshot.
    pub fn evaluate(
        &self,
        n: &BigInt,
        roles: &[Option<BigInt>],
        alu: &Alu,
        store_bits: u64,
        work: &mut Work,
    ) -> Result<Outcome, Refusal> {
        self.evaluate_on(Some(n), roles, alu, store_bits, work)
    }

    /// [`Effect::evaluate`] for an event that may have no number (`None`: a program reading `n` is
    /// refused with [`Refusal::NoNumber`]).
    pub fn evaluate_on(
        &self,
        n: Option<&BigInt>,
        roles: &[Option<BigInt>],
        alu: &Alu,
        store_bits: u64,
        work: &mut Work,
    ) -> Result<Outcome, Refusal> {
        self.check().map_err(Refusal::Malformed)?;
        if roles.len() != self.arity {
            return Err(Refusal::Malformed(EffectError::Updates {
                arity: self.arity,
                given: roles.len(),
            }));
        }
        let number = n.map_or(Value::Unknown(SymbolId(0)), |n| Value::Int(n.clone()));
        let args: Vec<Value> = std::iter::once(number)
            .chain(roles.iter().enumerate().map(|(i, v)| match v {
                Some(v) => Value::Int(v.clone()),
                None => Value::Unknown(SymbolId(i as u64 + 1)),
            }))
            .collect();
        let run =
            |op: &Operation, role: Option<usize>, work: &mut Work| -> Result<BigInt, Refusal> {
                match call_one(op, &args, alu, store_bits, None, work) {
                    Ok(Value::Int(v)) if v < BigInt::from(0) => Err(Refusal::Negative { role }),
                    Ok(Value::Int(v)) => Ok(v),
                    Ok(Value::Unknown(s)) => Err(unread(s)),
                    Ok(_) => Err(Refusal::NotInteger { role }),
                    Err(e) => Err(classify(e)),
                }
            };
        if let Some(q) = &self.query {
            return run(q, None, work).map(Outcome::Answer);
        }
        let mut out = Vec::with_capacity(self.arity);
        for (i, u) in self.updates.iter().enumerate() {
            out.push(match u {
                Update::Keep => Written::Keep,
                Update::Unknown => Written::Unknown,
                Update::Set(op) => Written::Value(run(op, Some(i), work)?),
            });
        }
        Ok(Outcome::Update(out))
    }
}

/// The input a value-less argument stands for: the number (symbol 0) or a role (`1 + role`).
fn unread(s: SymbolId) -> Refusal {
    match s.0 {
        0 => Refusal::NoNumber,
        r => Refusal::Unread {
            role: r as usize - 1,
        },
    }
}

/// An execution error as a refusal: an unknown read, a spent bound, or another failure.
fn classify(e: ExecError) -> Refusal {
    fn alu(e: &ExecError) -> Option<&AluError> {
        match e {
            ExecError::Step(StepError::Alu(a)) => Some(a),
            ExecError::Call { error, .. } => alu(error),
            _ => None,
        }
    }
    fn spent(e: &ExecError) -> bool {
        match e {
            ExecError::Work
            | ExecError::Step(StepError::BudgetExhausted { .. })
            | ExecError::Step(StepError::TraceFull { .. }) => true,
            ExecError::Call { error, .. } => spent(error),
            _ => false,
        }
    }
    match alu(&e) {
        Some(AluError::Undetermined { symbol, .. }) => unread(*symbol),
        Some(a) if a.class() == ErrorClass::Resource => Refusal::Budget(e),
        _ if spent(&e) => Refusal::Budget(e),
        _ => Refusal::Failed(e),
    }
}

#[cfg(test)]
mod tests;
