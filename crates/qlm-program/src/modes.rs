//! Calls whose values are LABELLED by how they were obtained, so that no value is ever substituted
//! silently.
//!
//! A caller declares what it may call ([`Callable`]) and the modes it allows, in the order to try
//! them ([`Mode`]):
//! - [`Mode::Supplied`]: a primitive of the ALU that the caller declares as given, never learned;
//! - [`Mode::Acquired`]: an acquired program of the library, executed exactly by [`exec::call`]
//!   and halting inside a step contract (its own, or a wider one the caller names: calls that
//!   needed more than the operation's own contract are counted);
//! - [`Mode::Verified`]: an ALU primitive standing in for an acquired program whose equality with
//!   it is recorded as proved FOR THAT IDENTITY ([`Proof`]), on arguments inside the domain the
//!   proof states. The proof is the caller's claim, carried as data with its source: nothing here
//!   checks it;
//! - [`Mode::UnverifiedNative`]: an ALU primitive standing in for a program with no proof.
//!
//! A call that no allowed mode can serve is REFUSED: there is no value, and the refusal is
//! counted. The [`Report`] gives, per mode and for refusals, the calls and the distinct calls, and
//! the steps executed by acquired programs. Results are remembered per callable and arguments
//! (execution is deterministic; the memory an operation may read is fixed for the executor's
//! life), so a repeated call is counted and not re-executed.
//!
//! **Several results.** An acquired program may have several results ([`Served::further`] holds
//! those after the first). An ALU primitive has one result and its own arity, so a primitive
//! (supplied, verified or unverified) serves a callable only where the callable has ONE result and,
//! if it has an acquired program, that program takes as many arguments as the primitive. Anywhere
//! else the primitive does not apply: the call goes to the next allowed mode (the acquired program,
//! if allowed) or is refused and counted. No primitive ever stands in for part of a result.
//!
//! Nothing here knows what any callable computes: which primitive is "supplied", which may stand
//! in for which program, and which identities are proved are all the caller's data.

use crate::capability::{CapabilityError, Id, Library};
use crate::exec::{self, ExecError, Work};
use crate::graph::{Operation, StepBound};
use crate::primitive;
use crate::store::Store;
use qlm_alu::{Alu, AluOp, BigInt, Value};
use std::collections::{BTreeMap, HashMap};

/// How a value was obtained.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Mode {
    Supplied,
    Acquired,
    Verified,
    UnverifiedNative,
}

impl Mode {
    /// Every mode, in a fixed order (the order of the report's counters).
    pub const ALL: [Mode; 4] = [
        Mode::Supplied,
        Mode::Acquired,
        Mode::Verified,
        Mode::UnverifiedNative,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Mode::Supplied => "supplied",
            Mode::Acquired => "acquired",
            Mode::Verified => "verified",
            Mode::UnverifiedNative => "unverified-native",
        }
    }

    pub fn from_name(s: &str) -> Option<Mode> {
        Mode::ALL.into_iter().find(|m| m.name() == s)
    }
}

/// Inclusive bounds on one integer argument (`None`: unbounded on that side).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Bound {
    pub min: Option<BigInt>,
    pub max: Option<BigInt>,
}

impl Bound {
    fn holds(&self, v: &Value) -> bool {
        let Value::Int(i) = v else { return false };
        self.min.as_ref().is_none_or(|m| i >= m) && self.max.as_ref().is_none_or(|m| i <= m)
    }
}

/// A recorded claim that an acquired program equals an ALU primitive on a domain: one bound per
/// argument (integers only), and where the proof is. Supplied by the caller; not checked here.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Proof {
    pub native: AluOp,
    pub domain: Vec<Bound>,
    pub source: String,
}

/// One thing a caller may call, by the ways it could be served.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Callable {
    /// The ALU primitive it IS, if it is a supplied primitive.
    pub supplied: Option<AluOp>,
    /// The acquired program that computes it, by identity.
    pub acquired: Option<Id>,
    /// An ALU primitive claimed (without proof) to compute the same.
    pub native: Option<AluOp>,
}

/// Why an executor cannot be made, or a call cannot be attempted (a refusal is not an error).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ModeError {
    /// No mode is allowed.
    NoModes,
    /// A mode is named twice.
    Repeated(Mode),
    /// `Verified` is allowed and no proof is registered.
    NoProofs,
    /// `UnverifiedNative` is allowed and no callable names a native primitive.
    NoNative,
    /// A callable's program is not in the library.
    Library(CapabilityError),
    /// No callable has this number.
    NoCallable(usize),
    /// This callable (by number) is both a supplied primitive and an acquired program: the primitive
    /// would serve it as `supplied` and the program would never run nor be audited.
    SuppliedAndAcquired(usize),
    /// The caller's aggregate work limit is spent (see [`Work`]); nothing is remembered or counted.
    Work,
    /// A primitive named (supplied, native or proved) that has no program form: only binary ALU operations are
    /// executed, as one-node programs ([`crate::primitive`]).
    NoProgramForm(AluOp),
    /// A binary primitive whose program could not be built: the builder's own cause.
    Primitive { op: AluOp, cause: String },
}

/// What a call gave: its mode (`None`: refused) and its value (`None` exactly when refused): the
/// first result, and in `further` the results after it, in the order the program declares its
/// outputs (empty for one result, and when refused).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Served {
    pub mode: Option<Mode>,
    pub value: Option<Value>,
    pub further: Vec<Value>,
    /// An acquired call that needed more steps than the operation's own contract allows.
    pub beyond_own_contract: bool,
}

/// Counts per mode (in the order of [`Mode::ALL`]) and for refusals.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub by_mode: [u64; 4],
    pub refused: u64,
}

impl Counts {
    pub fn of(&self, mode: Mode) -> u64 {
        self.by_mode[mode as usize]
    }

    pub fn total(&self) -> u64 {
        self.by_mode.iter().sum::<u64>() + self.refused
    }

    fn count(&mut self, mode: Option<Mode>) {
        match mode {
            Some(m) => self.by_mode[m as usize] += 1,
            None => self.refused += 1,
        }
    }
}

/// The account of an executor's calls.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Report {
    /// Every call, repeats included.
    pub calls: Counts,
    /// Distinct (callable, arguments).
    pub distinct: Counts,
    /// Steps executed by acquired programs (failed attempts included, up to their allowance).
    pub acquired_steps: u64,
    /// The most steps one successful acquired call took.
    pub acquired_max_steps: u64,
    /// Distinct acquired calls that needed more than the operation's own contract.
    pub distinct_beyond_own_contract: u64,
    /// Steps executed by primitives (supplied, verified or unverified native), each as its one-node program.
    pub primitive_steps: u64,
}

impl Served {
    /// Every result, in order (`None` exactly when refused).
    pub fn values(&self) -> Option<Vec<Value>> {
        let first = self.value.clone()?;
        Some(
            std::iter::once(first)
                .chain(self.further.iter().cloned())
                .collect(),
        )
    }
}

struct Entry {
    callable: Callable,
    /// The program, and the program under the caller's contract when one is named.
    program: Option<(Operation, Option<Operation>)>,
}

/// Serves calls by the allowed modes in order, and keeps the account.
pub struct Executor {
    entries: Vec<Entry>,
    order: Vec<Mode>,
    proofs: BTreeMap<Id, Proof>,
    alu: Alu,
    bits: u64,
    memory: Option<Store>,
    memo: HashMap<(usize, Vec<Value>), usize>,
    served: Vec<((usize, Vec<Value>), Served)>,
    report: Report,
    /// The program of every primitive a callable or proof names, built once.
    primitives: HashMap<AluOp, Operation>,
}

/// What an executor is made from. Every limit is the caller's: `alu` (its number limits), `bits`
/// (the store of each acquired call), `contract` (a step contract replacing each called
/// operation's own at the top level; `None`: its own) and `memory` (what operations that declare
/// reading memory may read; `None`: such calls cannot be served as acquired).
pub struct Setup<'a> {
    pub library: &'a Library,
    pub callables: Vec<Callable>,
    pub proofs: BTreeMap<Id, Proof>,
    pub order: &'a [Mode],
    pub contract: Option<StepBound>,
    pub alu: Alu,
    pub bits: u64,
    pub memory: Option<Store>,
}

impl Executor {
    pub fn new(setup: Setup<'_>) -> Result<Executor, ModeError> {
        let order = setup.order.to_vec();
        if order.is_empty() {
            return Err(ModeError::NoModes);
        }
        for (i, m) in order.iter().enumerate() {
            if order[..i].contains(m) {
                return Err(ModeError::Repeated(*m));
            }
        }
        if order.contains(&Mode::Verified) && setup.proofs.is_empty() {
            return Err(ModeError::NoProofs);
        }
        if order.contains(&Mode::UnverifiedNative)
            && setup.callables.iter().all(|c| c.native.is_none())
        {
            return Err(ModeError::NoNative);
        }
        if let Some(i) =
            (setup.callables.iter()).position(|c| c.supplied.is_some() && c.acquired.is_some())
        {
            return Err(ModeError::SuppliedAndAcquired(i));
        }
        let named = (setup.callables.iter())
            .flat_map(|c| [c.supplied, c.native])
            .flatten()
            .chain(setup.proofs.values().map(|p| p.native));
        let mut primitives = HashMap::new();
        for op in named {
            if let std::collections::hash_map::Entry::Vacant(e) = primitives.entry(op) {
                // only an operation that is not binary has no program form; any other failure to build one is its own
                if op.arity() != primitive::PRIMITIVE_ARITY {
                    return Err(ModeError::NoProgramForm(op));
                }
                e.insert(
                    primitive::alu_operation(op)
                        .map_err(|cause| ModeError::Primitive { op, cause })?,
                );
            }
        }
        let mut entries = Vec::with_capacity(setup.callables.len());
        for callable in setup.callables {
            let program = match callable.acquired {
                None => None,
                Some(id) => {
                    let own = setup.library.get(id).map_err(ModeError::Library)?;
                    let wide = setup.contract.map(|steps| Operation {
                        steps,
                        ..own.clone()
                    });
                    Some((own, wide))
                }
            };
            entries.push(Entry { callable, program });
        }
        Ok(Executor {
            entries,
            order,
            proofs: setup.proofs,
            alu: setup.alu,
            bits: setup.bits,
            memory: setup.memory,
            memo: HashMap::new(),
            served: Vec::new(),
            report: Report::default(),
            primitives,
        })
    }

    /// The modes allowed, in the order tried.
    pub fn order(&self) -> &[Mode] {
        &self.order
    }

    pub fn report(&self) -> Report {
        self.report
    }

    /// Every distinct call so far, in order of first call, with what served it.
    pub fn served(&self) -> impl Iterator<Item = (usize, &[Value], &Served)> {
        (self.served.iter()).map(|((c, args), s)| (*c, args.as_slice(), s))
    }

    /// The acquired program run exactly: its results and whether it needed more than its own
    /// contract; `None` when it gives none.
    fn acquired(
        &mut self,
        callable: usize,
        args: &[Value],
        work: &mut Work,
    ) -> Result<Option<(Vec<Value>, bool)>, ModeError> {
        let Some((own, wide)) = &self.entries[callable].program else {
            return Ok(None);
        };
        let run = wide.as_ref().unwrap_or(own);
        if args.len() != run.inputs.len() {
            return Ok(None);
        }
        let (own_allowed, allowed) = (exec::allowance(own, args), exec::allowance(run, args));
        let before = work.used;
        let result = exec::call(run, args, &self.alu, self.bits, self.memory.as_ref(), work);
        let used = work.used - before;
        if result == Err(ExecError::Work) {
            return Err(ModeError::Work);
        }
        self.report.acquired_steps += used.min(allowed);
        Ok(result.ok().map(|v| {
            self.report.acquired_max_steps = self.report.acquired_max_steps.max(used);
            // halting after `used` steps needs an allowance above `used`
            (v, used >= own_allowed)
        }))
    }

    /// The primitive's value, where a primitive can serve this callable at all (see the module
    /// documentation: one result, and the arity of the acquired program if there is one).
    /// The primitive runs as its one-node program through the one executor, on its own step allowance
    /// ([`primitive::PRIMITIVE_STEPS`], not drawn from the caller's work) and the ALU's number limits (no store bound
    /// beyond them), so it gives exactly the ALU's value or refusal.
    fn native(&mut self, callable: usize, op: AluOp, args: &[Value]) -> Option<Vec<Value>> {
        let fits = match &self.entries[callable].program {
            None => true,
            Some((own, _)) => own.outputs.len() == 1 && own.inputs.len() == op.arity(),
        };
        if !fits {
            return None;
        }
        let ran = primitive::run(self.primitives.get(&op)?, args, &self.alu);
        self.report.primitive_steps += ran.steps;
        ran.result.ok().map(|v| vec![v])
    }

    fn one(
        &mut self,
        callable: usize,
        args: &[Value],
        work: &mut Work,
    ) -> Result<Served, ModeError> {
        let c = self.entries[callable].callable.clone();
        for i in 0..self.order.len() {
            let mode = self.order[i];
            let (values, beyond) = match mode {
                Mode::Supplied => (
                    c.supplied.and_then(|op| self.native(callable, op, args)),
                    false,
                ),
                Mode::Acquired => match self.acquired(callable, args, work)? {
                    Some((v, beyond)) => (Some(v), beyond),
                    None => (None, false),
                },
                Mode::Verified => {
                    let proof = c.acquired.and_then(|id| self.proofs.get(&id));
                    let inside = |p: &&Proof| {
                        p.domain.len() == args.len()
                            && p.domain.iter().zip(args).all(|(b, v)| b.holds(v))
                    };
                    let native = proof.filter(inside).map(|p| p.native);
                    let v = native.and_then(|op| self.native(callable, op, args));
                    (v, false)
                }
                Mode::UnverifiedNative => (
                    c.native.and_then(|op| self.native(callable, op, args)),
                    false,
                ),
            };
            if let Some(mut values) = values {
                let further = values.split_off(1);
                return Ok(Served {
                    mode: Some(mode),
                    value: values.pop(),
                    further,
                    beyond_own_contract: beyond,
                });
            }
        }
        Ok(Served {
            mode: None,
            value: None,
            further: Vec::new(),
            beyond_own_contract: false,
        })
    }

    /// Calls callable number `callable` on `args`: what served it and its value, or a refusal.
    /// Steps of acquired programs are drawn from `work`; when it is spent the call is an error and
    /// leaves no trace in the account.
    pub fn call(
        &mut self,
        callable: usize,
        args: &[Value],
        work: &mut Work,
    ) -> Result<Served, ModeError> {
        if callable >= self.entries.len() {
            return Err(ModeError::NoCallable(callable));
        }
        let key = (callable, args.to_vec());
        let at = match self.memo.get(&key) {
            Some(at) => *at,
            None => {
                let saved = self.report;
                let served = match self.one(callable, args, work) {
                    Ok(s) => s,
                    Err(e) => {
                        self.report = saved;
                        return Err(e);
                    }
                };
                self.report.distinct.count(served.mode);
                self.report.distinct_beyond_own_contract += u64::from(served.beyond_own_contract);
                self.served.push((key.clone(), served));
                self.memo.insert(key, self.served.len() - 1);
                self.served.len() - 1
            }
        };
        let served = self.served[at].1.clone();
        self.report.calls.count(served.mode);
        Ok(served)
    }

    /// Re-executes the first `limit` distinct SUBSTITUTED calls (verified or unverified native) by
    /// their acquired programs under the contract `wide`: how many were checked, and the numbers
    /// (positions in [`Executor::served`]) of those whose program gave another value or none.
    /// A substituted call with no acquired program counts as disagreeing.
    pub fn audit(
        &self,
        limit: usize,
        wide: StepBound,
        work: &mut Work,
    ) -> Result<(usize, Vec<usize>), ModeError> {
        let (mut checked, mut bad) = (0, Vec::new());
        for (at, ((callable, args), served)) in self.served.iter().enumerate() {
            let substituted = matches!(served.mode, Some(Mode::Verified | Mode::UnverifiedNative));
            if !substituted || checked == limit {
                continue;
            }
            checked += 1;
            let value = match &self.entries[*callable].program {
                None => None,
                Some((own, _)) => {
                    let op = Operation {
                        steps: wide,
                        ..own.clone()
                    };
                    match exec::call(&op, args, &self.alu, self.bits, self.memory.as_ref(), work) {
                        Err(ExecError::Work) => return Err(ModeError::Work),
                        r => r.ok(),
                    }
                }
            };
            if value != served.values() {
                bad.push(at);
            }
        }
        Ok((checked, bad))
    }
}
