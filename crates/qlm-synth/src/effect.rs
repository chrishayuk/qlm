//! Effect acquisition: the smallest effect ([`qlm_program::effect::Effect`]) consistent with observed
//! state transitions, with the assignment of each example's participants to roles left latent.
//!
//! **Examples** ([`Transition`]): an event's number (or none), and for each participant, in order of
//! mention, its state before (a count, unknown, or absent); then either every participant's state after,
//! or an answer (a query). Nothing else: no text, no names, no role annotations.
//!
//! **Arity.** The most frequent number of participants (ties: the smallest). Examples with another
//! number are not fitted (their orientation is `None`).
//!
//! **Hypotheses** ([`order`]): per role `Keep`, `Unknown` or `Set(term)`; for a query, one term. Terms
//! are linear terms over the number and the roles, in the documented enumeration policy.
//!
//! **Search.** Updates: the combinations of one hypothesis per role, by total size, then by the
//! hypotheses' positions (lexicographic); all-`Keep` is skipped (it is no effect). The first combination
//! consistent with every fitted example under SOME orientation (an assignment of its participants to
//! the roles, [`order::orientations`]) is the result; each example's orientation is the first under
//! which it fits. Queries: the first term whose answer matches every example under some orientation.
//!
//! **Consistency** is decided by EXECUTING the candidate: each `Set` (and each query) runs as an effect
//! through [`Effect::evaluate_on`] on the example's pre-event snapshot, so a refusal (a value-less input
//! read, a negative count, no number, a value too large for the ALU or the store) is never consistent.
//! For one role under one orientation:
//! - `Keep` fits when the state after equals the state before (absent, unknown or the same count);
//! - `Unknown` fits when the state after is unknown and the state before was not;
//! - `Set` fits when the program's result equals the count after.
//!
//! The fit of each (hypothesis, role) on each (example, orientation) is computed once, on demand, and
//! combined; by the one-snapshot rule an effect's outcome is its roles' outcomes together. The chosen
//! effect is then executed WHOLE on every fitted example with its orientation and must agree (else
//! [`EffectStatus::Disagreed`], never expected).
//!
//! **Bounds**, all the caller's ([`EffectPlan`] and the [`Meter`]): the largest term, the most hypotheses
//! per role and orientations, each program's step allowance, the store and the ALU, and the account:
//! one expansion per combination (or query term) tested, every executed step. A spent account or a
//! cancellation is a status, not an error. The search is deterministic.
//!
//! This reproduces MID-SEM-001's `acquire_effect` (parity: `tests/effect_acquire_parity.rs`).

pub mod json;
pub mod order;

use crate::budget::{Meter, Spent};
use order::Hypothesis;
use qlm_alu::{Alu, AluOp, BigInt, ErrorClass, Limits};
use qlm_program::effect::{self, Effect, Outcome, Update, Written, MAX_ROLES};
use qlm_program::exec::ExecError;
use qlm_program::graph::{Operation, StepBound};
use qlm_program::step::StepError;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

/// A participant's state, as observed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RoleState {
    Absent,
    Unknown,
    Value(BigInt),
}

impl RoleState {
    fn value(&self) -> Option<BigInt> {
        match self {
            RoleState::Value(v) => Some(v.clone()),
            _ => None,
        }
    }
}

/// What an example shows after the event.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Observation {
    /// Every participant's state after, in the order of `before`.
    After(Vec<RoleState>),
    /// A query's answer.
    Answer(BigInt),
}

/// One example (see the module documentation).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Transition {
    pub n: Option<BigInt>,
    /// One per participant, in order of mention.
    pub before: Vec<RoleState>,
    pub observation: Observation,
}

/// The limits of an effect acquisition, beside its [`Meter`]; all supplied by the caller.
#[derive(Clone, Debug)]
pub struct EffectPlan {
    /// The binary ALU operations terms apply, in the policy's operator order.
    pub ops: Vec<AluOp>,
    /// Most applications in a term.
    pub max_size: usize,
    /// Most terms per role (`Keep` and `Unknown` not counted).
    pub max_terms: usize,
    /// Most orientations (assignments of participants to roles).
    pub max_orientations: usize,
    /// Each program's step allowance.
    pub steps: StepBound,
    /// Each program's store, in bits.
    pub store_bits: u64,
    pub limits: Limits,
}

/// Whether the examples are updates or a query.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Update,
    Query,
}

/// How an effect acquisition ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EffectStatus {
    Found,
    /// No hypothesis within the plan fits every example.
    Exhausted,
    Spent(Spent),
    Cancelled,
    /// The combination fits role by role but the whole effect does not (never expected).
    Disagreed,
}

/// The result of an effect acquisition.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EffectAcquisition {
    pub status: EffectStatus,
    pub kind: Kind,
    pub arity: usize,
    pub effect: Option<Effect>,
    /// The chosen hypotheses: one per role, or the query's one `Set`.
    pub hypotheses: Option<Vec<Hypothesis>>,
    /// Per example, the participants bound to roles `0, 1, ...` (`None`: not fitted, or nothing found).
    pub orientations: Vec<Option<Vec<usize>>>,
    /// The examples fitted (those of the chosen arity; 0 when nothing is found).
    pub fitted: usize,
    /// Hypotheses per role (or query terms) enumerated.
    pub candidates: usize,
    /// Combinations (or query terms) tested.
    pub tested: u64,
}

/// Why an effect acquisition is refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EffectError {
    NoExamples,
    /// Some examples answer and some update.
    MixedKinds,
    /// The chosen arity is 0 or above [`MAX_ROLES`].
    Arity(usize),
    /// Example `.0` has an `After` with not one state per participant.
    Shape(usize),
    /// An operation that is not binary.
    Operator(AluOp),
    /// More terms than `max_terms`.
    Terms,
    /// More orientations than `max_orientations`.
    Orientations,
    /// A program could not be built.
    Effect(effect::EffectError),
    /// A program exceeded its own step allowance (not the account): the plan's per-program bounds are
    /// too small for its terms. (A value too large for the ALU's limits, like a full store, means the
    /// candidate does not fit that example: the search goes on.)
    Program(effect::Refusal),
}

/// Whether `e` is the ALU refusing a value too large for its limits (in the program or a call).
fn alu_resource(e: &ExecError) -> bool {
    match e {
        ExecError::Step(StepError::Alu(a)) => a.class() == ErrorClass::Resource,
        ExecError::Call { error, .. } => alu_resource(error),
        _ => false,
    }
}

/// Why the search stopped early.
enum Stop {
    Spent(Spent),
    Cancelled,
    Error(EffectError),
}

/// The search's state: the examples fitted, their orientations, the executable hypotheses and the
/// fits computed so far.
struct Search<'a> {
    examples: Vec<&'a Transition>,
    orientations: Vec<Vec<usize>>,
    alu: Alu,
    store_bits: u64,
    /// Per hypothesis and role (update), or per term (query, role 0): its effect.
    effects: Vec<Vec<Option<Effect>>>,
    /// `fit[(h, r)][e * orientations + o]`.
    fits: HashMap<(usize, usize), Vec<bool>>,
    cancel: Option<&'a AtomicBool>,
}

impl Search<'_> {
    fn cancelled(&self) -> bool {
        self.cancel.is_some_and(|c| c.load(Ordering::Relaxed))
    }

    /// Runs one candidate effect on example `e` under orientation `o`.
    fn run(
        &self,
        eff: &Effect,
        e: usize,
        o: usize,
        meter: &mut Meter,
    ) -> Result<Option<Outcome>, Stop> {
        let ex = self.examples[e];
        let roles: Vec<Option<BigInt>> = (self.orientations[o].iter())
            .map(|&p| ex.before[p].value())
            .collect();
        match eff.evaluate_on(
            ex.n.as_ref(),
            &roles,
            &self.alu,
            self.store_bits,
            &mut meter.work,
        ) {
            Ok(out) => Ok(Some(out)),
            Err(effect::Refusal::Budget(_)) if meter.steps_left() == 0 => {
                Err(Stop::Spent(Spent::Steps))
            }
            // a number too large for the ALU's limits on this example: the candidate does not fit
            // it (as a full store does), and the search goes on
            Err(effect::Refusal::Budget(e)) if alu_resource(&e) => Ok(None),
            Err(r @ effect::Refusal::Budget(_)) => Err(Stop::Error(EffectError::Program(r))),
            Err(_) => Ok(None),
        }
    }

    /// Whether what a role's update wrote agrees with participant `p`'s states in example `e`.
    fn agrees(&self, w: &Written, e: usize, p: usize) -> bool {
        let ex = self.examples[e];
        let Observation::After(after) = &ex.observation else {
            return false;
        };
        let (bef, aft) = (&ex.before[p], &after[p]);
        match w {
            Written::Keep => bef == aft,
            Written::Unknown => *aft == RoleState::Unknown && *bef != RoleState::Unknown,
            Written::Value(v) => *aft == RoleState::Value(v.clone()),
        }
    }

    /// The fit of hypothesis `h` at role `r` (`hyp`) on every (example, orientation), computed once.
    fn fit(
        &mut self,
        h: usize,
        r: usize,
        hyp: &Hypothesis,
        meter: &mut Meter,
    ) -> Result<&[bool], Stop> {
        if !self.fits.contains_key(&(h, r)) {
            if self.cancelled() {
                return Err(Stop::Cancelled);
            }
            let os = self.orientations.len();
            let mut row = vec![false; self.examples.len() * os];
            for e in 0..self.examples.len() {
                for o in 0..os {
                    let p = self.orientations[o][r];
                    row[e * os + o] = match (hyp, &self.effects[h][r]) {
                        (Hypothesis::Keep, _) => self.agrees(&Written::Keep, e, p),
                        (Hypothesis::Unknown, _) => self.agrees(&Written::Unknown, e, p),
                        (Hypothesis::Set(_), Some(eff)) => match self.run(eff, e, o, meter)? {
                            Some(Outcome::Update(w)) => self.agrees(&w[r], e, p),
                            Some(Outcome::Answer(v)) => {
                                self.examples[e].observation == Observation::Answer(v)
                            }
                            None => false,
                        },
                        (Hypothesis::Set(_), None) => unreachable!("every term has an effect"),
                    };
                }
            }
            self.fits.insert((h, r), row);
        }
        Ok(&self.fits[&(h, r)])
    }
}

/// The most frequent count of participants; ties go to the smallest.
fn arity_of(examples: &[Transition]) -> usize {
    let mut counts: Vec<(usize, usize)> = Vec::new();
    for ex in examples {
        match counts.iter_mut().find(|(a, _)| *a == ex.before.len()) {
            Some((_, c)) => *c += 1,
            None => counts.push((ex.before.len(), 1)),
        }
    }
    counts.sort_unstable();
    let best = counts.iter().map(|(_, c)| *c).max().unwrap_or(0);
    counts
        .iter()
        .find(|(_, c)| *c == best)
        .map_or(0, |(a, _)| *a)
}

/// Acquires the effect `examples` show (see the module documentation).
pub fn acquire(
    examples: &[Transition],
    plan: &EffectPlan,
    meter: &mut Meter,
    cancel: Option<&AtomicBool>,
) -> Result<EffectAcquisition, EffectError> {
    let first = examples.first().ok_or(EffectError::NoExamples)?;
    let kind = match first.observation {
        Observation::After(_) => Kind::Update,
        Observation::Answer(_) => Kind::Query,
    };
    for (i, ex) in examples.iter().enumerate() {
        match (&ex.observation, kind) {
            (Observation::After(a), Kind::Update) if a.len() != ex.before.len() => {
                return Err(EffectError::Shape(i))
            }
            (Observation::After(_), Kind::Update) | (Observation::Answer(_), Kind::Query) => {}
            _ => return Err(EffectError::MixedKinds),
        }
    }
    if let Some(op) = plan.ops.iter().find(|o| o.arity() != 2) {
        return Err(EffectError::Operator(*op));
    }
    let arity = arity_of(examples);
    if arity == 0 || arity > MAX_ROLES {
        return Err(EffectError::Arity(arity));
    }
    let orientations =
        order::orientations(arity, plan.max_orientations).ok_or(EffectError::Orientations)?;
    let terms = order::linear_terms(&plan.ops, arity, plan.max_size, plan.max_terms)
        .ok_or(EffectError::Terms)?;
    let fitted: Vec<usize> = (0..examples.len())
        .filter(|&i| examples[i].before.len() == arity)
        .collect();
    let hypotheses = match kind {
        Kind::Update => order::update_hypotheses(&terms),
        Kind::Query => terms.into_iter().map(Hypothesis::Set).collect(),
    };
    let compile = |t: &order::Hypothesis| -> Result<Option<Operation>, EffectError> {
        match t {
            Hypothesis::Set(t) => t
                .compile(arity, plan.steps)
                .map(Some)
                .map_err(EffectError::Effect),
            _ => Ok(None),
        }
    };
    let programs: Vec<Option<Operation>> =
        hypotheses.iter().map(compile).collect::<Result<_, _>>()?;
    let effect_of = |op: &Option<Operation>, r: usize| -> Option<Effect> {
        let op = op.clone()?;
        Some(match kind {
            Kind::Query => Effect {
                arity,
                updates: vec![Update::Keep; arity],
                query: Some(op),
            },
            Kind::Update => {
                let mut updates = vec![Update::Keep; arity];
                updates[r] = Update::Set(op);
                Effect {
                    arity,
                    updates,
                    query: None,
                }
            }
        })
    };
    let roles = if kind == Kind::Query { 1 } else { arity };
    let mut search = Search {
        examples: fitted.iter().map(|&i| &examples[i]).collect(),
        orientations,
        alu: Alu::new(plan.limits),
        store_bits: plan.store_bits,
        effects: (programs.iter())
            .map(|p| (0..roles).map(|r| effect_of(p, r)).collect())
            .collect(),
        fits: HashMap::new(),
        cancel,
    };
    let mut out = EffectAcquisition {
        status: EffectStatus::Exhausted,
        kind,
        arity,
        effect: None,
        hypotheses: None,
        orientations: vec![None; examples.len()],
        fitted: 0,
        candidates: hypotheses.len(),
        tested: 0,
    };
    let found = match find(&mut search, &hypotheses, roles, meter, &mut out.tested) {
        Ok(f) => f,
        Err(Stop::Spent(s)) => {
            out.status = EffectStatus::Spent(s);
            return Ok(out);
        }
        Err(Stop::Cancelled) => {
            out.status = EffectStatus::Cancelled;
            return Ok(out);
        }
        Err(Stop::Error(e)) => return Err(e),
    };
    let Some((combo, chosen)) = found else {
        return Ok(out);
    };
    let picked: Vec<Hypothesis> = combo.iter().map(|&h| hypotheses[h].clone()).collect();
    let effect = match kind {
        Kind::Query => search.effects[combo[0]][0].clone().expect("a query term"),
        Kind::Update => Effect {
            arity,
            updates: (combo.iter())
                .map(|&h| match (&hypotheses[h], &programs[h]) {
                    (Hypothesis::Keep, _) => Update::Keep,
                    (Hypothesis::Unknown, _) => Update::Unknown,
                    (Hypothesis::Set(_), p) => Update::Set(p.clone().expect("a program")),
                })
                .collect(),
            query: None,
        },
    };
    // the whole effect, executed on every fitted example with its orientation
    for (e, &o) in chosen.iter().enumerate() {
        let agrees = match search.run(&effect, e, o, meter) {
            Ok(Some(Outcome::Update(w))) => {
                (w.iter().enumerate()).all(|(r, w)| search.agrees(w, e, search.orientations[o][r]))
            }
            Ok(Some(Outcome::Answer(v))) => {
                search.examples[e].observation == Observation::Answer(v)
            }
            Ok(None) => false,
            Err(Stop::Spent(s)) => {
                out.status = EffectStatus::Spent(s);
                return Ok(out);
            }
            Err(Stop::Error(err)) => return Err(err),
            Err(Stop::Cancelled) => unreachable!("running does not check cancellation"),
        };
        if !agrees {
            out.status = EffectStatus::Disagreed;
            return Ok(out);
        }
    }
    for (e, &o) in chosen.iter().enumerate() {
        out.orientations[fitted[e]] = Some(search.orientations[o].clone());
    }
    out.status = EffectStatus::Found;
    out.fitted = fitted.len();
    out.effect = Some(effect);
    out.hypotheses = Some(picked);
    Ok(out)
}

/// The first consistent combination (one hypothesis per role) in the search order, and per fitted
/// example the first orientation under which it fits.
fn find(
    s: &mut Search<'_>,
    hypotheses: &[Hypothesis],
    roles: usize,
    meter: &mut Meter,
    tested: &mut u64,
) -> Result<Option<(Vec<usize>, Vec<usize>)>, Stop> {
    let sizes: Vec<usize> = hypotheses.iter().map(Hypothesis::size).collect();
    let max_total = sizes.last().copied().unwrap_or(0) * roles;
    let os = s.orientations.len();
    let mut result: Result<Option<(Vec<usize>, Vec<usize>)>, Stop> = Ok(None);
    for total in 0..=max_total {
        order::combinations_of_size(&sizes, roles, total, &mut |combo| {
            if combo.iter().all(|&h| hypotheses[h] == Hypothesis::Keep) {
                return true;
            }
            if s.cancelled() {
                result = Err(Stop::Cancelled);
                return false;
            }
            if let Err(spent) = meter.expand() {
                result = Err(Stop::Spent(spent));
                return false;
            }
            *tested += 1;
            let mut all = vec![true; s.examples.len() * os];
            for (r, &h) in combo.iter().enumerate() {
                match s.fit(h, r, &hypotheses[h], meter) {
                    Ok(f) => all.iter_mut().zip(f).for_each(|(a, b)| *a &= *b),
                    Err(stop) => {
                        result = Err(stop);
                        return false;
                    }
                }
            }
            let chosen: Option<Vec<usize>> = (all.chunks(os))
                .map(|row| row.iter().position(|&b| b))
                .collect();
            match chosen {
                Some(chosen) => {
                    result = Ok(Some((combo.to_vec(), chosen)));
                    false
                }
                None => true,
            }
        });
        if !matches!(result, Ok(None)) {
            return result;
        }
    }
    result
}
