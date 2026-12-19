//! Effects applied to the working graph: an event writes new versions of state, never overwrites.
//!
//! [`apply`] takes an effect (`qlm_program::effect`), the entity nodes bound to its roles (binding is the
//! caller's: role selection is not done here), the event's number and the caller's bounds, and:
//! 1. reads every role's **current** state first, as one pre-event snapshot ([`state`]);
//! 2. evaluates the effect on that snapshot through `qlm_program::exec` (`Effect::evaluate`), so the order of a
//!    multi-role event's updates cannot change its result;
//! 3. opens a region and writes, for an update, an **Event** node (provenance: the effect's id and the
//!    execution mode given; `number` = n; a `role:<i>` edge to each bound entity) and one new state node per
//!    non-`Keep` role (`value`, or marked `unknown`), each with an `after` edge from the Event and a
//!    `version_of` edge to the state it supersedes; for a query, a **Result** node with the answer's `value`
//!    and a `derived_from` edge to every role's current state node (a query writes no state).
//!    With [`EffectNumber::Node`], the Event or Result has one additional `derived_from`
//!    edge to the bound number. The region must have room for that edge.
//! 4. commits the region, or discards it and returns a [`Refusal`].
//!
//! Undefined is exactly the research reference's `apply_effect` returning `None`: a program reads a role
//! whose state is absent or unknown, or a result is negative. A refusal changes nothing: the region is
//! discarded, and every check that can be made before writing is made first. Every bound is the caller's:
//! the region's state budgets, the versions an entity may have, the programs' ALU limits, store size and
//! aggregate work.

pub mod state;

pub use state::{
    current_node, current_state, is_state_node, observe, versions, EffectTypes, State,
};

use crate::labelled::provenance;
use crate::quantity::graph::write_result;
use qlm_alu::{Alu, BigInt, Value};
use qlm_program::capability::Id;
use qlm_program::effect::{self, Effect, EffectError, Outcome, Written};
use qlm_program::exec::{ExecError, Work};
use qlm_program::modes::Mode as Execution;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Graph, ModelRef, NodeKind, Provenance, StateBudgets, StateError};

/// An effect offered for application: its content id (computed once) and the execution mode its values are
/// labelled with (`Acquired` for an acquired effect, `Supplied` for a given one).
///
/// The fields are public, so [`apply`] checks them again: the id must be the effect's own content id, and the
/// mode `Acquired` or `Supplied`. `Verified` and `UnverifiedNative` label a primitive standing in for a program;
/// an effect is always run as its own programs, so they have no meaning here.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EffectCapability {
    pub id: Id,
    pub effect: Effect,
    pub mode: Execution,
}

impl EffectCapability {
    /// The effect with its content id, labelled `mode` (refused: a malformed effect, or a mode other than
    /// `Acquired` or `Supplied`).
    pub fn new(effect: Effect, mode: Execution) -> Result<EffectCapability, Refusal> {
        check_mode(mode)?;
        Ok(EffectCapability {
            id: effect.id().map_err(malformed)?,
            effect,
            mode,
        })
    }

    /// Checks that the id is the effect's content id and the mode one an effect can have.
    pub fn check(&self) -> Result<(), Refusal> {
        check_mode(self.mode)?;
        if self.effect.id().map_err(malformed)? != self.id {
            return Err(Refusal::Identity);
        }
        Ok(())
    }
}

fn check_mode(mode: Execution) -> Result<(), Refusal> {
    match mode {
        Execution::Acquired | Execution::Supplied => Ok(()),
        m => Err(Refusal::Mode(m)),
    }
}

fn malformed(e: EffectError) -> Refusal {
    Refusal::Effect(effect::Refusal::Malformed(e))
}

/// The caller's bounds for one application.
#[derive(Clone, Copy, Debug)]
pub struct Bounds<'a> {
    /// The region the event is written in (its nodes and each node's edges).
    pub region: StateBudgets,
    /// The most state versions one entity may have; exceeding it is a refusal, never pruning.
    pub max_versions: usize,
    pub alu: &'a Alu,
    /// The store size of each program run, in bits.
    pub store_bits: u64,
    /// Steps of all the event's programs together.
    pub work: u64,
}

/// Proposal and direct application use the same eligibility and conversion.
pub(crate) fn number_of(g: &Graph, t: &EffectTypes, node: NodeId) -> Result<i64, Refusal> {
    if !matches!(g.kind(node), Some(NodeKind::Quantity | NodeKind::Result)) {
        return Err(Refusal::Bindings("the number is not a quantity or result"));
    }
    if crate::cycle::is_rejected(g, node) {
        return Err(Refusal::Bindings("the number was rejected"));
    }
    let Some(Value::Int(v)) = g.attr(node, t.value) else {
        return Err(Refusal::NotInteger { role: None });
    };
    i64::try_from(v).map_err(|_| Refusal::Range { role: None })
}

/// What a committed application wrote (ids after the commit).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Applied {
    /// The Event node, and per role the new state node (`None` for `Keep`).
    Event {
        event: NodeId,
        states: Vec<Option<NodeId>>,
    },
    /// The query's Result node and its answer.
    Answer { result: NodeId, value: i64 },
}

/// Why an application wrote nothing.
#[derive(Clone, Debug, PartialEq)]
pub enum Refusal {
    /// The bindings do not fit: not one distinct entity node per role.
    Bindings(&'static str),
    /// Undefined: a program read role `role`, whose state was `read` (absent or unknown).
    Unread { role: usize, read: State },
    /// Undefined: a negative count (`role`), or a negative answer (`None`).
    Negative { role: Option<usize> },
    /// A value that is not an integer.
    NotInteger { role: Option<usize> },
    /// An integer beyond the effect state's 64 bits: a range bound, not undefined (a cut, not an evaluation).
    Range { role: Option<usize> },
    /// An entity would exceed `max_versions`.
    Versions { role: usize },
    /// A program bound was reached (work, a call's allowance, the ALU's limits).
    Budget(ExecError),
    /// The effect is malformed, or a program failed otherwise.
    Effect(effect::Refusal),
    /// The graph refused a read or a write (a state budget, a malformed chain).
    State(StateError),
    /// The write contract refused a write list (nothing of it was written).
    Write(crate::cycle::WriteRefusal),
    /// An execution mode an effect cannot be labelled with (`Verified`, `UnverifiedNative`).
    Mode(Execution),
    /// A capability whose id is not its effect's content id.
    Identity,
}

/// Where the number supplied to an effect comes from. A graph binding
/// carries no copy of the value: the executor reads it on the graph and
/// records that exact operand on the Event or Result it commits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EffectNumber {
    Literal(i64),
    Node(NodeId),
    Absent,
}

impl From<i64> for EffectNumber {
    fn from(n: i64) -> Self {
        Self::Literal(n)
    }
}

impl From<Option<i64>> for EffectNumber {
    fn from(n: Option<i64>) -> Self {
        n.map_or(Self::Absent, Self::Literal)
    }
}

/// Applies `cap` to the entities `bindings` (one per role, in role order) with number `n` (see the module
/// documentation).
pub fn apply(
    g: &mut Graph,
    t: &EffectTypes,
    cap: &EffectCapability,
    bindings: &[NodeId],
    n: impl Into<EffectNumber>,
    bounds: Bounds<'_>,
) -> Result<Applied, Refusal> {
    cap.check()?;
    check_bindings(g, t, &cap.effect, bindings)?;
    let mut previous = Vec::with_capacity(bindings.len());
    for &b in bindings {
        previous.push(current_node(g, t, b).map_err(Refusal::State)?);
    }
    apply_versions_counted(g, t, cap, bindings, &previous, n, bounds, &mut 0)
}

/// [`apply`] reading, for each role, the state version `previous[i]` (a state node of `bindings[i]`, or `None`
/// for no state) instead of the entity's current one, so a caller that keeps several hypothetical histories
/// (the cycle's derivations, `crate::cycle`) reads and extends its own. The new state node supersedes
/// `previous[i]`; `max_versions` bounds the length of that version's chain. `n` may be absent (a program that
/// reads it is then refused, [`qlm_program::effect::Refusal::NoNumber`], and the Event carries no `number`).
/// Also returns the steps the effect's programs used. [`apply`] is this with the current versions.
pub fn apply_versions(
    g: &mut Graph,
    t: &EffectTypes,
    cap: &EffectCapability,
    bindings: &[NodeId],
    previous: &[Option<NodeId>],
    n: Option<i64>,
    bounds: Bounds<'_>,
) -> Result<(Applied, u64), Refusal> {
    let mut used = 0;
    apply_versions_counted(g, t, cap, bindings, previous, n, bounds, &mut used).map(|a| (a, used))
}

/// [`apply_versions`], setting `used` to the steps the programs used whether or not the application is refused
/// (a caller charging work counts a refused evaluation too).
#[allow(clippy::too_many_arguments)]
pub fn apply_versions_counted(
    g: &mut Graph,
    t: &EffectTypes,
    cap: &EffectCapability,
    bindings: &[NodeId],
    previous: &[Option<NodeId>],
    n: impl Into<EffectNumber>,
    bounds: Bounds<'_>,
    used: &mut u64,
) -> Result<Applied, Refusal> {
    *used = 0;
    cap.check()?;
    let e = &cap.effect;
    check_bindings(g, t, e, bindings)?;
    if previous.len() != bindings.len() {
        return Err(Refusal::Bindings("not one version per role"));
    }
    // 1. one pre-event snapshot, at the versions given
    let mut nodes = Vec::with_capacity(e.arity);
    let mut snapshot = Vec::with_capacity(e.arity);
    let mut history = Vec::with_capacity(e.arity);
    for (&b, &s) in bindings.iter().zip(previous) {
        let st = match s {
            None => State::Absent,
            Some(s) => {
                if !state::is_state_of(g, t, s, b) {
                    return Err(Refusal::State(StateError::Malformed(
                        "a version that is not a state of its entity",
                    )));
                }
                state::state_of_node(g, t, s).map_err(Refusal::State)?
            }
        };
        nodes.push(s);
        snapshot.push(st);
        history.push(state::chain_len(g, t, b, s).map_err(Refusal::State)?);
    }
    let (n, source) = match n.into() {
        EffectNumber::Absent => (None, None),
        EffectNumber::Literal(v) => (Some(v), None),
        EffectNumber::Node(node) => (Some(number_of(g, t, node)?), Some(node)),
    };
    // 2. evaluate on it
    let values: Vec<Option<BigInt>> = (snapshot.iter())
        .map(|s| match s {
            State::Value(v) => Some(BigInt::from(*v)),
            _ => None,
        })
        .collect();
    let mut work = Work::new(bounds.work);
    let number = n.map(BigInt::from);
    let outcome = e.evaluate_on(
        number.as_ref(),
        &values,
        bounds.alu,
        bounds.store_bits,
        &mut work,
    );
    *used = work.used;
    let outcome = outcome.map_err(|r| refusal(r, &snapshot))?;
    let prov = Provenance {
        mode: provenance(cap.mode),
        by: Some(ModelRef(cap.id.bytes())),
        op: "effect".to_string(),
    };
    match outcome {
        Outcome::Answer(v) => {
            let value = i64::try_from(v).map_err(|_| Refusal::Range { role: None })?;
            let read: Vec<NodeId> = nodes.iter().flatten().copied().chain(source).collect();
            in_region(g, bounds.region, |g| {
                let v = Value::Int(BigInt::from(value));
                let r = write_result(g, (t.value, t.derived_from), v, &read, prov)
                    .map_err(Refusal::Write)?;
                Ok((r, vec![]))
            })
            .map(|(result, _)| Applied::Answer { result, value })
        }
        Outcome::Update(written) => {
            // checked before writing: values in range, every entity's history within its bound
            let mut new = Vec::with_capacity(e.arity);
            for (i, w) in written.into_iter().enumerate() {
                new.push(match w {
                    Written::Keep => None,
                    Written::Unknown => Some(State::Unknown),
                    Written::Value(v) => Some(State::Value(
                        i64::try_from(v).map_err(|_| Refusal::Range { role: Some(i) })?,
                    )),
                });
                if new[i].is_some() && history[i] >= bounds.max_versions {
                    return Err(Refusal::Versions { role: i });
                }
            }
            in_region(g, bounds.region, |g| {
                let ev = g.add_node(NodeKind::Event, prov.clone())?;
                if let Some(n) = n {
                    g.set_attr(ev, t.number, Value::Int(BigInt::from(n)))?;
                }
                if let Some(src) = source {
                    g.add_edge(ev, t.derived_from, src, 1.0)?;
                }
                for (i, &b) in bindings.iter().enumerate() {
                    g.add_edge(ev, t.roles[i], b, 1.0)?;
                }
                let mut states = Vec::with_capacity(new.len());
                for (i, s) in new.iter().enumerate() {
                    states.push(match s {
                        None => None,
                        Some(s) => {
                            let at = (nodes[i], history[i] + 1);
                            let w = state::write_state(g, t, bindings[i], *s, at, prov.clone())?;
                            g.add_edge(ev, t.after, w, 1.0)?;
                            Some(w)
                        }
                    });
                }
                Ok((ev, states))
            })
            .map(|(event, states)| Applied::Event { event, states })
        }
    }
}

/// One distinct entity node per role.
fn check_bindings(
    g: &Graph,
    t: &EffectTypes,
    e: &Effect,
    bindings: &[NodeId],
) -> Result<(), Refusal> {
    if bindings.len() != e.arity {
        return Err(Refusal::Bindings("not one binding per role"));
    }
    if e.arity > t.roles.len() {
        return Err(Refusal::Bindings(
            "more roles than the interned role relations",
        ));
    }
    if (1..bindings.len()).any(|i| bindings[..i].contains(&bindings[i])) {
        return Err(Refusal::Bindings("one entity bound to two roles"));
    }
    if bindings
        .iter()
        .any(|&b| g.kind(b) != Some(NodeKind::Entity))
    {
        return Err(Refusal::Bindings("a binding that is not an entity node"));
    }
    Ok(())
}

/// Runs `write` in a new region and commits what it returns (reached from the first node), or discards the
/// region on any refusal; ids are translated to their committed values.
fn in_region(
    g: &mut Graph,
    budgets: StateBudgets,
    write: impl FnOnce(&mut Graph) -> Result<(NodeId, Vec<Option<NodeId>>), Refusal>,
) -> Result<(NodeId, Vec<Option<NodeId>>), Refusal> {
    let region = g.open_region(budgets).map_err(Refusal::State)?;
    match write(g) {
        Ok((root, others)) => match g.commit_region(&region, &[root]) {
            Ok(remap) => {
                let get = |n: NodeId| remap.get(n).expect("the root reaches every written node");
                Ok((get(root), others.into_iter().map(|o| o.map(get)).collect()))
            }
            Err(err) => {
                g.discard_region(&region).map_err(Refusal::State)?;
                Err(Refusal::State(err))
            }
        },
        Err(err) => {
            g.discard_region(&region).map_err(Refusal::State)?;
            Err(err)
        }
    }
}

impl From<StateError> for Refusal {
    fn from(e: StateError) -> Self {
        Refusal::State(e)
    }
}

/// An evaluation refusal, with the snapshot's state for an unread role.
fn refusal(r: effect::Refusal, snapshot: &[State]) -> Refusal {
    match r {
        effect::Refusal::Unread { role } => Refusal::Unread {
            role,
            read: snapshot.get(role).copied().unwrap_or(State::Absent),
        },
        effect::Refusal::Negative { role } => Refusal::Negative { role },
        effect::Refusal::NotInteger { role } => Refusal::NotInteger { role },
        effect::Refusal::Budget(e) => Refusal::Budget(e),
        other => Refusal::Effect(other),
    }
}
