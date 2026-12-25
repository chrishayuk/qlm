//! **Distribution steps in a composed session.** Where the composition's order (model data) places a sequence of
//! distribution steps ([`crate::cycle::DistributionSteps`]), the session writes the position as a node of the
//! document's working graph (the block's state as dense rows, and the distribution so far as the sequence's
//! first row), runs the sequence on the cycle driver, reads the last row back, and discards the region: nothing
//! of a position's prediction outlives it.
//!
//! **The order is one list** ([`Entry`] in a composition's data, [`PlacedStep`]s in a session): the stages
//! below the open vocabulary, the open vocabulary, the computation reads, and the steps on the complete
//! distribution, each a step of the cycle, in the order they are applied. A step that reads the position's rows
//! says so ([`PlacedStep::rows`]); consecutive such steps run as one sequence of the cycle. A step that reads an
//! earlier distribution of the position names the step that made it ([`PlacedStep::reads`]).

use crate::cycle::{
    run_cycle, CycleConfig, CycleTypes, DenseBounds, DistributionStep, DistributionSteps,
    EffectBounds, InvokeBounds, Kind, Operator, Partial, Status, StepBounds, Verdict,
};
use crate::invoke::Bindings;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Graph, Mode, NodeKind, Provenance, StateBudgets};
use std::sync::Arc;

/// The name of the base model's distribution, for a step that reads it ([`PlacedStep::reads`]).
pub const BASE: &str = "prediction/base";

/// One entry of a composition's order (model data): a stage of its configuration (by index, in the
/// configuration's order), a distribution step, or the place of the open vocabulary and the reads above it.
/// What follows [`Entry::OpenVocabulary`] applies to the complete distribution, at a word start only.
#[derive(Clone, Debug)]
pub enum Entry {
    Stage(usize),
    Step(PlacedStep),
    OpenVocabulary,
}

/// The stages in their configured order with no step among them: the order of a composition that lists none.
pub fn stages_only(stages: usize) -> Vec<Entry> {
    (0..stages).map(Entry::Stage).collect()
}

/// The order of a composition with `stages` stages and `steps`, each standing after that many stages (`None`:
/// on the complete distribution, above the open vocabulary). Steps at the same place keep the order given.
pub fn order_of(
    stages: usize,
    steps: impl IntoIterator<Item = (Option<usize>, PlacedStep)>,
) -> Result<Vec<Entry>, String> {
    let mut at: Vec<Vec<PlacedStep>> = vec![Vec::new(); stages + 2];
    for (after, step) in steps {
        match after {
            Some(n) if n > stages => {
                return Err(format!(
                    "step '{}' stands after {n} stages, the composition has {stages}",
                    step.name
                ))
            }
            Some(n) => at[n].push(step),
            None => at[stages + 1].push(step),
        }
    }
    let complete = at.pop().expect("sized above");
    let mut order = Vec::new();
    for (i, here) in at.into_iter().enumerate() {
        if i > 0 {
            order.push(Entry::Stage(i - 1));
        }
        order.extend(here.into_iter().map(Entry::Step));
    }
    if !complete.is_empty() {
        order.push(Entry::OpenVocabulary);
        order.extend(complete.into_iter().map(Entry::Step));
    }
    Ok(order)
}

/// The steps of an order, in order.
pub fn steps_of(order: &[Entry]) -> impl Iterator<Item = &PlacedStep> {
    order.iter().filter_map(|e| match e {
        Entry::Step(s) => Some(s),
        _ => None,
    })
}

/// Checks an order of a composition with `stages` stages: every stage once, in the configuration's order; the
/// open vocabulary's place at most once, after them.
pub fn check_order(order: &[Entry], stages: usize) -> Result<(), String> {
    let (mut next, mut open) = (0, false);
    for e in order {
        match e {
            Entry::Stage(_) if open => {
                return Err("the order lists a stage after the open vocabulary's place".into())
            }
            Entry::Stage(i) if *i == next => next += 1,
            Entry::Stage(i) => {
                return Err(format!(
                    "the order lists stage {i} where stage {next} stands"
                ))
            }
            Entry::OpenVocabulary if open => {
                return Err("the order lists the open vocabulary's place twice".into())
            }
            Entry::OpenVocabulary => open = true,
            Entry::Step(_) => {}
        }
    }
    match next == stages {
        true => Ok(()),
        false => Err(format!(
            "the order lists {next} of the composition's {stages} stages"
        )),
    }
}

/// One distribution step of a session's order.
#[derive(Clone, Debug)]
pub struct PlacedStep {
    /// Whether it reads the position's rows: the block's state rows and the distributions kept for it. Such
    /// steps that follow one another run as one sequence. A step that reads the graph alone says false.
    pub rows: bool,
    /// Earlier distributions of the same position it also reads: (the `to` of the step that made it, or
    /// [`BASE`]; the dense row name it reads it under). The session keeps them for the position.
    pub reads: Vec<(String, String)>,
    pub name: String,
    /// The dense types it reads and writes.
    pub from: String,
    pub to: String,
    pub op: StepOperator,
}

/// What a step's read phase needs from its session: the derivation policy (the session's, a caller's choice; None: the
/// session has none, and a read that needs one makes nothing), whether every frame's derivations run whatever the
/// gate's weight, and how many reads the phase made (it adds to `made`).
pub struct StepReads<'a> {
    pub policy: Option<&'a mut dyn super::numeric::ReadPolicy>,
    pub every: bool,
    pub made: usize,
    /// What the reads wrote through [`crate::cycle::apply_writes`], in order.
    pub written: crate::cycle::AppliedWrites,
}

/// The read phase of the steps in `range` (address, select, write: a step that reads a word start makes its read on
/// the graph, once per word start), before any of them transforms the distribution. The one place a step's read is
/// made: a session's distribution (through [`run`]) and its push both come here. True when it wrote to the graph.
pub fn make_reads(
    g: &mut Graph,
    order: &[PlacedStep],
    range: std::ops::Range<usize>,
    reads: &mut StepReads<'_>,
) -> Result<bool, String> {
    if let Some((i, s)) = (order.iter().enumerate())
        .find(|(i, s)| !range.contains(i) && s.op.operator().reads_word_start())
    {
        return Err(PlacementError::ReadOutsideReadPlace {
            step: s.name.clone(),
            at: i,
        }
        .to_string());
    }
    let before = g.dense_values();
    for s in &order[range] {
        reads.made += usize::from(s.op.operator().read(g, reads)?);
    }
    Ok(g.dense_values() != before)
}

/// A step placed where the session cannot run what it declares.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlacementError {
    /// A step with a word-start read phase ([`crate::cycle::Operator::reads_word_start`]) stands outside the place
    /// whose reads the session makes (above the open vocabulary, below the steps on the complete distribution).
    ReadOutsideReadPlace { step: String, at: usize },
    /// The steps with a read phase are not one run of the order.
    ReadsNotContiguous { first: usize, gap: usize },
}

impl std::fmt::Display for PlacementError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PlacementError::ReadOutsideReadPlace { step, at } => write!(
                f,
                "step '{step}' (at {at}) has a word-start read: only a step above the open vocabulary and below \
                 the complete distribution can"
            ),
            PlacementError::ReadsNotContiguous { first, gap } => write!(
                f,
                "the steps with a word-start read run from {first} with a step without one at {gap}"
            ),
        }
    }
}

impl std::error::Error for PlacementError {}

/// The steps of `order` with a word-start read phase: one run of it (refused otherwise); empty where none has one.
pub fn read_place(order: &[PlacedStep]) -> Result<std::ops::Range<usize>, PlacementError> {
    let reads = |i: &usize| order[*i].op.operator().reads_word_start();
    let Some(first) = (0..order.len()).find(reads) else {
        return Ok(0..0);
    };
    let end = (first..order.len())
        .find(|i| !reads(i))
        .unwrap_or(order.len());
    match (end..order.len()).find(reads) {
        Some(_) => Err(PlacementError::ReadsNotContiguous { first, gap: end }),
        None => Ok(first..end),
    }
}

/// Refuses steps with a word-start read in `steps` (placed where the session makes no reads: below the open
/// vocabulary, or on the complete distribution), naming the first with its place in the order (`offset` + its index).
pub fn refuse_reads(steps: &[PlacedStep], offset: usize) -> Result<(), PlacementError> {
    match (steps.iter().enumerate()).find(|(_, s)| s.op.operator().reads_word_start()) {
        Some((i, s)) => Err(PlacementError::ReadOutsideReadPlace {
            step: s.name.clone(),
            at: offset + i,
        }),
        None => Ok(()),
    }
}

/// The operator of a placed step: model data, shared by the sessions.
#[derive(Clone)]
pub enum StepOperator {
    Occurrences(Arc<crate::occurrence::Form>),
    Clauses(Arc<crate::clause_read::ClauseRead>),
    Selected(Arc<crate::selected_read::SelectedRead>),
    EvidenceRead(Arc<crate::evidence_read::EvidenceRead>),
    CopyRead(Arc<crate::copy_read::CopyRead>),
    ExactMix(Arc<crate::exact::ExactMixStep>),
    MaskEvidence(Arc<super::MaskEvidence>),
    Slots(Arc<super::SlotStep>),
    Spell(Arc<super::SpellStep>),
    Numeric(Arc<super::NumericStep>),
    /// A call in a checked, checkpoint-bound graph of program uses.
    Invocation(Arc<crate::invoke::scoped::Bound>),
    /// Any other operator of the cycle (the order is open to operators the engine does not name).
    Other(Arc<dyn Operator + Send + Sync>),
}

impl std::fmt::Debug for StepOperator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "StepOperator({})", self.kind())
    }
}

impl StepOperator {
    /// The operator's kind, as a composition's configuration names it.
    pub fn kind(&self) -> &'static str {
        match self {
            StepOperator::EvidenceRead(_) => "evidence_read",
            StepOperator::CopyRead(_) => "copy_read",
            StepOperator::ExactMix(_) => "exact_log_linear",
            StepOperator::MaskEvidence(_) => "mask_evidence",
            StepOperator::Slots(_) => "slots",
            StepOperator::Spell(_) => "spell",
            StepOperator::Numeric(_) => "numeric_read",
            StepOperator::Occurrences(_) => crate::occurrence::NAME,
            StepOperator::Clauses(_) => crate::clause_read::NAME,
            StepOperator::Selected(_) => crate::selected_read::NAME,
            StepOperator::Invocation(_) => "graph_call",
            StepOperator::Other(_) => "operator",
        }
    }
    /// What the operator writes on the graph, by type name: all derived state ([`Operator::derived_types`]).
    pub fn derived_types(&self) -> Vec<String> {
        let op = self.operator();
        let mut names = op.derived_types();
        if op.occurrences().is_some() {
            names.extend(qlm_wgraph::occurrence::FIELDS.map(String::from));
        }
        names
    }

    /// The step's operator: what the cycle runs, through one lifecycle for every kind.
    pub fn operator(&self) -> &dyn Operator {
        match self {
            StepOperator::EvidenceRead(r) => &**r,
            StepOperator::CopyRead(r) => &**r,
            StepOperator::ExactMix(r) => &**r,
            StepOperator::MaskEvidence(r) => &**r,
            StepOperator::Slots(r) => &**r,
            StepOperator::Spell(r) => &**r,
            StepOperator::Numeric(r) => &**r,
            StepOperator::Occurrences(r) => r.operator(),
            StepOperator::Clauses(r) => &**r,
            StepOperator::Selected(r) => &**r,
            StepOperator::Invocation(r) => &**r,
            StepOperator::Other(r) => &**r,
        }
    }
}

fn chain(steps: &[PlacedStep]) -> Vec<DistributionStep<'_>> {
    (steps.iter())
        .map(|s| DistributionStep {
            name: &s.name,
            from: &s.from,
            to: &s.to,
            op: s.op.operator(),
        })
        .collect()
}

/// The end of the unit that starts at `i`: a step that reads the graph alone is a unit; steps that read the
/// position's rows and follow one another are one.
fn unit(order: &[PlacedStep], i: usize, end: usize) -> usize {
    match order[i].rows {
        false => i + 1,
        true => (i..end).find(|&j| !order[j].rows).unwrap_or(end),
    }
}

/// Checks a session's order: every sequence of row-reading steps is a chain, and a distribution a step reads
/// by name is the base's or made by a unit before it. `bounds` are where the order is cut (a sequence does not
/// run across the open vocabulary's place).
pub fn check(order: &[PlacedStep], bounds: &[usize]) -> Result<(), String> {
    use crate::sections::steps::check_inputs;
    use std::collections::BTreeMap;
    let mut made = BTreeMap::from([(BASE, 1usize)]);
    let aliases = crate::sections::steps::bindings(
        order
            .iter()
            .map(|s| (s.from.as_str(), s.to.as_str(), s.reads.as_slice())),
        |i, producer, alias| {
            // The chain input must be the same distribution kept for a
            // later unit. A placement boundary may change the domain.
            if !order[i].rows || bounds.contains(&i) {
                return false;
            }
            let made = if i == 0 {
                BASE
            } else {
                if order[i - 1].rows {
                    return false;
                }
                order[i - 1].to.as_str()
            };
            let end = bounds
                .iter()
                .copied()
                .find(|&b| b > i)
                .unwrap_or(order.len())
                .min(order.len());
            made == producer
                && !order[i..unit(order, i, end)]
                    .iter()
                    .any(|s| s.reads.iter().any(|(_, name)| name == alias))
        },
    )?;
    for s in order {
        if !s.rows && !s.reads.is_empty() {
            return Err(format!("step {:?} cannot read position rows", s.name));
        }
        match &s.op {
            StepOperator::CopyRead(r) => {
                check_inputs(&s.name, &s.reads, r.params().position_inputs())?
            }
            StepOperator::EvidenceRead(r) => {
                check_inputs(&s.name, &s.reads, r.params().position_inputs())?
            }
            _ => {}
        }
    }
    let mut i = 0;
    while i < order.len() {
        let cut = (bounds.iter().copied())
            .find(|&b| b > i)
            .unwrap_or(order.len());
        let j = unit(order, i, cut.min(order.len()));
        for s in &order[i..j] {
            if let Some(r) = s.reads.iter().find(|r| !made.contains_key(r.0.as_str())) {
                return Err(format!(
                    "step '{}' reads the distribution {} as {}: no step before it makes it",
                    s.name, r.0, r.1
                ));
            }
        }
        DistributionSteps::new(&chain(&order[i..j]))
            .check()
            .map_err(|e| e.to_string())?; // DB-2: this caller's own error is a String
        let output = order[j - 1].to.as_str();
        let count = made.entry(output).or_default();
        *count += 1;
        if *count > 1 && aliases.values().any(|&s| s == output) {
            return Err(format!("multiple producers for retained row {output:?}"));
        }
        i = j;
    }
    Ok(())
}

/// What the steps of a session have cost so far. `work` is logical (multiply-adds, as the cycle charged it).
/// The two physical figures are **declared bounds, not measurements**: the sum of the nodes the operators said
/// they would at most traverse, and the largest number of temporary values one said it would at most hold. Each
/// application's own count is checked against its bound inside the step ([`crate::cycle::Output::counted`]) and
/// a count above the bound refuses the step, so these are upper limits on what was counted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StepCosts {
    pub applications: u64,
    pub work: u64,
    pub nodes_read_bound: u64,
    pub held_bound_peak: u64,
}

impl StepCosts {
    /// Admission for a distribution operator, whether reading a row or
    /// settling a word. Limits are per operator. Only committed costs
    /// accumulate across requests.
    pub(super) fn admit(
        &mut self,
        g: &Graph,
        name: &str,
        op: &dyn Operator,
        limits: StepLimits,
    ) -> Result<(), String> {
        let p = op.physical(g);
        if self.reserve(limits, p) {
            return Ok(());
        }
        Err(format!(
            "step '{name}' would read {} nodes and hold {} values; the session allows {} and {}",
            p.nodes_read, p.held, limits.max_nodes_read, limits.max_held
        ))
    }

    /// An edit can span multiple effects. The session gives us its
    /// absolute read ceiling. Held scratch is a peak across effects.
    pub(crate) fn reserve_within(
        &mut self,
        mut ceiling: StepLimits,
        p: crate::cycle::Physical,
    ) -> bool {
        let Some(left) = ceiling.max_nodes_read.checked_sub(self.nodes_read_bound) else {
            return false;
        };
        ceiling.max_nodes_read = left;
        self.reserve(ceiling, p)
    }

    /// Reserve physical capacity before an application. A refused reservation
    /// charges nothing. Logical work is accounted when it actually runs.
    pub(crate) fn reserve(&mut self, limits: StepLimits, p: crate::cycle::Physical) -> bool {
        if p.nodes_read > limits.max_nodes_read || p.held > limits.max_held {
            return false;
        }
        let Some(total) = self.nodes_read_bound.checked_add(p.nodes_read) else {
            return false;
        };
        self.nodes_read_bound = total;
        self.held_bound_peak = self.held_bound_peak.max(p.held);
        true
    }
}

/// The coefficients from which a composed session sets each application's physical limits
/// ([`StepLimits`]): nodes read per document token, and values held per token, per value of the position's
/// rows and per value of the distribution's width. A caller's budget, never a hidden constant: a session
/// starts at the allowance its placed reads need ([`needed`]), reports it ([`super::ComposedSession::allowance`])
/// and takes another ([`super::ComposedSession::with_allowance`]). A larger allowance admits longer documents; it changes no
/// value computed for a document the smaller one admits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepAllowance {
    /// Nodes read per token by the steps at a word start (every Token, a slot read's Entity nodes).
    pub nodes_per_token: u64,
    /// Nodes read per token by the steps inside a spelled word and the numeric read.
    pub nodes_per_token_in_word: u64,
    /// Values held per document token.
    pub held_per_token: u64,
    /// Values held per value of the position's rows (and the distributions steps keep by name).
    pub held_per_row_value: u64,
    /// Values held per value of the distribution's width.
    pub held_per_width: u64,
}

impl StepAllowance {
    /// The allowance every composed session had before it was a caller's choice (14 Dec 2026): 3 nodes per token
    /// at a word start (2 inside a word), and 8 values per token, 4 per row value and 8 per width value held.
    pub const STANDARD: StepAllowance = StepAllowance {
        nodes_per_token: 3,
        nodes_per_token_in_word: 2,
        held_per_token: 8,
        held_per_row_value: 4,
        held_per_width: 8,
    };
}

impl StepAllowance {
    /// Each coefficient the larger of the two.
    pub fn max(self, other: StepAllowance) -> StepAllowance {
        StepAllowance {
            nodes_per_token: self.nodes_per_token.max(other.nodes_per_token),
            nodes_per_token_in_word: self
                .nodes_per_token_in_word
                .max(other.nodes_per_token_in_word),
            held_per_token: self.held_per_token.max(other.held_per_token),
            held_per_row_value: self.held_per_row_value.max(other.held_per_row_value),
            held_per_width: self.held_per_width.max(other.held_per_width),
        }
    }
}

/// Combine the placed operators with a candidate whose output is excluded from the parent row.
pub(super) fn needed(order: &[PlacedStep], candidate: Option<&dyn Operator>) -> StepAllowance {
    let mut total = StepAllowance::STANDARD;
    let mut growth = 0;
    for op in order.iter().map(|s| s.op.operator()).chain(candidate) {
        let (read, added) = op.requirements();
        total = total.max(read);
        growth += added;
    }
    total.nodes_per_token += growth;
    total
}

/// The physical limits of one application: set by the session from its document's token budget and width.
#[derive(Clone, Copy, Debug)]
pub struct StepLimits {
    pub max_nodes_read: u64,
    pub max_held: u64,
}

/// Whether origin `origin` can be pushed: every step's operator must accept it.
pub fn accepts(steps: &[PlacedStep], origin: Option<Mode>) -> Result<(), String> {
    (steps.iter().filter(|s| s.rows)).try_for_each(|s| s.op.operator().accepts(origin))
}

/// The cycle's bounds for a chain over rows of `width`: exactly its steps, one application each, the work its
/// operators declare, and one new node with one row per step.
fn bounds(chain: &[DistributionStep<'_>], width: usize) -> CycleConfig {
    let region = StateBudgets {
        max_nodes: 1,
        max_edges: 1,
        max_dense_values: width,
    };
    let mut expansions = [0; 3];
    let mut work = [0; 3];
    expansions[Kind::Dense.index()] = chain.len() as u64;
    work[Kind::Dense.index()] = chain
        .iter()
        .map(|s| s.op.work())
        .fold(0u64, u64::saturating_add);
    CycleConfig {
        search: crate::cycle::Search::PROPOSAL,
        max_steps: chain.len(),
        beam: 1,
        max_branches: 1,
        max_rejected_nodes: 0,
        max_expansions: expansions,
        max_work: work,
        kind_log_prior: [0.0; 3],
        step: StepBounds {
            region,
            invoke: InvokeBounds {
                top_caps: 0,
                max_operands: 0,
                max_bindings: 0,
                bindings: Bindings::Distinct,
            },
            effect: EffectBounds {
                top_effects: 0,
                max_bindings: 0,
                max_versions: 0,
                store_bits: 0,
                work: 0,
                region,
            },
            dense: DenseBounds {
                top_maps: 1,
                max_operands: 1,
            },
        },
    }
}

/// The distributions of a position that a later step reads by name, as they stood when they were made.
pub type Kept = Vec<(String, Arc<[f64]>)>;

/// Keeps `lp` under each name a step of `order` reads distribution `made` by.
pub fn keep(order: &[PlacedStep], kept: &mut Kept, made: &str, lp: &[f64]) {
    // One retained payload for this producer. Two equal rows made by
    // different producers still have distinct allocations and witnesses.
    let mut shared = None;
    for r in order.iter().flat_map(|s| &s.reads) {
        if r.0 == made && !kept.iter().any(|k| k.0 == r.1) {
            kept.push((
                r.1.clone(),
                Arc::clone(shared.get_or_insert_with(|| Arc::from(lp))),
            ));
        }
    }
}

/// Invoked before the temporary position and the step's input and output rows expire.
pub(crate) type Observer<'a> = dyn Fn(
        &Graph,
        NodeId,
        usize,
        &PlacedStep,
        &[f64],
        &[f64],
        &crate::cycle::Traversal<'_>,
    ) -> Result<(), String>
    + 'a;

/// Runs `order[range]` on distribution `lp`, unit by unit. `rows` are the position's dense rows (type name,
/// values), written on the position node for the steps that read them, with the distributions kept so far when
/// a step of the unit reads one. With `reads`, the steps' reads of the word start are made first ([`make_reads`]):
/// what a read writes is document state and stays. Everything else written is discarded before returning, on success
/// and on refusal alike.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_recorded(
    g: &mut Graph,
    t: &CycleTypes,
    order: &[PlacedStep],
    range: std::ops::Range<usize>,
    rows: &[(String, Vec<f64>)],
    kept: &mut Kept,
    mut lp: Vec<f64>,
    account: (StepLimits, &mut StepCosts, &dyn Fn() -> bool),
    reads: Option<&mut StepReads<'_>>,
    observe: Option<&Observer<'_>>,
) -> Result<Vec<f64>, String> {
    let (limits, costs, cancel) = account;
    // address, select, write: the steps' reads of this word start, before any transform
    if let Some(r) = reads {
        make_reads(g, order, range.clone(), r)?;
    }
    let mut i = range.start;
    while i < range.end {
        let j = unit(order, i, range.end);
        let steps = &order[i..j];
        let with_kept;
        let unit_rows: &[(String, Vec<f64>)] =
            match (steps[0].rows, steps.iter().any(|s| !s.reads.is_empty())) {
                (false, _) => &[],
                (true, false) => rows,
                (true, true) => {
                    // Earlier units may retain rows for later consumers.
                    // Only publish aliases requested by the current chain.
                    let mut inputs = rows.to_vec();
                    for (name, row) in kept.iter() {
                        if steps.iter().any(|s| s.reads.iter().any(|r| r.1 == *name)) {
                            inputs.push((name.clone(), row.to_vec()));
                        }
                    }
                    with_kept = inputs;
                    &with_kept
                }
            };
        lp = run_chain(
            g,
            t,
            order,
            i..j,
            unit_rows,
            lp,
            (limits, &mut *costs, cancel),
            observe,
        )?;
        keep(order, kept, &order[j - 1].to, &lp);
        i = j;
    }
    Ok(lp)
}

#[allow(clippy::too_many_arguments)]
fn run_chain(
    g: &mut Graph,
    t: &CycleTypes,
    steps: &[PlacedStep],
    range: std::ops::Range<usize>,
    rows: &[(String, Vec<f64>)],
    lp: Vec<f64>,
    account: (StepLimits, &mut StepCosts, &dyn Fn() -> bool),
    observe: Option<&Observer<'_>>,
) -> Result<Vec<f64>, String> {
    let unit = &steps[range.clone()];
    let chain = chain(unit);

    let (limits, costs, cancel) = account;
    let (Some(first), Some(last)) = (chain.first().map(|s| s.from), chain.last().map(|s| s.to))
    else {
        return Ok(lp);
    };
    let last_name = last.to_string();
    let e = |e: qlm_wgraph::StateError| format!("{e:?}");
    // physical bounds first: nothing is written for a step that would traverse or hold more than allowed
    for s in &chain {
        costs.admit(g, s.name, s.op, limits)?;
    }
    prepare(
        g,
        &chain,
        rows,
        chain.iter().filter_map(|s| s.op.occurrences()),
    )?;
    // each step's input type has the width of what reaches it, its output type the width its operator gives
    let (mut width, mut widest, mut total) = (lp.len(), lp.len(), lp.len());
    for s in &chain {
        g.declare_dense_log(s.from, width).map_err(e)?;
        width = s.op.out_width(width);
        g.declare_dense_log(s.to, width).map_err(e)?;
        widest = widest.max(width);
        total += width;
    }
    for (name, row) in rows {
        declare(g, steps, name, row.len())?;
    }
    let ty = |g: &Graph, name: &str| g.types.get(name).expect("declared above");
    let last = ty(g, last);
    let held: usize = rows.iter().map(|r| r.1.len()).sum();
    let region = g
        .open_region(StateBudgets {
            max_nodes: chain.len() + 1,
            max_edges: 1,
            max_dense_values: held + total,
        })
        .map_err(e)?;
    let result = (|| {
        let prov = Provenance {
            mode: Mode::Statistical,
            by: None,
            op: "position".into(),
        };
        let pos = g.add_node(NodeKind::Result, prov).map_err(e)?;
        for (name, row) in rows {
            g.set_dense(pos, ty(g, name), row).map_err(e)?;
        }
        g.set_dense(pos, ty(g, first), &lp).map_err(e)?;
        let meter = crate::cycle::Traversal::new(limits, *costs, cancel);
        let mut seq = DistributionSteps::new(&chain);
        seq.traversal = Some(&meter);
        let done = |g: &Graph, _: &CycleTypes, r: &[NodeId], _: &Partial| match r
            .first()
            .and_then(|&n| g.dense(n, last))
        {
            Some(_) => Verdict::Accept,
            None => Verdict::Continue,
        };
        let cfg = bounds(&chain, widest);
        let out = run_cycle(g, t, None, &[pos], &[], &[&seq], &done, &cfg, None)
            .map_err(|e| e.to_string())?; // E2 residue: this step's own error is a String (DB-2)
        *costs = meter.costs();
        costs.applications += out.expansions_by_kind[Kind::Dense.index()];
        costs.work += out.work_by_kind[Kind::Dense.index()];
        let row = (out.chains.first())
            .filter(|c| out.status == Status::Reached && c.verdict == Verdict::Accept)
            .and_then(|c| c.results.last()?.first().copied())
            .and_then(|n| g.dense(n, last));
        match row {
            Some(r) => {
                if let Some(f) = observe {
                    let mut previous = pos;
                    let results = &out.chains[0].results;
                    if results.len() != unit.len() {
                        return Err("incomplete distribution evidence".into());
                    }
                    for (index, (step, nodes)) in range.zip(unit.iter().zip(results)) {
                        let next = *nodes.first().ok_or("step without a result")?;
                        let input = g
                            .dense(previous, ty(g, &step.from))
                            .ok_or("step without an input row")?;
                        let output = g
                            .dense(next, ty(g, &step.to))
                            .ok_or("step without an output row")?;
                        // Explanations consume a separate bounded visit allowance.
                        // The measured prediction stays comparable to the unobserved read.
                        let inspection =
                            crate::cycle::Traversal::new(limits, StepCosts::default(), cancel);
                        f(g, pos, index, step, input, output, &inspection)?;
                        previous = next;
                    }
                }
                Ok(r.to_vec())
            }
            None => Err(format!(
                "the distribution steps ending at {last_name} did not finish ({:?}){}",
                out.status,
                seq.fault().map_or(String::new(), |f| format!(": {f}"))
            )),
        }
    })();
    g.discard_region(&region).map_err(e)?;
    result
}

/// Writes on the document's newest Token node the rows the chain's operators need there ([`Operator::prepare`]).
fn prepare(
    g: &mut Graph,
    chain: &[DistributionStep<'_>],
    rows: &[(String, Vec<f64>)],
    mut needs: impl Iterator<Item = qlm_wgraph::occurrence::Demand>,
) -> Result<(), String> {
    let e = |e: qlm_wgraph::StateError| format!("{e:?}");
    if let Some(mut demand) = needs.next() {
        for d in needs {
            if d.width != demand.width {
                return Err("inconsistent occurrence boundary".into());
            }
            demand.input_width = demand.input_width.min(d.input_width);
            demand.limit = demand.limit.min(d.limit);
            demand.depth = demand.depth.max(d.depth);
        }
        g.prepare_runs(crate::lexical::FORM, demand)
            .map_err(|err| format!("occurrence preparation: {err:?}"))?;
    }
    for s in chain {
        let new = s.op.prepare(g, rows)?;
        let Some(&token) = g.token_nodes().last() else {
            continue;
        };
        for (name, row) in new {
            let t = g.declare_dense(&name, row.len()).map_err(e)?;
            g.set_dense(token, t, &row).map_err(e)?;
        }
    }
    Ok(())
}

/// Whether any step writes on Token nodes (so every word needs its position computed).
pub fn settles(step: &PlacedStep) -> bool {
    step.op.operator().token_room() != (0, 0)
}

/// The room one Token node needs for every step's rows and edges.
pub fn token_room<'a>(steps: impl IntoIterator<Item = &'a PlacedStep>) -> (usize, usize) {
    (steps.into_iter().map(|s| s.op.operator().token_room()))
        .fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1))
}

/// What the steps write on the Token of the next word, now known to be `word` ([`Operator::settle`]): computed
/// from the graph as it stands (the word is not on it yet) and the pending position's rows, which are written
/// on a position node in a region discarded before returning. The caller writes the result with [`write`]
/// once the Token exists.
pub fn settle(
    g: &mut Graph,
    order: &[PlacedStep],
    steps: &[&PlacedStep],
    rows: &[(String, Vec<f64>)],
    word: u32,
    (origin, width): (Option<Mode>, usize),
    (limits, costs, cancel): (StepLimits, &mut StepCosts, &dyn Fn() -> bool),
) -> Result<Vec<crate::cycle::Settlement>, String> {
    // Admit the entire group before preparing the first position.
    // A read-only operator can demand a deeper relation or a tighter
    // document limit. Admit its preparation even without a Token write.
    let mut staged = *costs;
    let participating = steps.iter().copied().filter(|s| settles(s));
    if participating.clone().next().is_none() {
        return Ok(vec![]);
    }
    for &step in steps {
        let op = step.op.operator();
        if settles(step) || op.occurrences().is_some() {
            staged.admit(g, &step.name, op, limits)?;
        }
    }
    let all: Vec<DistributionStep<'_>> = participating
        .map(|s| DistributionStep {
            name: &s.name,
            from: &s.from,
            to: &s.to,
            op: s.op.operator(),
        })
        .collect();
    prepare(
        g,
        &all,
        rows,
        steps.iter().filter_map(|s| s.op.operator().occurrences()),
    )?;
    let e = |e: qlm_wgraph::StateError| format!("{e:?}");
    for (name, row) in rows {
        declare(g, order, name, row.len())?;
    }
    let region = g
        .open_region(StateBudgets {
            max_nodes: 1,
            max_edges: 1,
            max_dense_values: rows.iter().map(|r| r.1.len()).sum(),
        })
        .map_err(e)?;
    let result = (|| {
        let prov = Provenance {
            mode: Mode::Statistical,
            by: None,
            op: "position".into(),
        };
        let pos = g.add_node(NodeKind::Result, prov).map_err(e)?;
        for (name, row) in rows {
            let t = g.types.get(name).expect("declared above");
            g.set_dense(pos, t, row).map_err(e)?;
        }
        let mut out = Vec::new();
        let meter = crate::cycle::Traversal::new(limits, staged, cancel);
        for s in &all {
            let mut visit = meter.visitor(s.op.physical(g));
            if !s.op.accepts_evidence(g, origin, word, width, &mut visit)? {
                continue;
            }
            out.extend(s.op.settle_metered(g, pos, word, &mut visit)?);
        }
        staged = meter.costs();
        Ok(out)
    })();
    g.discard_region(&region).map_err(e)?;
    if result.is_ok() {
        *costs = staged;
    }
    result
}

#[cfg(test)]
#[path = "steps_write_tests.rs"]
mod write_tests;

/// Writes settlements on Token node `token`: every settlement's rows (on the Token) and writes, in the settlements'
/// order, as ONE list applied once by [`crate::cycle::apply_writes`], so a push's writes are all made or none is.
/// A subsequent verification refusal aborts the enclosing push transaction.
pub fn write(
    g: &mut Graph,
    token: NodeId,
    settlements: &[crate::cycle::Settlement],
    charge: &mut crate::cycle::selection::Visit<'_>,
) -> Result<crate::cycle::AppliedWrites, String> {
    use crate::cycle::{GraphWrite, Place};
    // each settlement's list, rows first; its fresh-node references stay its own (`join_scoped`)
    let lists: Vec<Vec<GraphWrite>> = (settlements.iter())
        .map(|s| {
            let rows = s.rows.iter().map(|(name, values)| GraphWrite::Row {
                at: Place::Token,
                name: name.clone(),
                values: values.clone(),
            });
            rows.chain(s.writes.iter().cloned()).collect()
        })
        .collect();
    let list =
        crate::cycle::join_scoped(lists.iter().map(Vec::as_slice)).map_err(|e| e.to_string())?;
    crate::cycle::selection::apply_verified(g, token, &list, charge)
}

/// Declares a position row: a distribution (a type some step reads or writes: log-probabilities, which may be
/// −∞) or one of the block's rows (finite).
fn declare(g: &mut Graph, steps: &[PlacedStep], name: &str, width: usize) -> Result<(), String> {
    let distribution = (steps.iter())
        .any(|s| s.from == name || s.to == name || s.reads.iter().any(|r| r.1 == name));
    match distribution {
        true => g.declare_dense_log(name, width),
        false => g.declare_dense(name, width),
    }
    .map(|_| ())
    .map_err(|e| format!("row {name}: {e:?}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn step(name: &str) -> PlacedStep {
        struct Same;
        impl Operator for Same {
            fn content(&self) -> qlm_program::capability::Id {
                qlm_program::template::ContentHasher::new("test/same").finish()
            }
            fn apply(
                &self,
                _: &Graph,
                _: NodeId,
                _: NodeId,
                row: &[f64],
            ) -> Result<crate::cycle::Output, String> {
                Ok(crate::cycle::Output {
                    row: row.to_vec(),
                    work: 0,
                    counted: Default::default(),
                })
            }
            fn work(&self) -> u64 {
                0
            }
            fn physical(&self, _: &Graph) -> crate::cycle::Physical {
                Default::default()
            }
        }
        PlacedStep {
            rows: true,
            reads: Vec::new(),
            name: name.into(),
            from: format!("{name}/below"),
            to: name.into(),
            op: StepOperator::Other(Arc::new(Same)),
        }
    }

    fn shape(order: &[Entry]) -> String {
        (order.iter())
            .map(|e| match e {
                Entry::Stage(i) => i.to_string(),
                Entry::Step(s) => s.name.clone(),
                Entry::OpenVocabulary => "|".into(),
            })
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// An order lists every stage once, in the configuration's order, and the open vocabulary's place at most
    /// once, after them; steps stand anywhere. `order_of` builds it from places, keeping the order given among
    /// steps at one place.
    #[test]
    fn an_order_is_one_list_and_is_checked() {
        let o = order_of(
            2,
            [
                (None, step("e")),
                (Some(1), step("b")),
                (Some(0), step("a")),
                (Some(1), step("c")),
                (Some(2), step("d")),
            ],
        )
        .unwrap();
        assert_eq!(shape(&o), "a 0 b c 1 d | e");
        check_order(&o, 2).unwrap();
        assert_eq!(steps_of(&o).count(), 5);
        assert_eq!(shape(&stages_only(3)), "0 1 2");
        check_order(&stages_only(3), 3).unwrap();
        assert!(order_of(2, [(Some(3), step("x"))]).is_err());
        // no step at the end: no place for the open vocabulary is listed
        assert_eq!(shape(&order_of(1, [(Some(1), step("a"))]).unwrap()), "0 a");
        for (bad, why) in [
            (
                vec![Entry::Stage(1), Entry::Stage(0)],
                "stage 1 where stage 0",
            ),
            (vec![Entry::Stage(0)], "1 of the composition's 2"),
            (
                vec![Entry::Stage(0), Entry::OpenVocabulary, Entry::Stage(1)],
                "after the open vocabulary",
            ),
            (
                vec![
                    Entry::Stage(0),
                    Entry::Stage(1),
                    Entry::OpenVocabulary,
                    Entry::OpenVocabulary,
                ],
                "twice",
            ),
        ] {
            let e = check_order(&bad, 2).unwrap_err();
            assert!(e.contains(why), "{e}");
        }
    }

    #[test]
    fn retained_aliases_are_visible_only_in_the_requesting_chain() {
        let mut g = Graph::new(&[], vec![], vec![], 0, true, qlm_wgraph::Predict::Final);
        g.set_state_budgets(StateBudgets {
            max_nodes: 8,
            max_edges: 8,
            max_dense_values: 16,
        });
        let types = CycleTypes::intern(&mut g, 0);
        let names = ["first", "second"];
        let order = names.map(|name| PlacedStep {
            reads: vec![(BASE.into(), name.into())],
            ..step(&format!("{name}/result"))
        });
        check(&order, &[1]).unwrap();
        let mut kept = Kept::new();
        keep(&order, &mut kept, BASE, &[0.]);
        assert_eq!(kept.len(), 2);
        let limits = StepLimits {
            max_nodes_read: 64,
            max_held: 64,
        };
        let seen = std::cell::Cell::new(0);
        for i in 0..2 {
            run_recorded(
                &mut g,
                &types,
                &order,
                i..i + 1,
                &[],
                &mut kept,
                vec![0.],
                (limits, &mut StepCosts::default(), &|| false),
                None,
                Some(&|g, pos, index, _, _, _, _| {
                    assert_eq!(i, index);
                    let row = |name| g.types.get(name).and_then(|ty| g.dense(pos, ty));
                    assert_eq!(row(names[i]), Some(&[0.][..]));
                    assert_eq!(row(names[1 - i]), None);
                    seen.set(seen.get() + 1);
                    Ok(())
                }),
            )
            .unwrap();
        }
        assert_eq!(seen.get(), 2);
    }

    #[test]
    fn retained_input_and_immediate_input_must_have_one_producer() {
        let stage = PlacedStep {
            rows: false,
            ..step("stage")
        };
        let first = PlacedStep {
            from: "retained".into(),
            ..step("first")
        };
        let later = PlacedStep {
            reads: vec![("stage".into(), "retained".into())],
            ..step("later")
        };
        let mut order = [stage, first, later];
        check(&order, &[2]).unwrap();
        order[2].reads[0].0 = BASE.into();
        assert!(check(&order, &[2]).is_err());
        order[2].reads[0].0 = "stage".into();
        order[2].from = "first".into();
        assert!(check(&order, &[])
            .unwrap_err()
            .contains("shadows chain row"));
        assert!(check(&order, &[1, 2]).is_err());
        order[1].to = "retained".into();
        assert!(check(&order, &[2]).is_err());
    }

    #[test]
    fn authority_aliases_share_payload_only_with_the_same_source() {
        let mut consumer = step("end");
        consumer.reads = vec![
            (BASE.into(), "left".into()),
            (BASE.into(), "right".into()),
            ("s".into(), "other".into()),
        ];
        let producer = PlacedStep {
            rows: false,
            ..step("s")
        };
        let order = [producer, consumer];
        check(&order, &[1]).unwrap();
        let mut kept = Kept::new();
        keep(&order, &mut kept, BASE, &[1.0]);
        keep(&order, &mut kept, "s", &[1.0]);
        assert_eq!(kept.len(), 3);
        assert!(Arc::ptr_eq(&kept[0].1, &kept[1].1));
        assert!(!Arc::ptr_eq(&kept[0].1, &kept[2].1));
        let mut conflict = order.clone();
        conflict[1].reads[2].1 = "left".into();
        assert!(check(&conflict, &[1]).is_err());
        let mut ignored = order.clone();
        ignored[1].rows = false;
        assert!(check(&ignored, &[1]).is_err());
        assert!(check(
            &[order[0].clone(), order[0].clone(), order[1].clone()],
            &[2]
        )
        .is_err());
    }

    /// A step reads by name only a distribution made before it; consecutive row-reading steps are one chain.
    #[test]
    fn a_step_reads_only_what_is_made_before_it() {
        let reading = |name: &str, made: &str| PlacedStep {
            reads: vec![(made.into(), "kept".into())],
            ..step(name)
        };
        let graph_only = |name: &str| PlacedStep {
            rows: false,
            ..step(name)
        };
        check(&[graph_only("s"), reading("a", BASE)], &[1]).unwrap();
        check(&[graph_only("s"), reading("a", "s")], &[1]).unwrap();
        let e = check(&[reading("a", "s"), graph_only("s")], &[2]).unwrap_err();
        assert!(e.contains("no step before it makes it"), "{e}");
        // two row-reading steps in a row must chain (the second reads what the first writes)
        assert!(check(&[step("a"), step("b")], &[2]).is_err());
        let chained = PlacedStep {
            from: "a".into(),
            ..step("b")
        };
        check(&[step("a"), chained.clone()], &[2]).unwrap();
        // not across the open vocabulary's place: each side is its own sequence
        check(&[step("a"), step("b")], &[1]).unwrap();
    }
}
