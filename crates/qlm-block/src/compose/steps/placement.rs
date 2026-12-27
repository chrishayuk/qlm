//! The order of a composition: its entries, the steps placed in a session, what each reads, and where reads go.

use super::*;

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
    pub policy: Option<&'a mut dyn crate::compose::numeric::ReadPolicy>,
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
