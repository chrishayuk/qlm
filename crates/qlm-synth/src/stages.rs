//! An acquisition in stages on one account: choose capabilities, search terms, then search program
//! graphs (loops, branches, state). Each stage is optional and draws on what is left; what any of them
//! finds is a program graph in its own frame, accepted by the exact engine.

use crate::address::{select, Select, SelectError, Selection};
use crate::budget::Meter;
use crate::enumerate::{self, TermAcquisition, TermError, TermPlan};
use crate::refine::{self, Acquisition, Plan};
use crate::space::{Space, SpaceError};
use crate::task::{Example, InputError, Task};
use crate::term::Lowered;
use qlm_program::graph::Operation;
use std::sync::atomic::AtomicBool;

/// The stages to run and their limits.
#[derive(Clone, Copy, Debug)]
pub struct Stages {
    pub select: Option<Select>,
    /// The term search, and the most expansions and steps it may take of the account.
    pub terms: Option<(TermPlan, u64, u64)>,
    pub graph: Option<Plan>,
}

/// What each stage did.
#[derive(Clone, Debug, Default)]
pub struct Report {
    /// The acquired program, by the last stage that ran.
    pub program: Option<Lowered>,
    /// The operations offered, by position (all, in order, without selection).
    pub offered: Vec<usize>,
    pub selection: Option<Selection>,
    pub terms: Option<TermAcquisition>,
    pub graph: Option<Acquisition>,
}

/// Why a staged acquisition is refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StageError {
    Input(InputError),
    Space(SpaceError),
    Terms(TermError),
    /// The operations or examples cannot be probed.
    Select(SelectError),
}

/// Runs `stages` for `task`; selection probes `pool` if there is one, otherwise `initial`.
pub fn acquire(
    task: &Task,
    operations: &[Operation],
    initial: &[Example],
    pool: &[Example],
    stages: Stages,
    meter: &mut Meter,
    cancel: Option<&AtomicBool>,
) -> Result<Report, StageError> {
    task.check_all(initial, pool).map_err(StageError::Input)?;
    let mut report = Report {
        offered: (0..operations.len()).collect(),
        ..Report::default()
    };
    if let Some(s) = stages.select {
        let probed = if pool.is_empty() { initial } else { pool };
        let chosen = select(task, operations, probed, s, meter).map_err(StageError::Select)?;
        report.offered = chosen.chosen.clone();
        report.selection = Some(chosen);
    }
    let offered: Vec<Operation> = (report.offered.iter())
        .map(|j| operations[*j].clone())
        .collect();
    if let Some((plan, expansions, steps)) = stages.terms {
        let mut part = Meter::new(
            expansions.min(meter.expansions_left()),
            steps.min(meter.steps_left()),
        );
        let a = enumerate::acquire(task, &offered, initial, pool, plan, &mut part, cancel)
            .map_err(StageError::Terms)?;
        meter.charge(part.expansions, part.work.used);
        report.program = a.program.clone();
        report.terms = Some(a);
    }
    if let (None, Some(plan)) = (&report.program, stages.graph) {
        let space = Space::with_operations(task, &offered).map_err(StageError::Space)?;
        let a = refine::acquire_within(task, &space, initial, pool, plan, meter, cancel)
            .map_err(StageError::Input)?;
        report.program = a.program.clone().map(|graph| Lowered {
            graph,
            frame: task.frame.clone(),
        });
        report.graph = Some(a);
    }
    Ok(report)
}
