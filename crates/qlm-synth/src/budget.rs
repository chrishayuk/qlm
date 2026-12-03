//! One account of work, shared by every stage of an acquisition: a stage draws on what the stages
//! before it left, so moving between mechanisms never grants a fresh allowance.

use qlm_program::exec::Work;

/// What has been used, against what the caller allows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Meter {
    /// Choices tried.
    pub expansions: u64,
    pub max_expansions: u64,
    /// Steps executed, those inside calls included.
    pub work: Work,
}

/// What ran out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Spent {
    Expansions,
    Steps,
}

impl Meter {
    pub fn new(max_expansions: u64, max_steps: u64) -> Meter {
        Meter {
            expansions: 0,
            max_expansions,
            work: Work::new(max_steps),
        }
    }

    /// Choices left.
    pub fn expansions_left(&self) -> u64 {
        self.max_expansions.saturating_sub(self.expansions)
    }

    /// Steps left.
    pub fn steps_left(&self) -> u64 {
        self.work.limit.saturating_sub(self.work.used)
    }

    /// Records what a stage with its own counters used.
    pub fn charge(&mut self, expansions: u64, steps: u64) {
        self.expansions = self
            .expansions
            .saturating_add(expansions)
            .min(self.max_expansions);
        self.work.used = self.work.used.saturating_add(steps).min(self.work.limit);
    }

    /// Counts one choice; an error when either allowance was already spent.
    pub fn expand(&mut self) -> Result<(), Spent> {
        if self.expansions >= self.max_expansions {
            return Err(Spent::Expansions);
        }
        if self.work.used >= self.work.limit {
            return Err(Spent::Steps);
        }
        self.expansions += 1;
        Ok(())
    }
}
