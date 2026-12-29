//! The session's committed transitions ([`crate::compose::reconstruct`]): running and committing a transition, the
//! reconstruction epoch, the settings a replay shares, adopting a reconstruction, and the test hook for faults.

use super::ComposedSession;
use crate::compose::reconstruct::Transition;
use crate::model::Model;
use std::ops::Deref;

impl<M: Deref<Target = Model> + Clone> ComposedSession<M> {
    /// Runs transition `body` (after its checks), atomically: a refusal or failure leaves the session as it was before
    /// the transition. Most refusals are made before anything is written; a failure after a write (an invariant of a
    /// step broken mid-write) is rolled back by the one rebuild path: the committed transitions, which do not include
    /// the failed one, are run again from the recipe ([`Self::replay`]) and the result replaces the session, keeping its
    /// records as they stood before the transition. Only if that replay itself fails (an engine fault, never a valid
    /// input's) does the session end ([`super::BROKEN`]).
    pub(in crate::compose) fn transition<T, E>(
        &mut self,
        body: impl FnOnce(&mut Self) -> Result<T, E>,
    ) -> Result<T, E> {
        self.checked_transition(false, body)
    }

    /// Observers may fail after populating position caches even if no
    /// persistent node was written. In that case restore the committed prefix.
    pub(super) fn checked_transition<T, E>(
        &mut self,
        restore_on_error: bool,
        body: impl FnOnce(&mut Self) -> Result<T, E>,
    ) -> Result<T, E> {
        let depth = self.depth;
        // a request inside another (a scored push's read and push) is the outer request's: one roll-back, there
        let outer = depth == 0;
        let before = Before {
            committed_nodes: self.log.last().map_or(0, |c| c.nodes.end),
            revision: self.doc.graph().mutation_revision(),
            log: self.log.len(),
            traces: self.traces.len(),
            history: self.base.history().len(),
            costs: self.step_costs(),
            incomplete: self.incomplete,
        };
        self.depth = depth + 1;
        // a panic inside the request (an engine fault) cannot be rolled back from here: the session ends, then the
        // panic goes on to the caller
        let out = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| body(self))) {
            Ok(out) => out,
            Err(panic) => {
                self.depth = depth;
                self.incomplete = true;
                std::panic::resume_unwind(panic)
            }
        };
        // (restored, not decremented: a Token edit's adoption replaces the session inside the request)
        self.depth = depth;
        if outer
            && out.is_err()
            && !before.incomplete
            && (restore_on_error || self.wrote_uncommitted(&before))
        {
            self.roll_back(&before);
        }
        out
    }

    /// Whether the request that started at `before` changed the session: committed a transition (a read made inside
    /// it), changed the graph, or left a push's in-progress flag.
    fn wrote_uncommitted(&self, before: &Before) -> bool {
        self.incomplete
            || self.log.len() > before.log
            || self.doc.graph().mutation_revision() != before.revision
    }

    /// Restores the session to the committed transitions it had before the failed one began, keeping
    /// its records as they stood at `before`, in the same epoch: the replay makes the committed transitions' nodes
    /// again, with the same ids (checked: the same number of nodes, each with the logical key it had), so every id
    /// handed out still names its node. If the replay is refused, or makes other ids, the session ends
    /// ([`super::BROKEN`]): an engine fault, never a valid input's (the replay of committed transitions is checked
    /// at every gate request).
    fn roll_back(&mut self, before: &Before) {
        // a read the failed transition made and committed on its own (a word start's, inside a push) goes with it:
        // the request is atomic
        self.log.truncate(before.log);
        let side = match self.replay(None) {
            Ok(side) if self.same_ids(&side, before.committed_nodes) => side,
            _ => {
                self.incomplete = true;
                return;
            }
        };
        let mut history = self.base.history().to_vec();
        history.truncate(before.history);
        self.traces.truncate(before.traces);
        let epochs = std::mem::take(&mut self.epochs);
        self.adopt(side);
        // Adoption keeps the calling session's records, including any
        // read inside the failed request. Restore just the committed cost.
        self.record_costs(before.costs);
        self.base.set_history(history);
        self.epochs = epochs;
    }

    /// Whether `side` made the same committed transitions as this session, each ending at the same node (the last at
    /// `committed`): the replay is deterministic (checked at every gate request: `story_diagnostics()["replay"]`), so
    /// equal ranges are equal ids. (Not compared node by node: the failed transition may have changed committed nodes
    /// here, e.g. closed a spelled word's region, which is what the replay restores.)
    fn same_ids(&self, side: &Self, committed: usize) -> bool {
        let ends = |s: &Self| s.log.iter().map(|c| c.nodes.end).collect::<Vec<_>>();
        ends(self) == ends(side) && side.log.last().map_or(0, |c| c.nodes.end) == committed
    }

    /// Where a transition starts: the number of nodes and of Token nodes on the graph.: the number of nodes and of Token nodes on the graph.
    pub(super) fn transition_start(&self) -> (usize, usize) {
        let g = self.doc.graph();
        (g.len(), g.token_nodes().len())
    }

    /// Commits `transition`, which started at `start` ([`Self::transition_start`]), to the session's log.
    pub(in crate::compose) fn commit(&mut self, transition: Transition, start: (usize, usize)) {
        let end = self.doc.graph().len().max(start.0);
        self.log.push(crate::compose::reconstruct::Committed {
            allowance: self.allowance(),
            transition,
            nodes: start.0..end,
            tokens_before: start.1,
        });
    }

    /// The current reconstruction epoch: node ids the graph gives now are of it ([`crate::compose::reconstruct::Epoch`]).
    pub fn epoch(&self) -> crate::compose::reconstruct::Epoch {
        self.epochs.current()
    }

    /// Sets whether the computation reads derive at every word start, committed as a transition when it changes.
    pub(in crate::compose) fn set_derive_every(&mut self, every: bool) {
        if self.derive_every != every {
            let start = self.transition_start();
            self.derive_every = every;
            self.commit(Transition::DeriveEvery(every), start);
        }
    }

    /// The type names the composition's operators declare they write: derived state, which a reconstruction
    /// regenerates ([`crate::compose::reconstruct::category`]).
    pub fn derived_types(&self) -> Vec<String> {
        (self.order.iter())
            .flat_map(|s| s.op.derived_types())
            .collect()
    }

    /// The type names on the document graph in neither category ([`crate::compose::reconstruct::category`]): a store
    /// with hidden authority. Empty for a compliant composition.
    pub fn unclassified_types(&self) -> Vec<String> {
        let declared = self.derived_types();
        let g = self.document().graph();
        (0..g.types.len())
            .map(|t| g.types.name(t as _).to_string())
            .filter(|n| crate::compose::reconstruct::category(n, &declared).is_none())
            .collect()
    }

    /// The committed transitions, in order ([`crate::compose::reconstruct`]).
    pub fn transitions(&self) -> impl Iterator<Item = &Transition> {
        self.log.iter().map(|c| &c.transition)
    }

    /// Takes `side`, a reconstruction of this session, in place of it: the session becomes `side`, keeping its own
    /// records (the scored history and the sources).
    pub(in crate::compose) fn adopt(&mut self, mut side: Self) {
        side.epochs = {
            let (lg, sg) = (self.document().graph(), side.document().graph());
            let (lk, sk) = (
                crate::compose::reconstruct::KeyMap::of(&lg, &self.log),
                crate::compose::reconstruct::KeyMap::of(&sg, &side.log),
            );
            self.epochs.advanced(&lg, &lk, &sk)
        };
        // records of what the session emitted (never rewritten): the scored history and the values said
        side.base.set_history(self.base.history().to_vec());
        side.traces = std::mem::take(&mut self.traces);
        side.sources = std::mem::take(&mut self.sources);
        side.step_costs.set(self.step_costs.get());
        #[cfg(feature = "test-support")]
        side.replays.set(self.replays.get());
        *self = side;
    }

    /// A fault injected at transition `at` of a reconstruction ([`Self::inject_reconstruction_fault`]).
    pub(in crate::compose) fn inject(
        &self,
        _at: usize,
    ) -> Result<(), crate::compose::reconstruct::ReconstructError> {
        #[cfg(feature = "test-support")]
        if self.fault == Some(_at) {
            return Err(crate::compose::reconstruct::ReconstructError::Injected { at: _at });
        }
        Ok(())
    }

    /// Makes the next graph edit's marking fail after the edit is applied (a fault the request rolls back). A test hook,
    /// built only with the feature `test-support`.
    #[cfg(feature = "test-support")]
    pub fn inject_mark_fault(&mut self) {
        self.mark_fault = true;
    }

    /// How many replays this session ran (reconstructions and roll-backs). A test hook, built only with the feature
    /// `test-support`.
    #[cfg(feature = "test-support")]
    pub fn replays_run(&self) -> usize {
        self.replays.get()
    }

    /// How this session's replays repeat its reads. A test hook, built only with the feature `test-support`.
    #[cfg(feature = "test-support")]
    pub fn replay_reads(&mut self, how: crate::compose::reconstruct::ReplayedReads) {
        self.replayed_reads = how;
    }

    /// Makes the next reconstruction fail at transition `at` (`None`: no fault). A test hook, built only with the
    /// feature `test-support`.
    #[cfg(feature = "test-support")]
    pub fn inject_reconstruction_fault(&mut self, at: Option<usize>) {
        self.fault = at;
    }
}

/// A session's extent before a transition, to restore its records to if the transition fails.
struct Before {
    /// The end of the nodes of the committed transitions.
    committed_nodes: usize,
    revision: u64,
    log: usize,
    traces: usize,
    history: usize,
    costs: crate::compose::StepCosts,
    /// Whether the session had ended before the transition (it is not restored then: [`super::BROKEN`]).
    incomplete: bool,
}
