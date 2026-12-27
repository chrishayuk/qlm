//! What a composed session derives and keeps between requests, and whether it was built, reused or dropped.
//!
//! A session's caches are rebuilt from its graph and the frozen model (constitution rule 1). A correct answer does
//! not say whether a kept result was used or made again, so the session counts it. A research consumer calls these
//! "derived execution plans"; here each is a [`Derived`] kind.
//!
//! The ledger counts and nothing else: it charges no cost, reserves nothing and is read by no admission, so a
//! session gives the same answers and refusals whether or not anyone reads it.

use qlm_program::capability::Id;
use sha2::{Digest, Sha256};

/// A result the session keeps for the position it is at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Derived {
    /// The distribution of the steps below the open vocabulary, with the rows later steps read by name.
    Stack,
    /// The distribution over the extended vocabulary, at this position and prefix.
    Extended,
    /// The occurrence relation the steps' reads ask for, which the graph keeps and checks itself
    /// ([`qlm_wgraph::Graph::prepare_runs`]). The graph lets go of a projection that no longer fits by writing it
    /// again, so a drop is seen here as a build.
    Runs,
}

impl Derived {
    /// Every kind, in the order of a [`Ledger`]'s report.
    pub const ALL: [Derived; 3] = [Derived::Stack, Derived::Extended, Derived::Runs];

    fn index(self) -> usize {
        match self {
            Derived::Stack => 0,
            Derived::Extended => 1,
            Derived::Runs => 2,
        }
    }
}

/// What a kept result was built from: the model data of the steps that made it, and the state of the session it read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Key {
    /// One id for the content ids of the steps that ran, in their order.
    pub steps: Id,
    /// The ids pushed when it was built.
    pub pushed: usize,
    /// The caller's graph edits made when it was built.
    pub edits: usize,
}

impl Key {
    /// The key of a result the steps with these content ids made, after `pushed` ids and `edits` graph edits.
    pub(super) fn of(steps: impl Iterator<Item = Id>, pushed: usize, edits: usize) -> Key {
        let mut h = Sha256::new();
        steps.for_each(|id| h.update(id.bytes()));
        Key {
            steps: Id::from_bytes(h.finalize().into()),
            pushed,
            edits,
        }
    }
}

/// The account of one kind.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Use {
    /// Times it was computed.
    pub built: u64,
    /// Times a kept result answered in place of a computation.
    pub reused: u64,
    /// Times a kept result was let go because something it read had changed.
    pub dropped: u64,
    /// Times a reconstruction of the session (a roll-back, a Token edit) made the kept result again from the same
    /// key: the result now kept is the reconstruction's, equal by construction and not the one first built.
    pub rebuilt: u64,
    /// What the result kept now was built from; `None` when none is kept.
    pub held: Option<Key>,
}

/// The account of every kind.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ledger {
    uses: [Use; Derived::ALL.len()],
}

impl Ledger {
    /// The account of `kind`.
    pub fn of(&self, kind: Derived) -> Use {
        self.uses[kind.index()]
    }

    pub(super) fn built(&mut self, kind: Derived, key: Key) {
        let u = &mut self.uses[kind.index()];
        u.built += 1;
        u.held = Some(key);
    }

    pub(super) fn reused(&mut self, kind: Derived) {
        self.uses[kind.index()].reused += 1;
    }

    /// What one run of steps found of the occurrence relation: each time it was written is a build under `key`,
    /// and each time it was found sufficient is a reuse of the one built. (Found sufficient before any was built,
    /// there was nothing to project: not counted.)
    pub(super) fn prepared(&mut self, key: Key, found: crate::compose::steps::Prepared) {
        let u = &mut self.uses[Derived::Runs.index()];
        if found.written > 0 {
            u.built += found.written;
            u.held = Some(key);
        }
        if u.held.is_some() {
            u.reused += found.kept;
        }
    }

    /// Lets go of `kind`'s result. Nothing is counted when none was kept.
    pub(super) fn dropped(&mut self, kind: Derived) {
        let u = &mut self.uses[kind.index()];
        if u.held.take().is_some() {
            u.dropped += 1;
        }
    }

    /// This account carried onto a reconstruction of its session, which keeps what `side` says: a result this
    /// session kept and the reconstruction does not keep under the same key was dropped, one the reconstruction
    /// keeps under another key was built, and one it keeps under the same key was rebuilt.
    pub(super) fn carried_onto(mut self, side: &Ledger) -> Ledger {
        for kind in Derived::ALL {
            let kept = side.of(kind).held;
            if self.of(kind).held != kept {
                self.dropped(kind);
                if let Some(key) = kept {
                    self.built(kind, key);
                }
            } else if kept.is_some() {
                self.uses[kind.index()].rebuilt += 1;
            }
        }
        self
    }
}
