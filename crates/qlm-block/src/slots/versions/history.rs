//! What a slot held as of a revision, retired versions included. Reads only: no production read asks for the past, and
//! the tests of edits, retirement and re-pointing observe it here.

use super::Version;
use crate::slots::{Binding, SlotView, SlotWriteError, Visibility};
use crate::state::NodeId;

impl SlotView<'_> {
    /// Latest version no later than an inclusive revision. Reject damaged
    /// histories and retired occurrences: what they held cannot be claimed.
    pub fn binding_at(
        &self,
        source: NodeId,
        class: u32,
        at: u64,
    ) -> Result<Option<Binding>, SlotWriteError> {
        match self.visibility_at(source, class, at)? {
            Visibility::Absent => Ok(None),
            Visibility::Live(b) => Ok(Some(b)),
            Visibility::Retired { revision, .. } => Err(SlotWriteError::Retired { revision }),
        }
    }

    /// The newest version (in chain order) no later than the snapshot, retired ones included. Never falls back
    /// across a retired version. An as-of read is history: it never asks whether the version is current.
    pub fn visibility_at(
        &self,
        source: NodeId,
        class: u32,
        at: u64,
    ) -> Result<Visibility, SlotWriteError> {
        let chain = self.chain(source, class)?;
        Ok(match chain.into_iter().find(|v| v.revision <= at) {
            None => Visibility::Absent,
            Some(Version {
                target: Some(target),
                revision,
                ..
            }) => Visibility::Live(Binding {
                source,
                class,
                target,
                revision,
            }),
            Some(Version {
                revision,
                retired: Some((reason, at_token)),
                ..
            }) => Visibility::Retired {
                source,
                class,
                revision,
                at_token,
                reason,
            },
            Some(_) => return Err(SlotWriteError::Incomplete),
        })
    }

    /// The version node `source`'s slot `class` held at revision `at` (retired or not): what a dependency on that
    /// occurrence points at.
    pub fn version_at(
        &self,
        source: NodeId,
        class: u32,
        at: u64,
    ) -> Result<Option<NodeId>, SlotWriteError> {
        Ok((self.chain(source, class)?.into_iter())
            .find(|v| v.revision <= at)
            .map(|v| v.node))
    }
}
