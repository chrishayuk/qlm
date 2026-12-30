//! The slot memory: its data, its settings and its read. What a caller decides (subject, focus, whether a span writes,
//! the condition token) is no part of it.
use crate::slots::{ResolvedRead, SlotConfig};

/// How the slot memory is read.
#[derive(Clone, Debug, PartialEq)]
pub enum SlotRead {
    /// The learned read with its tables.
    /// Shared ([`std::sync::Arc`]): a composition built from these sections holds the same tables.
    Learned(std::sync::Arc<ResolvedRead>),
    /// The fixed-strength read.
    Boost { gamma: f64 },
}

/// The slots section.
#[derive(Clone, Debug, PartialEq)]
pub struct SlotSection {
    pub config: SlotConfig,
    pub end: u32,
    pub read: SlotRead,
}
