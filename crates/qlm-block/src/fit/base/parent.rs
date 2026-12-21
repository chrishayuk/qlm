//! A finished checkpoint that a request builds on: opened, checked against the id the caller expects, and read with its
//! own vocabulary. It says nothing of which stages are fitted over it.
use super::super::corpus::UNKNOWN;
use super::Refusal;
use crate::sections::Sections;
use crate::spell::TextLayer;
use qlm_format::{Checkpoint, VERSION_NATIVE};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Parent {
    pub path: PathBuf,
    pub id: String,
}

/// An opened parent. Its text layer has an unknown word, which is what a word it does not hold becomes.
pub struct Opened {
    pub checkpoint: Checkpoint,
    pub sections: Sections,
    pub text: TextLayer,
}

/// Why a checkpoint cannot be a parent.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Unfit {
    Id {
        expected: String,
        found: String,
    },
    /// Not a native checkpoint: its format version.
    Format(u64),
    /// Its text layer has no unknown word.
    NoUnknown,
}

impl std::fmt::Display for Unfit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Id { expected, found } => write!(f, "its id is {found}, not {expected}"),
            Self::Format(v) => write!(f, "it has format version {v}, not {VERSION_NATIVE}"),
            Self::NoUnknown => write!(f, "it reads no word as {UNKNOWN}"),
        }
    }
}

impl Parent {
    /// Open and verify the checkpoint, then its id, its format and its vocabulary.
    pub fn open(&self) -> Result<Opened, Refusal> {
        let checkpoint = Checkpoint::open(&self.path)?;
        if checkpoint.id != self.id {
            return Err(Refusal::Parent(Unfit::Id {
                expected: self.id.clone(),
                found: checkpoint.id,
            }));
        }
        if checkpoint.format_version() != VERSION_NATIVE {
            return Err(Refusal::Parent(Unfit::Format(checkpoint.format_version())));
        }
        let sections = Sections::from_checkpoint(&checkpoint)?;
        let text = TextLayer::for_sections(checkpoint.vocab.clone(), &sections)
            .map_err(qlm_format::Error::Format)?;
        if text.unk().is_none() {
            return Err(Refusal::Parent(Unfit::NoUnknown));
        }
        Ok(Opened {
            checkpoint,
            sections,
            text,
        })
    }
}
