//! A finished model that a request builds on: the revision the caller names, read with its own vocabulary. It says
//! nothing of which stages are fitted over it.
use super::super::corpus::UNKNOWN;
use super::Refusal;
use crate::saved;
use crate::spell::TextLayer;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Parent {
    pub path: PathBuf,
    /// The revision's name.
    pub id: String,
}

/// An opened parent. Its text layer has an unknown word, which is what a word it does not hold becomes.
pub struct Opened {
    pub saved: saved::Opened,
    pub text: TextLayer,
}

/// Why a model cannot be a parent.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Unfit {
    /// Its text layer has no unknown word.
    NoUnknown,
}

impl std::fmt::Display for Unfit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoUnknown => write!(f, "it reads no word as {UNKNOWN}"),
        }
    }
}

impl Parent {
    /// Open and verify the revision, then its vocabulary.
    pub fn open(&self) -> Result<Opened, Refusal> {
        let saved = saved::open_named(&self.path, &self.id)?;
        let text = TextLayer::for_sections(saved.words.clone(), &saved.sections)
            .map_err(saved::Refusal::Content)?;
        if text.unk().is_none() {
            return Err(Refusal::Parent(Unfit::NoUnknown));
        }
        Ok(Opened { saved, text })
    }
}
