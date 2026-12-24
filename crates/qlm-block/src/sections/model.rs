//! The **model sections**: parts of the base model itself that a checkpoint carries on top of
//! its base arrays, read by [`crate::Model::from_checkpoint`] (unlike the composition sections,
//! which are data for a composed session).
//!
//! | section | feature | content |
//! |---|---|---|
//! | `readout_refit` | `readout-refit/1` | a refitted readout replacing the base's `w` ([`readout_refit`](super::readout_refit)) |
//! | `story_read` | `story-read/1` | the story read ([`story_read`](super::story_read)) |
//! | `interaction` | `interaction/1` | the interaction block ([`interaction`](super::interaction)) |
//! | `story_params` | `story-params/1` | story-memory coefficients replacing `config.story.params` ([`story_params`](super::story_params)) |
//! | `readout_rows` | `readout-rows/1` | readout terms over named rows ([`readout_rows`](super::readout_rows)) |
//!
//! Applied in that order: the model is the base model with each part replaced or added, exactly
//! as `Model::with_story_read`, `Model::with_interaction` and `StoryMemory::with_params` do it in
//! memory. A checkpoint without them loads as before.

use super::fields::bad;
use super::{interaction, readout_refit, readout_rows, story_params, story_read};
use crate::interact::Interaction;
use crate::readout::Readout;
use crate::story::{StoryParams, StoryRead};
use crate::Model;
use qlm_format::{Checkpoint, Error, Result};

/// (section name, feature) of every model section.
pub const MODEL_FEATURES: &[(&str, &str)] = &[
    (readout_refit::NAME, "readout-refit/1"),
    (story_read::NAME, "story-read/1"),
    (interaction::NAME, "interaction/1"),
    (story_params::NAME, "story-params/1"),
    (readout_rows::NAME, "readout-rows/1"),
];

/// The model sections of a checkpoint (all optional).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ModelSections {
    pub readout: Option<Readout>,
    pub story_read: Option<StoryRead>,
    pub interaction: Option<Interaction>,
    pub story_params: Option<StoryParams>,
    pub readout_rows: Option<crate::readout::rows::ReadoutRows>,
}

/// A section and its feature in `config.requires` come together, for the `(name, feature)`s given.
pub(super) fn check_features(ck: &Checkpoint, features: &[(&str, &str)]) -> Result<()> {
    let req = ck.requires()?;
    for &(name, feature) in features {
        let feature =
            if name == super::numeric::NAME && req.iter().any(|r| r == super::LEGACY_NUMERIC) {
                if req.iter().any(|r| r == feature) {
                    return bad("numeric-read/1 requires only the legacy numeric_read section");
                }
                super::LEGACY_NUMERIC
            } else {
                feature
            };
        let (sec, wanted) = (ck.config(name).is_some(), req.iter().any(|r| r == feature));
        if sec != wanted {
            return bad(if sec {
                format!("config.{name} without {feature} in config.requires (an engine without it would ignore it)")
            } else {
                format!("config.requires lists {feature} but there is no config.{name}")
            });
        }
    }
    Ok(())
}

impl ModelSections {
    pub fn is_empty(&self) -> bool {
        *self == ModelSections::default()
    }

    /// The checkpoint's model sections; `ck.vocab.len() + 1` outcomes and `+ 2` embedding rows.
    pub fn from_checkpoint(ck: &Checkpoint) -> Result<ModelSections> {
        check_features(ck, MODEL_FEATURES)?;
        let v1 = ck.vocab.len() + 1;
        let get = |n: &str| ck.config(n);
        Ok(ModelSections {
            readout: get(readout_refit::NAME)
                .map(|v| readout_refit::from_section(ck, v, v1))
                .transpose()?,
            story_read: get(story_read::NAME)
                .map(|v| story_read::from_section(ck, v, v1 + 1))
                .transpose()?,
            interaction: get(interaction::NAME)
                .map(|v| interaction::from_section(ck, v))
                .transpose()?,
            story_params: get(story_params::NAME)
                .map(story_params::from_section)
                .transpose()?,
            readout_rows: get(readout_rows::NAME)
                .map(|v| readout_rows::from_section(ck, v, v1))
                .transpose()?,
        })
    }

    /// `m` with these parts: the readout replaced (same shape), the story read and the
    /// interaction block added, the story coefficients replaced (the model needs story memory).
    pub fn apply(self, mut m: Model) -> Result<Model> {
        fn e(name: &'static str) -> impl Fn(String) -> Error {
            move |s| Error::Format(format!("config.{name}: {s}"))
        }
        if let Some(r) = self.readout {
            if (r.din, r.v1) != (m.readout.din, m.readout.v1) {
                return bad(format!(
                    "config.{}: a readout of {} x {}; the model's is {} x {}",
                    readout_refit::NAME,
                    r.din + 1,
                    r.v1,
                    m.readout.din + 1,
                    m.readout.v1
                ));
            }
            if let Some(i) = r.w.iter().position(|x| !x.is_finite()) {
                return bad(format!(
                    "config.{}: a non-finite entry at {i}",
                    readout_refit::NAME
                ));
            }
            m.readout = r;
        }
        if self.story_read.is_some() {
            m = m
                .with_story_read(self.story_read)
                .map_err(e(story_read::NAME))?;
        }
        if self.interaction.is_some() {
            m = m
                .with_interaction(self.interaction)
                .map_err(e(interaction::NAME))?;
        }
        if let Some(p) = self.story_params {
            let Some(story) = m.story.take() else {
                return bad(format!(
                    "config.{}: the model has no story memory",
                    story_params::NAME
                ));
            };
            // consumed, not copied (the model is returned only on success)
            m.story = Some(story.into_params(p).map_err(e(story_params::NAME))?);
        }
        if self.readout_rows.is_some() {
            m = m
                .with_readout_rows(self.readout_rows)
                .map_err(e(readout_rows::NAME))?;
        }
        Ok(m)
    }
}
