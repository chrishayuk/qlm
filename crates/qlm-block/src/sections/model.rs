//! The **model sections**: parts of the base model itself that a checkpoint carries on top of
//! its base arrays, read by [`crate::Model::from_checkpoint`] (unlike the composition sections,
//! which are data for a composed session).
//!
//! | section | feature | content |
//! |---|---|---|
//! | `story_params` | `story-params/1` | story-memory coefficients replacing `config.story.params` ([`story_params`](super::story_params)) |
//!
//! The model is the base model with the coefficients replaced, exactly as `StoryMemory::with_params`
//! does it in memory. A checkpoint without them loads as before.

use super::fields::bad;
use super::story_params;
use crate::story::StoryParams;
use crate::Model;
use qlm_format::{Checkpoint, Error, Result};

/// (section name, feature) of every model section.
pub const MODEL_FEATURES: &[(&str, &str)] = &[(story_params::NAME, "story-params/1")];

/// The model sections of a checkpoint (all optional).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ModelSections {
    pub story_params: Option<StoryParams>,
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
        let get = |n: &str| ck.config(n);
        Ok(ModelSections {
            story_params: get(story_params::NAME)
                .map(story_params::from_section)
                .transpose()?,
        })
    }

    /// `m` with these parts: the story coefficients replaced (the model needs story memory).
    pub fn apply(self, mut m: Model) -> Result<Model> {
        fn e(name: &'static str) -> impl Fn(String) -> Error {
            move |s| Error::Format(format!("config.{name}: {s}"))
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
        Ok(m)
    }
}
