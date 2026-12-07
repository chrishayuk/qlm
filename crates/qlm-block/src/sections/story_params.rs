//! `config.story_params` (version 1): story-memory coefficients that replace the base
//! checkpoint's (`config.story.params`, kept unchanged in the checkpoint).
//!
//! ```text
//! {"version": 1, "cache_content": "2.72", "cache_stop": "0.43", "trigger": "1.48",
//!  "signed": "2.01", "in_sentence": "0.53"}
//! ```

use super::fields::{bad, dec, Sec};
use crate::story::StoryParams;
use qlm_format::Result;
use serde_json::{json, Value};

pub(super) const NAME: &str = "story_params";

pub(super) fn to_section(p: &StoryParams) -> Value {
    json!({"version": 1, "cache_content": dec(p.cache_content), "cache_stop": dec(p.cache_stop),
           "trigger": dec(p.trigger), "signed": dec(p.signed), "in_sentence": dec(p.in_sentence)})
}

pub(super) fn from_section(v: &Value) -> Result<StoryParams> {
    let s = Sec::versioned(
        &format!("config.{NAME}"),
        v,
        &[
            "version",
            "cache_content",
            "cache_stop",
            "trigger",
            "signed",
            "in_sentence",
        ],
    )?;
    let p = StoryParams {
        cache_content: s.real("cache_content")?,
        cache_stop: s.real("cache_stop")?,
        trigger: s.real("trigger")?,
        signed: s.real("signed")?,
        in_sentence: s.real("in_sentence")?,
    };
    if p.as_array().iter().any(|x| !x.is_finite()) {
        return bad(format!("{}: coefficients must be finite", s.name));
    }
    Ok(p)
}
