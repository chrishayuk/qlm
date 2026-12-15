//! `config.readout_refit` (version 1): a refitted readout that replaces the base checkpoint's
//! (`w`, kept unchanged in the checkpoint).
//!
//! ```text
//! {"version": 1, "din": D, "vocab": V1}
//! readout_refit_w   <f8 [din + 1, vocab]   the last row the bias
//! ```

use super::fields::{bad, floats, Out, Sec};
use crate::model::source::Source;
use crate::readout::Readout;
use qlm_format::Result;
use serde_json::{json, Value};

pub(super) const NAME: &str = "readout_refit";

pub(super) fn to_section(r: &Readout, out: &mut Out) -> Value {
    out.float(&format!("{NAME}_w"), vec![r.din + 1, r.v1], r.w.clone());
    json!({"version": 1, "din": r.din, "vocab": r.v1})
}

pub(super) fn from_section(ck: &Source, v: &Value, v1: usize) -> Result<Readout> {
    let s = Sec::versioned(&format!("config.{NAME}"), v, &["version", "din", "vocab"])?;
    let (din, vocab) = (s.uint("din")? as usize, s.uint("vocab")? as usize);
    if vocab != v1 {
        return bad(format!(
            "{}.vocab {vocab}; the checkpoint has {v1} outcomes",
            s.name
        ));
    }
    let w = &floats(ck, &format!("{NAME}_w"), &[Some(din + 1), Some(v1)])?.data;
    if let Some(i) = w.iter().position(|x| !x.is_finite()) {
        return bad(format!("{NAME}_w has a non-finite entry at {i}"));
    }
    Ok(Readout {
        din,
        v1,
        w: w.clone(),
    })
}
