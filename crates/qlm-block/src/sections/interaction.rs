//! `config.interaction` (version 1): the interaction block ([`crate::interact::Interaction`]).
//!
//! ```text
//! {"version": 1, "din": DIN, "rank": M, "dout": DOUT, "at": AT}
//! interaction_mu  <f8 [din]       interaction_sd  <f8 [din]
//! interaction_p   <f8 [din, rank] interaction_r   <f8 [din, rank]
//! interaction_o   <f8 [rank, dout]
//! ```

use super::fields::{floats_kept, Out, Sec};
use crate::interact::{Interaction, InteractionParts};
use crate::model::source::Source;
use qlm_format::{Error, Result};
use serde_json::{json, Value};

pub(super) const NAME: &str = "interaction";

pub(super) fn to_section(b: &Interaction, out: &mut Out) -> Value {
    let p = b.parts();
    out.float(&format!("{NAME}_mu"), vec![p.din], p.mu);
    out.float(&format!("{NAME}_sd"), vec![p.din], p.sd);
    out.float(&format!("{NAME}_p"), vec![p.din, p.rank], p.p);
    out.float(&format!("{NAME}_r"), vec![p.din, p.rank], p.r);
    out.float(&format!("{NAME}_o"), vec![p.rank, p.dout], p.o);
    json!({"version": 1, "din": p.din, "rank": p.rank, "dout": p.dout, "at": p.at})
}

pub(super) fn from_section(ck: &Source, v: &Value) -> Result<Interaction> {
    let _r = ck.reading(NAME);
    let s = Sec::versioned(
        &format!("config.{NAME}"),
        v,
        &["version", "din", "rank", "dout", "at"],
    )?;
    let n = |k: &str| s.uint(k).map(|x| x as usize);
    let (din, rank, dout) = (n("din")?, n("rank")?, n("dout")?);
    let f = |k: &str, shape: &[usize]| -> Result<Vec<f64>> {
        let shape: Vec<Option<usize>> = shape.iter().map(|&x| Some(x)).collect();
        Ok(floats_kept(ck, &format!("{NAME}_{k}"), &shape)?.data)
    };
    Interaction::new(InteractionParts {
        din,
        rank,
        dout,
        at: n("at")?,
        mu: f("mu", &[din])?,
        sd: f("sd", &[din])?,
        p: f("p", &[din, rank])?,
        r: f("r", &[din, rank])?,
        o: f("o", &[rank, dout])?,
    })
    .map_err(|e| Error::Format(format!("{}: {e}", s.name)))
}
