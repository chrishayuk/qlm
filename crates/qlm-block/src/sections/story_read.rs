//! `config.story_read` (version 1): the story read ([`crate::story::StoryRead`]), its fitted
//! value table, addressing and distance parts.
//!
//! ```text
//! {"version": 1, "window": W, "d": D, "din": DIN, "rank": R, "rows": V + 2, "distance": true}
//! story_read_values       <f8 [rows, d]       the value table VP
//! story_read_q            <f8 [din, rank]
//! story_read_k            <f8 [d, rank]
//! story_read_value_maps   <f8 [window, d, d]  only with "distance": true (M)
//! story_read_query_bias   <f8 [din, window]   (U)
//! story_read_bias         <f8 [window]        (beta)
//! ```

use super::fields::{bad, floats_kept, Out, Sec};
use crate::model::source::Source;
use crate::story::{DistanceParts, StoryRead, StoryReadParts};
use qlm_format::{Error, Result};
use serde_json::{json, Value};

pub(super) const NAME: &str = "story_read";

pub(super) fn to_section(r: &StoryRead, out: &mut Out) -> Value {
    let p = r.parts();
    let (w, d, din, rank) = (p.window, p.d, p.din, p.rank);
    out.float(
        &format!("{NAME}_values"),
        vec![r.rows(), d],
        p.values.clone(),
    );
    out.float(&format!("{NAME}_q"), vec![din, rank], p.q.clone());
    out.float(&format!("{NAME}_k"), vec![d, rank], p.k.clone());
    if let Some(dp) = &p.distance {
        out.float(
            &format!("{NAME}_value_maps"),
            vec![w, d, d],
            dp.value_maps.clone(),
        );
        out.float(
            &format!("{NAME}_query_bias"),
            vec![din, w],
            dp.query_bias.clone(),
        );
        out.float(&format!("{NAME}_bias"), vec![w], dp.bias.clone());
    }
    json!({"version": 1, "window": w, "d": d, "din": din, "rank": rank, "rows": r.rows(),
           "distance": p.distance.is_some()})
}

/// The read over a checkpoint whose embedding has `rows` rows (V + 2).
pub(super) fn from_section(ck: &Source, v: &Value, rows: usize) -> Result<StoryRead> {
    let _r = ck.reading(NAME);
    let s = Sec::versioned(
        &format!("config.{NAME}"),
        v,
        &["version", "window", "d", "din", "rank", "rows", "distance"],
    )?;
    let n = |k: &str| s.uint(k).map(|x| x as usize);
    let (window, d, din, rank) = (n("window")?, n("d")?, n("din")?, n("rank")?);
    if n("rows")? != rows {
        return bad(format!(
            "{}.rows {}; the checkpoint's embedding has {rows}",
            s.name,
            n("rows")?
        ));
    }
    let f = |k: &str, shape: &[usize]| -> Result<Vec<f64>> {
        let shape: Vec<Option<usize>> = shape.iter().map(|&x| Some(x)).collect();
        Ok(floats_kept(ck, &format!("{NAME}_{k}"), &shape)?.data)
    };
    let distance = if s.flag("distance")? {
        Some(DistanceParts {
            value_maps: f("value_maps", &[window, d, d])?,
            query_bias: f("query_bias", &[din, window])?,
            bias: f("bias", &[window])?,
        })
    } else {
        for k in ["value_maps", "query_bias", "bias"] {
            if ck.array(&format!("{NAME}_{k}")).is_ok() {
                return bad(format!("{NAME}_{k} without {}.distance (true)", s.name));
            }
        }
        None
    };
    StoryRead::new(StoryReadParts {
        window,
        d,
        din,
        rank,
        values: f("values", &[rows, d])?,
        q: f("q", &[din, rank])?,
        k: f("k", &[d, rank])?,
        distance,
    })
    .map_err(|e| Error::Format(format!("{}: {e}", s.name)))
}
