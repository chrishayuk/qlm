//! `config.readout_rows` (version 1; 2 when a part is a decayed mean; 3 when a decayed mean has an origin
//! policy; 4 when a term has a target filter or excludes recent ids): readout terms over named rows ([`crate::readout::rows`]).
//!
//! ```text
//! {"version": 1, "vocab": V1, "before": B,
//!  "tables": [{"name": "ew", "rows": R, "width": W}, ...],
//!  "terms": [{"parts": [{"lookup": "ew", "offset": 1}, ...]}, ...]}
//! a decayed-mean part (version 2): {"decayed_mean": "ew", "min_offset": 4, "decays": ["0.7", "0.9", ...]}
//!   (decays as shortest round-trip decimals); width decays x the table's width + 1
//! with an origin policy (version 3), one of: "origins": ["observed", ...] (mode names or "unstated": weight 1,
//!   the rest 0), or "origin_weight": {"observed": "1", "statistical": "0.25", ..., "unstated": "0"} (every
//!   mode and "unstated", decimal strings)
//! a term filtered to the story's unseen outcomes (version 4, engine requirement 34):
//!   {"parts": [...], "target_filter": "unseen_in_story"}; absent: every outcome;
//!   or "unattested_after_prev" (ids with no order-2 row after the previous pushed id, a composition's exact memory)
//! the recency brake (version 4): {"parts": [...], "exclude_recent": k}: nothing at the last k pushed ids (END
//!   included, no reset at sentence ends), with the target filter by AND; absent: none
//! readout_rows_table_<name>   <f8 [rows, width]     one per table
//! readout_rows_term_<i>       <f8 [width, vocab]    one per term, i from 0; width = its parts' widths summed
//! ```

use super::fields::{bad, dec, floats, real, Out, Sec};
use crate::model::source::Source;
use crate::readout::rows::{OriginWeights, ReadoutRows, RowPart, RowTable, RowTerm, Target};
use qlm_format::{Error, Result};
use serde_json::{json, Value};

pub(super) const NAME: &str = "readout_rows";

pub(super) fn to_section(r: &ReadoutRows, out: &mut Out) -> Value {
    let tables: Vec<Value> = (r.tables.iter())
        .map(|t| {
            out.float(
                &format!("{NAME}_table_{}", t.name),
                vec![t.rows, t.width],
                t.data.clone(),
            );
            json!({"name": t.name, "rows": t.rows, "width": t.width})
        })
        .collect();
    let terms: Vec<Value> = (r.terms.iter().enumerate())
        .map(|(i, term)| {
            out.float(
                &format!("{NAME}_term_{i}"),
                vec![term.w.len() / r.v1(), r.v1()],
                term.w.clone(),
            );
            let parts: Vec<Value> = (term.parts.iter())
                .map(|p| match p {
                    RowPart::Lookup { table, offset } => {
                        json!({"lookup": r.tables[*table].name, "offset": offset})
                    }
                    RowPart::DecayedMean {
                        table,
                        min_offset,
                        decays,
                        origins,
                    } => {
                        let mut v = json!({
                            "decayed_mean": r.tables[*table].name,
                            "min_offset": min_offset,
                            "decays": decays.iter().map(|&l| dec(l)).collect::<Vec<_>>(),
                        });
                        if let Some(o) = origins {
                            v["origin_weight"] = origin_weight(o);
                        }
                        v
                    }
                })
                .collect();
            let mut v = json!({"parts": parts});
            if let Some(f) = term.target.name() {
                v["target_filter"] = json!(f);
            }
            if term.exclude_recent > 0 {
                v["exclude_recent"] = json!(term.exclude_recent);
            }
            v
        })
        .collect();
    // each version only when it is needed: an engine without decayed means (or origin policies) refuses the
    // section rather than misreading it
    let version = if r.has_target_filter() || r.exclude_reach() > 0 {
        4
    } else if r.has_origin_policy() {
        3
    } else if r.has_decay() {
        2
    } else {
        1
    };
    json!({"version": version, "vocab": r.v1(), "before": r.before, "tables": tables, "terms": terms})
}

/// An origin policy as written: every origin's weight, by name (the canonical form; "origins" lists are read as
/// the weights they mean).
fn origin_weight(o: &OriginWeights) -> Value {
    Value::Object(
        o.named()
            .map(|(n, x)| (n.to_string(), json!(dec(x))))
            .collect(),
    )
}

fn origins_of(p: &Sec<'_>) -> Result<Option<OriginWeights>> {
    let e = |m: String| Error::Format(format!("{}: {m}", p.name));
    match (p.opt("origins"), p.opt("origin_weight")) {
        (None, None) => Ok(None),
        (Some(_), Some(_)) => Err(e("both origins and origin_weight".into())),
        (Some(v), None) => {
            let names = (v
                .as_array()
                .ok_or(e("origins must be a list".into()))?
                .iter())
            .map(|x| x.as_str().ok_or(e("an origin must be a name".into())))
            .collect::<Result<Vec<_>>>()?;
            OriginWeights::only(&names).map(Some).map_err(e)
        }
        (None, Some(v)) => {
            let m = v
                .as_object()
                .ok_or(e("origin_weight must be an object".into()))?;
            let w = (m.iter())
                .map(|(k, x)| {
                    Ok((
                        k.as_str(),
                        real(x, &format!("{}.origin_weight.{k}", p.name))?,
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
            OriginWeights::weighted(&w).map(Some).map_err(e)
        }
    }
}

fn list<'a>(s: &Sec<'a>, k: &str) -> Result<&'a Vec<Value>> {
    s.get(k)?
        .as_array()
        .ok_or(Error::Format(format!("{}.{k} must be a list", s.name)))
}

pub(super) fn from_section(ck: &Source, v: &Value, v1: usize) -> Result<ReadoutRows> {
    let s = Sec::new(
        &format!("config.{NAME}"),
        v,
        &["version", "vocab", "before", "tables", "terms"],
    )?;
    let version = s.uint("version")?;
    if !(1..=4).contains(&version) {
        return bad(format!("{}.version must be 1, 2, 3 or 4", s.name));
    }
    if s.uint("vocab")? as usize != v1 {
        return bad(format!(
            "{}.vocab {}; the checkpoint has {v1} outcomes",
            s.name,
            s.uint("vocab")?
        ));
    }
    let mut tables = Vec::new();
    for (i, t) in list(&s, "tables")?.iter().enumerate() {
        let t = Sec::new(
            &format!("{}.tables[{i}]", s.name),
            t,
            &["name", "rows", "width"],
        )?;
        let (name, rows, width) = (
            t.text("name")?,
            t.uint("rows")? as usize,
            t.uint("width")? as usize,
        );
        let data = floats(
            ck,
            &format!("{NAME}_table_{name}"),
            &[Some(rows), Some(width)],
        )?
        .data
        .clone();
        tables.push(RowTable {
            name: name.into(),
            rows,
            width,
            data,
        });
    }
    let mut terms = Vec::new();
    for (i, term) in list(&s, "terms")?.iter().enumerate() {
        let term = Sec::new(
            &format!("{}.terms[{i}]", s.name),
            term,
            &["parts", "target_filter", "exclude_recent"],
        )?;
        // the recency brake (requirement 34): a count of the last pushed ids the term adds nothing at
        let exclude_recent = match term.opt("exclude_recent") {
            None => 0,
            Some(_) if version < 4 => {
                return bad(format!(
                    "{}: exclude_recent in a version {version} section",
                    term.name
                ))
            }
            Some(k) => match k.as_u64() {
                Some(k) if k > 0 => k as usize,
                _ => {
                    return bad(format!(
                        "{}.exclude_recent must be a positive count",
                        term.name
                    ))
                }
            },
        };
        let target = match term.opt("target_filter") {
            None => Target::All,
            Some(_) if version < 4 => {
                return bad(format!(
                    "{}: a target filter in a version {version} section",
                    term.name
                ))
            }
            Some(f) => Target::of_name(f.as_str().ok_or(Error::Format(format!(
                "{}.target_filter must be a name",
                term.name
            )))?)
            .map_err(|e| Error::Format(format!("{}: {e}", term.name)))?,
        };
        let mut parts = Vec::new();
        let mut width = 0;
        for (j, p) in list(&term, "parts")?.iter().enumerate() {
            let at = format!("{}.parts[{j}]", term.name);
            let decayed = p.get("decayed_mean").is_some();
            if decayed && version < 2 {
                return bad(format!("{at}: a decayed mean in a version 1 section"));
            }
            let p = if decayed {
                Sec::new(
                    &at,
                    p,
                    &[
                        "decayed_mean",
                        "min_offset",
                        "decays",
                        "origins",
                        "origin_weight",
                    ],
                )?
            } else {
                Sec::new(&at, p, &["lookup", "offset"])?
            };
            let name = p.text(if decayed { "decayed_mean" } else { "lookup" })?;
            let table = (tables.iter().position(|t| t.name == name))
                .ok_or(Error::Format(format!("{}: no table {name:?}", p.name)))?;
            let part = if decayed {
                let decays = (list(&p, "decays")?.iter())
                    .map(|v| real(v, &format!("{}.decays", p.name)))
                    .collect::<Result<Vec<_>>>()?;
                let origins = origins_of(&p)?;
                if origins.is_some() && version < 3 {
                    return bad(format!(
                        "{at}: an origin policy in a version {version} section"
                    ));
                }
                RowPart::DecayedMean {
                    table,
                    min_offset: p.uint("min_offset")? as usize,
                    decays,
                    origins,
                }
            } else {
                RowPart::Lookup {
                    table,
                    offset: p.uint("offset")? as usize,
                }
            };
            width += match &part {
                RowPart::Lookup { .. } => tables[table].width,
                RowPart::DecayedMean { decays, .. } => decays.len() * tables[table].width + 1,
            };
            parts.push(part);
        }
        let w = floats(ck, &format!("{NAME}_term_{i}"), &[Some(width), Some(v1)])?
            .data
            .clone();
        terms.push(RowTerm {
            parts,
            w,
            target,
            exclude_recent,
        });
    }
    ReadoutRows::new(s.uint("before")? as usize, tables, terms, v1)
        .map_err(|e| Error::Format(format!("{}: {e}", s.name)))
}
