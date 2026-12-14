//! `config.readout_rows` (version 1, or 2 when a part is a decayed mean): readout terms over named rows
//! ([`crate::readout::rows`]).
//!
//! ```text
//! {"version": 1, "vocab": V1, "before": B,
//!  "tables": [{"name": "ew", "rows": R, "width": W}, ...],
//!  "terms": [{"parts": [{"lookup": "ew", "offset": 1}, ...]}, ...]}
//! a decayed-mean part (version 2): {"decayed_mean": "ew", "min_offset": 4, "decays": ["0.7", "0.9", ...]}
//!   (decays as shortest round-trip decimals); width decays x the table's width + 1
//! readout_rows_table_<name>   <f8 [rows, width]     one per table
//! readout_rows_term_<i>       <f8 [width, vocab]    one per term, i from 0; width = its parts' widths summed
//! ```

use super::fields::{bad, dec, floats, real, Out, Sec};
use crate::readout::rows::{ReadoutRows, RowPart, RowTable, RowTerm};
use qlm_format::{Checkpoint, Error, Result};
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
                    } => json!({
                        "decayed_mean": r.tables[*table].name,
                        "min_offset": min_offset,
                        "decays": decays.iter().map(|&l| dec(l)).collect::<Vec<_>>(),
                    }),
                })
                .collect();
            json!({"parts": parts})
        })
        .collect();
    // version 2 only when it is needed: an engine without decayed means refuses it rather than misreading it
    let version = if r.has_decay() { 2 } else { 1 };
    json!({"version": version, "vocab": r.v1(), "before": r.before, "tables": tables, "terms": terms})
}

fn list<'a>(s: &Sec<'a>, k: &str) -> Result<&'a Vec<Value>> {
    s.get(k)?
        .as_array()
        .ok_or(Error::Format(format!("{}.{k} must be a list", s.name)))
}

pub(super) fn from_section(ck: &Checkpoint, v: &Value, v1: usize) -> Result<ReadoutRows> {
    let s = Sec::new(
        &format!("config.{NAME}"),
        v,
        &["version", "vocab", "before", "tables", "terms"],
    )?;
    let version = s.uint("version")?;
    if version != 1 && version != 2 {
        return bad(format!("{}.version must be 1 or 2", s.name));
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
        let term = Sec::new(&format!("{}.terms[{i}]", s.name), term, &["parts"])?;
        let mut parts = Vec::new();
        let mut width = 0;
        for (j, p) in list(&term, "parts")?.iter().enumerate() {
            let at = format!("{}.parts[{j}]", term.name);
            let decayed = p.get("decayed_mean").is_some();
            if decayed && version < 2 {
                return bad(format!("{at}: a decayed mean in a version 1 section"));
            }
            let p = if decayed {
                Sec::new(&at, p, &["decayed_mean", "min_offset", "decays"])?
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
                RowPart::DecayedMean {
                    table,
                    min_offset: p.uint("min_offset")? as usize,
                    decays,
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
        terms.push(RowTerm { parts, w });
    }
    ReadoutRows::new(s.uint("before")? as usize, tables, terms, v1)
        .map_err(|e| Error::Format(format!("{}: {e}", s.name)))
}
