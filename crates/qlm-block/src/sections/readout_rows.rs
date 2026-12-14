//! `config.readout_rows` (version 1): readout terms over named rows ([`crate::readout::rows`]).
//!
//! ```text
//! {"version": 1, "vocab": V1, "before": B,
//!  "tables": [{"name": "ew", "rows": R, "width": W}, ...],
//!  "terms": [{"parts": [{"lookup": "ew", "offset": 1}, ...]}, ...]}
//! readout_rows_table_<name>   <f8 [rows, width]     one per table
//! readout_rows_term_<i>       <f8 [width, vocab]    one per term, i from 0; width = its parts' widths summed
//! ```

use super::fields::{bad, floats, Out, Sec};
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
                .map(|p| {
                    let RowPart::Lookup { table, offset } = *p;
                    json!({"lookup": r.tables[table].name, "offset": offset})
                })
                .collect();
            json!({"parts": parts})
        })
        .collect();
    json!({"version": 1, "vocab": r.v1(), "before": r.before, "tables": tables, "terms": terms})
}

fn list<'a>(s: &Sec<'a>, k: &str) -> Result<&'a Vec<Value>> {
    s.get(k)?
        .as_array()
        .ok_or(Error::Format(format!("{}.{k} must be a list", s.name)))
}

pub(super) fn from_section(ck: &Checkpoint, v: &Value, v1: usize) -> Result<ReadoutRows> {
    let s = Sec::versioned(
        &format!("config.{NAME}"),
        v,
        &["version", "vocab", "before", "tables", "terms"],
    )?;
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
            let p = Sec::new(
                &format!("{}.parts[{j}]", term.name),
                p,
                &["lookup", "offset"],
            )?;
            let name = p.text("lookup")?;
            let table = (tables.iter().position(|t| t.name == name))
                .ok_or(Error::Format(format!("{}: no table {name:?}", p.name)))?;
            width += tables[table].width;
            parts.push(RowPart::Lookup {
                table,
                offset: p.uint("offset")? as usize,
            });
        }
        let w = floats(ck, &format!("{NAME}_term_{i}"), &[Some(width), Some(v1)])?
            .data
            .clone();
        terms.push(RowTerm { parts, w });
    }
    ReadoutRows::new(s.uint("before")? as usize, tables, terms, v1)
        .map_err(|e| Error::Format(format!("{}: {e}", s.name)))
}
