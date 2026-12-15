//! `config.exact_memory` (version 1): the exact-context memory's tables and parameters.
//!
//! ```text
//! {"version": 1, "vocab": V1, "order": N, "key_bits": B, "discount": "0.75", "floor": "0.01"}
//! exact_memory_ctx_{k}    <u8 [rows_k]  packed context keys (B bits per token, oldest highest)
//! exact_memory_next_{k}   <u4 [rows_k]  next token
//! exact_memory_count_{k}  <u4 [rows_k]  count (order N) or continuation count (lower orders)
//! ```
//! for k = 1..=N, rows sorted by (context, next), as [`ExactMemory::tables`] gives them.

use super::fields::{bad, dec, u4, u8s, Out, Sec};
use crate::exact::{key_bits, ExactConfig, ExactMemory, OrderRows};
use crate::model::source::Source;
use qlm_format::{IntData, Result};
use serde_json::{json, Value};

pub(super) const NAME: &str = "exact_memory";
const FIELDS: &[&str] = &["version", "vocab", "order", "key_bits", "discount", "floor"];

pub(super) fn to_section(m: &ExactMemory, out: &mut Out) -> Value {
    let c = m.config();
    for (i, o) in m.tables().iter().enumerate() {
        let k = i + 1;
        let n = o.len();
        out.int(
            &format!("{NAME}_ctx_{k}"),
            vec![n],
            IntData::U8(o.ctx.clone()),
        );
        out.int(
            &format!("{NAME}_next_{k}"),
            vec![n],
            IntData::U4(o.next.clone()),
        );
        out.int(
            &format!("{NAME}_count_{k}"),
            vec![n],
            IntData::U4(o.count.clone()),
        );
    }
    json!({"version": 1, "vocab": m.vocab(), "order": c.order, "key_bits": m.bits(),
           "discount": dec(c.discount), "floor": dec(c.floor)})
}

pub(super) fn from_section(ck: &Source, v: &Value, v1: usize) -> Result<ExactMemory> {
    let _r = ck.reading(NAME);
    let s = Sec::versioned(&format!("config.{NAME}"), v, FIELDS)?;
    let vocab = s.uint("vocab")? as usize;
    if vocab != v1 {
        return bad(format!(
            "{}.vocab {vocab}; the checkpoint has {v1} outcomes",
            s.name
        ));
    }
    let bits = s.uint("key_bits")?;
    if bits != key_bits(vocab) as u64 {
        return bad(format!(
            "{}.key_bits {bits}; vocabulary {vocab} packs {} bits",
            s.name,
            key_bits(vocab)
        ));
    }
    let config = ExactConfig {
        order: s.uint("order")? as usize,
        discount: s.real("discount")?,
        floor: s.real("floor")?,
    };
    let mut orders = Vec::with_capacity(config.order);
    for k in 1..=config.order {
        let ctx = u8s(ck, &format!("{NAME}_ctx_{k}"), &[None])?;
        let n = ctx.len();
        orders.push(OrderRows {
            ctx,
            next: u4(ck, &format!("{NAME}_next_{k}"), &[Some(n)])?,
            count: u4(ck, &format!("{NAME}_count_{k}"), &[Some(n)])?,
        });
    }
    ExactMemory::from_tables(vocab, config, orders)
        .map_err(|e| qlm_format::Error::Format(format!("{}: {e}", s.name)))
}
