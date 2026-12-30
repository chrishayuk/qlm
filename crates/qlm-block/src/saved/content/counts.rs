//! Counted keys: a key and two whole numbers, in parallel columns, in key order.
//!
//! **A decision with figures, not a carry-over:** each counted continuation is a relation from a context to a word.
//! As a use of its own it would cost about 60 bytes in Knotrail's own measurements against 16 here, so the 49 million
//! of the frozen model would be about 3 GB and not 0.8. They stay columns until something needs to address one.
use crate::saved::{
    content::table::{decode, encode, whole, Number, Words},
    draft::Draft,
    revision::{field, uint, Revision},
    schema::{label, name, role},
    Result,
};
use crate::OrderRows;
use knotrail::{ordered2::Value, Id};

/// What the three columns are.
pub type Names = [&'static str; 3];
/// The exact memory's: a context, the word that followed it, and how often.
pub const CONTINUATIONS: Names = ["context", "next", "count"];
/// A gate's: a key, how often it was seen, and how often reading there was right.
pub const GATE: Names = ["key", "seen", "hit"];
const ROW: usize = u64::SIZE + u32::SIZE + u32::SIZE;

pub fn write(draft: &mut Draft, words: Words<'_>, names: Names, rows: &OrderRows) -> Result<Id> {
    let n = rows.next.len();
    let counts = draft.node(label::COUNTS, &[(name::ROWS, Value::Uint(n as u64))])?;
    words.follow(draft, counts)?;
    let step = (draft.block_bytes / ROW).max(1);
    for at in (0..n).step_by(step) {
        let part = at..n.min(at + step);
        let columns = [
            encode(&rows.ctx[part.clone()]),
            encode(&rows.next[part.clone()]),
            encode(&rows.count[part]),
        ];
        let fields: Vec<_> = names
            .into_iter()
            .zip(columns.iter().map(|c| Value::Bytes(c)))
            .collect();
        let block = draft.node(label::BLOCK, &fields)?;
        draft.link(counts, role::BLOCK, block)?;
    }
    Ok(counts)
}

pub fn read(saved: &Revision<'_>, counts: Id, words: Words<'_>, names: Names) -> Result<OrderRows> {
    let node = saved.node(
        counts,
        label::COUNTS,
        &[name::ROWS],
        &[role::ROWS_FOLLOW, role::BLOCK],
    )?;
    let n = field(&node, name::ROWS, uint)?;
    words.check(saved, counts)?;
    let (mut ctx, mut next, mut count) = (vec![], vec![], vec![]);
    for id in saved.uses(counts, role::BLOCK)? {
        let block = saved.node(id, label::BLOCK, &names, &[])?;
        ctx.extend(decode::<u64>(whole(&block, names[0], u64::SIZE)?));
        next.extend(decode::<u32>(whole(&block, names[1], u32::SIZE)?));
        count.extend(decode::<u32>(whole(&block, names[2], u32::SIZE)?));
    }
    match [ctx.len(), next.len(), count.len()] == [n; 3] {
        true => Ok(OrderRows { ctx, next, count }),
        false => Err(format!("counts {counts} do not have {n} rows").into()),
    }
}
