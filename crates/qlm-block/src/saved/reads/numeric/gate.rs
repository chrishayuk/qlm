//! A counted gate: how often reading was right at each key, and the numbers that smooth it.
use crate::saved::{
    content::counts::{self, GATE},
    content::table::Words,
    content::vocabulary,
    draft::Draft,
    revision::{field, real, uint, Revision},
    schema::{label, role},
    Result,
};
use crate::{CountedGate, GateParams, OrderRows};
use knotrail::{ordered2::Value, Id};

const POOL: &str = "vocabulary_words";
const GATE_NAMES: [&str; 7] = [POOL, "a", "b", "s", "width", "coarse_length", "min_weight"];
/// A gate's keys pack places in its pool: the vocabulary's first words, then its own.
pub fn write(draft: &mut Draft, words: Words<'_>, g: &CountedGate) -> Result<Id> {
    let (p, pool) = (g.params(), g.pool());
    let shared = pool
        .iter()
        .zip(words.words)
        .take_while(|(a, b)| a == b)
        .count();
    let n = |n: usize| Value::Uint(n as u64);
    let values = [
        n(shared),
        Value::Float(p.a),
        Value::Float(p.b),
        Value::Float(p.s),
        n(p.width),
        n(p.coarse_len),
        Value::Float(p.min_lam),
    ];
    let node = draft.node(
        label::GATE,
        &GATE_NAMES.into_iter().zip(values).collect::<Vec<_>>(),
    )?;
    let (more, _) = vocabulary::write(draft, &pool[shared..])?;
    draft.link(node, role::VOCABULARY, more)?;
    let (keys, seen, hit) = g.fine_counts();
    let rows = OrderRows {
        ctx: keys.to_vec(),
        next: seen.to_vec(),
        count: hit.to_vec(),
    };
    let counts = counts::write(draft, words, GATE, &rows)?;
    draft.link(node, role::COUNTS, counts)?;
    Ok(node)
}
pub fn read(saved: &Revision<'_>, id: Id, words: Words<'_>) -> Result<CountedGate> {
    let node = saved.node(
        id,
        label::GATE,
        &GATE_NAMES,
        &[role::VOCABULARY, role::COUNTS],
    )?;
    let (n, x) = (
        |name| field(&node, name, uint),
        |name| field(&node, name, real),
    );
    let shared = words
        .words
        .get(..n(POOL)?)
        .ok_or("a gate with more words than the vocabulary")?;
    let more = vocabulary::read(saved, saved.one(id, role::VOCABULARY)?)?.0;
    let rows = counts::read(saved, saved.one(id, role::COUNTS)?, words, GATE)?;
    let params = GateParams {
        a: x("a")?,
        b: x("b")?,
        s: x("s")?,
        width: n("width")?,
        coarse_len: n("coarse_length")?,
        min_lam: x("min_weight")?,
    };
    Ok(CountedGate::from_packed(
        &[shared, &more].concat(),
        rows.ctx,
        rows.next,
        rows.count,
        params,
    )?)
}
