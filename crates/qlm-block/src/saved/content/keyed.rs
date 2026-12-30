//! Learned numbers at keys: each row is a key of whole numbers, and what was learned there. The keys' parts are named,
//! and hold words' rows, so the whole table follows the vocabulary.
use crate::saved::{
    content::table::{decode, encode, sound, Number, Words},
    draft::Draft,
    revision::{bytes, field, text, uint, Revision},
    schema::{label, name, role},
    Result,
};
use knotrail::{ordered2::Value, Id};

const KEY_WIDTH: &str = "key_width";
const VALUE_WIDTH: &str = "value_width";
const PARTS: &str = "parts";
const KEYS: &str = "keys";

/// The rows of a table, each with a key of `key` parts and `value` numbers.
#[derive(Debug, Default, PartialEq)]
pub struct Rows {
    pub key: usize,
    pub value: usize,
    pub keys: Vec<i64>,
    pub values: Vec<f64>,
}
impl Rows {
    /// From any order: the rows are sorted by key, and a key that comes twice is refused.
    pub fn new(key: usize, value: usize, mut rows: Vec<(Vec<i64>, Vec<f64>)>) -> Result<Self> {
        rows.sort_by(|a, b| a.0.cmp(&b.0));
        if rows.iter().any(|(k, v)| k.len() != key || v.len() != value)
            || rows.windows(2).any(|w| w[0].0 == w[1].0)
        {
            return Err("rows of one width, each key once".into());
        }
        let (keys, values): (Vec<_>, Vec<_>) = rows.into_iter().unzip();
        Ok(Rows {
            key,
            value,
            keys: keys.concat(),
            values: values.concat(),
        })
    }
    pub fn iter(&self) -> impl Iterator<Item = (&[i64], &[f64])> {
        self.keys
            .chunks(self.key)
            .zip(self.values.chunks(self.value))
    }
}

/// `parts` says what the parts of a key are.
pub fn write(draft: &mut Draft, words: Words<'_>, parts: &str, rows: &Rows) -> Result<Id> {
    sound(&rows.values)?;
    let n = rows.values.len() / rows.value;
    let table = draft.node(
        label::KEYED,
        &[
            (name::ROWS, Value::Uint(n as u64)),
            (KEY_WIDTH, Value::Uint(rows.key as u64)),
            (VALUE_WIDTH, Value::Uint(rows.value as u64)),
            (PARTS, Value::Text(parts)),
        ],
    )?;
    words.follow(draft, table)?;
    let step = (draft.block_bytes / (rows.key * i64::SIZE + rows.value * f64::SIZE)).max(1);
    for (k, v) in rows
        .keys
        .chunks(step * rows.key)
        .zip(rows.values.chunks(step * rows.value))
    {
        let fields = [
            (KEYS, Value::Bytes(&encode(k))),
            (name::VALUES, Value::Bytes(&encode(v))),
        ];
        let block = draft.node(label::BLOCK, &fields)?;
        draft.link(table, role::BLOCK, block)?;
    }
    Ok(table)
}

pub fn read(saved: &Revision<'_>, table: Id, words: Words<'_>, parts: &str) -> Result<Rows> {
    let names = [name::ROWS, KEY_WIDTH, VALUE_WIDTH, PARTS];
    let node = saved.node(
        table,
        label::KEYED,
        &names,
        &[role::ROWS_FOLLOW, role::BLOCK],
    )?;
    if field(&node, PARTS, text)? != parts {
        return Err(format!("the keys of {table} are not {parts}").into());
    }
    words.check(saved, table)?;
    let (n, key, value) = (
        field(&node, name::ROWS, uint)?,
        field(&node, KEY_WIDTH, uint)?,
        field(&node, VALUE_WIDTH, uint)?,
    );
    let mut rows = Rows {
        key,
        value,
        ..Rows::default()
    };
    for id in saved.uses(table, role::BLOCK)? {
        let block = saved.node(id, label::BLOCK, &[KEYS, name::VALUES], &[])?;
        rows.keys.extend(decode::<i64>(field(&block, KEYS, bytes)?));
        rows.values
            .extend(decode::<f64>(field(&block, name::VALUES, bytes)?));
    }
    sound(&rows.values)?;
    let whole =
        key > 0 && value > 0 && rows.keys.len() == n * key && rows.values.len() == n * value;
    let ascending = || rows.keys.chunks(key).is_sorted_by(|a, b| a < b);
    match whole && ascending() {
        true => Ok(rows),
        false => Err(format!("{table} does not have {n} rows in key order").into()),
    }
}
