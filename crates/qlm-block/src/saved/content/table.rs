//! Learned numbers. A table is a node that says what its rows and places are; its rows lie in order in blocks small
//! enough for a declaration. Changing one row writes one block again.
use crate::saved::{
    content::vocabulary,
    draft::Draft,
    refusal::narrowed,
    revision::{bytes, digest, field, text, uint, Node, Revision},
    schema::{axis, label, name, role},
    Refusal, Result,
};
use knotrail::{ordered2::Value, Id, Pin};

/// The most bytes of numbers a block can have: a declaration is at most 64 KiB with its label and property names.
pub const MOST_BLOCK_BYTES: usize = 65_000;
/// Every number is stored with its least significant byte first.
pub trait Number: Copy + 'static {
    const SIZE: usize = size_of::<Self>();
    const NAME: &'static str;
    /// Whether a model may hold it.
    fn is_sound(self) -> bool;
    fn put(self, out: &mut Vec<u8>);
    fn get(bytes: &[u8]) -> Self;
}
macro_rules! numbers {
    ($($t:ty: $name:literal, $sound:expr;)*) => {$(impl Number for $t {
        const NAME: &'static str = $name;
        fn is_sound(self) -> bool { $sound(self) }
        fn put(self, out: &mut Vec<u8>) { out.extend(self.to_le_bytes()) }
        fn get(bytes: &[u8]) -> Self { <$t>::from_le_bytes(bytes.try_into().expect("SIZE bytes")) }
    })*};
}
numbers!(u8: "u8", |_| true; u16: "u16_le", |_| true; u32: "u32_le", |_| true; u64: "u64_le", |_| true; i64: "i64_le", |_| true; f64: "f64_le", f64::is_finite;);

pub fn encode<T: Number>(values: &[T]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * T::SIZE);
    values.iter().for_each(|v| v.put(&mut out));
    out
}
pub fn decode<T: Number + 'static>(bytes: &[u8]) -> impl Iterator<Item = T> + '_ {
    let at = |i: usize| T::get(&bytes[i * T::SIZE..(i + 1) * T::SIZE]);
    (0..bytes.len() / T::SIZE).map(at)
}

/// The vocabulary that rows about words follow.
#[derive(Clone, Copy)]
pub struct Words<'a> {
    pub id: Id,
    pub words: &'a [String],
    /// The node of each word and then of END, in the order of the outcomes.
    pub nodes: &'a [Id],
    pub digest: Pin,
}
impl<'a> Words<'a> {
    pub fn new(id: Id, words: &'a [String], nodes: &'a [Id]) -> Self {
        Words {
            id,
            words,
            nodes,
            digest: vocabulary::digest(words),
        }
    }
    /// Notes on `table` that its rows, or the words in them, follow this vocabulary.
    pub fn follow(&self, draft: &mut Draft, table: Id) -> Result<()> {
        let order = [(name::WORDS, Value::Bytes(&self.digest))];
        Ok(draft.link_with(table, role::ROWS_FOLLOW, self.id, &order)?)
    }
    /// The node of the word with this row, or of END: what says `word` points at it, and not at its row.
    pub fn node(&self, word: u32) -> Result<Id> {
        let id = self.nodes.get(word as usize).copied();
        id.ok_or_else(|| format!("{word} is no word's row, nor END's").into())
    }
    /// The row of the word at `node`.
    pub fn row(&self, node: Id) -> Result<u32> {
        let row = self.nodes.iter().position(|&n| n == node);
        let row = row.ok_or_else(|| format!("node {node} is no word of this vocabulary"))?;
        narrowed("a word's row", row)
    }
    /// Refuses a table that was written for another vocabulary, or for these words in another order.
    pub fn check(&self, saved: &Revision<'_>, table: Id) -> Result<()> {
        let follows = saved.maybe_noted(table, role::ROWS_FOLLOW, name::WORDS)?;
        let follows = follows.and_then(|(target, words)| Some((target, digest(words)?)));
        match follows == Some((self.id, self.digest)) {
            true => Ok(()),
            false => {
                Err(format!("the rows of node {table} follow other words, or another order").into())
            }
        }
    }
}

/// What a table's rows and the places in a row are.
#[derive(Clone, Copy)]
pub struct Shape {
    pub row_is: &'static str,
    pub place_is: &'static str,
}
fn is_words(row_is: &str) -> bool {
    [axis::WORDS, axis::OUTCOMES, axis::INPUTS].contains(&row_is)
}
/// Whether `n` numbers are `rows` whole rows of `width`, and one for each word where the rows are about words.
fn fits(shape: Shape, words: Words<'_>, n: usize, rows: usize, width: usize) -> bool {
    let special = match shape.row_is {
        axis::OUTCOMES => 1,
        axis::INPUTS => 2,
        _ => 0,
    };
    width > 0
        && rows.checked_mul(width) == Some(n)
        && (!is_words(shape.row_is) || rows == words.words.len() + special)
}

/// `values` in rows of `width`.
pub fn write<T: Number>(
    draft: &mut Draft,
    shape: Shape,
    words: Words<'_>,
    width: usize,
    values: &[T],
) -> Result<Id> {
    sound(values)?;
    let n = values.len();
    let rows = n.checked_div(width).unwrap_or(0);
    if !fits(shape, words, n, rows, width) {
        return Err(format!(
            "{n} numbers are no {rows} rows of {width}, by {}",
            shape.row_is
        )
        .into());
    }
    let table = draft.node(
        label::TABLE,
        &[
            (name::ROWS, Value::Uint(rows as u64)),
            (name::ROW_IS, Value::Text(shape.row_is)),
            (name::PLACE_IS, Value::Text(shape.place_is)),
            (name::ELEMENT, Value::Text(T::NAME)),
        ],
    )?;
    if is_words(shape.row_is) {
        words.follow(draft, table)?;
    }
    let rows = (draft.block_bytes / (width * T::SIZE)).max(1);
    for part in values.chunks(rows * width) {
        let fields = [(name::VALUES, Value::Bytes(&encode(part)))];
        let block = draft.node(label::BLOCK, &fields)?;
        draft.link(table, role::BLOCK, block)?;
    }
    Ok(table)
}

/// The numbers of a table of this shape, with `width` in a row and one row for each word or special token.
pub fn read<T: Number>(
    saved: &Revision<'_>,
    table: Id,
    shape: Shape,
    words: Words<'_>,
    width: usize,
) -> Result<Vec<T>> {
    let node = saved.node(table, label::TABLE)?;
    let is = |n, want| Ok::<_, Refusal>(field(&node, n, text)? == want);
    if !(is(name::ROW_IS, shape.row_is)?
        && is(name::PLACE_IS, shape.place_is)?
        && is(name::ELEMENT, T::NAME)?)
    {
        return Err(format!(
            "table {table} is no {} by {} of {}",
            shape.row_is,
            shape.place_is,
            T::NAME
        )
        .into());
    }
    let rows = field(&node, name::ROWS, uint)?;
    if is_words(shape.row_is) {
        words.check(saved, table)?;
    }
    let mut out = Vec::new();
    for id in saved.uses(table, role::BLOCK)? {
        let block = saved.node(id, label::BLOCK)?;
        out.extend(decode::<T>(whole(&block, name::VALUES, T::SIZE)?));
    }
    sound(&out)?;
    if !fits(shape, words, out.len(), rows, width) {
        return Err(format!(
            "table {table} has {} numbers in {rows} rows of {width}",
            out.len()
        )
        .into());
    }
    Ok(out)
}
/// Refuses numbers that are not finite, when they are saved and when they are read.
pub(crate) fn sound<T: Number>(values: &[T]) -> Result<()> {
    match values.iter().position(|v| !v.is_sound()) {
        None => Ok(()),
        Some(i) => Err(format!("number {i} of a table is not finite").into()),
    }
}
/// The same, where the width is the table's own: every row has as many numbers.
pub fn read_any_width(
    saved: &Revision<'_>,
    table: Id,
    shape: Shape,
    words: Words<'_>,
) -> Result<Vec<f64>> {
    let size = |id| Ok(field(&saved.any(id)?, name::VALUES, bytes)?.len());
    let all = saved
        .uses(table, role::BLOCK)?
        .into_iter()
        .map(size)
        .sum::<Result<usize>>()?;
    let rows = field(&saved.any(table)?, name::ROWS, uint)?;
    read(saved, table, shape, words, all / f64::SIZE / rows.max(1))
}
/// A yes or no for each row.
pub fn write_mask(draft: &mut Draft, shape: Shape, words: Words<'_>, mask: &[bool]) -> Result<Id> {
    write(
        draft,
        shape,
        words,
        1,
        &mask.iter().map(|&b| u8::from(b)).collect::<Vec<_>>(),
    )
}
pub fn read_mask(
    saved: &Revision<'_>,
    table: Id,
    shape: Shape,
    words: Words<'_>,
) -> Result<Vec<bool>> {
    let bytes = read::<u8>(saved, table, shape, words, 1)?;
    let bit = |b| {
        (b <= 1)
            .then_some(b == 1)
            .ok_or_else(|| "a mask holds 0 or 1".into())
    };
    bytes.into_iter().map(bit).collect()
}
/// Bytes that hold whole numbers.
pub fn whole<'a>(block: &Node<'_, 'a>, name: &'a str, size: usize) -> Result<&'a [u8]> {
    let b = field(block, name, bytes)?;
    match b.len() % size {
        0 => Ok(b),
        _ => Err(format!("a block with a part of a number in {name}").into()),
    }
}
