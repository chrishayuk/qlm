//! How the read derives an answer, in typed fields. An acquired program that it may apply is a use of that program.
//!
//! Exact numbers are texts: a rational of any size has no other exact form in the store.
use super::MAX_DIGITS;
use crate::saved::{
    content::settings,
    draft::Draft,
    reads::programs::Programs,
    revision::{field, text, uint, Revision},
    schema::{label, name, role},
    Result,
};
use crate::{
    compose::{
        numeric_read_max_work, NumericReadConfig, QuestionKey, QuestionSpan,
        NUMERIC_READ_MAX_EXPANSIONS,
    },
    invoke::Invocable,
    quantity::{DeriveConfig, Domain, Expression, NumeralTokens},
    ModelLibrary,
};
use knotrail::{ordered2::Value, Id};
use qlm_alu::Value as Number;
use serde::{Deserialize, Serialize};

pub const OFFER: &str = "offers";
const PROGRAM: &str = "program";
const OFFER_NAMES: [&str; 4] = [name::TEXT, "domain", "work", "store_bits"];

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    operations: Vec<String>,
    depth: usize,
    beam: usize,
    max_abs: Option<String>,
    bound_from: usize,
    result_bits: u64,
    work_bits: u64,
    said_max_abs: String,
    said_max_places: usize,
    min_weight: f64,
    end_after: f64,
    sign: String,
    prefixes: Vec<String>,
    group_separator: Option<char>,
    group_length: usize,
    decimal_separator: Option<char>,
    question_delimiters: Vec<String>,
    question_mark: String,
    value_key: Key,
    yes_no_key: Key,
    end_word: String,
    max_offered: Option<usize>,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Key {
    question_words: usize,
    empty_as_none: bool,
}
impl Key {
    fn of(k: &QuestionKey) -> Self {
        Key {
            question_words: k.question_words,
            empty_as_none: k.empty_as_none,
        }
    }
    fn key(self) -> QuestionKey {
        QuestionKey {
            question_words: self.question_words,
            empty_as_none: self.empty_as_none,
        }
    }
}
fn number(s: &str) -> Result<Number> {
    Ok(Number::parse_bounded(s, MAX_DIGITS).map_err(|e| e.to_string())?)
}

/// The settings are used by `read`, and so is each offered program, in order.
pub fn write(
    draft: &mut Draft,
    read: Id,
    c: &NumericReadConfig,
    programs: &Programs,
) -> Result<()> {
    let d = &c.derive;
    if d.max_expansions != NUMERIC_READ_MAX_EXPANSIONS || d.max_work != numeric_read_max_work(d)? {
        return Err("a numeric read with bounds of its own".into());
    }
    let set = Config {
        operations: d.ops.iter().map(|o| o.name().into()).collect(),
        depth: d.depth,
        beam: d.beam,
        max_abs: d.max_abs.as_ref().map(ToString::to_string),
        bound_from: d.bound_from,
        result_bits: c.result_bits,
        work_bits: c.work_bits,
        said_max_abs: c.expression.max_abs.to_string(),
        said_max_places: c.expression.max_places,
        min_weight: c.min_lam,
        end_after: c.post_n,
        sign: c.sign.clone(),
        prefixes: c.tokens.prefixes.clone(),
        group_separator: c.tokens.group_sep,
        group_length: c.tokens.group_len,
        decimal_separator: c.tokens.decimal_sep,
        question_delimiters: c.question.delimiters.clone(),
        question_mark: c.question.mark.clone(),
        value_key: Key::of(&c.value_key),
        yes_no_key: Key::of(&c.bool_key),
        end_word: c.end_word.clone(),
        max_offered: c.max_offered,
    };
    let set = settings::write(draft, &set)?;
    draft.link(read, role::SETTINGS, set)?;
    for offered in &d.capabilities {
        let says = [
            Value::Text(&offered.name),
            Value::Text(offered.domain.name()),
            Value::Uint(offered.work),
            Value::Uint(offered.store_bits),
        ];
        let offer = draft.node(
            label::OFFER,
            &OFFER_NAMES.into_iter().zip(says).collect::<Vec<_>>(),
        )?;
        let program = programs
            .get(&offered.id.to_string())
            .ok_or("the read offers a program that is not there")?;
        draft.link(offer, PROGRAM, *program)?;
        draft.link(read, OFFER, offer)?;
    }
    Ok(())
}

pub fn read(
    saved: &Revision<'_>,
    read: Id,
    library: Option<&ModelLibrary>,
) -> Result<NumericReadConfig> {
    let offer = |id: Id| -> Result<Invocable> {
        let node = saved.node(id, label::OFFER, &OFFER_NAMES, &[PROGRAM])?;
        let n = |name| -> Result<u64> { Ok(field(&node, name, uint)?.try_into()?) };
        let domain = field(&node, OFFER_NAMES[1], text)?;
        let domain =
            Domain::from_name(domain).ok_or_else(|| format!("no program works on {domain}"))?;
        let program = crate::saved::reads::programs::name_of(saved, saved.one(id, PROGRAM)?)?;
        let program = program.parse().map_err(|e| format!("{program}: {e:?}"))?;
        let library = library.ok_or("a numeric read offers programs, and there are none")?;
        Ok(library.invocable(
            program,
            field(&node, name::TEXT, text)?,
            domain,
            n("work")?,
            n("store_bits")?,
        )?)
    };
    let s: Config = settings::of(saved, read)?;
    let mut derive = DeriveConfig {
        ops: s
            .operations
            .iter()
            .map(|o| o.parse().map_err(|e| format!("{o}: {e}").into()))
            .collect::<Result<_>>()?,
        depth: s.depth,
        beam: s.beam,
        max_abs: s.max_abs.as_deref().map(number).transpose()?,
        bound_from: s.bound_from,
        capabilities: saved
            .uses(read, OFFER)?
            .into_iter()
            .map(offer)
            .collect::<Result<_>>()?,
        max_expansions: NUMERIC_READ_MAX_EXPANSIONS,
        max_work: 0,
    };
    derive.max_work = numeric_read_max_work(&derive)?;
    let c = NumericReadConfig {
        derive,
        result_bits: s.result_bits,
        work_bits: s.work_bits,
        expression: Expression {
            max_abs: number(&s.said_max_abs)?,
            max_places: s.said_max_places,
        },
        min_lam: s.min_weight,
        post_n: s.end_after,
        sign: s.sign,
        tokens: NumeralTokens {
            prefixes: s.prefixes,
            group_sep: s.group_separator,
            group_len: s.group_length,
            decimal_sep: s.decimal_separator,
        },
        question: QuestionSpan {
            delimiters: s.question_delimiters,
            mark: s.question_mark,
        },
        value_key: s.value_key.key(),
        bool_key: s.yes_no_key.key(),
        end_word: s.end_word,
        max_offered: s.max_offered,
    };
    c.check()?;
    Ok(c)
}
