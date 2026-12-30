//! The occurrence read, in each of its three forms. A word that a rule or a program names is a use of that word's
//! node, and the program it runs is a use of that program's.
use crate::occurrence::{
    program::{Limits, Policy as ProgramPolicy, Program},
    Condition, Form, Policy, Read, Reuse, Rule,
};
use crate::saved::{
    content::settings,
    content::table::{self, Shape, Words},
    draft::Draft,
    reads::programs::{self, Programs},
    revision::{field, uint, Revision},
    schema::{axis, label, role},
    Result,
};
use knotrail::{ordered2::Value, Id};
use serde::{Deserialize, Serialize};

const BY_OUTCOME: Shape = Shape {
    row_is: axis::OUTCOMES,
    place_is: axis::FEATURES,
};
const RULE: &str = "rule";
/// The word that a rule waits for, and the one that stops it. How far back it stands is said on the use.
const WHEN: &str = "when";
const UNLESS: &str = "unless";
const BACK: &str = "back";
const ADDRESS: &str = "address";
const WEIGHT: &str = "weight";
const PROGRAM: &str = "program";
/// A word that the program names, in the order of its symbols.
const SYMBOL: &str = "symbol";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RulesSet {
    text: String,
    weights: [f64; 4],
    version: u32,
    max_tokens: usize,
    max_paths: usize,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ProgramSet {
    text: String,
    max_tokens: usize,
    weight: f64,
    limits: Limits,
}

pub fn write(draft: &mut Draft, words: Words<'_>, form: &Form, programs: &Programs) -> Result<Id> {
    match form {
        Form::Reuse(r) => {
            let node = draft.node(label::REUSE_READ, &[])?;
            let rarity = table::write(draft, BY_OUTCOME, words, 1, &r.rarity)?;
            draft.link(node, role::RARITY, rarity)?;
            let set = settings::write(draft, r)?;
            draft.link(node, role::SETTINGS, set)?;
            Ok(node)
        }
        Form::Rules(r) => write_rules(draft, words, r),
        Form::Program(p) => write_program(draft, words, p, programs),
    }
}
pub fn read(saved: &Revision<'_>, id: Id, words: Words<'_>) -> Result<Form> {
    match saved.0.get(id)?.record.label {
        label::REUSE_READ => {
            saved.node(id, label::REUSE_READ, &[], &[role::SETTINGS, role::RARITY])?;
            let mut r: Reuse = settings::of(saved, id)?;
            r.rarity = table::read(saved, saved.one(id, role::RARITY)?, BY_OUTCOME, words, 1)?;
            Ok(Form::Reuse(r))
        }
        label::RULES_READ => Ok(Form::Rules(read_rules(saved, id, words)?)),
        label::PROGRAM_READ => Ok(Form::Program(read_program(saved, id, words)?)),
        other => Err(format!("no occurrence read is a {other}").into()),
    }
}
/// The words with END, which is how the engine counts a read's width.
fn width(words: Words<'_>) -> usize {
    words.words.len() + 1
}

fn write_rules(draft: &mut Draft, words: Words<'_>, r: &Read) -> Result<Id> {
    if r.width != width(words) {
        return Err(format!("rules over {} outcomes, not {}", r.width, width(words)).into());
    }
    let node = draft.node(label::RULES_READ, &[])?;
    let waits = |rule: Id, role: &str, c: Condition, draft: &mut Draft| -> Result<()> {
        Ok(draft.link_with(
            rule,
            role,
            words.node(c.symbol)?,
            &[(BACK, Value::Uint(c.back as u64))],
        )?)
    };
    if r.policy
        .veto
        .is_some_and(|(i, _)| i >= r.policy.rules.len())
    {
        return Err("a veto of no rule".into());
    }
    for (i, one) in r.policy.rules.iter().enumerate() {
        let says =
            [(ADDRESS, one.address), (WEIGHT, one.weight)].map(|(n, v)| (n, Value::Uint(v as u64)));
        let rule = draft.node(label::RULE, &says)?;
        if let Some(c) = one.when {
            waits(rule, WHEN, c, draft)?;
        }
        if let Some((_, c)) = r.policy.veto.filter(|(of, _)| *of == i) {
            waits(rule, UNLESS, c, draft)?;
        }
        draft.link(node, RULE, rule)?;
    }
    let set = RulesSet {
        text: r.text.clone(),
        weights: r.weights,
        version: r.version,
        max_tokens: r.max_tokens,
        max_paths: r.max_paths,
    };
    let set = settings::write(draft, &set)?;
    draft.link(node, role::SETTINGS, set)?;
    Ok(node)
}
fn read_rules(saved: &Revision<'_>, id: Id, words: Words<'_>) -> Result<Read> {
    saved.node(id, label::RULES_READ, &[], &[RULE, role::SETTINGS])?;
    let condition = |rule: Id, role: &str| -> Result<Option<Condition>> {
        if saved.uses(rule, role)?.is_empty() {
            return Ok(None);
        }
        let found = saved.one_use(rule, role)?;
        let back = match found.record.properties().collect::<Vec<_>>()[..] {
            [(BACK, v)] => uint(v).ok_or("a rule's word stands at no place")?,
            _ => {
                return Err(
                    format!("the {role} of rule {rule} says something else than its place").into(),
                )
            }
        };
        Ok(Some(Condition {
            back,
            symbol: words.row(found.target)?,
        }))
    };
    let mut policy = Policy::default();
    for (i, rule) in saved.uses(id, RULE)?.into_iter().enumerate() {
        let node = saved.node(rule, label::RULE, &[ADDRESS, WEIGHT], &[WHEN, UNLESS])?;
        let (address, weight) = (field(&node, ADDRESS, uint)?, field(&node, WEIGHT, uint)?);
        policy.rules.push(Rule {
            address,
            weight,
            when: condition(rule, WHEN)?,
        });
        if let Some(c) = condition(rule, UNLESS)? {
            if policy.veto.replace((i, c)).is_some() {
                return Err(
                    "two rules have a word that stops them, and the engine takes one".into(),
                );
            }
        }
    }
    let set: RulesSet = settings::of(saved, id)?;
    let read = Read {
        text: set.text,
        weights: set.weights,
        version: set.version,
        policy,
        max_tokens: set.max_tokens,
        max_paths: set.max_paths,
        width: width(words),
    };
    read.check(width(words)).map_err(|e| format!("{e:?}"))?;
    Ok(read)
}

fn write_program(
    draft: &mut Draft,
    words: Words<'_>,
    p: &Program,
    programs: &Programs,
) -> Result<Id> {
    let p = p.policy().ok_or("a program read without its program")?;
    if p.width != width(words) {
        return Err(format!(
            "a program read over {} outcomes, not {}",
            p.width,
            width(words)
        )
        .into());
    }
    let node = draft.node(label::PROGRAM_READ, &[])?;
    let program = programs
        .get(&p.capability.to_string())
        .ok_or("the read's program is not in the library")?;
    draft.link(node, PROGRAM, *program)?;
    for symbol in &p.symbols {
        let row = words
            .words
            .iter()
            .position(|w| w == symbol)
            .ok_or_else(|| format!("no word {symbol}"))?;
        draft.link(node, SYMBOL, words.node(row as u32)?)?;
    }
    let set = ProgramSet {
        text: p.text,
        max_tokens: p.max_tokens,
        weight: p.weight,
        limits: p.limits,
    };
    let set = settings::write(draft, &set)?;
    draft.link(node, role::SETTINGS, set)?;
    Ok(node)
}
fn read_program(saved: &Revision<'_>, id: Id, words: Words<'_>) -> Result<Program> {
    saved.node(
        id,
        label::PROGRAM_READ,
        &[],
        &[PROGRAM, SYMBOL, role::SETTINGS],
    )?;
    let set: ProgramSet = settings::of(saved, id)?;
    let word = |node| {
        Ok(words
            .words
            .get(words.row(node)? as usize)
            .ok_or("END is no symbol")?
            .clone())
    };
    let capability = programs::name_of(saved, saved.one(id, PROGRAM)?)?;
    Program::new(ProgramPolicy {
        text: set.text,
        width: width(words),
        max_tokens: set.max_tokens,
        capability: capability
            .parse()
            .map_err(|e| format!("{capability}: {e:?}"))?,
        symbols: saved
            .uses(id, SYMBOL)?
            .into_iter()
            .map(word)
            .collect::<Result<_>>()?,
        weight: set.weight,
        limits: set.limits,
    })
    .map_err(|e| format!("{e:?}").into())
}
