//! The occurrence read, in each of its three forms. A word that a rule or a program names is a use of that word's
//! node, and the program it runs is a use of that program's.
use crate::occurrence::{
    program::{Limits, Policy as ProgramPolicy, Program, VERSION as PROGRAM_FORM},
    Condition, Form, Policy, Read, Reuse, Rule,
};
use crate::saved::{
    content::settings,
    content::table::{self, Shape, Words},
    draft::Draft,
    reads::programs::{self, Programs},
    revision::{field, uint, Revision},
    schema::{axis, label, role},
    Refusal, Result,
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
    /// How many rules it has. One that is lost has to be missed, because the others would give other answers.
    rules: usize,
    weights: [f64; 4],
    version: u32,
    max_tokens: usize,
    max_paths: usize,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ProgramSet {
    /// What the engine that saved it does with these settings.
    version: u32,
    text: String,
    /// How many words it names. The program knows them by their place, so one that is lost would rename the rest.
    symbols: usize,
    max_tokens: usize,
    weight: f64,
    limits: Limits,
}

/// What `owner` uses as `role`, in order: as many as it says it has.
fn counted<'a>(saved: &Revision<'a>, owner: Id, role: &'a str, said: usize) -> Result<Vec<Id>> {
    let found = saved.uses(owner, role)?;
    if found.len() != said {
        return Err(format!(
            "node {owner} has {} of its {said} uses as {role}",
            found.len()
        )
        .into());
    }
    Ok(found)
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
    match saved.any(id)?.label() {
        label::REUSE_READ => {
            saved.node(id, label::REUSE_READ)?;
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
        rules: r.policy.rules.len(),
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
    saved.node(id, label::RULES_READ)?;
    let condition = |rule, role| -> Result<Option<Condition>> {
        let Some((word, back)) = saved.maybe_noted(rule, role, BACK)? else {
            return Ok(None);
        };
        Ok(Some(Condition {
            back: uint(back).ok_or("a rule's word stands at no place")?,
            symbol: words.row(word)?,
        }))
    };
    let set: RulesSet = settings::of(saved, id)?;
    let mut policy = Policy::default();
    for (i, rule) in counted(saved, id, RULE, set.rules)?.into_iter().enumerate() {
        let node = saved.node(rule, label::RULE)?;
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
        version: PROGRAM_FORM,
        text: p.text,
        symbols: p.symbols.len(),
        max_tokens: p.max_tokens,
        weight: p.weight,
        limits: p.limits,
    };
    let set = settings::write(draft, &set)?;
    draft.link(node, role::SETTINGS, set)?;
    Ok(node)
}
fn read_program(saved: &Revision<'_>, id: Id, words: Words<'_>) -> Result<Program> {
    saved.node(id, label::PROGRAM_READ)?;
    let set: ProgramSet = settings::of(saved, id)?;
    if set.version != PROGRAM_FORM {
        return Err(Refusal::Meaning {
            part: label::PROGRAM_READ.into(),
            saved: set.version.to_string(),
            engine: PROGRAM_FORM.to_string(),
        });
    }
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
        symbols: counted(saved, id, SYMBOL, set.symbols)?
            .into_iter()
            .map(word)
            .collect::<Result<_>>()?,
        weight: set.weight,
        limits: set.limits,
    })
    .map_err(|e| format!("{e:?}").into())
}
