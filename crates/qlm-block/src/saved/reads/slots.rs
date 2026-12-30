//! The slot memory: which words can be keys and values, the rules that decide what a sentence writes, and the learned
//! read. What a document has written into its slots is session state, and is not here.
use crate::saved::{
    content::keyed::{self, Rows},
    content::settings,
    content::table::{self, Shape, Words},
    draft::Draft,
    revision::{field, flag, real, uint, Revision},
    schema::{axis, label, name},
    Refusal, Result,
};
use crate::{
    compose::{IdentityPolicy, SlotRulesConfig},
    sections::{SlotRead, SlotSection},
    slots::{read::Tables, Columns},
    ReadTables, SlotConfig,
};
use knotrail::{ordered2::Value, Id};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, HashMap},
    sync::Arc,
};

const CLASS_OF: &str = "class_of";
const VALUES: &str = "can_be_value";
const KEYS: &str = "can_be_key";
const MASKS: [&str; 2] = [VALUES, KEYS];
const READ: &str = "read";
const RULES: &str = "rules";
const FIXED: &str = "fixed";
const LEARNED: &str = "learned";
/// The learned read's evidence at a context.
const SEEN: &str = "seen";
const HIT: &str = "hit";
const FITTED: &str = "fitted";
const CLASSES: &str = "classes";
const AFTER: &str = "after";
/// What the parts of a key are. A place before the start of the text is -1, and so is an absent condition.
const CONTEXT: &str = "context words, oldest first";
const CONTEXT_CLASS: &str = "context words, oldest first; condition word; slot class";
const CONTEXT_NEXT: &str = "context words, oldest first; next word";
const ABSENT: i64 = -1;

const PER_WORD: Shape = Shape {
    row_is: axis::OUTCOMES,
    place_is: axis::FEATURES,
};
type Learned = ReadTables;

pub fn write(
    draft: &mut Draft,
    words: Words<'_>,
    s: &SlotSection,
    rules: Option<&SlotRulesConfig>,
) -> Result<Id> {
    if s.end as usize != words.words.len() {
        return Err("a slot memory's sentences end at END".into());
    }
    let c = &s.config;
    let fields = [
        ("recency", Value::Float(c.recency)),
        ("rho", Value::Float(c.rho)),
        ("carry", Value::Bool(c.carry)),
        ("consume", Value::Bool(c.consume)),
    ];
    let node = draft.node(label::SLOTS, &fields)?;
    let classes = table::write(draft, PER_WORD, words, 1, &c.slot_of)?;
    draft.link(node, CLASS_OF, classes)?;
    for (role, mask) in MASKS.into_iter().zip([&c.value, &c.addressable]) {
        let mask = table::write_mask(draft, PER_WORD, words, mask)?;
        draft.link(node, role, mask)?;
    }
    let read = match &s.read {
        SlotRead::Boost { gamma } => draft.node(
            label::SLOT_READ,
            &[
                (name::KIND, Value::Text(FIXED)),
                ("gamma", Value::Float(*gamma)),
            ],
        )?,
        SlotRead::Learned(r) => learned(draft, words, &r.observations())?,
    };
    draft.link(node, READ, read)?;
    if let Some(r) = rules {
        let rules = write_rules(draft, words, r)?;
        draft.link(node, RULES, rules)?;
    }
    Ok(node)
}
fn learned(draft: &mut Draft, words: Words<'_>, t: &Learned) -> Result<Id> {
    let n = |n: usize| Value::Uint(n as u64);
    let fields = [
        (name::KIND, Value::Text(LEARNED)),
        ("context", n(t.context)),
        ("classes", n(t.n_classes)),
        ("a", Value::Float(t.a)),
        ("b", Value::Float(t.b)),
        ("after_k", Value::Float(t.post_k)),
        ("beta", Value::Float(t.beta)),
    ];
    let node = draft.node(label::SLOT_READ, &fields)?;
    for (role, column) in [(SEEN, &t.gate.n), (HIT, &t.gate.hit), (FITTED, &t.gate.lam)] {
        let rows = column.iter().map(|(k, &v)| (k.clone(), vec![v])).collect();
        let table = keyed::write(draft, words, CONTEXT, &Rows::new(t.context, 1, rows)?)?;
        draft.link(node, role, table)?;
    }
    let with = |k: &[i64], more: &[i64], v: f64| ([k, more].concat(), vec![v]);
    let class = |((k, c), counts): (&(Vec<i64>, Option<u32>), &BTreeMap<u32, f64>)| {
        let condition = c.map_or(ABSENT, i64::from);
        counts
            .iter()
            .map(|(&class, &v)| with(k, &[condition, class.into()], v))
            .collect::<Vec<_>>()
    };
    let rows = Rows::new(t.context + 2, 1, t.classes.iter().flat_map(class).collect())?;
    let table = keyed::write(draft, words, CONTEXT_CLASS, &rows)?;
    draft.link(node, CLASSES, table)?;
    let after = |(k, counts): (&Vec<i64>, &BTreeMap<u32, f64>)| {
        counts
            .iter()
            .map(|(&next, &v)| with(k, &[next.into()], v))
            .collect::<Vec<_>>()
    };
    let rows = Rows::new(t.context + 1, 1, t.post.iter().flat_map(after).collect())?;
    let table = keyed::write(draft, words, CONTEXT_NEXT, &rows)?;
    draft.link(node, AFTER, table)?;
    Ok(node)
}

const PRONOUN: &str = "pronoun";
const LABEL: &str = "label";
const QUESTION: &str = "question";
const IDENTITY: &str = "identity";

/// How a mention finds the entity it is about, or makes one.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Identity {
    lexical: f64,
    introduced: f64,
    introduced_beside: f64,
    max_candidates: usize,
    max_assignments: usize,
}
impl Identity {
    fn of(p: &IdentityPolicy) -> Self {
        let &IdentityPolicy {
            lexical,
            introduced,
            introduced_beside,
            max_candidates,
            max_assignments,
        } = p;
        Identity {
            lexical,
            introduced,
            introduced_beside,
            max_candidates,
            max_assignments,
        }
    }
    fn policy(self) -> IdentityPolicy {
        let Identity {
            lexical,
            introduced,
            introduced_beside,
            max_candidates,
            max_assignments,
        } = self;
        IdentityPolicy {
            lexical,
            introduced,
            introduced_beside,
            max_candidates,
            max_assignments,
        }
    }
}

/// The rules point at the words they are about.
fn write_rules(draft: &mut Draft, words: Words<'_>, r: &SlotRulesConfig) -> Result<Id> {
    let fields = [
        ("topic", Value::Bool(r.topic)),
        ("max_versions", Value::Uint(r.max_versions.into())),
    ];
    let node = draft.node(label::SLOT_RULES, &fields)?;
    let pronouns = r.pronouns.iter().map(|w| (PRONOUN, w));
    for (role, &word) in pronouns
        .chain(r.label.iter().map(|w| (LABEL, w)))
        .chain(r.question.iter().map(|w| (QUESTION, w)))
    {
        draft.link(node, role, words.node(word)?)?;
    }
    let identity = settings::write(draft, &Identity::of(&r.identity))?;
    Ok(draft.link(node, IDENTITY, identity).map(|()| node)?)
}
fn read_rules(saved: &Revision<'_>, id: Id, words: Words<'_>) -> Result<SlotRulesConfig> {
    let names = ["topic", "max_versions"];
    let node = saved.node(
        id,
        label::SLOT_RULES,
        &names,
        &[PRONOUN, LABEL, QUESTION, IDENTITY],
    )?;
    let all = |role| {
        saved
            .uses(id, role)?
            .into_iter()
            .map(|w| words.row(w))
            .collect::<Result<Vec<u32>>>()
    };
    let at_most_one = |role| match all(role)?[..] {
        [] => Ok::<_, Refusal>(None),
        [w] => Ok(Some(w)),
        _ => Err(format!("rules {id} have more than one {role}").into()),
    };
    Ok(SlotRulesConfig {
        max_versions: field(&node, "max_versions", uint)?.try_into()?,
        identity: settings::read::<Identity>(saved, saved.one(id, IDENTITY)?)?.policy(),
        topic: field(&node, "topic", flag)?,
        pronouns: all(PRONOUN)?,
        label: at_most_one(LABEL)?,
        question: at_most_one(QUESTION)?,
    })
}

pub fn read(
    saved: &Revision<'_>,
    id: Id,
    words: Words<'_>,
) -> Result<(SlotSection, Option<SlotRulesConfig>)> {
    let names = ["recency", "rho", "carry", "consume"];
    let node = saved.node(
        id,
        label::SLOTS,
        &names,
        &[CLASS_OF, VALUES, KEYS, READ, RULES],
    )?;
    let config = SlotConfig {
        slot_of: table::read(saved, saved.one(id, CLASS_OF)?, PER_WORD, words, 1)?,
        value: table::read_mask(saved, saved.one(id, VALUES)?, PER_WORD, words)?,
        addressable: table::read_mask(saved, saved.one(id, KEYS)?, PER_WORD, words)?,
        recency: field(&node, "recency", real)?,
        rho: field(&node, "rho", real)?,
        carry: field(&node, "carry", flag)?,
        consume: field(&node, "consume", flag)?,
    };
    config.check()?;
    let read = read_read(saved, saved.one(id, READ)?, words)?;
    let rules = match saved.uses(id, RULES)?[..] {
        [] => None,
        [r] => Some(read_rules(saved, r, words)?),
        _ => return Err(format!("slots {id} have more than one set of rules").into()),
    };
    Ok((
        SlotSection {
            config,
            end: words.words.len().try_into()?,
            read,
        },
        rules,
    ))
}
fn read_read(saved: &Revision<'_>, id: Id, words: Words<'_>) -> Result<SlotRead> {
    let kind = field(&saved.0.get(id)?, name::KIND, crate::saved::revision::text)?;
    if kind == FIXED {
        let node = saved.node(id, label::SLOT_READ, &[name::KIND, "gamma"], &[])?;
        return Ok(SlotRead::Boost {
            gamma: field(&node, "gamma", real)?,
        });
    }
    if kind != LEARNED {
        return Err(format!("slots are not read by {kind}").into());
    }
    let names = [
        name::KIND,
        "context",
        "classes",
        "a",
        "b",
        "after_k",
        "beta",
    ];
    let node = saved.node(
        id,
        label::SLOT_READ,
        &names,
        &[SEEN, HIT, FITTED, CLASSES, AFTER],
    )?;
    let context = field(&node, "context", uint)?;
    let rows = |role, parts, more: usize| -> Result<Rows> {
        let rows = keyed::read(saved, saved.one(id, role)?, words, parts)?;
        match (rows.key, rows.value) == (context + more, 1) {
            true => Ok(rows),
            false => Err(format!("{role} is not keyed by {context} words").into()),
        }
    };
    let column = |role| {
        Ok::<_, Refusal>(
            rows(role, CONTEXT, 0)?
                .iter()
                .map(|(k, v)| (k.to_vec(), v[0]))
                .collect(),
        )
    };
    let mut classes: HashMap<_, BTreeMap<u32, f64>> = HashMap::new();
    for (k, v) in rows(CLASSES, CONTEXT_CLASS, 2)?.iter() {
        let condition = (k[context] != ABSENT)
            .then(|| k[context].try_into())
            .transpose()?;
        classes
            .entry((k[..context].to_vec(), condition))
            .or_default()
            .insert(k[context + 1].try_into()?, v[0]);
    }
    let mut post: HashMap<_, BTreeMap<u32, f64>> = HashMap::new();
    for (k, v) in rows(AFTER, CONTEXT_NEXT, 1)?.iter() {
        post.entry(k[..context].to_vec())
            .or_default()
            .insert(k[context].try_into()?, v[0]);
    }
    let tables = Tables {
        context,
        gate: Columns {
            n: column(SEEN)?,
            hit: column(HIT)?,
            lam: column(FITTED)?,
        },
        a: field(&node, "a", real)?,
        b: field(&node, "b", real)?,
        classes,
        n_classes: field(&node, "classes", uint)?,
        post,
        post_k: field(&node, "after_k", real)?,
        beta: field(&node, "beta", real)?,
    };
    Ok(SlotRead::Learned(Arc::new(tables.resolve()?)))
}
