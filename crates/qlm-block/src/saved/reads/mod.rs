//! The stages above the base model, in their order: a node each, with typed settings and what it learned.
use crate::saved::{
    content::counts::{self, CONTINUATIONS},
    content::settings,
    content::table::{self, Shape, Words},
    draft::Draft,
    meaning,
    revision::{field, real, text, Revision},
    schema::{axis, label, name, role},
    Result,
};
use crate::{
    clause_read::{ClauseRead, Data},
    invoke::scoped::language::Declaration,
    mix::{Gate, GateFeature},
    sections::{self, CompositionStage as Stage, Mixture},
    ExactConfig, ExactMemory, ExactMix, MaskTerm, Model, Sections,
};
use knotrail::{ordered2::Value, Id};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

mod numeric;
mod occurrences;
mod programs;
mod slots;
mod spelling;
mod steps;

use programs::Programs;

const BY_OUTCOME: Shape = Shape {
    row_is: axis::OUTCOMES,
    place_is: axis::FEATURES,
};
const BY_WORD: Shape = Shape {
    row_is: axis::WORDS,
    place_is: axis::FEATURES,
};
/// What a stage does, where that is a node of its own and not only settings.
const CONTENT: &str = "content";
const TERM: &str = "term";
const MASK: &str = "mask";
/// The word that turns a mask term on.
const AFTER: &str = "after";
const UNSEEN: &str = "unseen";
const SEEN: &str = "seen";

/// The words that stand before a text, for the counts of its first ones.
const PREFIX: &str = "stands_before";

/// How the exact memory was counted and how it is mixed in.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Exact {
    order: usize,
    discount: f64,
    floor: f64,
    mix: Mix,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
enum Mix {
    LogLinear {
        base: f64,
        memory: f64,
        floor: f64,
    },
    Linear {
        floor: f64,
        bias: f64,
        coefficients: Vec<f64>,
        features: Vec<String>,
    },
}
impl Mix {
    fn of(m: &ExactMix) -> Self {
        match m {
            ExactMix::LogLinear { k_base, w, floor } => Mix::LogLinear {
                base: *k_base,
                memory: *w,
                floor: *floor,
            },
            ExactMix::Linear {
                floor,
                gate,
                features,
            } => Mix::Linear {
                floor: *floor,
                bias: gate.bias,
                coefficients: gate.coef.clone(),
                features: features.iter().map(GateFeature::name).collect(),
            },
        }
    }
    fn mix(self) -> Result<ExactMix> {
        let mix = match self {
            Mix::LogLinear {
                base,
                memory,
                floor,
            } => ExactMix::LogLinear {
                k_base: base,
                w: memory,
                floor,
            },
            Mix::Linear {
                floor,
                bias,
                coefficients,
                features,
            } => ExactMix::Linear {
                floor,
                gate: Gate {
                    bias,
                    coef: coefficients,
                },
                features: features
                    .iter()
                    .map(|f| GateFeature::parse(f))
                    .collect::<Result<_, _>>()?,
            },
        };
        mix.check()?;
        Ok(mix)
    }
}

/// A read that the composition does not list would be lost in silence.
fn unsaved(s: &Sections) -> Option<&'static str> {
    let orphan = |has: bool, stage| has && !s.composition.contains(&stage);
    [
        (
            orphan(s.exact.is_some(), Stage::ExactMemory),
            "exact memory without its stage",
        ),
        (
            orphan(s.slots.is_some() || s.slot_rules.is_some(), Stage::Slots),
            "slots without their stage",
        ),
        (
            orphan(s.spell.is_some(), Stage::Spell),
            "spelling without its stage",
        ),
        (
            orphan(
                s.numeric.is_some() || s.read_policy.is_some() || s.read_templates.is_some(),
                Stage::NumericRead,
            ),
            "numeric read without its stage",
        ),
    ]
    .into_iter()
    .find_map(|(has, what)| has.then_some(what))
}

/// The node of each section that a model has. The order of the stages is the model's own, and has none.
pub type Places = BTreeMap<&'static str, Option<Id>>;

/// The sections `s` has, of those that a part's node can hold.
fn held(s: &Sections, of: &[&'static str]) -> impl Iterator<Item = &'static str> {
    let absent = [
        (s.read_policy.is_none(), sections::policy::NAME),
        (s.read_templates.is_none(), sections::read_templates::NAME),
        (
            s.capability_address.is_none(),
            sections::capability_address::NAME,
        ),
        (
            s.execution_contracts.is_none(),
            sections::execution_contracts::NAME,
        ),
    ];
    let of = of.to_vec();
    (of.into_iter()).filter(move |n| !absent.iter().any(|(is, name)| *is && name == n))
}
/// Notes that `node` holds these sections. The mixture lies in two stages, and the first is its place.
fn note(places: &mut Places, s: &Sections, of: &[&'static str], node: Id) {
    for name in held(s, of) {
        places.entry(name).or_insert(Some(node));
    }
}

/// The parts of a model above the base, by name. Each needs a record of what it learned from.
pub fn parts(s: &Sections) -> BTreeSet<&'static str> {
    let mut of: Vec<&[&str]> = (s.composition.iter())
        .map(|stage| meaning::of_stage(*stage))
        .collect();
    of.extend(s.capabilities.is_some().then_some(meaning::PROGRAMS));
    of.extend(s.graph_calls.is_some().then_some(meaning::GRAPH_CALLS));
    of.extend((!s.steps.is_empty()).then_some(meaning::STEP));
    let mut all: BTreeSet<_> = of.into_iter().flat_map(|of| held(s, of)).collect();
    all.extend((!s.composition.is_empty()).then_some(sections::COMPOSITION));
    all
}

/// Writes every part above the base, and says where each section is.
pub fn write(draft: &mut Draft, model: Id, words: Words<'_>, s: &Sections) -> Result<Places> {
    if let Some(what) = unsaved(s) {
        return Err(what.into());
    }
    s.check()?;
    let mut places = Places::new();
    let mut programs = Programs::new();
    if let Some((library, nodes)) = programs::write(draft, s)? {
        note(&mut places, s, meaning::PROGRAMS, library);
        draft.link(model, role::CAPABILITIES, library)?;
        programs = nodes;
    }
    if let Some(d) = &s.graph_calls {
        let means = meaning::now(meaning::GRAPH_CALLS)?;
        let calls = draft.node(label::GRAPH_CALLS, &[(name::MEANING, Value::Text(&means))])?;
        let payload = settings::write_exactly(draft, d.payload())?;
        draft.link(calls, role::SETTINGS, payload)?;
        draft.link(model, role::GRAPH_CALLS, calls)?;
        note(&mut places, s, meaning::GRAPH_CALLS, calls);
    }
    for step in &s.steps {
        let step = steps::write(draft, words, step)?;
        draft.link(model, role::STEP, step)?;
        note(&mut places, s, meaning::STEP, step);
    }
    for stage in &s.composition {
        let means = meaning::now(meaning::of_stage(*stage))?;
        let kind = [
            (name::KIND, Value::Text(stage.name())),
            (name::MEANING, Value::Text(&means)),
        ];
        let node = draft.node(label::STAGE, &kind)?;
        draft.link(model, role::STAGE, node)?;
        note(&mut places, s, meaning::of_stage(*stage), node);
        let lost = || format!("the {} has no content", stage.name());
        let (role, content) = match stage {
            Stage::ExactMemory => (role::SETTINGS, exact(draft, node, words, s)?),
            Stage::MaskTerms => {
                for t in &s.mixture.as_ref().ok_or_else(lost)?.mask_terms {
                    let term = write_term(draft, words, t)?;
                    draft.link(node, TERM, term)?;
                }
                continue;
            }
            Stage::Slots => (
                CONTENT,
                slots::write(
                    draft,
                    words,
                    s.slots.as_ref().ok_or_else(lost)?,
                    s.slot_rules.as_ref(),
                )?,
            ),
            Stage::Spell => (
                CONTENT,
                spelling::write(draft, words, s.spell.as_ref().ok_or_else(lost)?)?,
            ),
            Stage::NumericRead => {
                let n = s.numeric.as_ref().ok_or_else(lost)?;
                (
                    CONTENT,
                    numeric::write(
                        draft,
                        words,
                        n,
                        &programs,
                        s.read_policy.as_ref(),
                        s.read_templates.as_ref(),
                    )?,
                )
            }
            Stage::Occurrences => (
                CONTENT,
                occurrences::write(
                    draft,
                    words,
                    s.occurrences.as_ref().ok_or_else(lost)?,
                    &programs,
                )?,
            ),
            Stage::Clauses => {
                let r = s.clauses.as_ref().ok_or_else(lost)?;
                for (role, mask) in [(role::LINKS, &r.data.links), (role::COMMON, &r.data.common)] {
                    let table = table::write_mask(draft, BY_WORD, words, mask)?;
                    draft.link(node, role, table)?;
                }
                (role::SETTINGS, settings::write(draft, r)?)
            }
            Stage::Selected => (
                role::SETTINGS,
                settings::write(draft, s.selected.as_ref().ok_or_else(lost)?)?,
            ),
        };
        draft.link(node, role, content)?;
    }
    if !s.composition.is_empty() {
        places.insert(sections::COMPOSITION, None);
    }
    Ok(places)
}
fn exact(draft: &mut Draft, node: Id, words: Words<'_>, s: &Sections) -> Result<Id> {
    let memory = s.exact.as_ref().ok_or("no exact memory")?;
    let mix = s
        .mixture
        .as_ref()
        .and_then(|m| m.exact.as_ref())
        .ok_or("no mixture for the exact memory")?;
    for rows in memory.tables() {
        let counts = counts::write(draft, words, CONTINUATIONS, rows)?;
        draft.link(node, role::COUNTS, counts)?;
    }
    let c = memory.config();
    for &w in &s.exact_prefix {
        draft.link(node, PREFIX, words.node(w)?)?;
    }
    settings::write(
        draft,
        &Exact {
            order: c.order,
            discount: c.discount,
            floor: c.floor,
            mix: Mix::of(mix),
        },
    )
}
fn write_term(draft: &mut Draft, words: Words<'_>, t: &MaskTerm) -> Result<Id> {
    let node = draft.node(
        label::MASK_TERM,
        &[
            (UNSEEN, Value::Float(t.g_unseen)),
            (SEEN, Value::Float(t.g_seen)),
        ],
    )?;
    let mask = table::write_mask(draft, BY_OUTCOME, words, &t.mask)?;
    draft.link(node, MASK, mask)?;
    if let Some(w) = t.after_end {
        draft.link(node, AFTER, words.node(w)?)?;
    }
    Ok(node)
}
fn read_term(saved: &Revision<'_>, id: Id, words: Words<'_>) -> Result<MaskTerm> {
    let node = saved.node(id, label::MASK_TERM, &[UNSEEN, SEEN], &[MASK, AFTER])?;
    let after_end = match saved.uses(id, AFTER)?[..] {
        [] => None,
        _ => Some(words.row(saved.one(id, AFTER)?)?),
    };
    let mask = table::read_mask(saved, saved.one(id, MASK)?, BY_OUTCOME, words)?;
    let term = MaskTerm {
        mask,
        g_unseen: field(&node, UNSEEN, real)?,
        g_seen: field(&node, SEEN, real)?,
        after_end,
    };
    term.check()?;
    Ok(term)
}

/// `base` is the model below, of the same revision. A graph call reports its id as the model it came from.
pub fn read(
    saved: &Revision<'_>,
    model: Id,
    words: Words<'_>,
    base: &Model,
) -> Result<(Sections, Places)> {
    let mut at = Vec::new();
    let mut s = Sections::default();
    if !saved.uses(model, role::CAPABILITIES)?.is_empty() {
        let library = saved.one(model, role::CAPABILITIES)?;
        programs::read(saved, library, &mut s)?;
        at.push((meaning::PROGRAMS, library));
    }
    if !saved.uses(model, role::GRAPH_CALLS)?.is_empty() {
        let library = s
            .capabilities
            .as_ref()
            .ok_or("graph calls without programs")?;
        let calls = saved.one(model, role::GRAPH_CALLS)?;
        let node = saved.node(
            calls,
            label::GRAPH_CALLS,
            &[name::MEANING],
            &[role::SETTINGS],
        )?;
        meaning::check(&node, &meaning::now(meaning::GRAPH_CALLS)?)?;
        let payload = settings::of(saved, calls)?;
        s.graph_calls = Some(Declaration::saved(payload, library, base.id.clone())?);
        at.push((meaning::GRAPH_CALLS, calls));
    }
    for id in saved.uses(model, role::STEP)? {
        s.steps.push(steps::read(saved, id, words)?);
        at.push((meaning::STEP, id));
    }
    let (mut mix, mut terms) = (None, vec![]);
    for id in saved.uses(model, role::STAGE)? {
        let kind = saved.0.get(id)?;
        let stage = Stage::parse(field(&kind, name::KIND, text)?)?;
        if s.composition.contains(&stage) {
            return Err(format!("the {} comes twice", stage.name()).into());
        }
        let roles: &[&str] = match stage {
            Stage::ExactMemory => &[role::SETTINGS, role::COUNTS, PREFIX],
            Stage::MaskTerms => &[TERM],
            Stage::Slots | Stage::Spell | Stage::NumericRead | Stage::Occurrences => &[CONTENT],
            Stage::Clauses => &[role::SETTINGS, role::LINKS, role::COMMON],
            Stage::Selected => &[role::SETTINGS],
        };
        let node = saved.node(id, label::STAGE, &[name::KIND, name::MEANING], roles)?;
        meaning::check(&node, &meaning::now(meaning::of_stage(stage))?)?;
        match stage {
            Stage::ExactMemory => {
                let set: Exact = settings::of(saved, id)?;
                let counts = saved.uses(id, role::COUNTS)?.into_iter();
                let orders = counts
                    .map(|c| counts::read(saved, c, words, CONTINUATIONS))
                    .collect::<Result<_>>()?;
                let config = ExactConfig {
                    order: set.order,
                    discount: set.discount,
                    floor: set.floor,
                };
                s.exact = Some(Arc::new(ExactMemory::from_tables(
                    words.words.len() + 1,
                    config,
                    orders,
                )?));
                s.exact_prefix = saved
                    .uses(id, PREFIX)?
                    .into_iter()
                    .map(|w| words.row(w))
                    .collect::<Result<_>>()?;
                mix = Some(set.mix.mix()?);
            }
            Stage::MaskTerms => {
                let all = saved.uses(id, TERM)?.into_iter();
                terms = all
                    .map(|t| read_term(saved, t, words))
                    .collect::<Result<_>>()?;
            }
            Stage::Slots => {
                let (section, rules) = slots::read(saved, saved.one(id, CONTENT)?, words)?;
                (s.slots, s.slot_rules) = (Some(section), rules);
            }
            Stage::Spell => s.spell = Some(spelling::read(saved, saved.one(id, CONTENT)?, words)?),
            Stage::NumericRead => {
                let (section, policy, templates) = numeric::read(
                    saved,
                    saved.one(id, CONTENT)?,
                    words,
                    s.capabilities.as_ref(),
                )?;
                (s.numeric, s.read_policy, s.read_templates) = (Some(section), policy, templates);
            }
            Stage::Occurrences => {
                s.occurrences = Some(occurrences::read(saved, saved.one(id, CONTENT)?, words)?)
            }
            Stage::Clauses => {
                let mut r: ClauseRead = settings::of(saved, id)?;
                let mask = |role| table::read_mask(saved, saved.one(id, role)?, BY_WORD, words);
                r.data = Arc::new(Data {
                    links: mask(role::LINKS)?,
                    common: mask(role::COMMON)?,
                });
                s.clauses = Some(r);
            }
            Stage::Selected => s.selected = Some(settings::of(saved, id)?),
        }
        s.composition.push(stage);
        at.push((meaning::of_stage(stage), id));
    }
    s.mixture = (mix.is_some() || !terms.is_empty()).then_some(Mixture {
        exact: mix,
        mask_terms: terms,
    });
    s.check()?;
    s.attach_rows(words.words)?;
    s.attach_slots(&base.embed)?;
    let mut places = Places::new();
    for (of, node) in at {
        note(&mut places, &s, of, node);
    }
    if !s.composition.is_empty() {
        places.insert(sections::COMPOSITION, None);
    }
    Ok((s, places))
}
