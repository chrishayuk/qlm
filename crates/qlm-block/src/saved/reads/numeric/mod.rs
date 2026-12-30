//! The numeric read: its lexicon, when it reads, its yes-or-no answers, and what scores a derivation.
use crate::saved::{
    content::settings,
    content::table::{self, Shape, Words},
    draft::Draft,
    reads::programs::Programs,
    revision::{field, real, text, Revision},
    schema::{axis, label, name, role},
    Result,
};
use crate::{
    compose::{BooleanData, EndPrior, NumericData},
    quantity::scorer::Templates,
    sections::{NumericSection, ReadPolicySection, ReadTemplates},
    Comparison, ModelLibrary,
};
use knotrail::{ordered2::Value, Id};
use std::sync::Arc;

mod address;
mod config;
mod gate;
mod lexicon;
mod policy;
use lexicon::{Answers, Lexicon};

const LEXICON: &str = "lexicon";
const VALUE_GATE: &str = "value_gate";
const YES_NO_GATE: &str = "yes_no_gate";
const SIMILARITY: &str = "similarity";
const CONTENT: &str = "content_words";
const ANSWERS: &str = "answers";
const ADDRESS: &str = "address";
const POLICY: &str = "policy";
const TEMPLATES: &str = "templates";
const TEMPLATE_NAMES: &str = "template_parameters";
const PRIOR: [&str; 2] = ["end_prior_a", "end_prior_b"];
const TAU: &str = "tau";
const VECTORS: Shape = Shape {
    row_is: axis::WORDS,
    place_is: axis::FEATURES,
};
const PER_OUTCOME: Shape = Shape {
    row_is: axis::OUTCOMES,
    place_is: axis::FEATURES,
};
/// What a value may be written with: the engine's own limit for a lexicon's numbers.
const MAX_DIGITS: usize = crate::execution_contracts::MAX_DIGITS;

pub fn write(
    draft: &mut Draft,
    words: Words<'_>,
    s: &NumericSection,
    programs: &Programs,
    policy: Option<&ReadPolicySection>,
    templates: Option<&ReadTemplates>,
) -> Result<Id> {
    let d = &s.data;
    let (a, b) = d.end_prior.counts();
    let mut fields: Vec<_> = PRIOR.into_iter().zip([a, b].map(Value::Float)).collect();
    fields.extend(
        d.boolean
            .as_ref()
            .map(|b| (TAU, Value::Float(b.comparison.tau()))),
    );
    let node = draft.node(label::NUMERIC_READ, &fields)?;
    config::write(draft, node, &s.config, programs)?;
    if let Some(a) = &d.address {
        let a = address::write(draft, words, a)?;
        draft.link(node, ADDRESS, a)?;
    }
    let lexicon = settings::write(draft, &Lexicon::of(&d.lexicon))?;
    draft.link(node, LEXICON, lexicon)?;
    let g = gate::write(draft, words, &d.value_gate)?;
    draft.link(node, VALUE_GATE, g)?;
    if let Some(b) = &d.boolean {
        let g = gate::write(draft, words, &b.gate)?;
        draft.link(node, YES_NO_GATE, g)?;
        let per_outcome = b.comparison.rows().len() > b.comparison.dim() * words.words.len();
        let shape = if per_outcome { PER_OUTCOME } else { VECTORS };
        let vectors = table::write(draft, shape, words, b.comparison.dim(), b.comparison.rows())?;
        draft.link(node, SIMILARITY, vectors)?;
        let content = table::write_mask(draft, PER_OUTCOME, words, b.comparison.content())?;
        draft.link(node, CONTENT, content)?;
        let answers = settings::write(draft, &Answers::of(&b.table))?;
        draft.link(node, ANSWERS, answers)?;
    }
    if let Some(p) = policy {
        let by_word = templates.map(|t| [&*t.params.word_classes, &*t.params.word_vectors]);
        let p = policy::write(draft, words, p, by_word.unwrap_or_default())?;
        draft.link(node, POLICY, p)?;
    }
    if let Some(t) = templates {
        let names = settings::write(draft, &t.params)?;
        draft.link(node, TEMPLATE_NAMES, names)?;
        let t = settings::write(draft, &t.templates)?;
        draft.link(node, TEMPLATES, t)?;
    }
    Ok(node)
}

type Read = (
    NumericSection,
    Option<ReadPolicySection>,
    Option<ReadTemplates>,
);
pub fn read(
    saved: &Revision<'_>,
    id: Id,
    words: Words<'_>,
    library: Option<&ModelLibrary>,
) -> Result<Read> {
    let roles = [
        TEMPLATE_NAMES,
        ADDRESS,
        config::OFFER,
        role::SETTINGS,
        LEXICON,
        VALUE_GATE,
        YES_NO_GATE,
        SIMILARITY,
        CONTENT,
        ANSWERS,
        POLICY,
        TEMPLATES,
    ];
    let node = saved.node(id, label::NUMERIC_READ, &[PRIOR[0], PRIOR[1], TAU], &roles)?;
    let some = |role| -> Result<Option<Id>> {
        match saved.uses(id, role)?.is_empty() {
            true => Ok(None),
            false => saved.one(id, role).map(Some),
        }
    };
    let yes_no = |g: Id| -> Result<BooleanData> {
        let similarity = saved.one(id, SIMILARITY)?;
        let per_outcome = field(&saved.0.get(similarity)?, name::ROW_IS, text)? == axis::OUTCOMES;
        let shape = if per_outcome { PER_OUTCOME } else { VECTORS };
        let rows = table::read_any_width(saved, similarity, shape, words)?;
        let dim = rows.len() / (words.words.len() + usize::from(per_outcome));
        let content = table::read_mask(saved, saved.one(id, CONTENT)?, PER_OUTCOME, words)?;
        let comparison = Comparison::new(rows, dim, false, content, field(&node, TAU, real)?)?;
        let answers: Answers = settings::read(saved, saved.one(id, ANSWERS)?)?;
        Ok(BooleanData {
            gate: Arc::new(gate::read(saved, g, words)?),
            comparison: Arc::new(comparison),
            table: Arc::new(answers.table()?),
        })
    };
    let data = NumericData {
        lexicon: Arc::new(settings::read::<Lexicon>(saved, saved.one(id, LEXICON)?)?.lexicon()?),
        value_gate: Arc::new(gate::read(saved, saved.one(id, VALUE_GATE)?, words)?),
        end_prior: EndPrior::new(field(&node, PRIOR[0], real)?, field(&node, PRIOR[1], real)?)?,
        boolean: some(YES_NO_GATE)?.map(yes_no).transpose()?,
        address: some(ADDRESS)?
            .map(|a| address::read(saved, a, words))
            .transpose()?,
    };
    let config = config::read(saved, id, library)?;
    let policy = some(POLICY)?
        .map(|p| policy::read(saved, p, words))
        .transpose()?;
    let templates = |t: Id| -> Result<ReadTemplates> {
        let templates: Templates = settings::read(saved, t)?;
        templates.check()?;
        Ok(ReadTemplates {
            params: settings::read(saved, saved.one(id, TEMPLATE_NAMES)?)?,
            templates,
        })
    };
    let templates = some(TEMPLATES)?.map(templates).transpose()?;
    Ok((NumericSection { config, data }, policy, templates))
}
