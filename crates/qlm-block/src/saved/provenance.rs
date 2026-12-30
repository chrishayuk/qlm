//! Where a model comes from: what made it, and the texts that each part learned from. A text is one node, however many
//! parts read it, and each record points at the part it is about. No model is saved or opened without this, since it is
//! how anyone can tell what a model was trained on.
use super::{
    content::settings,
    draft::Draft,
    reads::Places,
    revision::{digest, field, text, Revision},
    schema::{label, name, role},
    Refusal, Result,
};
use knotrail::{
    ordered2::{Occurrence, Value as Property},
    Id, Pin,
};
use serde_json::{Map, Value};
use std::collections::{btree_map::Entry, BTreeMap};

/// The record of the base model's own stages. Every other record has a section's name.
pub const BASE: &str = "model";
const WRITER: &str = "writer";
const SOURCES: &str = "sources";
const PATH: &str = "path";
const SHA256: &str = "sha256";

const ENGINE_REVISION: &str = "engine_revision";
const ENGINE: &str = "engine_sha256";
const ENTRY_POINT: &str = "entry_point";
const CREATED: &str = "created";
const POPULATION: &str = "population_sha256";
const LABEL: &str = "label";
const NAMES: [&str; 6] = [
    ENGINE_REVISION,
    ENGINE,
    ENTRY_POINT,
    CREATED,
    POPULATION,
    LABEL,
];
/// A record of what one part learned, and from what.
const RECORD: &str = "record";
/// The part that a record is about.
const ABOUT: &str = "about";
const SOURCE: &str = "source";
const DETAIL: &str = "detail";
/// An earlier model that this one was made from.
const EARLIER: &str = "earlier";

/// A text or file, by the name its writer gave it and its content.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Source {
    pub path: String,
    pub sha256: Pin,
}

/// What one part learned from, and everything else its writer recorded.
#[derive(Clone, Debug, PartialEq)]
pub struct Record {
    pub writer: String,
    pub sources: Vec<Source>,
    pub detail: Map<String, Value>,
}

/// Where a whole model comes from.
#[derive(Clone, Debug, PartialEq)]
pub struct Provenance {
    /// The source revision of the engine that made it, and the digest of the program that ran.
    pub engine_revision: String,
    pub engine: Pin,
    pub entry_point: String,
    pub created: String,
    /// The digest of everything it learned from.
    pub population: Pin,
    pub label: Option<String>,
    /// By part: [`BASE`] and each section.
    pub records: BTreeMap<String, Record>,
    /// The steps that made it from earlier models, the last step last.
    pub earlier: Vec<Value>,
}

fn refused<T>(why: String) -> Result<T> {
    Err(Refusal::Provenance(why))
}

impl Source {
    fn of(v: &Value) -> Option<Self> {
        let sha256 = super::pin_of(v.get(SHA256)?.as_str()?).ok()?;
        let path = v.get(PATH)?.as_str()?.to_string();
        (v.as_object()?.len() == 2).then_some(Source { path, sha256 })
    }
}
impl Record {
    /// A fit's own record: `{"writer", "sources": [{"path", "sha256"}]}` and what else it measured.
    pub fn of(record: &Value) -> Result<Self> {
        let mut detail = record.as_object().cloned().unwrap_or_default();
        let (writer, sources) = (detail.remove(WRITER), detail.remove(SOURCES));
        let writer = writer.as_ref().and_then(Value::as_str).map(String::from);
        let sources = sources
            .as_ref()
            .and_then(Value::as_array)
            .and_then(|s| s.iter().map(Source::of).collect::<Option<Vec<_>>>());
        match (writer, sources) {
            (Some(writer), Some(sources)) => Ok(Record {
                writer,
                sources,
                detail,
            }),
            _ => refused("a record names its writer, and each source by path and sha256".into()),
        }
    }
}

/// Refuses a part without a record, and a record of a part that is not there.
fn check(records: &BTreeMap<String, Record>, places: &Places) -> Result<()> {
    let parts = || std::iter::once(BASE).chain(places.keys().copied());
    if let Some(part) = parts().find(|p| !records.contains_key(*p)) {
        return refused(format!("nothing says what {part} learned from"));
    }
    match records.keys().find(|r| !parts().any(|p| p == *r)) {
        Some(extra) => refused(format!(
            "a record of {extra}, which the model does not have"
        )),
        None => Ok(()),
    }
}

/// `places` has the node of each section, where it has one.
pub fn write(draft: &mut Draft, p: &Provenance, places: &Places) -> Result<Id> {
    check(&p.records, places)?;
    let mut says = vec![
        (ENGINE_REVISION, Property::Text(&p.engine_revision)),
        (ENGINE, Property::Bytes(&p.engine)),
        (ENTRY_POINT, Property::Text(&p.entry_point)),
        (CREATED, Property::Text(&p.created)),
        (POPULATION, Property::Bytes(&p.population)),
    ];
    says.extend(p.label.as_deref().map(|l| (LABEL, Property::Text(l))));
    let node = draft.node(label::PROVENANCE, &says)?;
    let mut sources = BTreeMap::new();
    for (part, r) in &p.records {
        let says = [
            (name::TEXT, Property::Text(part)),
            (WRITER, Property::Text(&r.writer)),
        ];
        let record = draft.node(label::RECORD, &says)?;
        draft.link(node, RECORD, record)?;
        if let Some(Some(place)) = places.get(part.as_str()) {
            draft.link(record, ABOUT, *place)?;
        }
        for s in &r.sources {
            let source = match sources.entry(s) {
                Entry::Occupied(e) => *e.get(),
                Entry::Vacant(e) => {
                    let says = [
                        (PATH, Property::Text(&s.path)),
                        (SHA256, Property::Bytes(&s.sha256)),
                    ];
                    *e.insert(draft.node(label::SOURCE, &says)?)
                }
            };
            draft.link(record, SOURCE, source)?;
        }
        let detail = settings::write_exactly(draft, &r.detail.clone().into())?;
        draft.link(record, DETAIL, detail)?;
    }
    for step in &p.earlier {
        let step = settings::write_exactly(draft, step)?;
        draft.link(node, EARLIER, step)?;
    }
    Ok(node)
}

fn read_record(saved: &Revision<'_>, id: Id, places: &Places) -> Result<(String, Record)> {
    let roles = [ABOUT, SOURCE, DETAIL];
    let node = saved.node(id, label::RECORD, &[name::TEXT, WRITER], &roles)?;
    let part = field(&node, name::TEXT, text)?;
    let about = match saved.uses(id, ABOUT)?[..] {
        [] => None,
        _ => Some(saved.one(id, ABOUT)?),
    };
    if places.get(part).copied().flatten() != about {
        return refused(format!("the record of {part} is about another node"));
    }
    let source = |id: Id| -> Result<Source> {
        let node = saved.node(id, label::SOURCE, &[PATH, SHA256], &[])?;
        Ok(Source {
            path: field(&node, PATH, text)?.into(),
            sha256: field(&node, SHA256, digest)?,
        })
    };
    let record = Record {
        writer: field(&node, WRITER, text)?.into(),
        sources: (saved.uses(id, SOURCE)?.into_iter())
            .map(source)
            .collect::<Result<_>>()?,
        detail: settings::read(saved, saved.one(id, DETAIL)?)?,
    };
    Ok((part.into(), record))
}

pub fn read(saved: &Revision<'_>, model: Id, places: &Places) -> Result<Provenance> {
    let id = match saved.uses(model, role::PROVENANCE)?[..] {
        [id] => id,
        [] => return refused("the model does not say where it comes from".into()),
        _ => return refused("the model says twice where it comes from".into()),
    };
    let node = saved.node(id, label::PROVENANCE, &NAMES, &[RECORD, EARLIER])?;
    let says = |node: &Occurrence<'_>, name| field(node, name, text).map(String::from);
    let mut records = BTreeMap::new();
    for r in saved.uses(id, RECORD)? {
        let (part, record) = read_record(saved, r, places)?;
        if records.insert(part.clone(), record).is_some() {
            return refused(format!("two records of {part}"));
        }
    }
    check(&records, places)?;
    let label = node.record.get(LABEL).is_some();
    Ok(Provenance {
        engine_revision: says(&node, ENGINE_REVISION)?,
        engine: field(&node, ENGINE, digest)?,
        entry_point: says(&node, ENTRY_POINT)?,
        created: says(&node, CREATED)?,
        population: field(&node, POPULATION, digest)?,
        label: label.then(|| says(&node, LABEL)).transpose()?,
        records,
        earlier: (saved.uses(id, EARLIER)?.into_iter())
            .map(|step| settings::read(saved, step))
            .collect::<Result<_>>()?,
    })
}
