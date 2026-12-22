//! The composed reads' fits as tasks of `qlm fit`: the reuse read, the clause read and the selected read, each over a
//! frozen parent. A request names its task in the field [`TASK`]; the rest of it is the task's own request, read with
//! that request's rules (unknown fields refused). A request without the field is a base fit or a recount, as before.
use super::{capability, Event, Observer, Refusal, Stage};
use crate::fit::{clauses, reuse, selected};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::path::Path;

/// The request field that names a composed read's fit.
pub const TASK: &str = "task";

/// Which read a composed fit acquires. Its name is the request's `task` value. For the clause and selected reads it is
/// also the section's name; the reuse read's section is `occurrence_read`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    ReuseRead,
    ClauseRead,
    SelectedRead,
    Capability,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Self::ReuseRead => "reuse_read",
            Self::ClauseRead => "clause_read",
            Self::Capability => "capability",
            Self::SelectedRead => "selected_read",
        }
    }
}

/// A composed fit, read and not yet run.
pub enum Composed {
    Reuse(reuse::Request),
    Clauses(clauses::Request),
    Selected(selected::Request),
    Capability(capability::Request),
}

/// A composed fit, run and not yet saved.
pub enum Fitted {
    Reuse(reuse::Fitted),
    Clauses(clauses::Fitted),
    Selected(selected::Fitted),
    Capability(Box<capability::Fitted>),
}

fn parse<T: serde::de::DeserializeOwned>(request: Value) -> Result<T, Refusal> {
    serde_json::from_value(request).map_err(Refusal::Request)
}

impl Composed {
    /// The task the request names, or None when it names none. A named task whose request is not its form is refused.
    pub fn read(request: &[u8]) -> Result<Option<Self>, Refusal> {
        let mut fields: Map<String, Value> =
            serde_json::from_slice(request).map_err(Refusal::Request)?;
        let Some(task) = fields.remove(TASK) else {
            return Ok(None);
        };
        let kind: Kind = serde_json::from_value(task).map_err(Refusal::Request)?;
        let rest = Value::Object(fields);
        Ok(Some(match kind {
            Kind::ReuseRead => Self::Reuse(parse(rest)?),
            Kind::ClauseRead => Self::Clauses(parse(rest)?),
            Kind::Capability => Self::Capability(parse(rest)?),
            Kind::SelectedRead => Self::Selected(parse(rest)?),
        }))
    }

    pub fn kind(&self) -> Kind {
        match self {
            Self::Reuse(_) => Kind::ReuseRead,
            Self::Clauses(_) => Kind::ClauseRead,
            Self::Capability(_) => Kind::Capability,
            Self::Selected(_) => Kind::SelectedRead,
        }
    }

    /// What the request names: the task and its parent. The parent and texts are checked when the fit starts.
    pub fn summary(&self) -> Value {
        let (parent, id) = match self {
            Self::Reuse(r) => (&r.parent, &r.parent_id),
            Self::Clauses(r) => (&r.parent, &r.parent_id),
            Self::Capability(r) => (&r.parent, &r.parent_id),
            Self::Selected(r) => (&r.parent, &r.parent_id),
        };
        json!({"task": self.kind().name(), "parent": parent, "parent_id": id})
    }

    pub fn fit(
        self,
        cancel: &(dyn Fn() -> bool + Sync),
        report: &dyn Fn(Stage, Event),
    ) -> Result<Fitted, Refusal> {
        Ok(match self {
            Self::Reuse(r) => {
                let progress = |s, p| report(Stage::ReuseRead(s), Event::Progress(p));
                Fitted::Reuse(reuse::fit(r, cancel, &progress).map_err(Refusal::ReuseRead)?)
            }
            Self::Clauses(r) => {
                let progress = |s, p| report(Stage::ClauseRead(s), Event::Progress(p));
                Fitted::Clauses(clauses::fit(r, cancel, &progress).map_err(Refusal::ClauseRead)?)
            }
            Self::Capability(r) => {
                let observer = Observer { cancel, report };
                observer.start(Stage::Capability)?;
                let f = capability::fit(r, cancel)?;
                observer.done(Stage::Capability, f.record.clone());
                Fitted::Capability(Box::new(f))
            }
            Self::Selected(r) => {
                Fitted::Selected(selected::fit(r, cancel).map_err(Refusal::SelectedRead)?)
            }
        })
    }
}

impl Fitted {
    /// Write the parent with the read added, and return the new checkpoint's id.
    pub fn save(&self, out: &Path, engine: String, created: &str) -> Result<String, Refusal> {
        match self {
            Self::Reuse(f) => f.save(out, engine, created).map_err(Refusal::ReuseRead),
            Self::Clauses(f) => f.save(out, engine, created).map_err(Refusal::ClauseRead),
            Self::Capability(f) => f.save(out, engine, created).map_err(Refusal::Format),
            Self::Selected(f) => f.save(out, engine, created).map_err(Refusal::SelectedRead),
        }
    }

    /// The fitted read and what its fit measured, as the final report gives them.
    pub fn report(&self) -> Value {
        match self {
            Self::Reuse(f) => json!({"read": f.read(), "fits": f.outcomes()}),
            Self::Clauses(f) => json!({"read": f.read(), "fits": f.estimates.outcomes()}),
            Self::Capability(f) => f.record.clone(),
            Self::Selected(f) => json!({"read": f.read(), "fit": f.record()}),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn refused(request: Value) -> Refusal {
        match Composed::read(&serde_json::to_vec(&request).unwrap()) {
            Err(e) => e,
            Ok(Some(c)) => panic!("read as {:?}", c.kind()),
            Ok(None) => panic!("read as no task"),
        }
    }

    #[test]
    fn a_request_without_a_task_is_no_composed_fit() {
        let r = json!({"parent": "p", "texts": []});
        assert!(Composed::read(&serde_json::to_vec(&r).unwrap())
            .unwrap()
            .is_none());
    }

    #[test]
    fn an_unknown_task_or_a_field_its_request_lacks_is_refused_typed() {
        assert!(matches!(
            refused(json!({"task": "story_read"})),
            Refusal::Request(_)
        ));
        assert!(matches!(refused(json!({"task": 3})), Refusal::Request(_)));
        // each task's request keeps its own rule: an unknown field is refused, not ignored
        for task in ["reuse_read", "clause_read", "selected_read"] {
            let e =
                refused(json!({"task": task, "parent": "p", "parent_id": "x", "unexpected": 1}));
            assert!(matches!(e, Refusal::Request(_)), "{task}");
        }
    }

    #[test]
    fn a_request_that_is_not_json_is_refused_typed() {
        assert!(matches!(Composed::read(b"{"), Err(Refusal::Request(_))));
    }

    #[test]
    fn the_task_names_are_the_reads_section_names() {
        assert_eq!(Kind::ReuseRead.name(), "reuse_read");
        assert_eq!(Kind::ClauseRead.name(), crate::clause_read::NAME);
        assert_eq!(Kind::SelectedRead.name(), crate::selected_read::NAME);
        for k in [Kind::ReuseRead, Kind::ClauseRead, Kind::SelectedRead] {
            assert_eq!(serde_json::from_value::<Kind>(json!(k.name())).unwrap(), k);
        }
    }
}
