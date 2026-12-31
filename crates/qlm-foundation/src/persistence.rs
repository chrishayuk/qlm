//! A revision is one ordered2 commit. Immutable parents keep previous evidence addressable.
use super::*;
use knotrail::{
    ordered2::{
        commit, Body, Durability, EdgeDecl, Edit, Graph, Repository, Store, Value as Field, Verify,
    },
    Id, Pin,
};
const BRANCH: &str = "foundation";
fn err(e: impl std::fmt::Debug) -> String {
    format!("Knotrail: {e:?}")
}
fn put(edits: &mut Vec<Edit>, id: Id, label: &str, value: Field, uses: &[Id]) -> Result<()> {
    put_fields(edits, id, label, &[("value", value)], uses)
}
fn put_fields(
    edits: &mut Vec<Edit>,
    id: Id,
    label: &str,
    values: &[(&str, Field)],
    uses: &[Id],
) -> Result<()> {
    edits.push(Edit::PutNode(
        id,
        Body::new(label, id, values).map_err(err)?,
    ));
    let edges = uses
        .iter()
        .enumerate()
        .map(|(i, &target)| {
            Ok(EdgeDecl {
                id: id * 10000 + i as u64 + 1,
                target,
                port: 0,
                weight: 1.,
                body: Body::new("Reads", id, &[]).map_err(err)?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    edits.push(Edit::SetRow(id, edges));
    Ok(())
}
fn value<'a>(g: &Graph<'a>, id: Id, label: &str) -> Result<Field<'a>> {
    let r = g.get(id).map_err(err)?.record;
    if r.origin == id && r.label == label && r.properties().count() == 1 {
        if let Some(v) = r.get("value") {
            return Ok(v);
        }
    }
    Err(format!("invalid {label} node"))
}
fn text<'a>(g: &Graph<'a>, id: Id, label: &str) -> Result<&'a str> {
    match value(g, id, label)? {
        Field::Text(v) => Ok(v),
        _ => Err(format!("invalid {label} text")),
    }
}
fn exact_body(g: &Graph, id: Id, label: &str, props: &[(&str, Field)]) -> Result<()> {
    if Body::from(g.get(id).map_err(err)?.record) != Body::new(label, id, props).map_err(err)? {
        return Err(format!("invalid {label} properties"));
    }
    Ok(())
}
fn dependencies(g: &Graph, id: Id) -> Result<Vec<Id>> {
    Ok(g.row(id)
        .map_err(err)?
        .uses()
        .iter()
        .map(|x| x.target)
        .collect())
}
fn history(g: &Graph, l: &Limits) -> Result<Vec<String>> {
    if text(g, 1, "Foundation")? != "3" {
        return Err("unsupported model".into());
    }
    let ids = dependencies(g, 1)?;
    if ids.len() > l.max_stories.min(10000) {
        return Err("story budget exceeded".into());
    }
    let mut docs = vec![];
    for (i, id) in ids.into_iter().enumerate() {
        if id != 1000 + i as u64 {
            return Err("incorrect observation order".into());
        }
        let observation = text(g, id, "Story")?;
        if observation.len() > 60000 || !g.row(id).map_err(err)?.uses().is_empty() {
            return Err("invalid story node".into());
        }
        docs.push(observation.to_owned());
    }
    Ok(docs)
}
fn repo(path: &Path) -> Result<(Repository, Store<'static>, Pin)> {
    if !path.is_file() {
        return Err("missing model".into());
    }
    let r = Repository::open(path, Durability::Device).map_err(err)?;
    let tip = r
        .head(BRANCH)
        .map_err(err)?
        .ok_or("no Foundation revision")?;
    let store = r.load(Verify::Now).map_err(err)?;
    Ok((r, store, tip))
}
mod authority;
mod retention;
use authority::*;
impl Model {
    /// Current repository footprint, shared by all pins. No estimate of bytes
    /// exclusive to a revision, file-system allocation or transient journals.
    pub fn storage(&self) -> Result<Report> {
        let r = Repository::open(&self.path, Durability::Device).map_err(err)?;
        let head = r.head(BRANCH).map_err(err)?.ok_or("missing branch")?;
        let packs = r.packs().map_err(err)?;
        let database = self.path.metadata().map_err(err)?.len();
        let bytes = packs
            .iter()
            .try_fold(0u64, |n, p| n.checked_add(p.length))
            .ok_or("pack size overflow")?;
        let total = database
            .checked_add(bytes)
            .ok_or("repository size overflow")?;
        if r.head(BRANCH).map_err(err)? != Some(head) {
            return Err("repository head changed".into());
        }
        Ok(
            json!({"scope":"whole_repository","head":hex(head),"database_bytes":database,
                  "pack_count":packs.len(),"pack_bytes":bytes,"total_bytes":total}),
        )
    }
    pub fn open(path: &Path, expected: Option<&str>, limits: &Limits) -> Result<Self> {
        let (_, store, head) = repo(path)?;
        let graph = match expected {
            Some(pin) => knotrail_learn::replay::reopen(&store, pin).map_err(|e| e.to_string())?,
            None => Graph::open(&store, head).map_err(err)?,
        };
        let revision = graph.commit();
        let docs = history(&graph, limits)?;
        let tokens = validate(&docs, limits, true)?;
        let (data, enabled) = resolve(&graph)?;
        let engine = learner::Engine::new(&docs, data, enabled)?;
        Ok(Self {
            path: path.into(),
            revision,
            n: docs.len(),
            tokens,
            enabled,
            engine,
        })
    }
    pub fn train(
        path: &Path,
        docs: &[String],
        limits: &Limits,
        stop: &dyn Fn() -> bool,
        emit: &dyn Fn(Event),
    ) -> Result<Self> {
        if path.exists() {
            return Err("destination exists".into());
        }
        publish(path, None, docs, limits, stop, emit)
    }
    pub fn append(
        &mut self,
        extra: &[String],
        limits: &Limits,
        stop: &dyn Fn() -> bool,
        emit: &dyn Fn(Event),
    ) -> Result<Report> {
        check(stop)?;
        if extra.is_empty() {
            return Err("empty continuation".into());
        }
        let (_, store, tip) = repo(&self.path)?;
        if self.revision != tip {
            return Err("stale parent".into());
        }
        let mut docs = history(&Graph::open(&store, tip).map_err(err)?, limits)?;
        docs.extend_from_slice(extra);
        *self = publish(&self.path, Some((tip, self.n)), &docs, limits, stop, emit)?;
        Ok(self.info())
    }
    pub fn set_authority(
        &mut self,
        enabled: bool,
        limits: &Limits,
        stop: &dyn Fn() -> bool,
    ) -> Result<Report> {
        check(stop)?;
        let (_, store, _) = repo(&self.path)?;
        let graph = Graph::open(&store, self.revision).map_err(err)?;
        let joint = dependencies(&graph, PLAN)?[1];
        let standing = dependencies(&graph, joint)?[3];
        self.revise(standing, Decision::Flag(enabled), limits, stop)
    }
}
fn publish(
    path: &Path,
    parent: Option<(Pin, usize)>,
    docs: &[String],
    l: &Limits,
    stop: &dyn Fn() -> bool,
    emit: &dyn Fn(Event),
) -> Result<Model> {
    check(stop)?;
    validate(docs, l, true)?;
    let (choice, policy) = learner::acquire(docs, stop, emit)?;
    let mut edits = vec![];
    let ids = (1000..1000 + docs.len() as u64).collect::<Vec<_>>();
    for (i, story) in docs.iter().enumerate().skip(parent.map_or(0, |x| x.1)) {
        check(stop)?;
        put(&mut edits, ids[i], "Story", Field::Text(story), &[])?;
    }
    put(&mut edits, 1, "Foundation", Field::Text("3"), &ids)?;
    let mut previous = None;
    if let Some((pin, _)) = parent {
        let (_, ss, _) = repo(path)?;
        let g = Graph::open(&ss, pin).map_err(err)?;
        previous = Some(retention::prior_nodes(&g)?);
    }
    write_plan(&mut edits, &choice, &policy, docs.len(), previous)?;
    emit(json!({"stage":"publish","stories":docs.len()}));
    check(stop)?;
    let mut r = if parent.is_some() {
        Repository::open(path, Durability::Device)
    } else {
        Repository::create(path, Durability::Device)
    }
    .map_err(err)?;
    let store = r.load(Verify::Now).map_err(err)?;
    let parents = parent.map(|x| x.0);
    if r.head(BRANCH).map_err(err)? != parents {
        return Err("stale parent".into());
    }
    let c = commit(&store, parents.as_slice(), &edits).map_err(err)?;
    let id = r.publish(BRANCH, &c, &[]).map_err(err)?;
    // Close the writer before the independent pinned reopen.
    drop(r);
    Model::open(path, Some(&hex(id)), l)
}
mod intervention;
pub use intervention::Decision;
mod occurrence;
pub use occurrence::Occurrence;

#[cfg(test)]
mod native_tests {
    use super::*;
    #[test]
    fn story_nodes_and_plan_properties_are_native_at_every_revision() {
        let dir = std::env::temp_dir().join(format!(
            "default-native-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("graph.db");
        let docs = include_str!("../../../examples/data/lesson.txt")
            .lines()
            .map(str::to_owned)
            .collect::<Vec<_>>();
        let limits = Limits {
            max_stories: 120,
            max_tokens: 20000,
            max_steps: 0,
            max_evidence: 0,
        };
        let mut m = Model::train(&path, &docs, &limits, &|| false, &|_| {}).unwrap();
        let a = m.pin();
        let previous = m.locate(0, 0, 0).unwrap();
        m.append(&docs[..20], &limits, &|| false, &|_| {}).unwrap();
        assert_ne!(m.rebind(&previous).unwrap(), m.locate(100, 0, 0).unwrap());
        {
            let (_, store, _) = repo(&path).unwrap();
            for (pin, n) in [(a, 100), (m.pin(), 120)] {
                let graph = knotrail_learn::replay::reopen(&store, &pin).unwrap();
                let ids = dependencies(&graph, 1).unwrap();
                assert_eq!(ids.len(), n);
                for (i, id) in ids.iter().enumerate() {
                    assert_eq!(*id, 1000 + i as u64);
                    assert_eq!(text(&graph, *id, "Story").unwrap(), docs[i % 100]);
                }
                let mut kinds = std::collections::BTreeSet::new();
                for item in graph.nodes().unwrap() {
                    let r = item.record;
                    for (_, v) in r.properties() {
                        assert!(!matches!(v, Field::Bytes(_) | Field::Resource(..)));
                    }
                    match r.label {
                        "Definition" | "Offer" => {
                            assert!(matches!(r.get("lag"), Some(Field::Uint(_))));
                            assert!(matches!(r.get("operation"), Some(Field::Uint(_))))
                        }
                        "Standing" | "Promoted" | "Qualified" => {
                            assert!(matches!(r.get("value"), Some(Field::Bool(_))))
                        }
                        "Interpolation" | "CheckGain" => {
                            assert!(matches!(r.get("value"), Some(Field::Float(_))))
                        }
                        "SearchN" => assert!(matches!(r.get("value"), Some(Field::Uint(_)))),
                        _ => continue,
                    }
                    kinds.insert(r.label);
                }
                assert_eq!(kinds.len(), 8);
            }
        }
        std::fs::remove_dir_all(dir).unwrap();
    }
}
