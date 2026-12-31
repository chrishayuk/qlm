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
fn put(edits: &mut Vec<Edit>, id: Id, label: &str, data: &[u8], uses: &[Id]) -> Result<()> {
    edits.push(Edit::PutNode(
        id,
        Body::new(label, id, &[("data", Field::Bytes(data))]).map_err(err)?,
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
fn body<'a>(g: &Graph<'a>, id: Id, label: &str) -> Result<&'a [u8]> {
    let node = g.get(id).map_err(err)?;
    if node.record.label == label {
        if let Some(Field::Bytes(x)) = node.record.get("data") {
            return Ok(x);
        }
    }
    Err(format!("invalid {label} node"))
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
    if body(g, 1, "Foundation")? != b"2" {
        return Err("unsupported model".into());
    }
    let ids = dependencies(g, 1)?;
    if ids.len() > l.max_stories.min(10000) / 20 {
        return Err("story budget exceeded".into());
    }
    let mut docs = vec![];
    for (i, id) in ids.into_iter().enumerate() {
        if id != 1000 + i as u64 {
            return Err("incorrect observation order".into());
        }
        let text = std::str::from_utf8(body(g, id, "Observations")?).map_err(err)?;
        let start = docs.len();
        docs.extend(text.split('\0').map(str::to_owned));
        if docs.len() != start + 20 {
            return Err("invalid block".into());
        }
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
    let ids = (1000..1000 + docs.len() as u64 / 20).collect::<Vec<_>>();
    for (i, group) in docs
        .chunks(20)
        .enumerate()
        .skip(parent.map_or(0, |x| x.1 / 20))
    {
        put(
            &mut edits,
            ids[i],
            "Observations",
            group.join("\0").as_bytes(),
            &[],
        )?;
    }
    put(&mut edits, 1, "Foundation", b"2", &ids)?;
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
