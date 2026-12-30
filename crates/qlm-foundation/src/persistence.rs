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
    if body(g, 1, "Foundation")? != b"1" {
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
fn resolve(g: &Graph) -> Result<(Vec<u8>, bool)> {
    let data = body(g, 2, "Acquisition")?;
    if dependencies(g, 2)? != [1] {
        return Err("missing observations".into());
    }
    // Executable programs live only on definition nodes. Rebuild their ordered
    // arguments using the actual graph dependencies, with separate qualifications.
    let mut evidence: Value = serde_json::from_slice(data).map_err(err)?;
    let count = evidence[1]["rules"]
        .as_array()
        .ok_or("missing rules")?
        .len();
    if !(1..=2).contains(&count) || !evidence[1].is_object() {
        return Err("invalid rule count".into());
    }
    let mut program = vec![];
    for i in 0..=count {
        let id = 101 + i as u64;
        let links = if i == 0 { vec![2] } else { vec![2, id - 1] };
        if dependencies(g, id)? != links || dependencies(g, id + 100)? != [id, 2] {
            return Err("broken program dependencies".into());
        }
        let [lag, op] = body(g, id, "Definition")? else {
            return Err("invalid definition".into());
        };
        let active = match body(g, id + 100, "Qualification")? {
            [1] => true,
            [0] => false,
            _ => return Err("invalid qualification".into()),
        };
        let operand = json!({"lag":lag,"op":op});
        program.push(operand.clone());
        if i == 0 {
            if !active {
                return Err("unqualified first operand".into());
            }
            evidence[1]["first"] = operand;
        } else {
            let r = evidence[1]["rules"][i - 1]
                .as_object_mut()
                .ok_or("invalid rule")?;
            r.insert("prog".into(), json!(program));
            r.insert("active".into(), json!(active));
        }
    }
    let data = serde_json::to_vec(&evidence).map_err(err)?;
    learner::sequence(&data)?;
    if dependencies(g, 3)? != [102, 202] {
        return Err("missing dependency".into());
    }
    match body(g, 3, "Standing")? {
        [1] => Ok((data, true)),
        [0] => Ok((data, false)),
        _ => Err("invalid standing".into()),
    }
}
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
        let revision = if let Some(s) = expected {
            if s.len() != 64 || !s.is_ascii() {
                return Err("invalid pin".into());
            }
            let mut x = [0; 32];
            for (i, v) in x.iter_mut().enumerate() {
                *v = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).map_err(err)?
            }
            if hex(x) != s {
                return Err("noncanonical pin".into());
            }
            x
        } else {
            head
        };
        let graph = Graph::open(&store, revision).map_err(err)?;
        let docs = history(&graph, limits)?;
        let tokens = validate(&docs, limits, true)?;
        let (data, enabled) = resolve(&graph)?;
        let engine = learner::Engine::new(&docs, &data, enabled)?;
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
        publish(path, None, docs, true, limits, stop, emit)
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
        *self = publish(
            &self.path,
            Some((tip, self.n)),
            &docs,
            self.enabled,
            limits,
            stop,
            emit,
        )?;
        Ok(self.info())
    }
    pub fn set_authority(
        &mut self,
        enabled: bool,
        limits: &Limits,
        stop: &dyn Fn() -> bool,
    ) -> Result<Report> {
        check(stop)?;
        if enabled == self.enabled {
            return Err("unchanged authority".into());
        }
        if self.n > limits.max_stories || self.tokens > limits.max_tokens {
            return Err("budget exceeded".into());
        }
        let (mut r, store, tip) = repo(&self.path)?;
        if tip != self.revision {
            return Err("stale parent".into());
        }
        let mut e = vec![];
        put(&mut e, 3, "Standing", &[enabled as u8], &[102, 202])?;
        let c = commit(&store, &[tip], &e).map_err(err)?;
        check(stop)?;
        let id = r.publish(BRANCH, &c, &[]).map_err(err)?;
        // Close the writer before the independent pinned reopen.
        drop(r);
        *self = Self::open(&self.path, Some(&hex(id)), limits)?;
        Ok(self.info())
    }
}
fn publish(
    path: &Path,
    parent: Option<(Pin, usize)>,
    docs: &[String],
    enabled: bool,
    l: &Limits,
    stop: &dyn Fn() -> bool,
    emit: &dyn Fn(Event),
) -> Result<Model> {
    check(stop)?;
    validate(docs, l, true)?;
    let payload = learner::acquire(docs, stop, emit)?;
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
    put(&mut edits, 1, "Foundation", b"1", &ids)?;
    let mut evidence: Value = serde_json::from_slice(&payload).map_err(err)?;
    evidence[1]
        .as_object_mut()
        .ok_or("missing fit")?
        .remove("first");
    for r in evidence[1]["rules"].as_array_mut().ok_or("missing rules")? {
        let fields = r.as_object_mut().ok_or("missing fit")?;
        fields.remove("prog");
        fields.remove("active");
    }
    put(
        &mut edits,
        2,
        "Acquisition",
        &serde_json::to_vec(&evidence).map_err(err)?,
        &[1],
    )?;
    for (i, (lag, op, active)) in learner::sequence(&payload)?.into_iter().enumerate() {
        let id = 101 + i as u64;
        let links = if i == 0 { vec![2] } else { vec![2, id - 1] };
        put(&mut edits, id, "Definition", &[lag, op], &links)?;
        put(
            &mut edits,
            id + 100,
            "Qualification",
            &[active as u8],
            &[id, 2],
        )?;
    }
    put(&mut edits, 3, "Standing", &[enabled as u8], &[102, 202])?;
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
