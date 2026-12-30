//! One revision of a saved model, and what has been read of it. A node, a property or a use that nobody reads would be
//! part of the model and change nothing, so [`Revision::finish`] refuses a revision that has one.
use crate::saved::{
    schema::{MAIN, ORIGIN, PORT, WEIGHT},
    Result,
};
use knotrail::{
    ordered2::{Durability, Graph, Occurrence, Outgoing, Repository, Store, Value, Verify},
    Id, Pin,
};
use std::{cell::RefCell, collections::HashMap, path::Path};

/// The store of a repository, to read and not to write: also when nobody may write its files. Everything is verified
/// before anything is read. This is the only way in which a program here opens a model it does not change.
pub fn look(repository: &Path) -> Result<Store<'static>> {
    Ok(Repository::look(repository, |from| from.load(Verify::Now))?)
}
/// The same, with the newest revision of the model in it.
pub fn look_newest(repository: &Path) -> Result<(Store<'static>, Pin)> {
    let read = |from: &Repository| Ok((from.load(Verify::Now)?, from.head(MAIN)?));
    match Repository::look(repository, read)? {
        (store, Some(pin)) => Ok((store, pin)),
        (_, None) => Err(format!("{} holds no model", repository.display()).into()),
    }
}

/// A repository to publish in, and its store. Everything is verified first here too, so that no revision is ever
/// published on top of damage that its edit did not happen to read.
pub fn open_to_edit(repository: &Path) -> Result<(Repository, Store<'static>)> {
    let to = Repository::open(repository, Durability::Device)?;
    let store = to.load(Verify::Now)?;
    Ok((to, store))
}

/// What was asked of one node: its properties and the roles of its uses, by name.
#[derive(Default)]
struct Asked<'a> {
    properties: Vec<&'a str>,
    roles: Vec<&'a str>,
}
fn note<'a>(all: &mut Vec<&'a str>, name: &'a str) {
    if !all.contains(&name) {
        all.push(name);
    }
}

pub struct Revision<'a> {
    pub graph: Graph<'a>,
    asked: RefCell<HashMap<Id, Asked<'a>>>,
}
impl<'a> Revision<'a> {
    pub fn new(graph: Graph<'a>) -> Self {
        Revision {
            graph,
            asked: RefCell::default(),
        }
    }
    /// The node `id`, whatever it is.
    pub fn any(&self, id: Id) -> Result<Node<'_, 'a>> {
        let found = self.graph.get(id)?;
        if found.record.origin != ORIGIN {
            return Err(format!("node {id} is not from the writer of models").into());
        }
        self.asked.borrow_mut().entry(id).or_default();
        Ok(Node { found, of: self })
    }
    /// The node `id`, which must have this label.
    pub fn node(&self, id: Id, label: &str) -> Result<Node<'_, 'a>> {
        let node = self.any(id)?;
        match node.label() == label {
            true => Ok(node),
            false => Err(format!("node {id} is a {}, not a {label}", node.label()).into()),
        }
    }
    fn found(&self, owner: Id, role: &'a str) -> Result<Vec<Outgoing<'a>>> {
        note(
            &mut self.asked.borrow_mut().entry(owner).or_default().roles,
            role,
        );
        let row = self.graph.row(owner)?;
        let uses = row.uses().iter().filter(|u| u.record.label == role);
        uses.map(|u| plain(u).map(|()| *u)).collect()
    }
    /// What `owner` uses as `role`, in order.
    pub fn uses(&self, owner: Id, role: &'a str) -> Result<Vec<Id>> {
        let target = |u: Outgoing<'a>| says_nothing(&u).map(|()| u.target);
        self.found(owner, role)?.into_iter().map(target).collect()
    }
    /// Every use that `owner` has, in order, with its role.
    pub fn every_use(&self, owner: Id) -> Result<Vec<(&'a str, Id)>> {
        let row = self.graph.row(owner)?;
        let mut all = Vec::new();
        for u in row.uses() {
            plain(u)?;
            says_nothing(u)?;
            all.push((u.record.label, u.target));
        }
        let mut asked = self.asked.borrow_mut();
        let roles = &mut asked.entry(owner).or_default().roles;
        all.iter().for_each(|(role, _)| note(roles, role));
        Ok(all)
    }
    /// The one use that `owner` has as `role`.
    pub fn one(&self, owner: Id, role: &'a str) -> Result<Id> {
        self.maybe(owner, role)?
            .ok_or_else(|| format!("node {owner} has no {role}").into())
    }
    /// The same, where the use may be absent.
    pub fn maybe(&self, owner: Id, role: &'a str) -> Result<Option<Id>> {
        match self.uses(owner, role)?[..] {
            [] => Ok(None),
            [id] => Ok(Some(id)),
            _ => Err(format!("node {owner} has more than one {role}").into()),
        }
    }
    /// The same, where the use itself says one thing, called `name`.
    pub fn maybe_noted(
        &self,
        owner: Id,
        role: &'a str,
        name: &str,
    ) -> Result<Option<(Id, Value<'a>)>> {
        let u = match self.found(owner, role)?[..] {
            [] => return Ok(None),
            [u] => u,
            _ => return Err(format!("node {owner} has more than one {role}").into()),
        };
        let mut says = u.record.properties();
        match (says.next(), says.next()) {
            (Some((n, value)), None) if n == name => Ok(Some((u.target, value))),
            _ => Err(
                format!("the {role} of node {owner} says something else than its {name}").into(),
            ),
        }
    }

    /// Refuses whatever of the revision nobody has asked for.
    pub fn finish(&self) -> Result<()> {
        let asked = self.asked.borrow();
        for node in self.graph.nodes()? {
            let what = format!("{} {}", node.record.label, node.id);
            let Some(asked) = asked.get(&node.id) else {
                return Err(format!("nothing in the model reads {what}").into());
            };
            let mut names = node.record.properties().map(|(n, _)| n);
            if let Some(n) = names.find(|n| !asked.properties.contains(n)) {
                return Err(format!("{what} has the property {n}, which nobody reads").into());
            }
            let row = self.graph.row(node.id)?;
            let mut roles = row.uses().iter().map(|u| u.record.label);
            if let Some(r) = roles.find(|r| !asked.roles.contains(r)) {
                return Err(format!("{what} has a use as {r}, which nobody reads").into());
            }
        }
        Ok(())
    }
}
/// Refuses a use with a weight, a port or an origin that the writer never gives, because no reader asks for them.
fn plain(u: &Outgoing<'_>) -> Result<()> {
    match (u.port, u.weight, u.record.origin) == (PORT, WEIGHT, ORIGIN) {
        true => Ok(()),
        false => Err(format!(
            "use {} has a port, a weight or an origin that nobody reads",
            u.id
        )
        .into()),
    }
}
fn says_nothing(u: &Outgoing<'_>) -> Result<()> {
    match u.record.properties().next() {
        None => Ok(()),
        Some((n, _)) => {
            Err(format!("use {} has the property {n}, which nobody reads", u.id).into())
        }
    }
}

/// A node being read. What it is asked for is noted in its revision.
#[derive(Clone, Copy)]
pub struct Node<'r, 'a> {
    found: Occurrence<'a>,
    of: &'r Revision<'a>,
}
impl<'a> Node<'_, 'a> {
    pub fn id(&self) -> Id {
        self.found.id
    }
    pub fn label(&self) -> &'a str {
        self.found.record.label
    }
    fn note(&self, name: &'a str) {
        let mut asked = self.of.asked.borrow_mut();
        note(
            &mut asked.entry(self.found.id).or_default().properties,
            name,
        );
    }
    pub fn get(&self, name: &'a str) -> Option<Value<'a>> {
        self.note(name);
        self.found.record.get(name)
    }
    /// Everything it says.
    pub fn properties(&self) -> Vec<(&'a str, Value<'a>)> {
        let all: Vec<_> = self.found.record.properties().collect();
        all.iter().for_each(|(name, _)| self.note(name));
        all
    }
}

/// A property of a node, of the type the caller expects.
pub fn field<'a, T>(
    node: &Node<'_, 'a>,
    name: &'a str,
    of: impl Fn(Value<'a>) -> Option<T>,
) -> Result<T> {
    let value = node.get(name).and_then(of);
    value.ok_or_else(|| format!("a {} without a fitting {name}", node.label()).into())
}
/// The same, where the property may be absent.
pub fn maybe_field<'a, T>(
    node: &Node<'_, 'a>,
    name: &'a str,
    of: impl Fn(Value<'a>) -> Option<T>,
) -> Result<Option<T>> {
    match node.get(name) {
        None => Ok(None),
        Some(_) => field(node, name, of).map(Some),
    }
}
pub fn uint(v: Value<'_>) -> Option<usize> {
    match v {
        Value::Uint(n) => n.try_into().ok(),
        _ => None,
    }
}
pub fn flag(v: Value<'_>) -> Option<bool> {
    match v {
        Value::Bool(b) => Some(b),
        _ => None,
    }
}
pub fn real(v: Value<'_>) -> Option<f64> {
    match v {
        Value::Float(x) => Some(x),
        _ => None,
    }
}
pub fn text(v: Value<'_>) -> Option<&str> {
    match v {
        Value::Text(s) => Some(s),
        _ => None,
    }
}
pub fn bytes(v: Value<'_>) -> Option<&[u8]> {
    match v {
        Value::Bytes(b) => Some(b),
        _ => None,
    }
}
pub fn digest(v: Value<'_>) -> Option<Pin> {
    bytes(v)?.try_into().ok()
}
