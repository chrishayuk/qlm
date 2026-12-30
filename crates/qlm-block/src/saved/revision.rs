//! One revision of a saved model, read by label and role. Whatever a reader does not know is refused: a property or a
//! use that nobody reads would be part of the model and change nothing.
use crate::saved::Result;
use knotrail::{
    ordered2::{Durability, Graph, Occurrence, Outgoing, Repository, Row, Store, Value, Verify},
    Id, Pin,
};
use std::path::Path;

/// The store of a repository, to read and not to write: also when nobody may write its files. Everything is verified
/// before anything is read. This is the only way in which a program here opens a model it does not change.
pub fn look(repository: &Path) -> Result<Store<'static>> {
    Ok(Repository::look(repository, |from| from.load(Verify::Now))?)
}

/// A repository to publish in, and its store. Everything is verified first here too, so that no revision is ever
/// published on top of damage that its edit did not happen to read.
pub fn open_to_edit(repository: &Path) -> Result<(Repository, Store<'static>)> {
    let to = Repository::open(repository, Durability::Device)?;
    let store = to.load(Verify::Now)?;
    Ok((to, store))
}

pub struct Revision<'a>(pub Graph<'a>);
impl<'a> Revision<'a> {
    /// The node `id`, which must have this label, and no property or role beyond these.
    pub fn node(
        &self,
        id: Id,
        label: &str,
        names: &[&str],
        roles: &[&str],
    ) -> Result<Occurrence<'a>> {
        let node = self.0.get(id)?;
        if node.record.label != label {
            return Err(format!("node {id} is a {}, not a {label}", node.record.label).into());
        }
        if let Some((n, _)) = node.record.properties().find(|(n, _)| !names.contains(n)) {
            return Err(format!("{label} {id} has the unknown property {n}").into());
        }
        if let Some(u) = self
            .row(id)?
            .uses()
            .iter()
            .find(|u| !roles.contains(&u.record.label))
        {
            return Err(format!("{label} {id} has the unknown role {}", u.record.label).into());
        }
        Ok(node)
    }
    pub fn row(&self, id: Id) -> Result<Row<'a>> {
        Ok(self.0.row(id)?)
    }
    /// What `owner` uses as `role`, in order.
    pub fn uses(&self, owner: Id, role: &str) -> Result<Vec<Id>> {
        let row = self.row(owner)?;
        let uses = row.uses().iter().filter(|u| u.record.label == role);
        Ok(uses.map(|u| u.target).collect())
    }
    /// The one use that `owner` has as `role`.
    pub fn one_use(&self, owner: Id, role: &str) -> Result<Outgoing<'a>> {
        let row = self.row(owner)?;
        let mut uses = row.uses().iter().filter(|u| u.record.label == role);
        match (uses.next(), uses.next()) {
            (Some(u), None) => Ok(*u),
            (None, _) => Err(format!("node {owner} has no {role}").into()),
            _ => Err(format!("node {owner} has more than one {role}").into()),
        }
    }
    pub fn one(&self, owner: Id, role: &str) -> Result<Id> {
        Ok(self.one_use(owner, role)?.target)
    }
}

/// A property of a node, of the type the caller expects.
pub fn field<'a, T>(
    node: &Occurrence<'a>,
    name: &str,
    of: impl Fn(Value<'a>) -> Option<T>,
) -> Result<T> {
    let value = node.record.get(name).and_then(of);
    value.ok_or_else(|| format!("a {} without a fitting {name}", node.record.label).into())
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
