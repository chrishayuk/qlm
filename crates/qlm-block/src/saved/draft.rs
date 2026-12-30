//! A graph being declared, and its publication as one commit.
use crate::saved::{
    content::table::MOST_BLOCK_BYTES,
    schema::{ORIGIN, PORT, WEIGHT},
    Result,
};
use knotrail::{
    ordered2::{load, Body, Commit, EdgeDecl, Store, Value},
    Error, Id, Pin,
};

/// A node's declaration and its ordered uses.
struct Node {
    body: Body,
    uses: Vec<EdgeDecl>,
}

/// Nodes in the order they were declared; a node's id is its place, from 1.
pub struct Draft {
    /// How many bytes of numbers go into one node. Readers take any size.
    pub(crate) block_bytes: usize,
    nodes: Vec<Node>,
    uses: u64,
}
impl Draft {
    pub fn new(block_bytes: usize) -> Self {
        Draft {
            block_bytes: block_bytes.min(MOST_BLOCK_BYTES),
            nodes: vec![],
            uses: 0,
        }
    }
    pub fn node(&mut self, label: &str, properties: &[(&str, Value<'_>)]) -> Result<Id, Error> {
        let body = Body::new(label, ORIGIN, properties)?;
        let uses = Vec::new();
        self.nodes.push(Node { body, uses });
        Ok(self.nodes.len() as Id)
    }
    /// The next ordered use of `target` by `owner`.
    pub fn link(&mut self, owner: Id, role: &str, target: Id) -> Result<(), Error> {
        self.link_with(owner, role, target, &[])
    }
    /// The same, with properties of the use itself.
    pub fn link_with(
        &mut self,
        owner: Id,
        role: &str,
        target: Id,
        properties: &[(&str, Value<'_>)],
    ) -> Result<(), Error> {
        self.uses += 1;
        let owner = &mut self.nodes[owner as usize - 1];
        owner.uses.push(EdgeDecl {
            id: self.uses,
            target,
            port: PORT,
            weight: WEIGHT,
            body: Body::new(role, ORIGIN, properties)?,
        });
        Ok(())
    }
    /// The first commit of a model. `source` names what it was made from.
    pub fn commit(self, source: Pin) -> Result<Commit> {
        let rows = (1..).zip(self.nodes);
        let rows = rows.map(|(id, node)| Ok((id, node.body, node.uses)));
        Ok(load(&Store::new(), source, rows)?)
    }
}
