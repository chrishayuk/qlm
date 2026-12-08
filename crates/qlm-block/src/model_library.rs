//! **The model's capability library**: the capabilities a checkpoint carries (section `capabilities/1`,
//! [`crate::sections`]) as part of the model graph, and their occurrences in a document's working graph.
//!
//! - **Store.** The library is the canonical content-addressed store ([`qlm_program::capability::Library`]);
//!   loading checks every entry's content id and dependencies, so a tampered capability is refused.
//! - **Resolution.** Every capability is resolved once, with its dependencies, into the [`Operation`] that
//!   `qlm_program::exec` runs. A working-graph node refers to a model-graph object by its content hash,
//!   [`ModelRef`]; [`ModelLibrary::resolve`] turns a `ModelRef` back into that operation (`None` for a hash the
//!   library does not hold), and [`ModelLibrary::resolve_node`] does it for a Capability node.
//! - **Occurrences.** [`ModelLibrary::write_nodes`] writes one [`NodeKind::Capability`] node per library entry
//!   (dependencies included), in id order, with `ModelRef` = its content id. Bounded: exactly
//!   [`ModelLibrary::len`] nodes, counted against the graph's `max_nodes` (a composed session adds the library's
//!   size to its document budget, [`crate::compose::Composition::session_with`]).
//!
//! Next step (target, not done here): **addressing over Capability nodes**. `invoke::invoke_step` still takes the
//! caller's address scores for a caller-supplied list of capabilities; an `Address` over these nodes (by their
//! features, the operands the state offers, or a learned scorer) would make capability selection itself a read
//! of the working graph.

use crate::invoke::Invocable;
use crate::quantity::Domain;
use qlm_program::capability::{Id, Library};
use qlm_program::graph::Operation;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Graph, Mode, ModelRef, NodeKind, Provenance};
use std::collections::BTreeMap;

/// The name a Capability node's provenance gives its source (the checkpoint section).
pub const NODE_SOURCE: &str = "capabilities/1";

/// A capability library, checked, with every capability resolved to its executable operation.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelLibrary {
    library: Library,
    /// Every entry's operation (dependencies resolved), by its content id's bytes.
    ops: BTreeMap<[u8; 32], Operation>,
}

/// The `ModelRef` of a capability: its content id.
pub fn model_ref(id: Id) -> ModelRef {
    ModelRef(id.bytes())
}

impl ModelLibrary {
    /// Checks `library` whole (content ids, dependencies, depth) and resolves every entry.
    pub fn new(library: Library) -> Result<ModelLibrary, String> {
        library
            .validate()
            .map_err(|e| format!("capabilities: {e:?}"))?;
        let ops = (library.entries())
            .map(|(id, _)| {
                (library.get(id))
                    .map(|op| (id.bytes(), op))
                    .map_err(|e| format!("capabilities: {e:?}"))
            })
            .collect::<Result<_, _>>()?;
        Ok(ModelLibrary { library, ops })
    }

    /// The store.
    pub fn library(&self) -> &Library {
        &self.library
    }

    pub fn len(&self) -> usize {
        self.ops.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    /// The content ids, in id order.
    pub fn ids(&self) -> impl Iterator<Item = Id> + '_ {
        self.library.entries().map(|(id, _)| id)
    }

    /// The operation `id` names, if the library holds it.
    pub fn get(&self, id: Id) -> Option<&Operation> {
        self.ops.get(&id.bytes())
    }

    /// The operation a `ModelRef` names, if the library holds it.
    pub fn resolve(&self, r: ModelRef) -> Option<&Operation> {
        self.ops.get(&r.0)
    }

    /// The operation a Capability node of `g` stands for (`None` for another kind of node, a node with no
    /// `ModelRef`, or a `ModelRef` this library does not hold).
    pub fn resolve_node(&self, g: &Graph, n: NodeId) -> Option<&Operation> {
        match g.kind(n) {
            Some(NodeKind::Capability) => self.resolve(g.model_ref(n)?),
            _ => None,
        }
    }

    /// Writes one Capability node per entry, in id order, each with its `ModelRef` (and provenance: mode
    /// Acquired, by itself, op [`NODE_SOURCE`]). Writes `self.len()` nodes, or none: a graph without room for all
    /// of them refuses before any is written.
    pub fn write_nodes(&self, g: &mut Graph) -> Result<Vec<NodeId>, String> {
        g.room_for(self.len(), &[])
            .map_err(|e| format!("{} capability nodes: {e:?}", self.len()))?;
        let mut out = Vec::with_capacity(self.len());
        for id in self.ids() {
            let r = model_ref(id);
            let prov = Provenance {
                mode: Mode::Acquired,
                by: Some(r),
                op: NODE_SOURCE.into(),
            };
            let n = g
                .add_node(NodeKind::Capability, prov)
                .map_err(|e| format!("{e:?}"))?;
            g.set_model_ref(n, r).map_err(|e| format!("{e:?}"))?;
            out.push(n);
        }
        Ok(out)
    }

    /// The capability `id` offered to a derivation or a cycle step, under the domain and bounds the caller
    /// states (checked: [`Invocable::check`]).
    pub fn invocable(
        &self,
        id: Id,
        name: &str,
        domain: Domain,
        work: u64,
        store_bits: u64,
    ) -> Result<Invocable, String> {
        let op = self
            .get(id)
            .ok_or_else(|| format!("capability {id} is not in the checkpoint's library"))?;
        let c = Invocable {
            id,
            name: name.into(),
            op: op.clone(),
            domain,
            work,
            store_bits,
        };
        c.check()?;
        Ok(c)
    }
}
