//! **The model's capability library**: the capabilities a checkpoint carries (section `capabilities/1`,
//! [`crate::sections`]) as part of the model graph, and their occurrences in a document's working graph.
//!
//! - **Store.** The library is the canonical content-addressed store ([`qlm_program::capability::Library`]);
//!   loading checks every entry's content id and dependencies, so a tampered capability is refused.
//! - **Resolution.** Every capability is resolved once, with its dependencies, into the [`Operation`] that
//!   `qlm_program::exec` runs. A working-graph node refers to a model-graph object by its content hash,
//!   [`ModelRef`]; [`ModelLibrary::resolve`] turns a `ModelRef` back into that operation (`None` for a hash the
//!   library does not hold), and [`ModelLibrary::resolve_node`] does it for a Capability node.
//! - **Promotion provenance.** A promoted capability's record (`qlm_synth::compose::Provenance` in its JSON form:
//!   mode, the step ids it was composed from, the template id, the constants hash, the verification record) is kept
//!   BESIDE the store, by content id ([`ModelLibrary::with_provenance`], [`ModelLibrary::provenance`]), and is never
//!   part of a capability's identity. Each record is checked: its shape, its capability in the library, and the
//!   capabilities it was composed from among that capability's dependencies.
//! - **Occurrences.** [`ModelLibrary::write_nodes`] writes one [`NodeKind::Capability`] node per library entry
//!   (dependencies included), in id order, with `ModelRef` = its content id. Bounded: exactly
//!   [`ModelLibrary::len`] nodes, counted against the graph's `max_nodes` (a composed session adds the library's
//!   size to its document budget, [`crate::compose::Composition::session_with`]).
//!
//! **Addressing over Capability nodes**: [`crate::capability_address`] resolves the nodes into candidates and scores
//! them with a fitted counted table (an `Address`, and the cycle's and `invoke_step`'s scorer).

use crate::execution_contracts::ExecutionContracts;
use crate::invoke::Invocable;
use crate::quantity::Domain;
use qlm_program::capability::{Id, Library};
use qlm_program::graph::Operation;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Graph, Mode, ModelRef, NodeKind, Provenance};
use serde_json::Value;
use std::collections::BTreeMap;
use std::sync::Arc;

/// The name a Capability node's provenance gives its source (the checkpoint section).
pub const NODE_SOURCE: &str = "capabilities/1";

/// A capability library, checked, with every capability resolved to its executable operation.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelLibrary {
    library: Library,
    /// Every entry's operation (dependencies resolved), by its content id's bytes.
    ops: BTreeMap<[u8; 32], Operation>,
    /// Promotion provenance, by content id (beside the store; never part of an identity).
    provenance: BTreeMap<Id, Value>,
    /// The checkpoint's execution contracts for this library, if it has them: then every capability the library
    /// offers ([`ModelLibrary::invocable`], [`crate::capability_address::capability_candidates`]) runs under its
    /// contract, and one without a contract is refused.
    contracts: Option<Arc<ExecutionContracts>>,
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
        Ok(ModelLibrary {
            library,
            ops,
            provenance: BTreeMap::new(),
            contracts: None,
        })
    }

    /// With the promotion provenance `records` (by content id), each checked ([`check_provenance`]); replaces any
    /// recorded before.
    pub fn with_provenance(mut self, records: BTreeMap<Id, Value>) -> Result<ModelLibrary, String> {
        for (&id, v) in &records {
            check_provenance(&self.library, id, v)?;
        }
        self.provenance = records;
        Ok(self)
    }

    /// The promotion provenance recorded for `id`, if any.
    pub fn provenance(&self, id: Id) -> Option<&Value> {
        self.provenance.get(&id)
    }

    /// Every promotion provenance record, by content id.
    pub fn provenances(&self) -> &BTreeMap<Id, Value> {
        &self.provenance
    }

    /// The store.
    pub fn library(&self) -> &Library {
        &self.library
    }

    /// With the checkpoint's execution contracts, read against this library
    /// ([`ExecutionContracts::from_json`]): from then on every capability this library offers is held to its
    /// contract ([`ExecutionContracts::hold`]). Refused if a contract names a program this library does not hold.
    pub fn with_execution_contracts(
        mut self,
        contracts: ExecutionContracts,
    ) -> Result<ModelLibrary, String> {
        if let Some(id) = contracts.top().keys().find(|id| self.get(**id).is_none()) {
            return Err(format!(
                "execution contracts: capability {id} is not in this library"
            ));
        }
        self.contracts = Some(Arc::new(contracts));
        Ok(self)
    }

    /// The execution contracts its capabilities are held to, if any (`None`: they run unchecked, on the domain
    /// their caller declares).
    pub fn execution_contracts(&self) -> Option<&Arc<ExecutionContracts>> {
        self.contracts.as_ref()
    }

    /// `cap`, held to its contract when the library has contracts (refused without one); unchanged otherwise.
    pub(crate) fn under_contracts(&self, mut cap: Invocable) -> Result<Invocable, String> {
        match &self.contracts {
            Some(c) => c.hold(&mut cap)?,
            None => cap.check().map_err(|e| e.to_string())?, // DB-2: a String boundary
        }
        Ok(cap)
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
    /// states (checked: [`Invocable::check`]). With the library's execution contracts it is held to its contract,
    /// and refused if it has none.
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
        self.under_contracts(Invocable {
            id,
            name: name.into(),
            op: op.clone(),
            domain,
            work,
            store_bits,
            contract: None,
        })
    }
}

fn id_text(v: Option<&Value>, what: &str) -> Result<Id, String> {
    (v.and_then(Value::as_str))
        .ok_or_else(|| format!("{what} must be a capability id (text)"))?
        .parse()
        .map_err(|e| format!("{what}: {e:?}"))
}

fn exact_keys(v: &Value, what: &str, keys: &[&str]) -> Result<(), String> {
    let o = v
        .as_object()
        .ok_or_else(|| format!("{what} must be an object"))?;
    if let Some(k) = o.keys().find(|k| !keys.contains(&k.as_str())) {
        return Err(format!("{what}: unknown field {k:?}"));
    }
    if let Some(k) = keys.iter().find(|k| !o.contains_key(**k)) {
        return Err(format!("{what}: missing field {k:?}"));
    }
    Ok(())
}

/// Checks a promotion provenance record for capability `id` of `library`: exactly `{"mode": text, "composed_from":
/// [ID, ...], "template": ID, "constants": ID, "verification": {"kind": text, "cases": n, "domain": text, "case_set":
/// ID, "work": n}}` (the JSON form `qlm_synth::compose::json::provenance_json` writes), `id` in the library, and every
/// id of `composed_from` one of its dependencies.
pub fn check_provenance(library: &Library, id: Id, v: &Value) -> Result<(), String> {
    let what = format!("provenance of {id}");
    let program = v.get("acquisition").is_some();
    if program {
        check_acquisition(id, v, &what)?;
    } else {
        exact_keys(
            v,
            &what,
            &[
                "mode",
                "composed_from",
                "template",
                "constants",
                "verification",
            ],
        )?;
    }
    let entry = (library.entries())
        .find(|(i, _)| *i == id)
        .map(|(_, e)| e)
        .ok_or_else(|| format!("{what}: the capability is not in the library"))?;
    if !v["mode"].is_string() {
        return Err(format!("{what}: mode must be text"));
    }
    let from = (v["composed_from"].as_array())
        .filter(|a| program || !a.is_empty())
        .ok_or_else(|| format!("{what}: composed_from must be a non-empty list"))?;
    for x in from {
        let dep = id_text(Some(x), &format!("{what}: composed_from"))?;
        if !entry.dependencies.contains(&dep) {
            return Err(format!(
                "{what}: composed from {dep}, which is not one of its dependencies"
            ));
        }
    }
    if program {
        let deps: Vec<String> = entry.dependencies.iter().map(ToString::to_string).collect();
        if v["composed_from"] != serde_json::json!(deps) {
            return Err(format!("{what}: dependency mismatch"));
        }
    } else {
        id_text(v.get("template"), &format!("{what}: template"))?;
        id_text(v.get("constants"), &format!("{what}: constants"))?;
    }
    let ver = &v["verification"];
    let vw = format!("{what}: verification");
    exact_keys(ver, &vw, &["kind", "cases", "domain", "case_set", "work"])?;
    if !ver["kind"].is_string() || !ver["domain"].is_string() {
        return Err(format!("{vw}: kind and domain must be text"));
    }
    if !ver["cases"].is_u64() || !ver["work"].is_u64() {
        return Err(format!(
            "{vw}: cases and work must be non-negative integers"
        ));
    }
    id_text(ver.get("case_set"), &format!("{vw}: case_set"))?;
    Ok(())
}

fn check_acquisition(id: Id, v: &Value, what: &str) -> Result<(), String> {
    exact_keys(
        v,
        what,
        &[
            "mode",
            "composed_from",
            "acquisition",
            "bounds",
            "verification",
            "record_id",
        ],
    )?;
    let a = &v["acquisition"];
    let b = &v["bounds"];
    let verification = &v["verification"];
    exact_keys(
        a,
        what,
        &["request", "search", "steps", "max_steps", "claim"],
    )?;
    exact_keys(
        b,
        what,
        &[
            "work",
            "store_bits",
            "work_bits",
            "result_bits",
            "max_steps",
        ],
    )?;
    id_text(a.get("request"), what)?;
    let bad = || format!("{what}: invalid acquisition or verification record");
    if v["mode"] != qlm_program::modes::Mode::Acquired.name()
        || [&a["search"], &a["claim"], &verification["domain"]]
            .iter()
            .any(|x| x.as_str().is_none_or(|s| s.trim().is_empty()))
        || a["steps"].as_u64().ok_or_else(bad)?
            > a["max_steps"].as_u64().filter(|n| *n > 0).ok_or_else(bad)?
        || b.as_object().ok_or_else(bad)?.values().any(|x| !x.is_u64())
        || verification["work"].as_u64().ok_or_else(bad)?
            > b["max_steps"].as_u64().ok_or_else(bad)?
        || verification["cases"].as_u64().is_none_or(|n| n == 0)
        || verification["kind"] != "functional test (caller cases)"
    {
        return Err(bad());
    }
    let mut record = v.clone();
    record.as_object_mut().ok_or_else(bad)?.remove("record_id");
    if id_text(v.get("record_id"), what)? != qlm_program::capability::provenance_id(id, &record) {
        return Err(format!("{what}: record id mismatch"));
    }
    Ok(())
}
