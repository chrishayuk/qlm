//! **The execution contracts a checkpoint carries** (section `execution_contracts`, feature
//! `execution-contracts/1`): for the acquired programs of its capability library, the contract each is held to
//! when called at the top level, every contract those name for nested calls, and the evidence that the contracts
//! hold. Model-graph data beside the capability library; being in the manifest, the checkpoint id covers it, so
//! changing a bound changes the checkpoint id and no program id.
//!
//! ```text
//! {"version": 1,
//!  "policy": NAME,                          the qualification policy the evidence was gathered under
//!  "top": {PROGRAM_ID: CONTRACT_ID, ...},   who chooses the contract of a top-level call: the checkpoint
//!  "contracts": {CONTRACT_ID: CONTRACT, ...},   `qlm_program::contract`, format `execution-contract/1`
//!  "evidence": {EVIDENCE_ID: EVIDENCE, ...}}
//! ```
//!
//! Checked on load:
//! - every contract is stored under its id (the SHA-256 of its canonical form): a changed bound is refused;
//! - every program `top` names is in the capability library, and its contract resolves into a plan
//!   (`qlm_program::contract::Plan`): the contract is for that program, and at every depth each called program
//!   has the contract its caller names, present and for that program. A program that reads memory, or whose
//!   contract names a missing one, is refused;
//! - every contract in the section is reached from `top`: none is carried that nothing uses;
//! - every evidence record is stored under its id (the SHA-256 of its canonical JSON), has exactly the fields
//!   of `execution-evidence/1`, and names a contract of the section.
//!
//! **Evidence** is a separate record with its own id, naming the contract: more testing adds evidence and
//! changes no contract id. `execution-evidence/1` (every integer a decimal string): `format`, `contract`,
//! `coverage` (`"every input"` or `"sampled"`: stated, never implied), `cases`, `right`, `failures` (a list),
//! `failure_count`, `failure_explanation`, `reference`, `data` (hash of the cases), `drawn` (how they were
//! drawn), `most_steps`, `most_steps_at`, `nested` (the nested contracts and limits in force), `engine`, and
//! `enforcement` (`"checked"` when the cases ran through checked execution with the exact nested contracts and
//! limits). **Evidence is a functional test, not a proof**, and a sample does not show that the rest of the box
//! is right. Nothing here re-runs it.
//!
//! **Qualified for delivery** ([`ExecutionContracts::unqualified`] is empty): every contract has at least one
//! evidence record, gathered under checked execution, in which every case was right or every failure is
//! explained. A section may be loaded without being qualified (research); what a delivered run does with an
//! unqualified contract is the executor's rule, not this module's.

use crate::invoke::Invocable;
use crate::model_library::ModelLibrary;
use knotrail::walk::{walk, Order, Step};
use qlm_program::capability::Id;
use qlm_program::contract::json::{contract, contract_json};
use qlm_program::contract::{ContractId, Contracts, Plan};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::convert::Infallible;
use std::sync::Arc;

/// The format of an evidence record.
pub const EVIDENCE_FORMAT: &str = "execution-evidence/1";

/// The longest decimal text of a number read from a checkpoint: in a contract, the numeric read's configuration or
/// its lexicon (the reader's bound: a contract's own bounds have no size limit).
pub const MAX_DIGITS: usize = 4096;

const EVIDENCE_FIELDS: [&str; 16] = [
    "cases",
    "contract",
    "coverage",
    "data",
    "drawn",
    "enforcement",
    "engine",
    "failure_count",
    "failure_explanation",
    "failures",
    "format",
    "most_steps",
    "most_steps_at",
    "nested",
    "reference",
    "right",
];

/// A checkpoint's execution contracts, checked against its capability library (see the module documentation).
#[derive(Clone, Debug, PartialEq)]
pub struct ExecutionContracts {
    policy: String,
    contracts: Contracts,
    top: BTreeMap<Id, ContractId>,
    plans: BTreeMap<Id, Plan>,
    /// By evidence id (64 hexadecimal digits).
    evidence: BTreeMap<String, Value>,
}

fn sha256(text: &str) -> String {
    crate::canonical::sha256_hex(text.as_bytes())
}

fn decimal(v: &Value) -> Option<u64> {
    let s = v.as_str()?;
    (s == "0" || !s.starts_with('0') && !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
        .then(|| s.parse().ok())
        .flatten()
}

/// The shape of one evidence record, and the contract it names.
fn check_evidence(id: &str, v: &Value) -> Result<ContractId, String> {
    let e = |m: &str| format!("evidence {id}: {m}");
    let o = v.as_object().ok_or_else(|| e("must be an object"))?;
    if let Some(k) = o.keys().find(|k| !EVIDENCE_FIELDS.contains(&k.as_str())) {
        return Err(e(&format!("unknown field {k:?}")));
    }
    if let Some(k) = EVIDENCE_FIELDS.iter().find(|k| !o.contains_key(**k)) {
        return Err(e(&format!("lacks {k}")));
    }
    if o["format"] != EVIDENCE_FORMAT {
        return Err(e(&format!("format must be {EVIDENCE_FORMAT}")));
    }
    if !matches!(o["coverage"].as_str(), Some("every input" | "sampled")) {
        return Err(e("coverage must be \"every input\" or \"sampled\""));
    }
    for k in ["cases", "right", "failure_count", "most_steps"] {
        decimal(&o[k]).ok_or_else(|| e(&format!("{k} must be a decimal string")))?;
    }
    if !o["failures"].is_array() || !o["most_steps_at"].is_array() {
        return Err(e("failures and most_steps_at must be lists"));
    }
    let texts = [
        "data",
        "drawn",
        "enforcement",
        "engine",
        "failure_explanation",
        "reference",
    ];
    if let Some(k) = texts.iter().find(|k| !o[**k].is_string()) {
        return Err(e(&format!("{k} must be a string")));
    }
    let canonical = crate::canonical::canonical(v).map_err(|x| e(&format!("{x:?}")))?;
    if sha256(&canonical) != id {
        return Err(e("is not stored under its id"));
    }
    (o["contract"].as_str().and_then(|s| s.parse().ok()))
        .ok_or_else(|| e("contract must be a contract id"))
}

impl ExecutionContracts {
    /// Checks the whole against `library` (see the module documentation).
    pub fn new(
        library: &ModelLibrary,
        policy: String,
        contracts: Contracts,
        top: BTreeMap<Id, ContractId>,
        evidence: BTreeMap<String, Value>,
    ) -> Result<ExecutionContracts, String> {
        if policy.is_empty() {
            return Err("execution contracts: no qualification policy is named".into());
        }
        if top.is_empty() {
            return Err("execution contracts: no program has a contract".into());
        }
        let mut plans = BTreeMap::new();
        for (&program, &chosen) in &top {
            let op = (library.get(program)).ok_or_else(|| {
                format!("execution contracts: program {program} is not in the capabilities section")
            })?;
            let plan = Plan::new(&contracts, chosen, op).map_err(|e| {
                format!("execution contracts: program {program}, contract {chosen}: {e:?}")
            })?;
            plans.insert(program, plan);
        }
        // Every plan above resolved, so each contract reached here is present and names exactly the
        // contracts of the programs it calls.
        let mut reached = BTreeSet::new();
        let Ok(None::<()>) = walk(
            Order::Breadth,
            top.values().copied(),
            |_| Ok::<_, Infallible>(()),
            |id| {
                reached.insert(id);
                let calls = contracts.get(id).map(|c| c.calls.values().copied());
                Ok(Step::Into(calls.into_iter().flatten()))
            },
        ) else {
            unreachable!("nothing stops this walk")
        };
        if let Some((id, _)) = contracts.entries().find(|(id, _)| !reached.contains(id)) {
            return Err(format!(
                "execution contracts: contract {id} is used by no program"
            ));
        }
        for (id, v) in &evidence {
            let named = check_evidence(id, v)?;
            if contracts.get(named).is_none() {
                return Err(format!(
                    "evidence {id}: its contract {named} is not in the section"
                ));
            }
        }
        Ok(ExecutionContracts {
            policy,
            contracts,
            top,
            plans,
            evidence,
        })
    }

    /// The qualification policy the section names.
    pub fn policy(&self) -> &str {
        &self.policy
    }

    pub fn contracts(&self) -> &Contracts {
        &self.contracts
    }

    /// The contract a top-level call of `program` is held to, resolved; `None`: the program has no contract here.
    pub fn plan(&self, program: Id) -> Option<&Plan> {
        self.plans.get(&program)
    }

    /// Holds `cap` to its contract: every application then runs in the checked executor. With contracts there is no
    /// unchecked capability: one the section gives no contract is refused, by name, never run on its declared
    /// domain instead. This is the one place a capability is given its contract (the composition's offered
    /// capabilities, the library's, and the Capability nodes' all come here).
    pub fn hold(&self, cap: &mut Invocable) -> Result<(), String> {
        let plan = self.plan(cap.id).ok_or_else(|| {
            format!(
                "capability {} ({}) has no execution contract: it cannot be offered",
                cap.id, cap.name
            )
        })?;
        cap.contract = Some(Arc::new(plan.clone()));
        cap.check().map_err(|e| e.to_string()) // DB-2: this caller's own error is a String
    }

    /// The programs with a contract, and the contract of each.
    pub fn top(&self) -> &BTreeMap<Id, ContractId> {
        &self.top
    }

    /// The evidence records naming `contract`, by evidence id.
    pub fn evidence(&self, contract: ContractId) -> impl Iterator<Item = (&str, &Value)> {
        let name = contract.to_string();
        (self.evidence.iter())
            .filter(move |(_, v)| v["contract"] == name.as_str())
            .map(|(id, v)| (id.as_str(), v))
    }

    /// The contracts not qualified for delivery, each with why (empty: all are). A contract is qualified by an
    /// evidence record gathered under checked execution in which every case was right or the failures are
    /// explained.
    pub fn unqualified(&self) -> Vec<(ContractId, &'static str)> {
        let mut out = Vec::new();
        for (id, _) in self.contracts.entries() {
            let records: Vec<&Value> = self.evidence(id).map(|(_, v)| v).collect();
            let checked = |v: &&Value| v["enforcement"] == "checked";
            let sound = |v: &&Value| {
                let none = v["failure_count"] == "0"
                    && v["failures"].as_array().is_some_and(Vec::is_empty);
                (none && v["cases"] == v["right"])
                    || v["failure_explanation"]
                        .as_str()
                        .is_some_and(|s| !s.is_empty())
            };
            let why = if records.is_empty() {
                "no evidence"
            } else if !records.iter().any(checked) {
                "no evidence gathered under checked execution"
            } else if !records.iter().any(|v| checked(v) && sound(v)) {
                "unexplained failures"
            } else {
                continue;
            };
            out.push((id, why));
        }
        out
    }

    /// The section's JSON form (read back by [`ExecutionContracts::from_json`]).
    pub fn to_json(&self) -> Value {
        let contracts: Map<String, Value> = (self.contracts.entries())
            .map(|(id, c)| (id.to_string(), contract_json(c)))
            .collect();
        let top: Map<String, Value> = (self.top.iter())
            .map(|(p, c)| (p.to_string(), json!(c.to_string())))
            .collect();
        let evidence: Map<String, Value> = (self.evidence.iter())
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        json!({"version": 1, "policy": self.policy, "top": top, "contracts": contracts, "evidence": evidence})
    }

    /// Reads the section, checked against `library`.
    pub fn from_json(v: &Value, library: &ModelLibrary) -> Result<ExecutionContracts, String> {
        let o = v
            .as_object()
            .ok_or("execution contracts: must be an object")?;
        let fields = ["version", "policy", "top", "contracts", "evidence"];
        if let Some(k) = o.keys().find(|k| !fields.contains(&k.as_str())) {
            return Err(format!("execution contracts: unknown field {k:?}"));
        }
        if let Some(k) = fields.iter().find(|k| !o.contains_key(**k)) {
            return Err(format!("execution contracts: lacks {k}"));
        }
        if o["version"].as_u64() != Some(1) {
            return Err("execution contracts: version must be 1".into());
        }
        let object = |k: &str| {
            o[k].as_object()
                .ok_or_else(|| format!("execution contracts: {k} must be an object"))
        };
        let mut contracts = Contracts::new();
        for (id, record) in object("contracts")? {
            let c = contract(record, MAX_DIGITS).map_err(|e| format!("contract {id}: {e:?}"))?;
            let stored = contracts
                .insert(c)
                .map_err(|e| format!("contract {id}: {e:?}"))?;
            if stored.to_string() != *id {
                return Err(format!(
                    "contract {id}: is not stored under its id ({stored})"
                ));
            }
        }
        let mut top = BTreeMap::new();
        for (program, chosen) in object("top")? {
            let p: Id = program
                .parse()
                .map_err(|e| format!("execution contracts: top: {e:?}"))?;
            let c: ContractId =
                (chosen.as_str().and_then(|s| s.parse().ok())).ok_or_else(|| {
                    format!("execution contracts: top.{program} must be a contract id")
                })?;
            top.insert(p, c);
        }
        let evidence = object("evidence")?
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let policy = o["policy"]
            .as_str()
            .ok_or("execution contracts: policy must be a string")?;
        ExecutionContracts::new(library, policy.to_string(), contracts, top, evidence)
    }
}
