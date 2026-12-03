//! Programs: the immutable, shared part of a working graph (operations, their lift tables,
//! token classes, the read-out rule and the budgets).

use crate::basics::{Budgets, Token, TypeId, Value};
use crate::*;
use std::sync::Arc;

/// What an operation reads from the nodes it addresses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValueKind {
    /// The addressed node's word.
    Word,
    /// The addressed node's successor (the token that followed it).
    Successor,
    /// The addressed node's class (its "c" features).
    Class,
}

/// One addressing operation, by feature-type name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Op {
    pub q: String,
    pub k: String,
    pub v: ValueKind,
}

impl Op {
    pub fn new(q: &str, k: &str, v: ValueKind) -> Self {
        Op {
            q: q.into(),
            k: k.into(),
            v,
        }
    }
}

/// How the graph turns its state into a next-token distribution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Predict {
    /// The successors of the last pass's addressed nodes (WG-001's read-out).
    Final,
    /// The successors of every pass's addressed nodes, accumulated.
    All,
    /// The last pass's write on the current node, predicting its own values (WG-002's R-id).
    Identity,
}
#[derive(Clone, Copy)]
pub(crate) struct ResolvedOp {
    pub(crate) q: TypeId,
    pub(crate) k: TypeId,
    pub(crate) v: ValueKind,
    pub(crate) out: TypeId,  // "p{p}"
    pub(crate) back: TypeId, // "p{p}b"
}

/// The read-only part of a working graph: its operations, their lift tables, the token
/// classes and the prediction rule. Shared (by `Arc`) by every story's graph.
pub struct Program {
    pub ops: Vec<Op>,
    pub lifts: Vec<LiftTable>,
    pub cls: Vec<Value>,
    pub end: Token,
    pub frozen: bool,
    pub predict: Predict,
    pub(crate) types: Types,
    pub(crate) resolved: Vec<ResolvedOp>,
    pub(crate) rows: Vec<LiftRows>,
    /// Result budgets for every graph of this program.
    pub budgets: Budgets,
}

impl Program {
    /// `cls[tok]` is the class of a token; tokens at or beyond `cls.len()` have class -1.
    pub fn new(
        ops: &[Op],
        lifts: Vec<LiftTable>,
        cls: Vec<Value>,
        end: Token,
        frozen: bool,
        predict: Predict,
    ) -> Arc<Self> {
        assert_eq!(ops.len(), lifts.len(), "one lift table per operation");
        let mut types = Types::default();
        for t in crate::basics::ORIGINAL {
            types.id(t);
        }
        let resolved = ops
            .iter()
            .enumerate()
            .map(|(i, o)| ResolvedOp {
                q: types.id(&o.q),
                k: types.id(&o.k),
                v: o.v,
                out: types.id(&format!("p{}", i + 1)),
                back: types.id(&format!("p{}b", i + 1)),
            })
            .collect();
        let rows = lifts.iter().map(LiftRows::new).collect();
        Arc::new(Program {
            budgets: Budgets::default(),
            ops: ops.to_vec(),
            lifts,
            cls,
            end,
            frozen,
            predict,
            types,
            resolved,
            rows,
        })
    }
}

impl Program {
    /// The same program with other result budgets (e.g. at most 4 addressed nodes).
    pub fn with_budgets(self: &Arc<Self>, budgets: Budgets) -> Arc<Self> {
        Arc::new(Program {
            budgets,
            ops: self.ops.clone(),
            lifts: self.lifts.clone(),
            cls: self.cls.clone(),
            end: self.end,
            frozen: self.frozen,
            predict: self.predict,
            types: self.types.clone(),
            resolved: self.resolved.clone(),
            rows: self.rows.clone(),
        })
    }
}
