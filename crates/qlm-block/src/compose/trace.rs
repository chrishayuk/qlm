//! **Value-read traces.** When the numeric read's value is emitted (a value word the read
//! offered, a spelled value, or the sign and its magnitude), the stage records what produced
//! it: the frame and its quantity records, the gate's λ, the read's posterior over said values,
//! the whole derivation set with its probabilities, and the most probable derivation of the
//! emitted value as a tree (operation, operands: records or derivations, level).

use crate::quantity::{Derivation, Derivations, Expression, Operand, QuantityState, Transform};
use qlm_alu::AluOp;
use std::sync::Arc;

/// One value read: its frame and derivations (shared by the traces of the values it offers).
#[derive(Clone, Debug)]
pub struct ReadRecord {
    /// The frame text the derivations were read from.
    pub frame: String,
    pub state: QuantityState,
    pub derivations: Derivations,
    /// The read's Goal in the document's working graph, if the read selected a result. The derivations were
    /// computed in a region of that graph (each operand read from a node, each result written as a node); the
    /// region kept the Goal, linked by a `candidate` edge to the selected derivation, and what that derivation
    /// was derived from, and released the alternatives.
    pub goal: Option<qlm_wgraph::basics::NodeId>,
    /// The retained derivation items, (item index, node in the document graph), in item order.
    pub retained: Vec<(usize, qlm_wgraph::basics::NodeId)>,
}

/// The account of one emitted value.
#[derive(Clone, Debug)]
pub struct ValueTrace {
    /// Index of the emitted value's word in the word stream (its first word, with a sign).
    pub position: usize,
    /// The value as emitted (said form, e.g. "-12").
    pub value: String,
    /// The value gate's λ at the word start.
    pub lam: f64,
    /// With an address table: the key the weight was looked up under, one component per family (None: no word
    /// there). None without one.
    pub key: Option<Vec<Option<String>>>,
    /// The read's posterior over said values at the word start.
    pub posterior: Vec<(String, f64)>,
    pub read: Arc<ReadRecord>,
    /// Indices (into the derivations) of the derivations of the emitted value, most probable
    /// first.
    pub support: Vec<usize>,
}

/// A derivation as a tree.
#[derive(Clone, Debug, PartialEq)]
pub enum Node {
    /// A quantity record: its index, value, sentence and position.
    Record {
        index: usize,
        value: String,
        sentence: usize,
        position: usize,
    },
    /// An operation over two derivations.
    Apply {
        op: Transform,
        value: String,
        level: usize,
        args: Vec<Node>,
    },
}

impl ValueTrace {
    /// P(emitted value) under the read: the sum over its derivations.
    pub fn p_value(&self) -> f64 {
        let p = &self.read.derivations.probs;
        self.support.iter().map(|&i| p[i]).sum()
    }

    /// The most probable derivation of the emitted value, as a tree.
    pub fn top(&self) -> Option<Node> {
        self.support.first().map(|&i| self.node(i))
    }

    /// The derivation [`ValueTrace::top`] shows: the most probable one that gives the emitted value.
    pub fn emitted(&self) -> Option<usize> {
        self.support.first().copied()
    }

    /// The most probable derivation of the whole read, the first on ties. It is not always one of
    /// the emitted value's: a value's probability is the sum over its derivations, and the value is
    /// emitted through the gate and the vocabulary, so this does not say what was answered.
    pub fn most_probable(&self) -> Option<usize> {
        let p = &self.read.derivations.probs;
        (0..p.len()).rev().max_by(|&a, &b| p[a].total_cmp(&p[b]))
    }

    /// Derivation `i` as a tree.
    pub fn node(&self, i: usize) -> Node {
        let d: &Derivation = &self.read.derivations.items[i];
        let rec = |r: usize| {
            let x = &self.read.state.records[r];
            Node::Record {
                index: r,
                value: x.value.to_string(),
                sentence: x.sentence,
                position: x.position,
            }
        };
        match d.op.clone() {
            None => match d.operands.first() {
                Some(Operand::Record(r)) => rec(*r),
                _ => rec(d.used[0]),
            },
            Some(op) => Node::Apply {
                op,
                value: d.value.to_string(),
                level: d.level,
                args: (d.operands.iter())
                    .map(|o| match o {
                        Operand::Record(r) => rec(*r),
                        Operand::Derived(j) => self.node(*j),
                    })
                    .collect(),
            },
        }
    }
}

impl Node {
    /// Infix text of the tree ("(3 + 4) * 2").
    pub fn expression(&self) -> String {
        match self {
            Node::Record { value, .. } => value.clone(),
            Node::Apply { op, args, .. } => {
                let sym = match op.alu() {
                    Some(AluOp::Add) => "+".to_string(),
                    Some(AluOp::Sub) => "-".to_string(),
                    Some(AluOp::Mul) => "*".to_string(),
                    Some(AluOp::Div) => "/".to_string(),
                    _ => op.name(),
                };
                let part = |n: &Node| match n {
                    Node::Apply { .. } => format!("({})", n.expression()),
                    _ => n.expression(),
                };
                format!("{} {sym} {}", part(&args[0]), part(&args[1]))
            }
        }
    }
}

/// The derivations of the said value `said`, most probable first.
pub(super) fn support(d: &Derivations, said: &str, expr: &Expression) -> Vec<usize> {
    let mut s: Vec<usize> = (0..d.items.len())
        .filter(|&i| expr.text(&d.items[i].value).as_deref() == Some(said))
        .collect();
    s.sort_by(|&a, &b| d.probs[b].total_cmp(&d.probs[a]).then(a.cmp(&b)));
    s
}
