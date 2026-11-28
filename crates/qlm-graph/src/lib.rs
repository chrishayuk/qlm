//! The Q-LM working graph (QLM-WORKING-GRAPH-001 and 002 semantics).
//!
//! One node per token occurrence. Each node carries sparse weighted features by type:
//! the original types ("w" word, "c" class, "ps" position in sentence, "ss" sentence in
//! story) and written types ("p{p}" a pass's result on the current node, "p{p}b" its
//! causal revision of the addressed nodes). An inverted index maps (type, value) to the
//! nodes holding it.
//!
//! An operation (q, k, v) addresses earlier nodes: the current node's q-features meet the
//! earlier nodes' k-features through a learned lift table. It reads v ("w": the addressed
//! nodes' words, or "succ": their successors) and writes the result onto the current node.
//!
//! This crate is a port of the Python reference, `q-lm/v4/wgraph.py`, and must agree with
//! it exactly. Floating-point sums are taken in the reference's order: every map here
//! preserves insertion order, as Python dicts do. Equal addressing scores at the
//! `max_addr` cut are broken by node index, matching the reference with `TIE = "node"`.

pub mod synth;

use indexmap::IndexMap;
use qlm_core::{smoothing, Budgets, NodeId, Token, TypeId, Value, PS_CAP, SS_CAP};
use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

/// Python's built-in `sum()` over floats (CPython 3.12+): Neumaier-compensated summation,
/// the compensation added once at the end. The reference uses `sum()` for totals; plain
/// `+=` accumulations elsewhere are matched with plain addition.
pub fn py_sum<I: IntoIterator<Item = f64>>(xs: I) -> f64 {
    let mut it = xs.into_iter();
    let mut f = match it.next() {
        Some(x) => 0.0 + x,
        None => return 0.0,
    };
    let mut c = 0.0f64;
    for x in it {
        let t = f + x;
        if f.abs() >= x.abs() {
            c += (f - t) + x;
        } else {
            c += (x - t) + f;
        }
        f = t;
    }
    if c != 0.0 && c.is_finite() {
        f += c;
    }
    f
}

/// Sparse weighted features of one type, in insertion order.
pub type Features = IndexMap<Value, f64>;

/// A learned lift table: (query value, key value) -> lift. Only lifts above 1 address.
#[derive(Clone, Debug, Default)]
pub struct LiftTable {
    pub map: IndexMap<(Value, Value), f64>,
}

/// A lift table indexed by query value: the key values whose lift exceeds 1.
#[derive(Clone, Debug, Default)]
struct LiftRows {
    rows: HashMap<Value, Vec<(Value, f64)>>,
}

impl LiftRows {
    fn new(t: &LiftTable) -> Self {
        let mut rows: HashMap<Value, Vec<(Value, f64)>> = HashMap::new();
        for (&(q, k), &l) in &t.map {
            if l > 1.0 {
                rows.entry(q).or_default().push((k, l));
            }
        }
        LiftRows { rows }
    }
}

impl LiftTable {
    pub fn get(&self, q: Value, k: Value) -> Option<f64> {
        self.map.get(&(q, k)).copied()
    }
    pub fn len(&self) -> usize {
        self.map.len()
    }
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
}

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

/// A sparse next-token distribution: explicit probabilities, and `rest`, the weight on the
/// unigram for every token not listed (an explicit entry already includes rest * p_uni).
#[derive(Clone, Debug, Default)]
pub struct Dist {
    pub explicit: IndexMap<Token, f64>,
    pub rest: f64,
}

impl Dist {
    pub fn prob(&self, tok: Token, p_uni: &[f64]) -> f64 {
        match self.explicit.get(&tok) {
            Some(p) => *p,
            None => self.rest * p_uni[tok as usize],
        }
    }
}

#[derive(Clone, Debug, Default)]
struct Node {
    feats: Vec<Features>, // by TypeId; an empty map is an absent type
    disc: Vec<f64>,       // discarded mass by TypeId
    succ: Option<Token>,
}

impl Node {
    fn get(&self, t: TypeId) -> Option<&Features> {
        self.feats.get(t as usize)
    }
    fn slot(&mut self, t: TypeId) -> &mut Features {
        let t = t as usize;
        if self.feats.len() <= t {
            self.feats.resize_with(t + 1, Features::new);
        }
        &mut self.feats[t]
    }
    fn disc(&self, t: TypeId) -> f64 {
        self.disc.get(t as usize).copied().unwrap_or(0.0)
    }
    fn set_disc(&mut self, t: TypeId, x: f64) {
        let t = t as usize;
        if self.disc.len() <= t {
            self.disc.resize(t + 1, 0.0);
        }
        self.disc[t] = x;
    }
}

/// Feature-type names, interned.
#[derive(Clone, Debug, Default)]
pub struct Types {
    names: Vec<String>,
    ids: HashMap<String, TypeId>,
}

impl Types {
    pub fn id(&mut self, name: &str) -> TypeId {
        if let Some(&i) = self.ids.get(name) {
            return i;
        }
        let i = self.names.len() as TypeId;
        self.names.push(name.to_string());
        self.ids.insert(name.to_string(), i);
        i
    }
    pub fn get(&self, name: &str) -> Option<TypeId> {
        self.ids.get(name).copied()
    }
    pub fn name(&self, id: TypeId) -> &str {
        &self.names[id as usize]
    }
    pub fn len(&self) -> usize {
        self.names.len()
    }
    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }
}

#[derive(Clone, Copy)]
struct ResolvedOp {
    q: TypeId,
    k: TypeId,
    v: ValueKind,
    out: TypeId,  // "p{p}"
    back: TypeId, // "p{p}b"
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
    types: Types,
    resolved: Vec<ResolvedOp>,
    rows: Vec<LiftRows>,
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
        for t in qlm_core::ORIGINAL {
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

/// The working graph of one story prefix, built token by token.
pub struct Graph {
    pub budgets: Budgets,
    pub frozen: bool,
    pub predict: Predict,
    pub types: Types,
    prog: Arc<Program>,
    end: Token,
    nodes: Vec<Node>,
    index: Vec<IndexMap<Value, BTreeSet<NodeId>>>, // by TypeId
    all_addr: IndexMap<NodeId, f64>,
    sent: i64,
    pos: i64,
    t_w: TypeId,
    t_c: TypeId,
    t_ps: TypeId,
    t_ss: TypeId,
    /// Index lookups made by addressing (a cost measure, as the reference's `lookups`).
    pub lookups: u64,
    /// The `Trace` observability level: when set, every pass of `run` records what it did.
    pub tracing: bool,
    trace: Vec<PassTrace>,
}

/// One pass of one `run`, as computed (the `Trace` level). Recording copies values the
/// computation already produced; it never changes them.
#[derive(Clone, Debug, PartialEq)]
pub struct PassTrace {
    /// The query node (the current position).
    pub node: NodeId,
    /// The pass number (1-based) and its operation.
    pub pass: usize,
    pub q: String,
    pub k: String,
    pub v: ValueKind,
    /// The query node's q-features.
    pub query: Vec<(Value, f64)>,
    /// Addressed nodes with their scores, in the order kept (score, then node index).
    pub matches: Vec<(NodeId, f64)>,
    /// Sum of the kept scores, and the write strength tot / (tot + 1).
    pub total: f64,
    pub strength: f64,
    /// What was read: (addressed node, value read, weight contributed).
    pub read: Vec<(NodeId, Value, f64)>,
    /// The written feature on the query node after the write's bounds ("p{pass}").
    pub written: Vec<(Value, f64)>,
    /// Earlier nodes revised by the backward write ("p{pass}b"); empty when frozen.
    pub revised: Vec<NodeId>,
}

impl Graph {
    /// `cls[tok]` is the class of a token; tokens at or beyond `cls.len()` have class -1.
    pub fn new(
        ops: &[Op],
        lifts: Vec<LiftTable>,
        cls: Vec<Value>,
        end: Token,
        frozen: bool,
        predict: Predict,
    ) -> Self {
        Graph::from_program(Program::new(ops, lifts, cls, end, frozen, predict))
    }

    /// A fresh graph for one story, sharing a program's tables.
    pub fn from_program(prog: Arc<Program>) -> Self {
        let types = prog.types.clone();
        let (t_w, t_c, t_ps, t_ss) = (0, 1, 2, 3); // ORIGINAL, interned first
        Graph {
            budgets: prog.budgets,
            frozen: prog.frozen,
            predict: prog.predict,
            types,
            end: prog.end,
            prog,
            nodes: Vec::new(),
            index: Vec::new(),
            all_addr: IndexMap::new(),
            sent: 0,
            pos: 0,
            t_w,
            t_c,
            t_ps,
            t_ss,
            lookups: 0,
            tracing: false,
            trace: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    fn index_mut(&mut self, t: TypeId) -> &mut IndexMap<Value, BTreeSet<NodeId>> {
        let t = t as usize;
        if self.index.len() <= t {
            self.index.resize_with(t + 1, IndexMap::new);
        }
        &mut self.index[t]
    }

    fn class_of(&self, tok: Token) -> Value {
        if tok >= 0 && (tok as usize) < self.prog.cls.len() {
            self.prog.cls[tok as usize]
        } else {
            -1
        }
    }

    /// The features of type `t` on node `n` (empty if absent).
    pub fn features(&self, n: NodeId, t: &str) -> Features {
        match self.types.get(t) {
            Some(id) => self.nodes[n].get(id).cloned().unwrap_or_default(),
            None => Features::new(),
        }
    }

    pub fn discarded(&self, n: NodeId, t: &str) -> f64 {
        self.types
            .get(t)
            .map(|id| self.nodes[n].disc(id))
            .unwrap_or(0.0)
    }

    pub fn successor(&self, n: NodeId) -> Option<Token> {
        self.nodes[n].succ
    }

    /// Append the next token as a new node (and record it as the previous node's successor).
    pub fn add(&mut self, tok: Token) {
        if let Some(last) = self.nodes.last_mut() {
            last.succ = Some(tok);
        }
        let n = self.nodes.len();
        let vals = [
            (self.t_w, tok),
            (self.t_c, self.class_of(tok)),
            (self.t_ps, self.pos.min(PS_CAP)),
            (self.t_ss, self.sent.min(SS_CAP)),
        ];
        let mut node = Node::default();
        for &(t, v) in &vals {
            node.slot(t).insert(v, 1.0);
        }
        self.nodes.push(node);
        for &(t, v) in &vals {
            self.index_mut(t).entry(v).or_default().insert(n);
        }
        if tok == self.end {
            self.sent += 1;
            self.pos = 0;
        } else {
            self.pos += 1;
        }
    }

    /// Add evidence to node `n`'s features of type `t`. Weights carry absolute strength; they
    /// are scaled down only if their total with the discarded mass exceeds 1. The top
    /// `max_feat` at or above `prune` are kept; pruned features leave the index and their
    /// mass is recorded as discarded.
    pub fn write(&mut self, n: NodeId, t: TypeId, vals: &Features) {
        let mut new_keys = Vec::new();
        {
            let cur = self.nodes[n].slot(t);
            for (&v, &w) in vals {
                match cur.get_mut(&v) {
                    Some(x) => *x += w,
                    None => {
                        new_keys.push(v);
                        cur.insert(v, 0.0 + w);
                    }
                }
            }
        }
        for v in new_keys {
            self.index_mut(t).entry(v).or_default().insert(n);
        }
        let disc = self.nodes[n].disc(t);
        let cur = &self.nodes[n].feats[t as usize];
        let total = py_sum(cur.values().copied());
        let z = f64::max(1.0, total + disc);
        let mut scaled: Vec<(Value, f64)> = cur.iter().map(|(&v, &w)| (v, w / z)).collect();
        scaled.sort_by(|a, b| b.1.partial_cmp(&a.1).expect("no NaN weights")); // stable, as Python's sorted
        let mut kept = Features::new();
        for &(v, w) in scaled.iter().take(self.budgets.max_feat) {
            if w >= self.budgets.prune {
                kept.insert(v, w);
            }
        }
        let mut dropped = Vec::new();
        let mut dropped_w = Vec::new();
        for &(v, w) in &scaled {
            if !kept.contains_key(&v) {
                dropped.push(v);
                dropped_w.push(w);
            }
        }
        let dropped_mass = py_sum(dropped_w);
        for v in dropped {
            if let Some(set) = self.index_mut(t).get_mut(&v) {
                set.remove(&n);
            }
        }
        self.nodes[n].set_disc(t, disc / z + dropped_mass);
        self.nodes[n].feats[t as usize] = kept;
    }

    /// Scores over earlier nodes (the last node is the query), the `max_addr` highest kept,
    /// equal scores in node order.
    pub fn address(&mut self, q: TypeId, k: TypeId, lift: &LiftTable) -> Vec<(NodeId, f64)> {
        self.address_rows(q, k, &LiftRows::new(lift))
    }

    /// Addressing through a row-indexed lift table. Visits only the key values in the query
    /// value's lift row that are indexed, in index order, so every node's score is summed in
    /// the reference's order (which scans the whole index).
    fn address_rows(&mut self, q: TypeId, k: TypeId, lift: &LiftRows) -> Vec<(NodeId, f64)> {
        let qn = self.nodes.len() - 1;
        let lo = qn as i64 - self.budgets.max_nodes as i64;
        let mut score: IndexMap<NodeId, f64> = IndexMap::new();
        let qf = match self.nodes[qn].get(q) {
            Some(f) => f.clone(),
            None => return Vec::new(),
        };
        let empty = IndexMap::new();
        let idx = self.index.get(k as usize).unwrap_or(&empty);
        let mut hits: Vec<(usize, f64)> = Vec::new();
        for (&qv, &qw) in &qf {
            let row = match lift.rows.get(&qv) {
                Some(r) => r,
                None => continue,
            };
            hits.clear();
            for &(kv, l) in row {
                if let Some(pos) = idx.get_index_of(&kv) {
                    hits.push((pos, l));
                }
            }
            hits.sort_unstable_by_key(|h| h.0);
            for &(pos, l) in &hits {
                let (&kv, nodes) = idx.get_index(pos).expect("indexed");
                for &n in nodes {
                    if (n as i64) >= lo && n < qn {
                        self.lookups += 1;
                        let kw = self.nodes[n]
                            .get(k)
                            .and_then(|f| f.get(&kv))
                            .copied()
                            .unwrap_or(0.0);
                        if kw != 0.0 {
                            *score.entry(n).or_insert(0.0) += qw * kw * (l - 1.0);
                        }
                    }
                }
            }
        }
        let mut out: Vec<(NodeId, f64)> = score.into_iter().collect();
        out.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .expect("no NaN scores")
                .then(a.0.cmp(&b.0))
        });
        out.truncate(self.budgets.max_addr);
        out
    }

    /// Apply every pass at the current position; return the last pass's addressed nodes.
    pub fn run(&mut self) -> Vec<(NodeId, f64)> {
        if self.nodes.is_empty() {
            return Vec::new();
        }
        self.all_addr.clear();
        let qn = self.nodes.len() - 1;
        let mut addr = Vec::new();
        let prog = Arc::clone(&self.prog);
        for p in 0..prog.resolved.len() {
            let ResolvedOp {
                q,
                k,
                v,
                out: out_t,
                back: back_t,
            } = prog.resolved[p];
            addr = self.address_rows(q, k, &prog.rows[p]);
            let tot = py_sum(addr.iter().map(|x| x.1));
            let mut pt = self.tracing.then(|| PassTrace {
                node: qn,
                pass: p + 1,
                q: prog.ops[p].q.clone(),
                k: prog.ops[p].k.clone(),
                v,
                query: self.nodes[qn]
                    .get(q)
                    .map(|f| f.iter().map(|(&a, &b)| (a, b)).collect())
                    .unwrap_or_default(),
                matches: addr.clone(),
                total: tot,
                strength: 0.0,
                read: Vec::new(),
                written: Vec::new(),
                revised: Vec::new(),
            });
            if tot <= 0.0 {
                if let Some(pt) = pt {
                    self.trace.push(pt);
                }
                continue;
            }
            let strength = tot / (tot + 1.0);
            if let Some(pt) = pt.as_mut() {
                pt.strength = strength;
            }
            let mut wvals = Features::new();
            for &(n, s) in &addr {
                let read: Features = match v {
                    ValueKind::Word => self.nodes[n].get(self.t_w).cloned().unwrap_or_default(),
                    ValueKind::Class => self.nodes[n].get(self.t_c).cloned().unwrap_or_default(),
                    ValueKind::Successor => {
                        let mut f = Features::new();
                        f.insert(
                            self.nodes[n]
                                .succ
                                .expect("an addressed node has a successor"),
                            1.0,
                        );
                        f
                    }
                };
                for (x, w) in read {
                    let c = strength * s / tot * w;
                    if let Some(pt) = pt.as_mut() {
                        pt.read.push((n, x, c));
                    }
                    *wvals.entry(x).or_insert(0.0) += c;
                }
            }
            self.write(qn, out_t, &wvals);
            if let Some(pt) = pt.as_mut() {
                pt.written = self.nodes[qn]
                    .get(out_t)
                    .map(|f| f.iter().map(|(&a, &b)| (a, b)).collect())
                    .unwrap_or_default();
                if !self.frozen {
                    pt.revised = addr.iter().map(|x| x.0).collect();
                }
            }
            if !self.frozen {
                let qw = self.nodes[qn].get(self.t_w).cloned().unwrap_or_default();
                for &(n, s) in &addr {
                    let back: Features = qw
                        .iter()
                        .map(|(&x, &w)| (x, strength * s / tot * w))
                        .collect();
                    self.write(n, back_t, &back);
                }
            }
            for &(n, s) in &addr {
                *self.all_addr.entry(n).or_insert(0.0) += s;
            }
            if let Some(pt) = pt {
                self.trace.push(pt);
            }
        }
        addr
    }

    /// The recorded passes since the last call (empty unless `tracing`).
    pub fn take_trace(&mut self) -> Vec<PassTrace> {
        std::mem::take(&mut self.trace)
    }

    /// The token of node n (its word).
    pub fn token(&self, n: NodeId) -> Option<Token> {
        self.nodes
            .get(n)
            .and_then(|nd| nd.get(self.t_w))
            .and_then(|f| f.keys().next().copied())
    }

    /// The next-token distribution at the current position (runs every pass once).
    pub fn dist(&mut self, p_uni: &[f64]) -> Dist {
        if self.nodes.is_empty() {
            return Dist {
                explicit: IndexMap::new(),
                rest: 1.0,
            }; // an empty prefix: the unigram
        }
        let mut addr = self.run();
        if self.predict == Predict::Identity {
            let last = format!("p{}", self.prog.resolved.len());
            let vals = self.features(self.nodes.len() - 1, &last);
            let rest = 1.0 - py_sum(vals.values().copied());
            let explicit = vals
                .iter()
                .map(|(&y, &w)| (y, w + rest * p_uni[y as usize]))
                .collect();
            return Dist { explicit, rest };
        }
        if self.predict == Predict::All {
            addr = self.all_addr.iter().map(|(&n, &s)| (n, s)).collect();
        }
        let b = smoothing::BETA;
        let mut e: IndexMap<Token, f64> = IndexMap::new();
        let mut tot = 0.0;
        for &(n, s) in &addr {
            if let Some(y) = self.nodes[n].succ {
                *e.entry(y).or_insert(0.0) += s;
                tot += s;
            }
        }
        let explicit = e
            .iter()
            .map(|(&y, &x)| (y, x / (tot + b) + b / (tot + b) * p_uni[y as usize]))
            .collect();
        Dist {
            explicit,
            rest: b / (tot + b),
        }
    }

    /// The probability of every token of a story under this graph's predictions: at each
    /// position with a prefix, the passes run once and the next token is scored; at the
    /// story's first token, the unigram. Matches composite.py's WGComp.probs_ctx.
    pub fn story_probs(&mut self, toks: &[Token], p_uni: &[f64]) -> Vec<f64> {
        let mut out = Vec::with_capacity(toks.len());
        for &tok in toks {
            let p = if self.nodes.is_empty() {
                p_uni[tok as usize]
            } else {
                self.dist(p_uni).prob(tok, p_uni)
            };
            out.push(p.max(1e-12));
            self.add(tok);
        }
        out
    }
}

/// The lift table for a new pass (q, k), earlier passes fixed, counted on sample stories
/// (each story a list of sentences, each a list of tokens without the end token).
/// Equal to the reference's `wgraph.count_lift`.
#[allow(clippy::too_many_arguments)]
pub fn count_lift(
    stories: &[Vec<Vec<Token>>],
    ops: &[Op],
    lifts: &[LiftTable],
    q: &str,
    k: &str,
    cls: &[Value],
    end: Token,
    frozen: bool,
) -> LiftTable {
    let prog = Program::new(
        ops,
        lifts.to_vec(),
        cls.to_vec(),
        end,
        frozen,
        Predict::Final,
    );
    let mut hits: IndexMap<(Value, Value), f64> = IndexMap::new();
    let mut trials: IndexMap<(Value, Value), f64> = IndexMap::new();
    for story in stories {
        count_story(&prog, story, q, k, &mut hits, &mut trials);
    }
    finish_lift(&hits, &trials)
}

/// `count_lift` with stories counted in parallel (`threads` 0: all cores). Each story's
/// counts are merged in story order, so the result is deterministic and has the reference's
/// key order; its sums are grouped by story, so values may differ from the sequential
/// reference in the last bits.
#[allow(clippy::too_many_arguments)]
pub fn count_lift_parallel(
    stories: &[Vec<Vec<Token>>],
    ops: &[Op],
    lifts: &[LiftTable],
    q: &str,
    k: &str,
    cls: &[Value],
    end: Token,
    frozen: bool,
) -> LiftTable {
    use rayon::prelude::*;
    let prog = Program::new(
        ops,
        lifts.to_vec(),
        cls.to_vec(),
        end,
        frozen,
        Predict::Final,
    );
    let parts: Vec<(IndexMap<(Value, Value), f64>, IndexMap<(Value, Value), f64>)> = stories
        .par_iter()
        .map(|story| {
            let (mut h, mut t) = (IndexMap::new(), IndexMap::new());
            count_story(&prog, story, q, k, &mut h, &mut t);
            (h, t)
        })
        .collect();
    let mut hits: IndexMap<(Value, Value), f64> = IndexMap::new();
    let mut trials: IndexMap<(Value, Value), f64> = IndexMap::new();
    for (h, t) in parts {
        for (key, x) in t {
            *trials.entry(key).or_insert(0.0) += x;
        }
        for (key, x) in h {
            *hits.entry(key).or_insert(0.0) += x;
        }
    }
    finish_lift(&hits, &trials)
}

fn count_story(
    prog: &Arc<Program>,
    story: &[Vec<Token>],
    q: &str,
    k: &str,
    hits: &mut IndexMap<(Value, Value), f64>,
    trials: &mut IndexMap<(Value, Value), f64>,
) {
    let end = prog.end;
    let mut g = Graph::from_program(Arc::clone(prog));
    let (qt, kt) = (g.types.id(q), g.types.id(k));
    let toks: Vec<Token> = story
        .iter()
        .flat_map(|s| s.iter().copied().chain(std::iter::once(end)))
        .collect();
    for (t, &tok) in toks.iter().enumerate() {
        if t >= 2 {
            g.run();
            let qn = g.nodes.len() - 1;
            let qf = g.nodes[qn].get(qt).cloned().unwrap_or_default();
            for n in 0..qn {
                let succ = g.nodes[n].succ;
                if let Some(kf) = g.nodes[n].get(kt) {
                    for (&kv, &kw) in kf {
                        for (&qv, &qw) in &qf {
                            *trials.entry((qv, kv)).or_insert(0.0) += qw * kw;
                            if succ == Some(tok) {
                                *hits.entry((qv, kv)).or_insert(0.0) += qw * kw;
                            }
                        }
                    }
                }
            }
        }
        g.add(tok);
    }
}

fn finish_lift(
    hits: &IndexMap<(Value, Value), f64>,
    trials: &IndexMap<(Value, Value), f64>,
) -> LiftTable {
    let a = smoothing::ALPHA;
    let sh = py_sum(hits.values().copied());
    let st = py_sum(trials.values().copied());
    let h0 = sh / f64::max(st, 1e-12);
    let mut map = IndexMap::new();
    if h0 > 0.0 {
        for (&key, &m) in trials {
            let h = hits.get(&key).copied().unwrap_or(0.0);
            let r = (h + a * h0) / (m + a);
            if r > h0 {
                map.insert(key, r / h0);
            }
        }
    }
    LiftTable { map }
}

/// Every story's token probabilities (as `Graph::story_probs`), stories in parallel. Each
/// story is computed exactly as sequentially, so the result is identical to the reference.
pub fn story_probs_many(
    prog: &Arc<Program>,
    stories: &[Vec<Token>],
    p_uni: &[f64],
) -> Vec<Vec<f64>> {
    use rayon::prelude::*;
    stories
        .par_iter()
        .map(|toks| Graph::from_program(Arc::clone(prog)).story_probs(toks, p_uni))
        .collect()
}
