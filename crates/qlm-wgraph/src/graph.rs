//! The working graph of one story: addressing, bounded writes, read-outs and traces.

use crate::basics::{smoothing, Budgets, NodeId, Token, TypeId, Value, PS_CAP, SS_CAP};
use crate::*;
use indexmap::IndexMap;
use std::collections::BTreeSet;
use std::sync::Arc;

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
/// The capability to change a Token's word ([`Graph::retoken`]). A Token edit outside the session's logged edit
/// route would change the graph with no log, mark or cache drop, so the capability is issued once per process: the
/// logged route (qlm-block's `compose::edit_request`) claims it, and every later claim is refused. It cannot be
/// built or cloned elsewhere.
#[derive(Debug)]
pub struct TokenEditCapability(());

static TOKEN_EDIT_CLAIMED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

impl TokenEditCapability {
    /// The capability, to the first caller in the process; `None` to every later one. Public only because the
    /// logged route is in another crate: a composed session claims it when the first one is constructed, and refuses
    /// construction once a caller outside the route has claimed it first. Its unlogged use through
    /// `Document::graph_mut` closes when that becomes crate-private (17 Dec).
    pub fn claim() -> Option<Self> {
        let first = !TOKEN_EDIT_CLAIMED.swap(true, std::sync::atomic::Ordering::SeqCst);
        first.then_some(TokenEditCapability(()))
    }
}

/// Why [`Graph::retoken`] refused: nothing was changed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RetokenError {
    /// The node is not a Token node.
    NotAToken(NodeId),
    /// The node's token or the new one is the end token (it would change the sentence structure).
    End,
    /// A region is open on the graph (it holds typed nodes only; Token nodes change outside regions).
    RegionOpen,
}

impl std::fmt::Display for RetokenError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RetokenError::NotAToken(n) => write!(f, "node {n} is not a Token node"),
            RetokenError::End => f.write_str("the end token changes the sentence structure"),
            RetokenError::RegionOpen => f.write_str("a Token edit while a region is open"),
        }
    }
}

impl std::error::Error for RetokenError {}

/// The working graph of one story prefix, built token by token.
#[derive(Clone)]
pub struct Graph {
    pub budgets: Budgets,
    pub frozen: bool,
    pub predict: Predict,
    pub types: Types,
    prog: Arc<Program>,
    end: Token,
    pub(crate) nodes: Vec<Node>,
    index: Vec<IndexMap<Value, BTreeSet<NodeId>>>, // by TypeId
    all_addr: IndexMap<NodeId, f64>,
    pub(crate) sent: i64,
    pub(crate) pos: i64,
    t_w: TypeId,
    t_c: TypeId,
    t_ps: TypeId,
    t_ss: TypeId,
    /// Index lookups made by addressing (a cost measure, as the reference's `lookups`).
    pub lookups: u64,
    /// The `Trace` observability level: when set, every pass of `run` records what it did.
    pub tracing: bool,
    trace: Vec<PassTrace>,
    /// The current position: the last token node (typed nodes never become it).
    pub(crate) current: Option<NodeId>,
    /// The token nodes in order: the addressing window counts tokens, not typed nodes.
    pub(crate) token_nodes: Vec<NodeId>,
    /// Bumped whenever an existing Token node's word changes ([`Graph::token_revision`]).
    token_revision: u64,
    pub(crate) state: crate::state::State,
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
            current: None,
            token_nodes: Vec::new(),
            token_revision: 0,
            state: Default::default(),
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

    /// The features of type `t` on node `n` (empty if absent, or if `n` is not in the graph).
    pub fn features(&self, n: NodeId, t: &str) -> Features {
        match (self.types.get(t), self.nodes.get(n)) {
            (Some(id), Some(node)) => node.get(id).cloned().unwrap_or_default(),
            _ => Features::new(),
        }
    }

    /// The mass discarded from node `n`'s features of type `t` (0 if absent, or if `n` is not in the graph).
    pub fn discarded(&self, n: NodeId, t: &str) -> f64 {
        match (self.types.get(t), self.nodes.get(n)) {
            (Some(id), Some(node)) => node.disc(id),
            _ => 0.0,
        }
    }

    /// Changes Token node `n`'s token to `tok`, keeping its position, sentence, features of other types and edges: its
    /// word and class features, the index entries of both, and the previous Token node's successor. Checked whole
    /// before anything changes, so a refusal ([`RetokenError`]) changes nothing. Returns the token it had. The end
    /// token is refused on either side: it closes a sentence, so the edit would change the graph's sentence structure.
    /// Only the holder of the [`TokenEditCapability`] (the logged graph edit, `TokenSet`) can call it. Index entries
    /// it empties are kept, as a feature drop keeps them: addressing walks the index in its entries' order, so an edit
    /// and its inverse leave every entry where it was.
    pub fn retoken(
        &mut self,
        _: &TokenEditCapability,
        n: NodeId,
        tok: Token,
    ) -> Result<Token, RetokenError> {
        self.retoken_held(n, tok)
    }

    fn retoken_held(&mut self, n: NodeId, tok: Token) -> Result<Token, RetokenError> {
        if !self.state.regions.is_empty() {
            return Err(RetokenError::RegionOpen);
        }
        let i = (self.token_nodes.binary_search(&n)).map_err(|_| RetokenError::NotAToken(n))?;
        let old = self.token(n).ok_or(RetokenError::NotAToken(n))?;
        if old == self.end || tok == self.end {
            return Err(RetokenError::End);
        }
        let changes = [
            (self.t_w, old, tok),
            (self.t_c, self.class_of(old), self.class_of(tok)),
        ];
        for (t, from, to) in changes {
            if from == to {
                continue;
            }
            let w = self.nodes[n].slot(t);
            w.clear();
            w.insert(to, 1.0);
            let idx = self.index_mut(t);
            if let Some(s) = idx.get_mut(&from) {
                s.remove(&n);
            }
            idx.entry(to).or_default().insert(n);
        }
        if i > 0 {
            let p = self.token_nodes[i - 1];
            self.nodes[p].succ = Some(tok);
        }
        if old != tok {
            self.token_revision += 1;
        }
        Ok(old)
    }

    /// Whether any typed edge leaves or reaches node `n` (something on the graph was written from it or refers to it).
    pub fn is_referenced(&self, n: NodeId) -> bool {
        !self.out_edges(n).is_empty() || self.state.incoming.get(&n).is_some_and(|v| !v.is_empty())
    }

    /// The token that follows node `n` (`None` for the last token, a typed node, or an id not in the graph).
    pub fn successor(&self, n: NodeId) -> Option<Token> {
        self.nodes.get(n).and_then(|node| node.succ)
    }

    /// Append the next token as a new node (and record it as the previous node's successor).
    /// Panics while a region is open (`crate::region`): a region holds typed nodes only.
    pub fn add(&mut self, tok: Token) {
        assert!(
            self.state.regions.is_empty(),
            "a token added while a working-graph region is open"
        );
        if let Some(last) = self.current {
            self.nodes[last].succ = Some(tok);
        }
        let n = self.nodes.len();
        self.current = Some(n);
        self.token_nodes.push(n);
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

    /// Add evidence to token node `n`'s features of type `t`. Weights carry absolute strength; they
    /// are scaled down only if their total with the discarded mass exceeds 1. The top
    /// `max_feat` at or above `prune` are kept; pruned features leave the index and their
    /// mass is recorded as discarded.
    ///
    /// Refused, with nothing written: a node not in the graph (`NoNode`); a typed node, whose statistical
    /// features are written by [`Graph::set_features`] and indexed apart from the token index; and any write
    /// while a region is open (`crate::region`), where only the region's own (typed) nodes can be written.
    pub fn write(&mut self, n: NodeId, t: TypeId, vals: &Features) -> Result<(), StateError> {
        let node = self.nodes.get(n).ok_or(StateError::NoNode(n))?;
        if node.kind != NodeKind::Token {
            return Err(StateError::Malformed(
                "a token-feature write on a typed node",
            ));
        }
        if !self.state.regions.is_empty() {
            return Err(StateError::Malformed(
                "a token-feature write while a region is open",
            ));
        }
        self.write_token(n, t, vals);
        Ok(())
    }

    /// [`Graph::write`] once its checks hold (the passes write the current token node, outside any region).
    fn write_token(&mut self, n: NodeId, t: TypeId, vals: &Features) {
        let word = (t == self.t_w).then(|| self.token(n));
        self.write_token_features(n, t, vals);
        if word.is_some_and(|w| w.is_some() && w != self.token(n)) {
            self.token_revision += 1;
        }
    }

    fn write_token_features(&mut self, n: NodeId, t: TypeId, vals: &Features) {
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
        match self.current {
            Some(qn) => self.address_rows(qn, q, k, &LiftRows::new(lift), false),
            None => Vec::new(),
        }
    }

    /// Lift addressing with any node as the query (its q-features), over earlier nodes.
    pub fn address_from(
        &mut self,
        qn: NodeId,
        q: TypeId,
        k: TypeId,
        lift: &LiftTable,
    ) -> Vec<(NodeId, f64)> {
        if qn >= self.nodes.len() {
            return Vec::new();
        }
        self.address_rows(qn, q, k, &LiftRows::new(lift), false)
    }

    /// Statistical addressing of **typed** nodes: `qn`'s q-features meet the k-features written on typed nodes
    /// ([`Graph::set_features`]) through `lift`, scored exactly as [`Graph::address_from`] scores token nodes. The
    /// candidates are the typed nodes from the addressing window's start on, other than `qn`. Token prediction
    /// never reads typed features: only this call does.
    pub fn address_typed(
        &mut self,
        qn: NodeId,
        q: TypeId,
        k: TypeId,
        lift: &LiftTable,
    ) -> Vec<(NodeId, f64)> {
        if qn >= self.nodes.len() {
            return Vec::new();
        }
        self.address_rows(qn, q, k, &LiftRows::new(lift), true)
    }

    /// The first node of the addressing window ending at `qn`: the token node `max_nodes`
    /// tokens back (typed nodes between tokens do not shorten the window). On a graph of tokens
    /// only this is `qn - max_nodes`.
    fn window_start(&self, qn: NodeId) -> NodeId {
        let ord = self.token_nodes.partition_point(|&t| t < qn);
        match ord.checked_sub(self.budgets.max_nodes) {
            Some(i) => self.token_nodes[i],
            None => 0,
        }
    }

    /// The token nodes in the order they were added (the graph's token index): a token's ordinal here is its
    /// position in the token stream, whatever typed nodes lie between tokens.
    pub fn token_nodes(&self) -> &[NodeId] {
        &self.token_nodes
    }

    /// The current position (the last token node), if any token was added.
    pub fn current(&self) -> Option<NodeId> {
        self.current
    }

    /// Addressing through a row-indexed lift table. Visits only the key values in the query
    /// value's lift row that are indexed, in index order, so every node's score is summed in
    /// the reference's order (which scans the whole index).
    fn address_rows(
        &mut self,
        qn: NodeId,
        q: TypeId,
        k: TypeId,
        lift: &LiftRows,
        typed: bool,
    ) -> Vec<(NodeId, f64)> {
        let lo = self.window_start(qn) as i64;
        let mut score: IndexMap<NodeId, f64> = IndexMap::new();
        let qf = match self.nodes.get(qn).and_then(|node| node.get(q)) {
            Some(f) => f.clone(),
            None => return Vec::new(),
        };
        let empty = IndexMap::new();
        let idx = if typed {
            self.state.typed_index.get(&k).unwrap_or(&empty)
        } else {
            self.index.get(k as usize).unwrap_or(&empty)
        };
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
                    let admit = if typed { n != qn } else { n < qn };
                    if (n as i64) >= lo && admit {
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
    ///
    /// The passes write the current token node, which lies outside any open region, so while a region is open
    /// `run` is refused: it writes nothing and returns no nodes (check [`Graph::open_regions`] to tell this
    /// refusal from a pass that addressed nothing).
    pub fn run(&mut self) -> Vec<(NodeId, f64)> {
        if !self.state.regions.is_empty() {
            return Vec::new();
        }
        let Some(qn) = self.current else {
            return Vec::new();
        };
        self.all_addr.clear();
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
            addr = self.address_rows(qn, q, k, &prog.rows[p], false);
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
            self.write_token(qn, out_t, &wvals);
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
                    self.write_token(n, back_t, &back);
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
    /// A counter of changes to existing Token nodes' words (a word changed by [`Graph::retoken`], or by a feature
    /// write of the word type): appending a Token does not move it. What is derived from the Tokens' words compares
    /// their (node, word) pairs again only when it moved, so a story that was never edited pays nothing.
    pub fn token_revision(&self) -> u64 {
        self.token_revision
    }

    pub fn token(&self, n: NodeId) -> Option<Token> {
        self.nodes
            .get(n)
            .and_then(|nd| nd.get(self.t_w))
            .and_then(|f| f.keys().next().copied())
    }

    /// The next-token distribution at the current position (runs every pass once).
    ///
    /// Refused while a region is open (see [`Graph::run`]): nothing is written and the result is the empty
    /// `Dist::default()`, with no mass on any token (`rest` 0), never a distribution.
    pub fn dist(&mut self, p_uni: &[f64]) -> Dist {
        if !self.state.regions.is_empty() {
            return Dist::default();
        }
        let Some(cur) = self.current else {
            return Dist {
                explicit: IndexMap::new(),
                rest: 1.0,
            }; // an empty prefix: the unigram
        };
        let mut addr = self.run();
        if self.predict == Predict::Identity {
            let last = format!("p{}", self.prog.resolved.len());
            let vals = self.features(cur, &last);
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
    ///
    /// Refused while a region is open (tokens cannot be added then): nothing is written and the result is empty.
    pub fn story_probs(&mut self, toks: &[Token], p_uni: &[f64]) -> Vec<f64> {
        if !self.state.regions.is_empty() {
            return Vec::new();
        }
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

impl std::fmt::Debug for Graph {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Graph")
            .field("nodes", &self.nodes.len())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod retoken_tests {
    use super::*;

    /// "0 1 END 2 3": classes 0 1 0 1, END = 4.
    fn story() -> Graph {
        let mut g = Graph::new(&[], vec![], vec![0, 1, 0, 1, 2], 4, true, Predict::Final);
        for t in [0, 1, 4, 2, 3] {
            g.add(t);
        }
        g
    }

    /// Every type's index as addressing walks it: its non-empty entries, in order (an emptied entry is kept in its
    /// place, empty; no lookup reaches it).
    type OrderedIndex = Vec<Vec<(Value, BTreeSet<NodeId>)>>;

    /// Everything a token edit may touch: every node's features and successor, and the index in order.
    fn state(g: &Graph) -> (Vec<Vec<Features>>, Vec<Option<Token>>, OrderedIndex) {
        let feats = g.nodes.iter().map(|n| n.feats.clone()).collect();
        let succ = g.nodes.iter().map(|n| n.succ).collect();
        let index = (g.index.iter())
            .map(|m| {
                (m.iter())
                    .filter(|(_, s)| !s.is_empty())
                    .map(|(&v, s)| (v, s.clone()))
                    .collect()
            })
            .collect();
        (feats, succ, index)
    }

    #[test]
    fn a_token_edit_changes_the_word_its_class_the_index_and_the_predecessor() {
        let mut g = story();
        assert_eq!(g.retoken_held(1, 3), Ok(1));
        assert_eq!(g.token(1), Some(3));
        assert_eq!(g.successor(0), Some(3));
        assert_eq!(
            g.index[g.t_w as usize].get(&3),
            Some(&BTreeSet::from([1, 4]))
        );
        assert_eq!(
            g.index[g.t_w as usize].get(&1),
            Some(&BTreeSet::new()),
            "the emptied entry is kept, empty, where it was"
        );
        assert_eq!(
            g.index[g.t_c as usize].get(&1),
            Some(&BTreeSet::from([1, 4]))
        );
        // the first Token has no predecessor; a same-class edit leaves the class
        assert_eq!(g.retoken_held(0, 2), Ok(0));
        assert_eq!(
            g.index[g.t_c as usize].get(&0),
            Some(&BTreeSet::from([0, 3]))
        );
    }

    /// Property: every edit followed by its inverse restores the graph's state exactly.
    #[test]
    fn an_edit_and_its_inverse_restore_the_graph() {
        let before = state(&story());
        for n in [0, 1, 3, 4] {
            for tok in 0..4 {
                let mut g = story();
                let old = g.retoken_held(n, tok).unwrap();
                g.retoken_held(n, old).unwrap();
                assert_eq!(state(&g), before, "node {n} to {tok} and back");
            }
        }
    }

    #[test]
    fn the_token_revision_moves_only_when_an_existing_word_changes() {
        let mut g = story();
        let r0 = g.token_revision();
        g.add(1);
        assert_eq!(g.token_revision(), r0, "appending a Token");
        g.retoken_held(0, 0).unwrap();
        assert_eq!(g.token_revision(), r0, "a word set to itself");
        g.retoken_held(0, 3).unwrap();
        assert_eq!(g.token_revision(), r0 + 1, "a word changed");
        assert_eq!(g.retoken_held(2, 0), Err(RetokenError::End));
        assert_eq!(g.token_revision(), r0 + 1, "a refused change");
    }

    #[test]
    fn the_capability_is_issued_once() {
        // the first claim in this test binary is this test's (no other test claims it)
        let first = TokenEditCapability::claim();
        assert!(first.is_some() && TokenEditCapability::claim().is_none());
        let mut g = story();
        assert_eq!(g.retoken(first.as_ref().unwrap(), 1, 3), Ok(1));
    }

    #[test]
    fn refused_edits_change_nothing() {
        let mut g = story();
        let before = state(&g);
        assert_eq!(g.retoken_held(2, 0), Err(RetokenError::End), "END itself");
        assert_eq!(g.retoken_held(1, 4), Err(RetokenError::End), "to END");
        assert_eq!(g.retoken_held(9, 0), Err(RetokenError::NotAToken(9)));
        assert_eq!(state(&g), before);
    }
}
