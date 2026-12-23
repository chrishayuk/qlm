//! The working graph of one document. The original statistical passes
//! and story readouts are isolated in the optional lift program.

mod passes;
pub use passes::{story_probs_many, Dist, PassTrace};

use crate::basics::{Budgets, NodeId, Token, TypeId, Value, PS_CAP, SS_CAP};
use crate::*;
use indexmap::IndexMap;
use std::collections::BTreeSet;

/// The working graph of one story prefix, built token by token.
#[derive(Clone)]
pub struct Graph {
    pub budgets: Budgets,
    pub frozen: bool,
    pub predict: Predict,
    pub types: Types,
    passes: Option<passes::Passes>,
    end: Token,
    pub(crate) nodes: Vec<Node>,
    index: Vec<IndexMap<Value, BTreeSet<NodeId>>>, // by TypeId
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
    /// The current position: the last token node (typed nodes never become it).
    pub(crate) current: Option<NodeId>,
    /// The token nodes in order: the addressing window counts tokens, not typed nodes.
    pub(crate) token_nodes: Vec<NodeId>,
    /// Bumped whenever an existing Token node's word changes ([`Graph::token_revision`]).
    token_revision: u64,
    pub(crate) state: crate::state::State,
}

impl Graph {
    /// An empty working graph with the caller's sentence boundary
    /// and typed-state budgets. The session limits Token count separately.
    pub fn typed(end: Token, budgets: StateBudgets) -> Self {
        let mut g = Self::empty(end, None);
        g.set_state_budgets(budgets);
        g
    }

    fn empty(end: Token, passes: Option<passes::Passes>) -> Self {
        let prog = passes.as_ref().map(|p| &p.program);
        let types = prog.map_or_else(Types::token_types, |p| p.types.clone());
        let (t_w, t_c, t_ps, t_ss) = (0, 1, 2, 3); // ORIGINAL, interned first
        Graph {
            budgets: prog.map_or_else(Budgets::default, |p| p.budgets),
            frozen: prog.is_none_or(|p| p.frozen),
            predict: prog.map_or(Predict::Final, |p| p.predict),
            types,
            end,
            passes,
            nodes: Vec::new(),
            index: Vec::new(),
            sent: 0,
            pos: 0,
            t_w,
            t_c,
            t_ps,
            t_ss,
            lookups: 0,
            tracing: false,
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
        self.passes
            .as_ref()
            .and_then(|passes| passes.program.cls.get(tok as usize))
            .copied()
            .unwrap_or(-1)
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

    /// Whether any typed edge leaves or reaches node `n` (something on the graph was written from it or refers to it).
    pub fn is_referenced(&self, n: NodeId) -> bool {
        !self.out_edges(n).is_empty()
            || self
                .nodes
                .get(n)
                .is_some_and(|node| !node.incoming.is_empty())
    }

    /// The token that follows node `n` (`None` for the last token, a typed node, or an id not in the graph).
    pub fn successor(&self, n: NodeId) -> Option<Token> {
        self.nodes.get(n).and_then(|node| node.succ)
    }

    /// Tokens and sentence membership belong to the document. A region
    /// holds only typed nodes and cannot change the previous successor.
    /// Call this before preparing an append. The session checks capacity.
    pub fn check_token_scope(&self) -> Result<(), StateError> {
        if self.state.regions.is_empty() {
            Ok(())
        } else {
            Err(StateError::Malformed(
                "a token or sentence written while a region is open",
            ))
        }
    }

    /// Append the next token as a new node (and record it as the previous node's successor).
    /// Panics while a region is open. Use [`Self::check_token_scope`] before committing.
    pub fn add(&mut self, tok: Token) {
        self.check_token_scope()
            .expect("a token added while a working-graph region is open");
        if let Some(last) = self.current {
            self.nodes[last].succ = Some(tok);
        }
        let n = self.nodes.len();
        self.current = Some(n);
        self.token_nodes.push(n);
        self.mark_write();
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
        // Validate the entire update before changing a row or its inverted index.
        if vals.values().any(|w| !w.is_finite()) {
            return Err(StateError::Weight);
        }
        self.write_token(n, t, vals);
        Ok(())
    }

    /// [`Graph::write`] once its checks hold (the passes write the current token node, outside any region).
    fn write_token(&mut self, n: NodeId, t: TypeId, vals: &Features) {
        let word = (t == self.t_w).then(|| self.token(n));
        self.write_token_features(n, t, vals);
        self.mark_write();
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
            // Keep invalid scores visible to the fallible Address contract
            // even when the window truncates the candidate list.
            a.1.is_finite()
                .cmp(&b.1.is_finite())
                .then_with(|| b.1.partial_cmp(&a.1).unwrap_or_else(|| b.1.total_cmp(&a.1)))
                .then(a.0.cmp(&b.0))
        });
        out.truncate(self.budgets.max_addr);
        out
    }

    /// A counter of changes to existing Token nodes' words (by a feature write of the word type): appending a Token
    /// does not move it. What is derived from the Tokens' words compares
    /// their (node, word) pairs again only when it moved, so a story that was never edited pays nothing.
    pub fn token_revision(&self) -> u64 {
        self.token_revision
    }

    /// The token of node n (its word).
    pub fn token(&self, n: NodeId) -> Option<Token> {
        self.nodes
            .get(n)
            .and_then(|nd| nd.get(self.t_w))
            .and_then(|f| f.keys().next().copied())
    }
}

impl std::fmt::Debug for Graph {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Graph")
            .field("nodes", &self.nodes.len())
            .finish_non_exhaustive()
    }
}

#[test]
fn typed_documents_have_no_lift_program_and_keep_the_token_contract() {
    let caps = StateBudgets {
        max_nodes: 1,
        max_edges: 0,
        max_dense_values: 0,
    };
    for end in [0, 2, 9] {
        let mut g = Graph::typed(end, caps);
        assert!(g.passes.is_none());
        let mut original = Graph::new(&[], vec![], vec![], end, true, Predict::Final);
        original.set_state_budgets(caps);
        assert_eq!(g.state_budgets(), Some(caps));
        for (position, tok) in [1, end, end, 0, 2, 1].into_iter().enumerate() {
            if position == 1 {
                let prov = Provenance {
                    mode: Mode::Observed,
                    by: None,
                    op: "interleaved".into(),
                };
                for graph in [&mut g, &mut original] {
                    assert_eq!(graph.add_node(NodeKind::Entity, prov.clone()), Ok(1));
                    let rev = graph.mutation_revision();
                    assert_eq!(
                        graph.add_node(NodeKind::Entity, prov.clone()),
                        Err(StateError::Budget("max_nodes"))
                    );
                    assert_eq!(graph.mutation_revision(), rev);
                }
            }
            let region = g.open_region(caps).unwrap();
            let before = g.clone();
            assert!(matches!(
                g.check_token_scope(),
                Err(StateError::Malformed(_))
            ));
            assert_eq!(g.first_difference(&before, &|_| false), None);
            assert_eq!(g.mutation_revision(), before.mutation_revision());
            g.discard_region(&region).unwrap();
            let region = original.open_region(caps).unwrap();
            original.discard_region(&region).unwrap();
            g.check_token_scope().unwrap();
            g.add(tok);
            let node = g.current().unwrap();
            original.add(tok);
            assert_eq!(Some(node), original.current());
            assert_eq!(g.first_difference(&original, &|_| false), None);
            assert_eq!(g.mutation_revision(), original.mutation_revision());
            assert_eq!(g.features(node, "c").get(&-1), Some(&1.0));
            if position == 3 {
                assert_eq!(g.features(node, "ps").get(&0), Some(&1.0));
                assert_eq!(g.features(node, "ss").get(&2), Some(&1.0));
            }
            g.tracing = true;
            assert!(g.run().is_empty());
            assert!(g.take_trace().is_empty());
            for mode in [Predict::Final, Predict::Identity, Predict::All] {
                g.predict = mode;
                original.predict = mode;
                let a = g.dist(&[0.1; 10]);
                let b = original.dist(&[0.1; 10]);
                assert_eq!(
                    (a.explicit, a.rest.to_bits()),
                    (b.explicit, b.rest.to_bits())
                );
            }
        }
        assert!(g.passes.is_none());
    }
}
