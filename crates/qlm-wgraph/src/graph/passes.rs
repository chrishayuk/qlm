//! Original WG-001 / WG-002 statistical programs. Only graphs built
//! from a program retain its lift tables or record pass traces.

use super::*;
use crate::basics::smoothing;
use std::sync::Arc;

#[derive(Clone)]
pub(super) struct Passes {
    pub(super) program: Arc<Program>,
    trace: Vec<PassTrace>,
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
        Self::empty(
            prog.end,
            Some(Passes {
                program: prog,
                trace: Vec::new(),
            }),
        )
    }

    /// Apply every pass at the current position; return the last pass's addressed nodes.
    ///
    /// The passes write the current token node, which lies outside any open region, so while a region is open
    /// `run` is refused: it writes nothing and returns no nodes (check [`Graph::open_regions`] to tell this
    /// refusal from a pass that addressed nothing).
    pub fn run(&mut self) -> Vec<(NodeId, f64)> {
        self.run_passes(false)
    }

    fn run_passes(&mut self, accumulate: bool) -> Vec<(NodeId, f64)> {
        if !self.state.regions.is_empty() {
            return Vec::new();
        }
        let Some(qn) = self.current else {
            return Vec::new();
        };
        let Some(passes) = &self.passes else {
            return Vec::new();
        };
        let prog = Arc::clone(&passes.program);
        // Only the All readout consumes this sum, within this call.
        let mut all = accumulate.then(IndexMap::<NodeId, f64>::new);
        let mut addr = Vec::new();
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
                    self.passes.as_mut().expect("active program").trace.push(pt);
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
            if let Some(all) = &mut all {
                for &(n, s) in &addr {
                    *all.entry(n).or_insert(0.0) += s;
                }
            }
            if let Some(pt) = pt {
                self.passes.as_mut().expect("active program").trace.push(pt);
            }
        }
        all.map_or(addr, |a| a.into_iter().collect())
    }

    /// The recorded passes since the last call (empty unless `tracing`).
    pub fn take_trace(&mut self) -> Vec<PassTrace> {
        self.passes
            .as_mut()
            .map_or_else(Vec::new, |p| std::mem::take(&mut p.trace))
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
        let addr = self.run_passes(self.predict == Predict::All);
        if self.predict == Predict::Identity {
            let last = format!(
                "p{}",
                self.passes.as_ref().map_or(0, |p| p.program.resolved.len())
            );
            let vals = self.features(cur, &last);
            let rest = 1.0 - py_sum(vals.values().copied());
            let explicit = vals
                .iter()
                .map(|(&y, &w)| (y, w + rest * p_uni[y as usize]))
                .collect();
            return Dist { explicit, rest };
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
