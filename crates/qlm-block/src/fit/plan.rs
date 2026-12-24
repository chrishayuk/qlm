//! **Read plans**: the parts of execution that a fit of the read parameters cannot change,
//! computed once and reused (the first instance of a compiled learning plan).
//!
//! A cooperative fit of value tables, context maps (see [`crate::heads`]) and the readout
//! evaluates the same sentences many times while addressing stays frozen. Routes, further heads'
//! routes, first-pass states, current embeddings and role columns do not depend on what is
//! being fitted, so a [`ReadPlan`] holds them and each evaluation only re-reads:
//!
//! ```text
//!   compile  (Model, sentences) -> plan          routes, head routes, first-pass reads, [e_cur | g]
//!   states   (plan, Model)      -> X             the reads with the model's CURRENT tables
//!   grads    (plan, Model, g)   -> ReadGrads     read-parameter credit ([`crate::fit::reads`])
//! ```
//!
//! **Dependencies and invalidation.** A plan depends on the arm, the embedding (the current
//! embedding and the first-pass read), the addressing vectors and bands, the primary relevance
//! and attention rule, every further head's relevance and attention rule (their number
//! included), and the role blocks; and on the threshold policy. These are hashed into
//! [`ReadPlan::fingerprint`] at compilation. It does NOT depend on the value tables (`values/1`,
//! head values), context maps, the readout or story memory: exactly what cooperative fitting
//! changes. Using a plan with a model whose fingerprint differs is refused (recompile it).
//!
//! **Exactness.** States are assembled with the same functions in the same order as execution,
//! so they equal [`crate::Model::states`]-style execution bit for bit, and `grads` equals
//! [`crate::Model::read_grads`] bit for bit (tested).
//!
//! **Memory.** [`ReadPlan::bytes`] reports it: O(positions x width) for the read-free states,
//! O(positions x routes x first-pass width) for each route's first-pass read `Σ w s(node)` (so a
//! context map's read and credit are one product each, `acc U` and `acc ⊗ g`, as execution and
//! `read_grads` compute them), plus 16 bytes per route slot. Compile per chunk of
//! sentences to bound it; plans are independent. Credit is summed over at most
//! [`crate::fit::reads`]'s 32 fixed parts (so at most 32 gradient-sized buffers at once),
//! fixed by the number of sentences alone: results do not depend on the thread count (tested).

use super::reads::{sum_parts, ReadGrads};
use crate::model::Model;
use crate::route::{Policy, Route};
use crate::token_graph::{Table, TokenGraph};
use rayon::prelude::*;

/// One sentence's compiled reads.
#[derive(Clone, Debug)]
struct Sentence {
    seq: Vec<usize>,
    /// Per position: the primary route, then each further head's route.
    routes: Vec<Vec<Route>>,
    /// Per position, per route: the route's first-pass read `Σ w s(node)` (always compiled, so
    /// a plan serves a model that adds context maps; `None` when the route reads only START).
    aggs: Vec<Vec<Option<Vec<f64>>>>,
    /// Per position: the state without its read, `[e_cur | f | g]` with the read's columns
    /// removed (memory models are not planned, so `[e_cur | g]`).
    rest: Vec<Vec<f64>>,
}

/// A compiled read plan for a list of sentences (see the module documentation).
#[derive(Clone, Debug)]
pub struct ReadPlan {
    fingerprint: String,
    sentences: Vec<Sentence>,
    d: usize,
    width: usize,
}

fn push_f64s(buf: &mut Vec<u8>, xs: &[f64]) {
    xs.iter()
        .for_each(|x| buf.extend_from_slice(&x.to_bits().to_le_bytes()));
}

impl Model {
    /// The fingerprint of everything a read plan depends on (see [`crate::fit::plan`]).
    pub fn plan_fingerprint(&self) -> String {
        let mut b: Vec<u8> = Vec::new();
        b.extend_from_slice(self.arm.name().as_bytes());
        let e = &self.embed;
        b.extend_from_slice(&(e.rows() as u64).to_le_bytes());
        (0..e.rows()).for_each(|r| push_f64s(&mut b, &e.row(r)));
        b.extend_from_slice(&(self.address.q1 as u64).to_le_bytes());
        push_f64s(&mut b, &self.address.eq1);
        self.address
            .bands
            .iter()
            .for_each(|x| b.extend_from_slice(&(*x as u64).to_le_bytes()));
        let rel = |b: &mut Vec<u8>,
                   r: &crate::address::Relevance,
                   a: &crate::attention::AttentionConfig| {
            push_f64s(b, &r.m);
            push_f64s(b, &r.bb);
            match &r.qb {
                Some(q) => {
                    b.push(1);
                    push_f64s(b, q);
                }
                None => b.push(0),
            }
            b.extend_from_slice(format!("{a:?}").as_bytes());
        };
        rel(&mut b, &self.relevance, &self.attention);
        b.extend_from_slice(&(self.heads.len() as u64).to_le_bytes());
        for h in &self.heads {
            rel(&mut b, &h.relevance, &h.attention);
        }
        // role blocks by their numbers' bits (Debug-formatting the HMM tables cost ~0.8 s a call)
        b.extend_from_slice(&(self.roles.len() as u64).to_le_bytes());
        for r in &self.roles {
            b.extend_from_slice(r.kind.name().as_bytes());
            b.extend_from_slice(&(r.dim as u64).to_le_bytes());
            push_f64s(&mut b, &r.p);
            push_f64s(&mut b, &r.mu);
            push_f64s(&mut b, &[r.scl]);
            match &r.hmm {
                Some(h) => {
                    b.push(1);
                    b.extend_from_slice(&(h.k as u64).to_le_bytes());
                    b.extend_from_slice(&(h.v1 as u64).to_le_bytes());
                    push_f64s(&mut b, &h.pi);
                    push_f64s(&mut b, &h.a);
                    push_f64s(&mut b, &h.e);
                }
                None => b.push(0),
            }
            match &r.table {
                Some(t) => {
                    b.push(1);
                    push_f64s(&mut b, t);
                }
                None => b.push(0),
            }
        }
        qlm_format::sha256_hex(&b)
    }

    /// Compile a read plan for `seqs` under the threshold policy (see [`crate::fit::plan`]).
    /// Refused for models with the memory stage (its transform reads r) or without attention.
    pub fn read_plan(&self, seqs: &[Vec<usize>]) -> Result<ReadPlan, String> {
        if self.memory.is_some() || !self.arm.attention {
            return Err("read plans cover models with attention and no memory stage".into());
        }
        for s in seqs {
            if let Some(&t) = s.iter().find(|&&t| t > self.v) {
                return Err(format!("token {t} out of range"));
            }
        }
        let d = self.d();
        let sentences = seqs
            .par_iter()
            .map(|seq| {
                let (mut routes, mut first, mut rest, mut aggs) =
                    (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                self.walk_prefix(seq, seq.len(), &Policy::Threshold, true, |_, s, route| {
                    let (rs, p) = s.fit_routes(route);
                    first.push(p.first.clone());
                    let din = first[0].len();
                    aggs.push(
                        rs.iter()
                            .map(|r| crate::heads::first_pass_read(r, &first, din))
                            .collect(),
                    );
                    routes.push(rs);
                    let mut r = p.x[..d].to_vec();
                    r.extend_from_slice(&p.x[2 * d..]);
                    rest.push(r);
                    Ok(Some(p.first))
                })?;
                Ok(Sentence {
                    seq: seq.clone(),
                    routes,
                    aggs,
                    rest,
                })
            })
            .collect::<Result<_, String>>()?;
        Ok(ReadPlan {
            fingerprint: self.plan_fingerprint(),
            sentences,
            d,
            width: self.width(),
        })
    }
}

impl ReadPlan {
    pub fn fingerprint(&self) -> &str {
        &self.fingerprint
    }

    pub fn positions(&self) -> usize {
        self.sentences.iter().map(|s| s.seq.len()).sum()
    }

    /// The plan's memory in bytes (heap contents; see the module documentation).
    pub fn bytes(&self) -> usize {
        self.sentences
            .iter()
            .map(|s| {
                s.seq.len() * 8
                    + s.routes
                        .iter()
                        .flatten()
                        .map(|r| r.len() * std::mem::size_of::<crate::route::Slot>())
                        .sum::<usize>()
                    + s.aggs
                        .iter()
                        .flatten()
                        .map(|a| a.as_ref().map_or(0, |a| a.len() * 8))
                        .sum::<usize>()
                    + s.rest.iter().map(|r| r.len() * 8).sum::<usize>()
            })
            .sum()
    }

    fn check(&self, m: &Model) -> Result<(), String> {
        if m.plan_fingerprint() != self.fingerprint {
            return Err("the model's addressing, embedding, heads or role blocks differ from the plan's: recompile the plan".into());
        }
        Ok(())
    }

    /// One position's read with `m`'s current tables: the same operations, in the same order, as
    /// execution (`Session::position`).
    fn read_at(
        &self,
        m: &Model,
        s: &Sentence,
        t: usize,
        tg: &TokenGraph,
    ) -> Result<Vec<f64>, String> {
        let routes = &s.routes[t];
        let g = tg.graph_ref();
        let mut rt = tg
            .read(&g, Table::Values, &routes[0])
            .map_err(|e| format!("plan read: {e:?}"))?;
        if m.second_pass() {
            let aggs = &s.aggs[t];
            if let (Some(c), Some(acc)) = (&m.context, &aggs[0]) {
                c.add_aggregated(acc, &mut rt);
            }
            for (i, ((h, hr), acc)) in m.heads.iter().zip(&routes[1..]).zip(&aggs[1..]).enumerate()
            {
                let r2 = tg
                    .read(&g, Table::Head(i), hr)
                    .map_err(|e| format!("plan head: {e:?}"))?;
                rt.iter_mut().zip(&r2).for_each(|(a, b)| *a += b);
                if let (Some(c), Some(acc)) = (&h.context, acc) {
                    c.add_aggregated(acc, &mut rt);
                }
            }
        }
        Ok(rt)
    }

    /// States (positions x width, sentences in order) with `m`'s current value tables and
    /// context maps; refused if `m` does not match the plan's fingerprint.
    pub fn states(&self, m: &Model) -> Result<Vec<f64>, String> {
        self.check(m)?;
        let d = self.d;
        let parts: Vec<Vec<f64>> = self
            .sentences
            .par_iter()
            .map(|s| {
                let mut tg = TokenGraph::new(m, s.seq.len().saturating_sub(1))
                    .map_err(|e| format!("plan graph: {e:?}"))?;
                let mut x = Vec::with_capacity(s.seq.len() * self.width);
                for t in 0..s.seq.len() {
                    x.extend_from_slice(&s.rest[t][..d]);
                    tg.extend_prefix(m, &s.seq[..t])
                        .map_err(|e| format!("plan token: {e:?}"))?;
                    x.extend(self.read_at(m, s, t, &tg)?);
                    x.extend_from_slice(&s.rest[t][d..]);
                }
                Ok(x)
            })
            .collect::<Result<_, String>>()?;
        Ok(parts.concat())
    }

    /// Targets: every sentence's tokens, in order (the token each position predicts).
    pub fn targets(&self) -> Vec<usize> {
        self.sentences
            .iter()
            .flat_map(|s| s.seq.iter().copied())
            .collect()
    }

    /// Read-parameter credit from read credit `g` (positions x d), as
    /// [`crate::Model::read_grads`] computes it; refused if `m` does not match the plan.
    pub fn grads(&self, m: &Model, g: &[f64]) -> Result<ReadGrads, String> {
        self.check(m)?;
        let d = self.d;
        let n = self.positions();
        if g.len() != n * d {
            return Err(format!(
                "credit has {} entries, {n} positions x d {d} need {}",
                g.len(),
                n * d
            ));
        }
        if let Some(i) = g.iter().position(|x| !x.is_finite()) {
            return Err(format!("credit entry {i} is not finite"));
        }
        let mut offs = Vec::with_capacity(self.sentences.len());
        let mut o = 0;
        for s in &self.sentences {
            offs.push(o);
            o += s.seq.len();
        }
        sum_parts(m, self.sentences.len(), |i, out| {
            let (s, off) = (&self.sentences[i], offs[i]);
            for t in 0..s.seq.len() {
                let gt = &g[(off + t) * d..(off + t + 1) * d];
                out.scatter_with(
                    m,
                    |pos| crate::route::node_token(&s.seq, pos, m.start()),
                    &s.routes[t],
                    &s.aggs[t],
                    gt,
                );
            }
            Ok(())
        })
    }
}
