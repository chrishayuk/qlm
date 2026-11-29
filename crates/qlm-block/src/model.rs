//! **The block:** the stages composed. The model holds one value per stage of the
//! architecture and runs them in order; it adds no computation of its own beyond assembling
//! the state x = [e_cur; r; f] (the arm's blocks).

use crate::address::{Addressing, Relevance};
use crate::embed::Embeddings;
use crate::memory::{Activation, Memory};
use crate::read;
use crate::readout::{logsumexp, Readout};
use crate::route::{matched_route, threshold_route, Policy, Route};
use crate::trace::{Eval, Intervention, Replay, Stage, Trace};
use qlm_format::{Checkpoint, Error, Result};
use rayon::prelude::*;

/// Which stages the block uses (the FBLOCK arms: F0 [e], F1 [e; r], F2 [e; f(e)], F3 [e; r; f([e; r])]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Arm {
    pub attention: bool,
    pub memory: bool,
}

impl Arm {
    pub fn name(&self) -> &'static str {
        match (self.attention, self.memory) {
            (false, false) => "F0",
            (true, false) => "F1",
            (false, true) => "F2",
            (true, true) => "F3",
        }
    }
    pub fn blocks(&self) -> usize {
        1 + self.attention as usize + self.memory as usize
    }
}

#[derive(Clone, Debug)]
pub struct Model {
    pub id: String,
    pub arm: Arm,
    /// Words; END = v (output only), START = v + 1 (input only).
    pub v: usize,
    pub embed: Embeddings,
    pub address: Addressing,
    pub relevance: Relevance,
    /// Read budget of the fitted routing rule.
    pub top: usize,
    pub memory: Option<Memory>,
    pub readout: Readout,
}

fn cfg_usize(ck: &Checkpoint, k: &str) -> Result<usize> {
    ck.config(k)
        .and_then(|v| v.as_u64())
        .map(|x| x as usize)
        .ok_or(Error::Format(format!("config lacks {k}")))
}

fn bad<T>(s: String) -> Result<T> {
    Err(Error::Format(s))
}

impl Model {
    pub fn load(path: &str) -> Result<Self> {
        Self::from_checkpoint(&Checkpoint::open(path)?)
    }

    pub fn from_checkpoint(ck: &Checkpoint) -> Result<Self> {
        let d = cfg_usize(ck, "d")?;
        let dq = cfg_usize(ck, "dq")?;
        let flag = |k: &str| {
            ck.config(k)
                .and_then(|v| v.as_bool())
                .ok_or(Error::Format(format!("config lacks {k}")))
        };
        let arm = Arm {
            attention: flag("use_att")?,
            memory: flag("use_ffn")?,
        };
        let b: Vec<usize> = ck
            .config("bands")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_u64())
                    .map(|x| x as usize)
                    .collect()
            })
            .unwrap_or_default();
        if b.len() != 3 {
            return bad("config.bands must have 3 entries".into());
        }
        let ein = ck.array("ein")?;
        let v = ein.rows() - 2;
        if ein.cols() != d || ck.vocab.len() != v {
            return bad(format!(
                "ein is {:?}; d {d}, vocabulary {}",
                ein.shape,
                ck.vocab.len()
            ));
        }
        let (eq1, m, bb) = (ck.array("eq1")?, ck.array("m")?, ck.array("bb")?);
        if eq1.shape != vec![v + 2, dq + 1] || m.shape != vec![dq + 1, dq + 1] || bb.data.len() != 4
        {
            return bad("addressing arrays have the wrong shapes".into());
        }
        let memory = if arm.memory {
            let (keys, vals) = (ck.array("keys")?, ck.array("vals")?);
            let din = if arm.attention { 2 * d } else { d };
            if keys.cols() != din || vals.cols() != d || keys.rows() != vals.rows() {
                return bad("memory arrays have the wrong shapes".into());
            }
            let tau = ck.array("tau")?;
            if tau.data.len() != 1 {
                return bad(format!("tau must hold one value, not {:?}", tau.shape));
            }
            let mem = Memory::new(
                din,
                d,
                keys.data.clone(),
                vals.data.clone(),
                tau.data[0],
                cfg_usize(ck, "soft")?,
            );
            let version = match ck.config("memory_semantics") {
                None => 1, // absent: every checkpoint written before v2
                Some(v) => v.as_u64().ok_or_else(|| {
                    Error::Format(format!(
                        "config.memory_semantics is malformed ({v}); an integer version is required"
                    ))
                })?,
            };
            match version {
                1 => Some(mem),
                2 => {
                    let mem = mem.v2();
                    let positions = ck
                        .config("memory_positions")
                        .and_then(|v| v.as_u64())
                        .ok_or_else(|| {
                            Error::Format(
                                "memory v2 needs config.memory_positions (training positions assigned)"
                                    .into(),
                            )
                        })?;
                    mem.validate_v2(&ck.array("key_counts")?.data, positions as f64)
                        .map_err(|e| Error::Format(format!("memory v2 contract: {e}")))?;
                    Some(mem)
                }
                v => {
                    return bad(format!(
                        "memory semantics v{v} is not implemented by this engine (v1, v2)"
                    ))
                }
            }
        } else {
            None
        };
        let w = ck.array("w")?;
        let din = d * arm.blocks();
        if w.shape != vec![din + 1, v + 1] {
            return bad(format!(
                "readout is {:?}, expected [{}, {}]",
                w.shape,
                din + 1,
                v + 1
            ));
        }
        let model = Model {
            id: ck.id.clone(),
            arm,
            v,
            embed: Embeddings::dense(d, ein.data.clone()),
            address: Addressing {
                q1: dq + 1,
                eq1: eq1.data.clone(),
                bands: [b[0], b[1], b[2]],
            },
            relevance: Relevance {
                m: m.data.clone(),
                bb: [bb.data[0], bb.data[1], bb.data[2], bb.data[3]],
            },
            top: cfg_usize(ck, "top")?,
            memory,
            readout: Readout {
                din,
                v1: v + 1,
                w: w.data.clone(),
            },
        };
        if let Some(a) = ck.config("arm").and_then(|x| x.as_str()) {
            if a != model.arm.name() {
                return bad(format!(
                    "config.arm {a} does not match its stages ({})",
                    model.arm.name()
                ));
            }
        }
        Ok(model)
    }

    /// The same model with sparse embedding storage (identical results).
    pub fn with_sparse_embeddings(mut self) -> Self {
        self.embed = self.embed.to_sparse();
        self
    }

    pub fn d(&self) -> usize {
        self.embed.d()
    }
    pub fn v1(&self) -> usize {
        self.readout.v1
    }
    pub fn end(&self) -> usize {
        self.v
    }
    pub fn start(&self) -> usize {
        self.v + 1
    }
    /// State width D.
    pub fn width(&self) -> usize {
        self.readout.din
    }

    pub fn cur(&self, seq: &[usize]) -> Vec<usize> {
        (0..seq.len())
            .map(|t| if t == 0 { self.start() } else { seq[t - 1] })
            .collect()
    }

    /// Relevance of every earlier node at position t under `rel`.
    pub fn scores(&self, seq: &[usize], t: usize, rel: &Relevance) -> Vec<f64> {
        let cur = if t == 0 { self.start() } else { seq[t - 1] };
        self.address.scores(cur, seq, t, rel)
    }

    /// Address and route every position under a policy.
    pub fn routes(&self, seq: &[usize], policy: &Policy) -> Vec<Route> {
        if !self.arm.attention {
            return vec![Vec::new(); seq.len()];
        }
        let fitted = |t: usize| threshold_route(&self.scores(seq, t, &self.relevance), self.top);
        match policy {
            Policy::Explicit(r) => {
                assert_eq!(r.len(), seq.len(), "one route per position");
                r.clone()
            }
            Policy::Threshold => (0..seq.len()).map(fitted).collect(),
            Policy::Matched(rank) => (0..seq.len())
                .map(|t| {
                    let tpl = fitted(t);
                    if tpl.is_empty() {
                        tpl
                    } else {
                        matched_route(&tpl, &self.scores(seq, t, rank))
                    }
                })
                .collect(),
        }
    }

    fn transform(
        &self,
        mem: Option<&Memory>,
        ce: &[f64],
        r: &[f64],
    ) -> (Option<Activation>, Vec<f64>) {
        match mem {
            Some(m) => {
                let u: Vec<f64> = if self.arm.attention {
                    ce.iter().chain(r).cloned().collect()
                } else {
                    ce.to_vec()
                };
                let a = m.activate(&u);
                let f = m.output(&a);
                (Some(a), f)
            }
            None => (None, Vec::new()),
        }
    }

    fn state(&self, ce: &[f64], r: &[f64], f: &[f64]) -> Vec<f64> {
        let mut x = ce.to_vec();
        if self.arm.attention {
            x.extend_from_slice(r);
        }
        if self.arm.memory {
            x.extend_from_slice(f);
        }
        x
    }

    /// Run a sentence (token ids, END last), recording every stage.
    pub fn run(&self, seq: &[usize], policy: &Policy) -> Trace {
        let l = seq.len();
        let cur = self.cur(seq);
        let routes = self.routes(seq, policy);
        let (mut r, mut f, mut act) = (
            Vec::with_capacity(l),
            Vec::with_capacity(l),
            Vec::with_capacity(l),
        );
        let mut x = Vec::with_capacity(l * self.width());
        for t in 0..l {
            let ce = self.embed.row(cur[t]);
            let rt = read::read(&self.embed, seq, &routes[t]);
            let (a, ft) = self.transform(self.memory.as_ref(), &ce, &rt);
            x.extend(self.state(&ce, &rt, &ft));
            r.push(rt);
            f.push(ft);
            act.push(a);
        }
        let z = self.readout.logits(&x, l);
        let v1 = self.v1();
        let lse: Vec<f64> = z.chunks(v1).map(logsumexp).collect();
        let logp = (0..l).map(|t| z[t * v1 + seq[t]] - lse[t]).collect();
        Trace {
            seq: seq.to_vec(),
            cur,
            routes,
            r,
            act,
            f,
            x,
            z,
            lse,
            logp,
        }
    }

    /// Summed statistics over sentences (parallel; summed in sentence order: deterministic).
    pub fn evaluate(&self, seqs: &[Vec<usize>], policy: &Policy) -> Eval {
        let per: Vec<Eval> = seqs
            .par_iter()
            .map(|s| Eval::of(&self.run(s, policy)))
            .collect();
        let mut e = Eval::default();
        per.iter().for_each(|p| e.add(p));
        e
    }

    /// The log-probability of `seq[t]` with each alternative occupant of one slot: every
    /// earlier node not occupying another slot (the current occupant included), at the slot's
    /// weight. Returns (nodes, log-probabilities). Recomputes read, transform, decode at t.
    pub fn slot_alternatives(&self, tr: &Trace, t: usize, slot: usize) -> (Vec<usize>, Vec<f64>) {
        let route = &tr.routes[t];
        let occ = route[slot];
        let others: Vec<usize> = route
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != slot)
            .map(|(_, s)| s.node)
            .collect();
        let nodes: Vec<usize> = (0..t.saturating_sub(1))
            .filter(|j| !others.contains(j))
            .collect();
        let reads: Vec<Vec<f64>> = nodes
            .iter()
            .map(|&j| read::substitute(&self.embed, &tr.seq, &tr.r[t], occ.weight, occ.node, j))
            .collect();
        let lps = self.redecode_many(tr, t, &reads, self.memory.as_ref());
        (nodes, lps)
    }

    /// Position t's log-probability for each alternative read (and the memory given), as a
    /// change to the recorded logits: only the readout rows of r and f are multiplied, in one
    /// batched product.
    fn redecode_many(
        &self,
        tr: &Trace,
        t: usize,
        reads: &[Vec<f64>],
        mem: Option<&Memory>,
    ) -> Vec<f64> {
        let (d, dd) = (self.d(), self.width());
        let ce = &tr.x[t * dd..t * dd + d];
        let k = dd - d; // the r and f blocks
        let mut dx = Vec::with_capacity(reads.len() * k);
        for rt in reads {
            dx.extend(rt.iter().zip(&tr.r[t]).map(|(a, b)| a - b));
            if self.arm.memory {
                let (_, ft) = self.transform(mem, ce, rt);
                dx.extend(ft.iter().zip(&tr.f[t]).map(|(a, b)| a - b));
            }
        }
        let v1 = self.v1();
        self.readout
            .log_probs_delta(&tr.z[t * v1..(t + 1) * v1], &dx, reads.len(), d, tr.seq[t])
    }

    /// Apply interventions to a recorded run and recompute only what they invalidate.
    pub fn replay(&self, tr: &Trace, ivs: &[Intervention]) -> Replay {
        let l = tr.seq.len();
        let mut routes = tr.routes.clone();
        let mut from: Vec<Option<Stage>> = vec![None; l];
        let mut mem = None::<Memory>;
        let mut readout = None::<Readout>;
        let mark = |from: &mut Vec<Option<Stage>>, t: usize, s: Stage| {
            from[t] = Some(from[t].map_or(s, |o| o.min(s)))
        };
        for iv in ivs {
            match iv {
                Intervention::ReplaceSlot { pos, slot, node } => {
                    assert!(
                        *node + 1 < (*pos).max(1),
                        "node {node} is not earlier than the current node at {pos}"
                    );
                    routes[*pos][*slot].node = *node;
                    mark(&mut from, *pos, Stage::Read);
                }
                Intervention::SetSlotWeight { pos, slot, weight } => {
                    routes[*pos][*slot].weight = *weight;
                    mark(&mut from, *pos, Stage::Read);
                }
                Intervention::SetRoute { pos, route } => {
                    routes[*pos] = route.clone();
                    mark(&mut from, *pos, Stage::Read);
                }
                Intervention::MemoryValue { key, value } => {
                    mem.get_or_insert_with(|| {
                        self.memory.clone().expect("the model has no memory")
                    })
                    .set_value(*key, value);
                    for (t, a) in tr.act.iter().enumerate() {
                        if a.as_ref().is_some_and(|a| a.keys.contains(key)) {
                            mark(&mut from, t, Stage::Transform);
                        }
                    }
                }
                Intervention::MemoryKey { key, value } => {
                    mem.get_or_insert_with(|| {
                        self.memory.clone().expect("the model has no memory")
                    })
                    .set_key(*key, value);
                    (0..l).for_each(|t| mark(&mut from, t, Stage::Transform));
                }
                Intervention::DecoderColumn { class, column } => {
                    readout
                        .get_or_insert_with(|| self.readout.clone())
                        .set_column(*class, column);
                    (0..l).for_each(|t| mark(&mut from, t, Stage::Decode));
                }
            }
        }
        let mem = mem.as_ref().or(self.memory.as_ref());
        let changed_readout = readout.is_some();
        let readout = readout.as_ref().unwrap_or(&self.readout);
        let mut out = Replay {
            logp: tr.logp.clone(),
            recomputed: [0; 5],
            positions: Vec::new(),
        };
        for t in 0..l {
            let Some(s) = from[t] else { continue };
            out.positions.push(t);
            let ce = &tr.x[t * self.width()..t * self.width() + self.d()];
            let rt = if s <= Stage::Read {
                out.recomputed[Stage::Read as usize] += 1;
                read::read(&self.embed, &tr.seq, &routes[t])
            } else {
                tr.r[t].clone()
            };
            let ft = if mem.is_some() && s <= Stage::Transform {
                out.recomputed[Stage::Transform as usize] += 1;
                self.transform(mem, ce, &rt).1
            } else {
                tr.f[t].clone()
            };
            out.recomputed[Stage::Decode as usize] += 1;
            out.logp[t] = if changed_readout {
                readout.log_prob(&self.state(ce, &rt, &ft), tr.seq[t])
            } else {
                let mut dx: Vec<f64> = rt.iter().zip(&tr.r[t]).map(|(a, b)| a - b).collect();
                if self.arm.memory {
                    dx.extend(ft.iter().zip(&tr.f[t]).map(|(a, b)| a - b));
                }
                let v1 = self.v1();
                self.readout.log_probs_delta(
                    &tr.z[t * v1..(t + 1) * v1],
                    &dx,
                    1,
                    self.d(),
                    tr.seq[t],
                )[0]
            };
        }
        out
    }
}
