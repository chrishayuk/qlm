//! **The block:** the stages composed. The model holds one value per stage of the
//! architecture and runs them in order; it adds no computation of its own beyond assembling
//! the state x = [e_cur; r; f; g] (the arm's blocks, and the optional role block g).

use crate::address::{Addressing, Relevance};
use crate::attention::{slots, AttentionConfig, Detail};
use crate::embed::Embeddings;
use crate::hmm::Hmm;
use crate::memory::{Activation, Memory};
use crate::provenance::{Counterfactual, Eval, Execution, Intervention, Mode, Provenance, Stage};
use crate::read;
use crate::readout::{logsumexp, Readout};
use crate::role::{Role, RoleFilter, RoleKind};
use crate::route::{matched_route, Policy, Route, START_NODE};

/// Rows decoded per readout product (results do not depend on it).
const DECODE_CHUNK: usize = 64;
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
    /// The value table: what a read returns for each token. `None` means the embedding itself
    /// (every model so far). Replaceable independently of addressing, routing and memory.
    pub values: Option<Embeddings>,
    pub address: Addressing,
    pub relevance: Relevance,
    /// Read budget of the fitted routing rule (the checkpoint's `top`).
    pub top: usize,
    /// How a position's read is formed: candidates, selection, weighting
    /// ([`AttentionConfig`]). From the checkpoint's `attention` section, or the fitted rule.
    pub attention: AttentionConfig,
    pub memory: Option<Memory>,
    /// The optional role block ([`Role`]): the checkpoint's `role` section. `None` for every
    /// checkpoint without one (their states and results are unchanged).
    pub role: Option<Role>,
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
        let role = Self::role_from(ck, v)?;
        let w = ck.array("w")?;
        let din = d * arm.blocks() + role.as_ref().map_or(0, |r| r.dim);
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
            values: None,
            address: Addressing {
                q1: dq + 1,
                eq1: eq1.data.clone(),
                bands: [b[0], b[1], b[2]],
            },
            relevance: Relevance {
                m: m.data.clone(),
                bb: [bb.data[0], bb.data[1], bb.data[2], bb.data[3]],
                qb: match ck.array("qb") {
                    Ok(a) if a.shape == vec![4, dq + 1] => Some(a.data.clone()),
                    Ok(a) => return bad(format!("qb must be 4 x {}, not {:?}", dq + 1, a.shape)),
                    Err(_) => None,
                },
            },
            top: cfg_usize(ck, "top")?,
            attention: match ck.config("attention") {
                None => AttentionConfig::legacy(cfg_usize(ck, "top")?),
                Some(v) => AttentionConfig::from_json(v).map_err(Error::Format)?,
            },
            memory,
            role,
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

    /// The optional role block: `config.role` {kind, dim, states} with arrays role_pi (K),
    /// role_a (K x K), role_e (K x V1), role_p (K x dim), role_mu (dim), role_scl (1), and for
    /// the static kind role_table (V + 2 x K). Role arrays without the section are refused.
    fn role_from(ck: &Checkpoint, v: usize) -> Result<Option<Role>> {
        let Some(cfg) = ck.config("role") else {
            if ck.arrays.keys().any(|k| k.starts_with("role_")) {
                return bad("role arrays without config.role".into());
            }
            return Ok(None);
        };
        let kind = match cfg.get("kind").and_then(|x| x.as_str()) {
            Some("occurrence") => RoleKind::Occurrence,
            Some("static") => RoleKind::Static,
            k => return bad(format!("config.role.kind {k:?}: occurrence or static")),
        };
        let num = |key: &str| {
            cfg.get(key)
                .and_then(|x| x.as_u64())
                .map(|x| x as usize)
                .ok_or(Error::Format(format!("config.role lacks {key}")))
        };
        let (dim, k) = (num("dim")?, num("states")?);
        let arr = |name: &str, shape: Vec<usize>| -> Result<Vec<f64>> {
            let a = ck.array(name)?;
            if a.shape != shape {
                return bad(format!("{name} is {:?}, expected {shape:?}", a.shape));
            }
            if a.data.iter().any(|x| !x.is_finite()) {
                return bad(format!("{name} is not finite"));
            }
            Ok(a.data.clone())
        };
        let scl = arr("role_scl", vec![1])?[0];
        Ok(Some(Role {
            kind,
            hmm: Hmm::new(
                k,
                v + 1,
                arr("role_pi", vec![k])?,
                arr("role_a", vec![k, k])?,
                arr("role_e", vec![k, v + 1])?,
            ),
            dim,
            p: arr("role_p", vec![k, dim])?,
            mu: arr("role_mu", vec![dim])?,
            scl,
            table: match kind {
                RoleKind::Static => Some(arr("role_table", vec![v + 2, k])?),
                RoleKind::Occurrence => None,
            },
        }))
    }

    /// The role columns at positions 0..n of `seq` (n <= seq.len() + 1): the filter reads
    /// `seq[t - 1]` before position t, from a sentence start. Empty rows without a role block.
    pub fn role_features(&self, seq: &[usize], n: usize) -> Vec<Vec<f64>> {
        let Some(role) = &self.role else {
            return vec![Vec::new(); n];
        };
        let mut f = role.start();
        (0..n)
            .map(|t| {
                if t > 0 {
                    role.push(&mut f, seq[t - 1]);
                }
                role.feature(&f, if t == 0 { self.start() } else { seq[t - 1] })
            })
            .collect()
    }

    /// A role filter at a sentence start (sessions), if the model has a role block.
    pub(crate) fn role_filter(&self) -> Option<RoleFilter> {
        self.role.as_ref().map(Role::start)
    }

    /// Width of the role columns (0 without a role block).
    pub fn role_width(&self) -> usize {
        self.role.as_ref().map_or(0, |r| r.dim)
    }

    /// The same model with sparse embedding storage (identical results).
    pub fn with_sparse_embeddings(mut self) -> Self {
        self.embed = self.embed.to_sparse();
        self
    }

    /// The table reads take their vectors from.
    pub fn value_table(&self) -> &Embeddings {
        self.values.as_ref().unwrap_or(&self.embed)
    }

    /// The same model with another value table (same rows and width as the embedding).
    pub fn with_values(mut self, values: Embeddings) -> Self {
        assert_eq!(
            (values.rows(), values.d()),
            (self.embed.rows(), self.embed.d()),
            "a value table has the embedding's shape"
        );
        self.values = Some(values);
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

    /// Every read candidate at position t with its relevance under the fitted addressing, as
    /// (node, score): earlier words j < t - 1 (within the window, if any), then the current
    /// node (self) and START when the attention configuration includes them.
    pub fn candidates_at(&self, seq: &[usize], t: usize) -> Vec<(usize, f64)> {
        let c = self.attention.candidates;
        let mut out: Vec<(usize, f64)> = self
            .scores(seq, t, &self.relevance)
            .into_iter()
            .enumerate()
            .collect();
        if let Some(w) = c.window {
            // candidates j < t - 1 are at distance t - 1 - j >= 1; keep distances 1..=w
            let lo = t.saturating_sub(1).saturating_sub(w);
            out.retain(|&(j, _)| j >= lo);
        }
        if t >= 1 {
            let cur = seq[t - 1];
            if c.self_node {
                out.push((t - 1, self.address.score(cur, cur, 0, &self.relevance)));
            }
            if c.start {
                out.push((
                    START_NODE,
                    self.address.score(cur, self.start(), t, &self.relevance),
                ));
            }
        }
        out
    }

    /// The fitted policy's route at position t under the attention configuration.
    pub fn attention_route(&self, seq: &[usize], t: usize) -> Route {
        self.attention_at(seq, t).route
    }

    /// Position t's attention in full, for inspection: every candidate's score, the route, mass,
    /// entropy and effective reads (the same computation as the route itself).
    pub fn attention_at(&self, seq: &[usize], t: usize) -> Detail {
        if !self.arm.attention {
            return Detail::new(Vec::new(), Vec::new());
        }
        let cand = self.candidates_at(seq, t);
        let scores: Vec<f64> = cand.iter().map(|&(_, s)| s).collect();
        let route = slots(self.attention.weigh(&scores), |i| cand[i].0);
        Detail::new(cand, route)
    }

    /// The route at one position (it depends only on `seq[..t]`). `Explicit` policies hold
    /// their routes; use [`Model::routes`] for them.
    pub fn route_at(&self, seq: &[usize], t: usize, policy: &Policy) -> Route {
        if !self.arm.attention {
            return Vec::new();
        }
        let fitted = || self.attention_route(seq, t);
        match policy {
            Policy::Explicit(r) => r[t].clone(),
            Policy::Threshold => fitted(),
            Policy::Matched(rank) => {
                let tpl = fitted();
                if tpl.is_empty() {
                    tpl
                } else {
                    matched_route(&tpl, &self.scores(seq, t, rank))
                }
            }
        }
    }

    /// Address and route every position under a policy.
    pub fn routes(&self, seq: &[usize], policy: &Policy) -> Vec<Route> {
        if let Policy::Explicit(r) = policy {
            assert_eq!(r.len(), seq.len(), "one route per position");
        }
        (0..seq.len())
            .map(|t| self.route_at(seq, t, policy))
            .collect()
    }

    /// One position's computation, the single code path shared by every execution mode and by
    /// incremental sessions: read, transform, and the state row x_t (appended to `x`).
    /// It reads only `seq[..t]` (the current node is `seq[t - 1]`, or START at t = 0); `g` is
    /// the position's role columns (empty without a role block), from the same prefix.
    pub(crate) fn position(
        &self,
        seq: &[usize],
        t: usize,
        route: &Route,
        g: &[f64],
        x: &mut Vec<f64>,
    ) -> (Vec<f64>, Option<Activation>, Vec<f64>) {
        let cur = if t == 0 { self.start() } else { seq[t - 1] };
        let ce = self.embed.row(cur);
        let rt = read::read(self.value_table(), seq, route);
        let (a, ft) = self.transform(self.memory.as_ref(), &ce, &rt);
        x.extend(self.state(&ce, &rt, &ft, g));
        (rt, a, ft)
    }

    /// Target log-probabilities for rows of states, decoded in fixed chunks of rows (row results
    /// do not depend on the chunking).
    fn decode_logp(
        &self,
        x: &[f64],
        seq: &[usize],
        keep_logits: bool,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let (l, dd, v1) = (seq.len(), self.width(), self.v1());
        let mut logp = Vec::with_capacity(l);
        let mut lse = Vec::with_capacity(l);
        let mut zall = if keep_logits {
            Vec::with_capacity(l * v1)
        } else {
            Vec::new()
        };
        for a in (0..l).step_by(DECODE_CHUNK) {
            let b = (a + DECODE_CHUNK).min(l);
            let z = self.readout.logits(&x[a * dd..b * dd], b - a);
            for (i, row) in z.chunks(v1).enumerate() {
                let s = logsumexp(row);
                lse.push(s);
                logp.push(row[seq[a + i]] - s);
            }
            if keep_logits {
                zall.extend_from_slice(&z);
            }
        }
        (logp, lse, zall)
    }

    /// Execute a sentence in a mode. Every mode computes identical predictions.
    pub fn execute(&self, seq: &[usize], policy: &Policy, mode: Mode) -> Execution {
        if mode == Mode::Fast {
            let mut x = Vec::with_capacity(seq.len() * self.width());
            let g = self.role_features(seq, seq.len());
            for t in 0..seq.len() {
                let route = self.route_at(seq, t, policy);
                self.position(seq, t, &route, &g[t], &mut x);
            }
            let (logp, _, _) = self.decode_logp(&x, seq, false);
            return Execution {
                logp,
                provenance: None,
            };
        }
        let tr = self.provenance(seq, policy, mode == Mode::Full);
        Execution {
            logp: tr.logp.clone(),
            provenance: Some(tr),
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

    fn state(&self, ce: &[f64], r: &[f64], f: &[f64], g: &[f64]) -> Vec<f64> {
        let mut x = ce.to_vec();
        if self.arm.attention {
            x.extend_from_slice(r);
        }
        if self.arm.memory {
            x.extend_from_slice(f);
        }
        x.extend_from_slice(g);
        x
    }

    /// Run a sentence (token ids, END last), recording every stage (the `Full` mode).
    pub fn run(&self, seq: &[usize], policy: &Policy) -> Provenance {
        self.provenance(seq, policy, true)
    }

    /// The provenance of a sentence. With `logits` false (the `Inspect` mode) the per-position
    /// logits are not kept, so interventions cannot be applied to it.
    fn provenance(&self, seq: &[usize], policy: &Policy, logits: bool) -> Provenance {
        let l = seq.len();
        let cur = self.cur(seq);
        let routes = self.routes(seq, policy);
        let (mut r, mut f, mut act) = (
            Vec::with_capacity(l),
            Vec::with_capacity(l),
            Vec::with_capacity(l),
        );
        let mut x = Vec::with_capacity(l * self.width());
        let g = self.role_features(seq, l);
        for t in 0..l {
            let (rt, a, ft) = self.position(seq, t, &routes[t], &g[t], &mut x);
            r.push(rt);
            f.push(ft);
            act.push(a);
        }
        let (logp, lse, z) = self.decode_logp(&x, seq, logits);
        Provenance {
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
            .map(|s| {
                // routes are needed for the route statistics; logits are not kept
                Eval::of(&self.provenance(s, policy, false))
            })
            .collect();
        let mut e = Eval::default();
        per.iter().for_each(|p| e.add(p));
        e
    }

    /// The log-probability of `seq[t]` with each alternative occupant of one slot: every
    /// earlier node not occupying another slot (the current occupant included), at the slot's
    /// weight. Returns (nodes, log-probabilities). Recomputes read, transform, decode at t.
    pub fn slot_alternatives(
        &self,
        tr: &Provenance,
        t: usize,
        slot: usize,
    ) -> (Vec<usize>, Vec<f64>) {
        assert!(
            tr.intervenable(),
            "slot alternatives need a Full-mode provenance (with logits)"
        );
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
            .map(|&j| {
                read::substitute(
                    self.value_table(),
                    &tr.seq,
                    &tr.r[t],
                    occ.weight,
                    occ.node,
                    j,
                )
            })
            .collect();
        let lps = self.redecode_many(tr, t, &reads, self.memory.as_ref());
        (nodes, lps)
    }

    /// Position t's log-probability for each alternative read (and the memory given), as a
    /// change to the recorded logits: only the readout rows of r and f are multiplied, in one
    /// batched product.
    fn redecode_many(
        &self,
        tr: &Provenance,
        t: usize,
        reads: &[Vec<f64>],
        mem: Option<&Memory>,
    ) -> Vec<f64> {
        let (d, dd) = (self.d(), self.width());
        let ce = &tr.x[t * dd..t * dd + d];
        let k = dd - d; // the r and f blocks, and the role block (unchanged by a read)
        let mut dx = Vec::with_capacity(reads.len() * k);
        for rt in reads {
            dx.extend(rt.iter().zip(&tr.r[t]).map(|(a, b)| a - b));
            if self.arm.memory {
                let (_, ft) = self.transform(mem, ce, rt);
                dx.extend(ft.iter().zip(&tr.f[t]).map(|(a, b)| a - b));
            }
            dx.extend(std::iter::repeat_n(0.0, self.role_width()));
        }
        let v1 = self.v1();
        self.readout
            .log_probs_delta(&tr.z[t * v1..(t + 1) * v1], &dx, reads.len(), d, tr.seq[t])
    }

    /// Apply interventions to a recorded run and recompute only what they invalidate.
    pub fn intervene(&self, tr: &Provenance, ivs: &[Intervention]) -> Counterfactual {
        assert!(
            tr.intervenable(),
            "intervention needs a Full-mode provenance (with logits)"
        );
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
        let mut out = Counterfactual {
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
                read::read(self.value_table(), &tr.seq, &routes[t])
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
            // the role columns depend only on the tokens: no intervention changes them
            let dd = self.width();
            let g = &tr.x[(t + 1) * dd - self.role_width()..(t + 1) * dd];
            out.logp[t] = if changed_readout {
                readout.log_prob(&self.state(ce, &rt, &ft, g), tr.seq[t])
            } else {
                let mut dx: Vec<f64> = rt.iter().zip(&tr.r[t]).map(|(a, b)| a - b).collect();
                if self.arm.memory {
                    dx.extend(ft.iter().zip(&tr.f[t]).map(|(a, b)| a - b));
                }
                dx.extend(std::iter::repeat_n(0.0, self.role_width()));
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
