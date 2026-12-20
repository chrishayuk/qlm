//! Execution: the one per-position code path shared by every mode and by sessions, the
//! execution modes, and evaluation.

use super::Model;
use crate::heads::FirstPassStore;
use crate::memory::{Activation, Memory};
use crate::provenance::{Eval, Execution, Mode, Provenance};
use crate::read_parts::{ReadParts, ReadSource};
use crate::role::RoleFilter;
use crate::route::{Policy, Route};
use crate::story::StoryContext;
use crate::token_graph::{Reads, Table};
use qlm_wgraph::linalg::logsumexp;
use rayon::prelude::*;

/// Rows decoded per readout product (results do not depend on it).
const DECODE_CHUNK: usize = 64;

impl Model {
    /// One position's computation, the single code path shared by every execution mode and by
    /// incremental sessions: read, transform, and the state row x_t (appended to `x`).
    /// It reads only `seq[..t]` (the current node is `seq[t - 1]`, or START at t = 0); `roles`
    /// holds the role blocks' filters advanced over the same prefix (empty without role
    /// blocks). The role columns are formed here, from the filters and the route the read
    /// uses (the attended block reads through it).
    ///
    /// `first` holds the first-pass states of positions 0..t ([`crate::heads`]); for a model
    /// with further heads or a contextual value this position's is appended to it, otherwise
    /// it is left untouched (and may stay empty).
    pub(crate) fn position(
        &self,
        seq: &[usize],
        t: usize,
        route: &Route,
        roles: &[RoleFilter],
        first: &mut Vec<Vec<f64>>,
        x: &mut Vec<f64>,
    ) -> (Vec<f64>, Option<Activation>, Vec<f64>) {
        self.position_from(Reads::Array, seq, t, route, roles, first, x, None)
    }

    /// [`Model::position`] with its reads (and further heads' routes) taken from `reads`: the
    /// token array, or the rows and nodes of a session's token graph ([`crate::token_graph`]),
    /// which must hold `seq`'s current sentence. Both give the same state bit for bit. Given
    /// `parts`, each read is also recorded there ([`crate::read_parts`]); the state is the same.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn position_from<F: FirstPassStore + ?Sized>(
        &self,
        reads: Reads<'_>,
        seq: &[usize],
        t: usize,
        route: &Route,
        roles: &[RoleFilter],
        first: &mut F,
        x: &mut Vec<f64>,
        mut parts: Option<&mut ReadParts>,
    ) -> (Vec<f64>, Option<Activation>, Vec<f64>) {
        let cur = if t == 0 { self.start() } else { seq[t - 1] };
        let ce = self.embed.row(cur);
        let mut rt = self.read_from(reads, Table::Values, seq, route);
        if let Some(p) = parts.as_deref_mut() {
            p.add(ReadSource::Primary, route, rt.clone(), rt.clone());
        }
        let g = self.role_columns(roles, seq, t, route);
        if self.second_pass() {
            debug_assert_eq!(
                first.count(),
                t,
                "first-pass states of every earlier position"
            );
            first.push_state(self.first_pass_state(reads, seq, route, &g, &rt));
            if let Some(c) = &self.context {
                let p = parts.as_deref_mut();
                c.add_recorded(ReadSource::PrimaryContext, route, &*first, &mut rt, p);
            }
            for (i, h) in self.heads.iter().enumerate() {
                let hr = self.head_route_from(reads, h, seq, t);
                let r2 = self.read_from(reads, Table::Head(i), seq, &hr);
                rt.iter_mut().zip(&r2).for_each(|(a, b)| *a += b);
                if let Some(p) = parts.as_deref_mut() {
                    p.add(ReadSource::Head(i), &hr, r2.clone(), r2);
                }
                if let Some(c) = &h.context {
                    let p = parts.as_deref_mut();
                    c.add_recorded(ReadSource::HeadContext(i), &hr, &*first, &mut rt, p);
                }
            }
        }
        let (a, ft) = self.transform(self.memory.as_ref(), &ce, &rt);
        x.extend(self.state(&ce, &rt, &ft, &g));
        if let Some(p) = parts {
            p.base = self.state(&ce, &vec![0.0; rt.len()], &ft, &g);
        }
        (rt, a, ft)
    }

    /// A position's first-pass state `[Σ a e(tok) | g]`: the embedding read through the primary
    /// route (equal to `primary` when there is no learned value table), then the role columns.
    /// The embedding read is taken from `reads` (the token array or a token graph's rows).
    pub(crate) fn first_pass_state(
        &self,
        reads: Reads<'_>,
        seq: &[usize],
        route: &Route,
        g: &[f64],
        primary: &[f64],
    ) -> Vec<f64> {
        let mut s = if self.values.is_some() {
            self.read_from(reads, Table::Embed, seq, route)
        } else {
            primary.to_vec()
        };
        s.extend_from_slice(g);
        s
    }

    /// Target log-probabilities for rows of states, decoded in fixed chunks of rows (row results
    /// do not depend on the chunking).
    pub(super) fn decode_logp(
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
        self.execute_in_story(seq, policy, mode, None)
    }

    /// As [`Model::execute`], for a sentence inside a story: `story` holds the story read's
    /// candidates ([`Model::story_context`]; `None` is a sentence on its own).
    pub fn execute_in_story(
        &self,
        seq: &[usize],
        policy: &Policy,
        mode: Mode,
        story: Option<&StoryContext>,
    ) -> Execution {
        if mode == Mode::Fast {
            let x = self.states_in_story(seq, policy, story, None);
            let (logp, _, _) = self.decode_logp(&x, seq, false);
            return Execution {
                logp,
                provenance: None,
            };
        }
        let tr = self.provenance(seq, policy, mode == Mode::Full, story);
        Execution {
            logp: tr.logp.clone(),
            provenance: Some(tr),
        }
    }

    /// The finished states of a sentence's positions (positions x D), nothing decoded: the state
    /// before each token of `seq`, which need not end in END (a prefix's states are the same).
    /// With `each`, every position's reads are recorded and handed over with its finished state.
    pub(crate) fn states_in_story(
        &self,
        seq: &[usize],
        policy: &Policy,
        story: Option<&StoryContext>,
        mut each: Option<&mut dyn FnMut(usize, &[f64], &ReadParts)>,
    ) -> Vec<f64> {
        let w = self.width();
        let mut x = Vec::with_capacity(seq.len() * w);
        let mut fs = self.role_filters();
        let mut first = Vec::new();
        for t in 0..seq.len() {
            if t > 0 {
                self.advance_roles(&mut fs, seq[t - 1]);
            }
            let route = self.route_at(seq, t, policy);
            let mut parts = each.as_ref().map(|_| ReadParts::default());
            let (rt, _, _) = self.position_from(
                Reads::Array,
                seq,
                t,
                &route,
                &fs,
                &mut first,
                &mut x,
                parts.as_mut(),
            );
            let row = &mut x[t * w..];
            let s1 = self.first_pass_of(seq, t, &route, &rt, row, &first, story);
            self.finish_recorded(row, &s1, story, parts.as_mut());
            if let (Some(f), Some(p)) = (each.as_mut(), &parts) {
                f(t, row, p);
            }
        }
        x
    }

    pub(super) fn transform(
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

    pub(super) fn state(&self, ce: &[f64], r: &[f64], f: &[f64], g: &[f64]) -> Vec<f64> {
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
        self.provenance(seq, policy, true, None)
    }

    /// As [`Model::run`], for a sentence inside a story (`story`: the story read's candidates).
    /// The recorded states `x` are the finished ones (what the readout decodes); the recorded
    /// reads `r` are the sentence's own.
    pub fn run_in_story(
        &self,
        seq: &[usize],
        policy: &Policy,
        story: Option<&StoryContext>,
    ) -> Provenance {
        self.provenance(seq, policy, true, story)
    }

    /// The first-pass state `finish_state` needs, only when there is a story read to make.
    #[allow(clippy::too_many_arguments)]
    fn first_pass_of(
        &self,
        seq: &[usize],
        t: usize,
        route: &Route,
        rt: &[f64],
        row: &[f64],
        first: &[Vec<f64>],
        story: Option<&StoryContext>,
    ) -> Vec<f64> {
        if story.is_some() && self.story_read.is_some() {
            self.first_pass_at(seq, t, route, rt, row, first)
        } else {
            Vec::new()
        }
    }

    /// The provenance of a sentence. With `logits` false (the `Inspect` mode) the per-position
    /// logits are not kept, so interventions cannot be applied to it.
    pub(super) fn provenance(
        &self,
        seq: &[usize],
        policy: &Policy,
        logits: bool,
        story: Option<&StoryContext>,
    ) -> Provenance {
        let l = seq.len();
        let cur = self.cur(seq);
        let routes = self.routes(seq, policy);
        let (mut r, mut f, mut act) = (
            Vec::with_capacity(l),
            Vec::with_capacity(l),
            Vec::with_capacity(l),
        );
        let mut x = Vec::with_capacity(l * self.width());
        let mut fs = self.role_filters();
        let mut first = Vec::new();
        for t in 0..l {
            if t > 0 {
                self.advance_roles(&mut fs, seq[t - 1]);
            }
            let (rt, a, ft) = self.position(seq, t, &routes[t], &fs, &mut first, &mut x);
            let row = &mut x[t * self.width()..];
            let s1 = self.first_pass_of(seq, t, &routes[t], &rt, row, &first, story);
            self.finish_state(row, &s1, story);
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
                Eval::of(&self.provenance(s, policy, false, None))
            })
            .collect();
        let mut e = Eval::default();
        per.iter().for_each(|p| e.add(p));
        e
    }
}
