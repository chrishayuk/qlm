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
    /// The position read shared by batch, generation and graph inspection.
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
    ///
    /// # Panics
    /// Invalid input or graph refusal. Use [`Model::try_execute`] for checked execution.
    pub fn execute(&self, seq: &[usize], policy: &Policy, mode: Mode) -> Execution {
        self.execute_in_story(seq, policy, mode, None)
    }

    /// As [`Model::execute`], for a sentence inside a story: `story` holds the story read's
    /// candidates ([`Model::story_context`]; `None` is a sentence on its own).
    ///
    /// # Panics
    /// Invalid input or graph refusal. Use [`Model::try_execute_in_story`] for checked execution.
    pub fn execute_in_story(
        &self,
        seq: &[usize],
        policy: &Policy,
        mode: Mode,
        story: Option<&StoryContext>,
    ) -> Execution {
        self.try_execute_in_story(seq, policy, mode, story)
            .expect("invalid batch execution")
    }

    /// Check untrusted routes before scoring or returning any rows.
    pub fn try_execute(
        &self,
        seq: &[usize],
        policy: &Policy,
        mode: Mode,
    ) -> Result<Execution, String> {
        self.try_execute_in_story(seq, policy, mode, None)
    }

    /// Checked sentence execution with an optional story context.
    pub fn try_execute_in_story(
        &self,
        seq: &[usize],
        policy: &Policy,
        mode: Mode,
        story: Option<&StoryContext>,
    ) -> Result<Execution, String> {
        let mut routes = Vec::new();
        let mut r = Vec::new();
        let mut f = Vec::new();
        let mut act = Vec::new();
        let mut x = Vec::with_capacity(seq.len() * self.width());
        self.walk_prefix(seq, seq.len(), policy, false, |_, s, route| {
            let p = s.finished_position(route, story, self.second_pass(), None);
            x.extend(p.x);
            if mode != Mode::Fast {
                routes.push(route.clone());
                r.push(p.read);
                f.push(p.output);
                act.push(p.activation);
            }
            Ok(Some(p.first))
        })?;
        let (logp, lse, z) = self.decode_logp(&x, seq, mode == Mode::Full);
        let provenance = (mode != Mode::Fast).then(|| Provenance {
            seq: seq.to_vec(),
            cur: self.cur(seq),
            routes,
            r,
            act,
            f,
            x,
            z,
            lse,
            logp: logp.clone(),
        });
        Ok(Execution { logp, provenance })
    }

    /// Stream the same positions with their constituent reads, without decoding.
    pub(crate) fn states_in_story(
        &self,
        seq: &[usize],
        policy: &Policy,
        story: Option<&StoryContext>,
        each: &mut dyn FnMut(usize, &[f64], &ReadParts),
    ) -> Result<(), String> {
        self.walk_prefix(seq, seq.len(), policy, false, |t, s, route| {
            let mut parts = ReadParts::default();
            let p = s.finished_position(route, story, self.second_pass(), Some(&mut parts));
            each(t, &p.x, &parts);
            Ok(Some(p.first))
        })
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

    /// Full provenance with recoverable route and graph errors.
    pub fn try_run(&self, seq: &[usize], policy: &Policy) -> Result<Provenance, String> {
        Ok(self
            .try_execute(seq, policy, Mode::Full)?
            .provenance
            .expect("Full mode records provenance"))
    }

    /// Run a sentence (token ids, END last), recording every stage (the `Full` mode).
    ///
    /// # Panics
    /// Invalid input or graph refusal. Use [`Model::try_run`] for checked execution.
    pub fn run(&self, seq: &[usize], policy: &Policy) -> Provenance {
        self.try_run(seq, policy)
            .expect("invalid sentence or policy")
    }

    /// As [`Model::run`], for a sentence inside a story (`story`: the story read's candidates).
    /// The recorded states `x` are the finished ones (what the readout decodes); the recorded
    /// reads `r` are the sentence's own.
    ///
    /// # Panics
    /// Invalid input or graph refusal. Use [`Model::try_execute_in_story`] for checked execution.
    pub fn run_in_story(
        &self,
        seq: &[usize],
        policy: &Policy,
        story: Option<&StoryContext>,
    ) -> Provenance {
        self.execute_in_story(seq, policy, Mode::Full, story)
            .provenance
            .expect("Full mode records provenance")
    }

    /// Summed statistics over sentences (parallel; summed in sentence order: deterministic).
    ///
    /// # Panics
    /// Invalid input or graph refusal. Use [`Model::try_evaluate`] for checked execution.
    pub fn evaluate(&self, seqs: &[Vec<usize>], policy: &Policy) -> Eval {
        self.try_evaluate(seqs, policy).expect("invalid evaluation")
    }

    /// Validate the complete batch before dispatching any sentence.
    pub fn try_evaluate(&self, seqs: &[Vec<usize>], policy: &Policy) -> Result<Eval, String> {
        for s in seqs {
            policy.validate_positions(s.len())?;
            if s.iter().any(|&tok| tok > self.v) {
                return Err("token out of range".into());
            }
        }
        let per = seqs
            .par_iter()
            .map(|s| {
                let result = self.try_execute(s, policy, Mode::Inspect)?;
                Ok(Eval::of(
                    &result.provenance.expect("Inspect records provenance"),
                ))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let mut e = Eval::default();
        per.iter().for_each(|p| e.add(p));
        Ok(e)
    }
}
