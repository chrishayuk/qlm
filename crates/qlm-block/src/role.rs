//! **Role** (optional): contextual-role blocks appended to the state, x = [e_cur; r; f; g_1; ...].
//!
//! A model holds an ordered list of role blocks (none for most checkpoints). Each block's
//! columns come from a K-vector u_t of role probabilities, projected to `dim` columns by a
//! fixed matrix P, then centred and scaled by constants of the readout's training split:
//!
//! ```text
//!   g_t = (u_t P - mu) * scl
//! ```
//!
//! where u_t (K) is, by [`RoleKind`]:
//! - `Occurrence`: the HMM forward posterior over hidden states after the current word
//!   `seq[t-1]`, given the sentence so far (the predictive state starts at pi at each sentence
//!   start; post = pred * E[:, y], normalised; next pred = post A). Zero at t = 0 (START). The
//!   HMM (pi, A, E) is EM-trained in the research layer (`q-lm/v5/hmm.py`).
//! - `Static`: the current word's row of a fixed table T (its average occurrence role over the
//!   readout's training occurrences; zero for START and unseen words).
//! - `Attended`: a fixed table T read through the position's route, the same route the
//!   attention read uses: u_t = Σ_slot weight · T[token at slot], in slot order. T is the
//!   average role *after* each token (its mean forward posterior over the readout's training
//!   occurrences; zero rows for unseen tokens and START). A START slot reads T's START row,
//!   which must be zero; an empty route gives u = 0.
//!
//! The occurrence filter runs one step per token ([`Role::push`], which is
//! [`Hmm::filter_step`]), so a session updates it incrementally and a full run uses the same
//! steps. The attended block reads the route the position's read already uses (computed once,
//! in `Session::position`). Either way the role at t depends only on `seq[..t]` (and, for
//! `Attended`, the route the policy gives).
//! Reference: `q-lm/v6/ctx10k.py` (arms H1, K2 and K4; K4 is `comp(..., avg_after)`) and
//! `q-lm/v6/gen_model.py` (H1 + K4).

use crate::hmm::Hmm;
use crate::route::{node_token, Route};
use std::borrow::Cow;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoleKind {
    Occurrence,
    Static,
    Attended,
}

impl RoleKind {
    pub fn name(&self) -> &'static str {
        match self {
            RoleKind::Occurrence => "occurrence",
            RoleKind::Static => "static",
            RoleKind::Attended => "attended",
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        match s {
            "occurrence" => Some(RoleKind::Occurrence),
            "static" => Some(RoleKind::Static),
            "attended" => Some(RoleKind::Attended),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Role {
    pub kind: RoleKind,
    /// The HMM: K hidden states over V1 emission columns (words and END). Required by
    /// `Occurrence`; also present for a `Static` block from the legacy `config.role` section
    /// (which always stores one, unused); `None` otherwise.
    pub hmm: Option<Hmm>,
    /// Projected width (the state's role columns).
    pub dim: usize,
    /// K x dim.
    pub p: Vec<f64>,
    pub mu: Vec<f64>,
    pub scl: f64,
    /// (V + 2) x K average roles by token (`Static` and `Attended`).
    pub table: Option<Vec<f64>>,
}

/// The forward filter within one sentence: the predictive state before the next token and the
/// posterior after the last token (zero before any token). Empty for kinds without a filter.
#[derive(Clone, Debug)]
pub struct RoleFilter {
    pred: Vec<f64>,
    post: Vec<f64>,
}

impl RoleFilter {
    /// The forward posterior over role states after the tokens read (zero at a sentence start;
    /// empty for kinds without a filter).
    pub fn posterior(&self) -> &[f64] {
        &self.post
    }

    /// The filter's state as one row: its prediction, then its posterior (empty for kinds without a filter).
    pub(crate) fn to_row(&self) -> Vec<f64> {
        self.pred.iter().chain(&self.post).copied().collect()
    }

    /// The filter whose state is `row` ([`RoleFilter::to_row`]).
    pub(crate) fn from_row(row: &[f64]) -> RoleFilter {
        let (pred, post) = row.split_at(row.len() / 2);
        RoleFilter {
            pred: pred.to_vec(),
            post: post.to_vec(),
        }
    }
}

impl Role {
    /// K, the number of role states (P's rows).
    pub fn states(&self) -> usize {
        self.p.len() / self.dim
    }

    /// The filter at a sentence start.
    pub fn start(&self) -> RoleFilter {
        match (&self.hmm, self.kind) {
            (Some(h), RoleKind::Occurrence) => RoleFilter {
                pred: h.pi.clone(),
                post: vec![0.0; h.k],
            },
            _ => RoleFilter {
                pred: Vec::new(),
                post: Vec::new(),
            },
        }
    }

    /// Read token `y` (a word or END). A no-op for the static and attended kinds.
    pub fn push(&self, f: &mut RoleFilter, y: usize) {
        if self.kind != RoleKind::Occurrence {
            return;
        }
        self.hmm
            .as_ref()
            .expect("an occurrence role has an HMM")
            .filter_step(&mut f.pred, &mut f.post, y);
    }

    /// Whether the filter can read token `y`: some state it predicts emits `y` (the posterior's
    /// normaliser is positive and finite). Kinds without a filter read every token.
    pub(crate) fn reads(&self, f: &RoleFilter, y: usize) -> bool {
        if self.kind != RoleKind::Occurrence {
            return true;
        }
        let h = self.hmm.as_ref().expect("an occurrence role has an HMM");
        let z: f64 = f
            .pred
            .iter()
            .enumerate()
            .map(|(s, &p)| p * h.emit(s, y))
            .sum();
        z > 0.0 && z.is_finite()
    }

    /// Whether the block's columns depend on the route (a changed route changes them).
    pub fn reads_route(&self) -> bool {
        self.kind == RoleKind::Attended
    }

    /// The role columns g at position t of `seq` (the current node is `seq[t - 1]`, or START,
    /// token `start`, at t = 0), given the filter and the position's route: `project(input)`.
    pub fn feature(
        &self,
        f: &RoleFilter,
        seq: &[usize],
        t: usize,
        start: usize,
        route: &Route,
    ) -> Vec<f64> {
        self.project(&self.input_ref(f, t, route, |pos| node_token(seq, pos, start)))
    }

    /// The block's input u at position t (K role probabilities, before projection): the
    /// filter's posterior (occurrence), the current word's table row (static), or the table read
    /// through the route (attended).
    pub fn input(
        &self,
        f: &RoleFilter,
        seq: &[usize],
        t: usize,
        start: usize,
        route: &Route,
    ) -> Vec<f64> {
        self.input_ref(f, t, route, |pos| node_token(seq, pos, start))
            .into_owned()
    }

    /// [`Role::input`], borrowed where it is stored (the per-position path copies nothing).
    pub(crate) fn input_ref<'a>(
        &'a self,
        f: &'a RoleFilter,
        t: usize,
        route: &Route,
        word: impl Fn(usize) -> usize,
    ) -> Cow<'a, [f64]> {
        let k = self.states();
        match self.kind {
            RoleKind::Occurrence => Cow::Borrowed(&f.post),
            RoleKind::Static => {
                let cur = word(crate::route::current_node(t));
                Cow::Borrowed(&self.table()[cur * k..(cur + 1) * k])
            }
            RoleKind::Attended => {
                let table = self.table();
                let mut u = vec![0.0; k];
                for s in route {
                    let y = word(s.node);
                    for (o, &ty) in u.iter_mut().zip(&table[y * k..(y + 1) * k]) {
                        *o += s.weight * ty;
                    }
                }
                Cow::Owned(u)
            }
        }
    }

    fn table(&self) -> &[f64] {
        self.table
            .as_deref()
            .expect("a static or attended role has a table")
    }

    /// (u P - mu) * scl.
    pub fn project(&self, u: &[f64]) -> Vec<f64> {
        let mut z = vec![0.0; self.dim];
        for (s, &us) in u.iter().enumerate() {
            if us == 0.0 {
                continue;
            }
            let row = &self.p[s * self.dim..(s + 1) * self.dim];
            for (o, &ps) in z.iter_mut().zip(row) {
                *o += us * ps;
            }
        }
        z.iter()
            .zip(&self.mu)
            .map(|(zi, m)| (zi - m) * self.scl)
            .collect()
    }
}
