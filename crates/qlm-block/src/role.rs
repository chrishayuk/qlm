//! **Role** (optional): a contextual-role block appended to the state, x = [e_cur; r; f; g].
//!
//! The role of the current node comes from a discrete HMM over tokens (pi, A, E; EM-trained in
//! the research layer, `q-lm/v5/hmm.py`), projected to `dim` columns by a fixed matrix P, then
//! centred and scaled by constants of the readout's training split:
//!
//! ```text
//!   g_t = (u_t P - mu) * scl
//! ```
//!
//! where u_t (K) is, by [`RoleKind`]:
//! - `Occurrence`: the HMM forward posterior over hidden states after the current word
//!   `seq[t-1]`, given the sentence so far (the predictive state starts at pi at each sentence
//!   start; post = pred * E[:, y], normalised; next pred = post A). Zero at t = 0 (START).
//! - `Static`: the current word's row of a fixed table (its average occurrence role over the
//!   readout's training occurrences; zero for START and unseen words).
//!
//! The filter runs one step per token ([`Role::push`]), so a session updates it incrementally
//! and a full run uses the same steps: the role at t depends only on `seq[..t]`.
//! Reference: `q-lm/v6/ctx10k.py` (arms H1 and K2).

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoleKind {
    Occurrence,
    Static,
}

impl RoleKind {
    pub fn name(&self) -> &'static str {
        match self {
            RoleKind::Occurrence => "occurrence",
            RoleKind::Static => "static",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Role {
    pub kind: RoleKind,
    /// Hidden states K.
    pub k: usize,
    /// Emission columns (words and END).
    pub v1: usize,
    /// Projected width (the state's role columns).
    pub dim: usize,
    pub pi: Vec<f64>,
    /// K x K, row from-state.
    pub a: Vec<f64>,
    /// K x V1.
    pub e: Vec<f64>,
    /// K x dim.
    pub p: Vec<f64>,
    pub mu: Vec<f64>,
    pub scl: f64,
    /// (V + 2) x K average roles by current node (`Static` only).
    pub table: Option<Vec<f64>>,
}

/// The forward filter within one sentence: the predictive state before the next token and the
/// posterior after the last token (zero before any token).
#[derive(Clone, Debug)]
pub struct RoleFilter {
    pred: Vec<f64>,
    post: Vec<f64>,
}

impl Role {
    /// The filter at a sentence start.
    pub fn start(&self) -> RoleFilter {
        RoleFilter {
            pred: self.pi.clone(),
            post: vec![0.0; self.k],
        }
    }

    /// Read token `y` (a word or END). A no-op for the static kind.
    pub fn push(&self, f: &mut RoleFilter, y: usize) {
        if self.kind == RoleKind::Static {
            return;
        }
        let k = self.k;
        let mut z = 0.0;
        for s in 0..k {
            let v = f.pred[s] * self.e[s * self.v1 + y];
            f.post[s] = v;
            z += v;
        }
        f.post.iter_mut().for_each(|x| *x /= z);
        f.pred.iter_mut().for_each(|x| *x = 0.0);
        for i in 0..k {
            let pi = f.post[i];
            let row = &self.a[i * k..(i + 1) * k];
            for (o, &aij) in f.pred.iter_mut().zip(row) {
                *o += pi * aij;
            }
        }
    }

    /// The role columns g for the current node `cur` (START at t = 0) given the filter.
    pub fn feature(&self, f: &RoleFilter, cur: usize) -> Vec<f64> {
        let u: &[f64] = match self.kind {
            RoleKind::Occurrence => &f.post,
            RoleKind::Static => {
                let t = self.table.as_ref().expect("a static role has a table");
                &t[cur * self.k..(cur + 1) * self.k]
            }
        };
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
