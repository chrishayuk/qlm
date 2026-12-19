//! **Static word embeddings from corpus statistics**: positive pointwise mutual information (PPMI) over positional
//! contexts, factorised by a truncated SVD. This is the engine's port of q-lm `v6/embed.py` (QLM-EMBED-001 stage E1,
//! commit 6873f16, sha256 3f01ce64…ac5fc), the procedure B2Y's embedding was built with. It is statistical estimation
//! and factorisation only (principles: permitted mechanisms), and needs no base model.
//!
//! **Contexts.** Each sentence is padded with two `START` before and two `END` after (`END = V`, `START = V + 1`). For
//! each position `t` of the sentence and each offset `o` in [`PpmiSpec::offsets`] (in order, index `oi`), the word at
//! `t` co-occurs with context `oi · (V + 2) + token[t + o]`, so offsets stay separate and word order counts. A
//! sentence's words must be ids below `V`.
//!
//! **PPMI**, with context smoothing `alpha`: `pmi = ln(count / total / (p_w · p_c))`, `p_w` a word's share of all
//! co-occurrences and `p_c` its context's count to the power `alpha`, normalised to sum to one (summed in numpy's
//! pairwise order, [`pairwise_sum`]). Only `pmi > 0` is kept. These are the reference's operations in its order.
//!
//! **Embedding.** `E = (U · S) / √max(S, SINGULAR_FLOOR)`, which is `U · √S`, from [`truncated_svd`] with the caller's
//! declared budget. The reference used scikit-learn's randomized solver, whose bits are not reproduced: parity with
//! it is a subspace parity, declared and tested in the Python suite. Every result is deterministic in its inputs and
//! budget.

use qlm_wgraph::factorise::{truncated_svd, Csr, FactoriseError, SvdBudget, MAX_VALUES};
use qlm_wgraph::linalg::{pairwise_sum, Matrix};

/// The reference's floor under a singular value before its square root is divided by.
pub const SINGULAR_FLOOR: f64 = 1e-12;

/// The contexts and smoothing of a PPMI matrix.
#[derive(Clone, Debug, PartialEq)]
pub struct PpmiSpec {
    /// Context offsets, each in `-2..=2` and not 0 (the padding is two tokens on each side), without repeats.
    pub offsets: Vec<i64>,
    /// Context-distribution smoothing exponent, in (0, 1].
    pub alpha: f64,
}

/// Why an embedding fit refused.
#[derive(Clone, Debug, PartialEq)]
pub enum EmbedError {
    /// A vocabulary of 0 words.
    EmptyVocabulary,
    /// No co-occurrence at all (no sentence with a word).
    EmptyCorpus,
    /// Sentence `sentence` has word id `id`, not below the vocabulary size.
    WordOutOfRange { sentence: usize, id: usize },
    /// An offset of 0, beyond the padding, or repeated.
    Offset(i64),
    /// No offsets.
    NoOffsets,
    /// `alpha` outside (0, 1].
    Alpha(f64),
    /// The factorisation refused.
    Factorise(FactoriseError),
    /// A size computed from the vocabulary does not fit in a `usize` (named).
    Overflow(&'static str),
}

impl std::fmt::Display for EmbedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EmbedError::EmptyVocabulary => write!(f, "a vocabulary of 0 words"),
            EmbedError::Overflow(what) => write!(f, "{what} overflows"),
            EmbedError::EmptyCorpus => write!(f, "a corpus without a word"),
            EmbedError::WordOutOfRange { sentence, id } => {
                write!(
                    f,
                    "sentence {sentence} has word id {id}, outside the vocabulary"
                )
            }
            EmbedError::Offset(o) => {
                write!(f, "context offset {o}: not 0, within ±{PAD}, no repeat")
            }
            EmbedError::NoOffsets => write!(f, "no context offsets"),
            EmbedError::Alpha(a) => write!(f, "smoothing exponent {a} is not in (0, 1]"),
            EmbedError::Factorise(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for EmbedError {}

impl From<FactoriseError> for EmbedError {
    fn from(e: FactoriseError) -> EmbedError {
        EmbedError::Factorise(e)
    }
}

/// The padding on each side of a sentence (so offsets reach at most this far).
const PAD: i64 = 2;

impl PpmiSpec {
    fn check(&self) -> Result<(), EmbedError> {
        if self.offsets.is_empty() {
            return Err(EmbedError::NoOffsets);
        }
        for (i, &o) in self.offsets.iter().enumerate() {
            // unsigned_abs: i64::MIN has no i64 magnitude
            if o == 0 || o.unsigned_abs() > PAD.unsigned_abs() || self.offsets[..i].contains(&o) {
                return Err(EmbedError::Offset(o));
            }
        }
        if !(self.alpha > 0.0 && self.alpha <= 1.0) {
            return Err(EmbedError::Alpha(self.alpha));
        }
        Ok(())
    }
}

/// The PPMI matrix of `sentences` over a vocabulary of `v` words: `v × offsets · (v + 2)`, rows in word order and each
/// row's contexts in increasing order (see the module documentation).
pub fn ppmi(sentences: &[Vec<usize>], v: usize, spec: &PpmiSpec) -> Result<Csr, EmbedError> {
    spec.check()?;
    if v == 0 {
        return Err(EmbedError::EmptyVocabulary);
    }
    let width = (v.checked_add(2)).ok_or(EmbedError::Overflow("vocabulary + 2"))?;
    let (end, start) = (v, v + 1);
    let cols = (spec.offsets.len().checked_mul(width))
        .ok_or(EmbedError::Overflow("offsets x (vocabulary + 2)"))?;
    // the dense tables below are v + 1 and cols long: each must be a length one allocation can hold
    if v >= MAX_VALUES {
        return Err(EmbedError::Overflow("vocabulary + 1 values"));
    }
    if cols > MAX_VALUES {
        return Err(EmbedError::Overflow("offsets x (vocabulary + 2) values"));
    }
    // co-occurrence pairs, then counted by sorting: (word, context)
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for (si, s) in sentences.iter().enumerate() {
        if let Some(&id) = s.iter().find(|&&w| w >= v) {
            return Err(EmbedError::WordOutOfRange { sentence: si, id });
        }
        let padded: Vec<usize> = [start, start]
            .into_iter()
            .chain(s.iter().copied())
            .chain([end, end])
            .collect();
        for (oi, &o) in spec.offsets.iter().enumerate() {
            for t in 0..s.len() {
                let at = PAD as usize + t;
                let c = padded[(at as i64 + o) as usize];
                pairs.push((padded[at], oi * width + c));
            }
        }
    }
    if pairs.is_empty() {
        return Err(EmbedError::EmptyCorpus);
    }
    pairs.sort_unstable();
    let (mut rows, mut ctx, mut count) = (Vec::new(), Vec::new(), Vec::<f64>::new());
    for &(w, c) in &pairs {
        match (rows.last(), ctx.last()) {
            (Some(&lw), Some(&lc)) if lw == w && lc == c => {
                *count.last_mut().expect("a count") += 1.0
            }
            _ => {
                rows.push(w);
                ctx.push(c);
                count.push(1.0);
            }
        }
    }
    // integer counts: every sum below is exact, so its order does not matter
    let total: f64 = count.iter().sum();
    let (mut row_sum, mut col_sum) = (vec![0.0; v], vec![0.0; cols]);
    for ((&w, &c), &n) in rows.iter().zip(&ctx).zip(&count) {
        row_sum[w] += n;
        col_sum[c] += n;
    }
    let pw: Vec<f64> = row_sum.iter().map(|x| x / total).collect();
    let mut pc: Vec<f64> = col_sum.iter().map(|x| x.powf(spec.alpha)).collect();
    let z = pairwise_sum(&pc);
    pc.iter_mut().for_each(|x| *x /= z);
    let (mut indptr, mut indices, mut data) = (vec![0usize; v + 1], Vec::new(), Vec::new());
    for ((&w, &c), &n) in rows.iter().zip(&ctx).zip(&count) {
        let pmi = (n / total / (pw[w] * pc[c])).ln();
        if pmi > 0.0 {
            indices.push(c);
            data.push(pmi);
            indptr[w + 1] += 1;
        }
    }
    for r in 0..v {
        indptr[r + 1] += indptr[r];
    }
    Ok(Csr::new(v, cols, indptr, indices, data)?)
}

/// The `v × dims` embedding `U · √S` of a PPMI matrix (see the module documentation).
pub fn embedding(ppmi: &Csr, dims: usize, budget: &SvdBudget) -> Result<Matrix, EmbedError> {
    let svd = truncated_svd(ppmi, dims, budget)?;
    let mut e = Vec::with_capacity(ppmi.rows() * dims);
    for r in 0..ppmi.rows() {
        for (c, &s) in svd.s.iter().enumerate() {
            e.push(svd.u[r * dims + c] * s / s.max(SINGULAR_FLOOR).sqrt());
        }
    }
    Matrix::new(ppmi.rows(), dims, e).map_err(|_| EmbedError::Factorise(FactoriseError::NotFinite))
}

#[cfg(test)]
#[path = "embed_tests.rs"]
mod tests;
