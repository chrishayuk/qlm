//! **Mix.** Composition of two next-token distributions over the same outcomes: a base model's
//! log-probabilities and another source's probabilities (e.g. the exact-context memory).
//!
//! Two compositions, each a pure function of its inputs:
//! - **log-linear (geometric):** log q = k_base · log p_base + w · log max(p_other, floor) - log Z.
//!   With k_base = 1 - w it is the weighted geometric mean; with k_base = 1 a product of experts.
//!   The base's contextual ratios survive where the other source is flat.
//! - **linear:** q = (1 - λ) p_base + λ p_other, in the log domain (log-add-exp), with the other
//!   source floored the same way. λ may depend on the context through a [`Gate`].
//!
//! - **linear in probability:** q = (1 - λ) p_base + Σ additions, summed in probability and then logged, with an
//!   explicit floor ([`linear_in_probability`]). The slot read, the copy read and the value read use it; its
//!   numbers differ from the log-domain form in the last bits, which is why both are kept: each is what its
//!   checkpoints were qualified with.
//!
//! [`Gate`] is a context-dependent weight λ = σ(bias + Σ_i c_i x_i) on caller-supplied features
//! x (e.g. log(1 + count) of a context's evidence in the memory).
//!
//! Reference: `q-lm-arch/v6/ngram.py` (`_MixSession.next_log_probs`: the "loglin" branch and the
//! gated linear branch).

use crate::cycle::selection::{ReadProposal, Reduction, Scale, Selection};
use qlm_wgraph::Graph;

/// Which of the token ids `0..n` are on `g`'s Token nodes (every pushed token, of any origin, the opening and END
/// included): the document's seen set, which mask terms ([`MaskTerm`]) and filtered readout terms
/// ([`crate::readout::rows::Target::UnseenInStory`]) both read; with the first Token node holding an id outside
/// `0..n`, if any (a mask term refuses it; a readout filter leaves it out, as it is no outcome of the readout).
pub fn seen_tokens(g: &Graph, n: usize) -> (Vec<bool>, Option<Option<qlm_wgraph::basics::Token>>) {
    let mut seen = vec![false; n];
    let mut outside = None;
    for &node in g.token_nodes() {
        let t = g.token(node);
        match t
            .and_then(|t| usize::try_from(t).ok())
            .and_then(|t| seen.get_mut(t))
        {
            Some(s) => *s = true,
            None => {
                outside.get_or_insert(t);
            }
        }
    }
    (seen, outside)
}

fn check(base: &[f64], other: &[f64], floor: f64) -> Result<(), String> {
    if base.len() != other.len() {
        return Err(format!(
            "distributions over {} and {} outcomes",
            base.len(),
            other.len()
        ));
    }
    if base.is_empty() {
        return Err("empty distributions".into());
    }
    if !(floor > 0.0 && floor.is_finite()) {
        return Err(format!("floor {floor} must be finite and > 0"));
    }
    Ok(())
}

/// log q = k_base · base + w · log max(other, floor), normalised (log-probabilities).
pub fn log_linear(
    base_lp: &[f64],
    other_p: &[f64],
    k_base: f64,
    w: f64,
    floor: f64,
) -> Result<Vec<f64>, String> {
    log_linear_recorded(base_lp, other_p, k_base, w, floor, |_, _| {})
}

pub(crate) fn log_linear_recorded(
    base_lp: &[f64],
    other_p: &[f64],
    k_base: f64,
    w: f64,
    floor: f64,
    record: impl FnMut(f64, f64),
) -> Result<Vec<f64>, String> {
    check(base_lp, other_p, floor)?;
    if !(k_base.is_finite() && w.is_finite()) {
        return Err(format!("weights ({k_base}, {w}) must be finite"));
    }
    let terms = other_p
        .iter()
        .enumerate()
        .map(|(i, p)| (i, log_term(*p, floor)));
    let proposal = ReadProposal::ordered(w, terms, Scale::Gate).map_err(|e| e.to_string())?;
    Selection::FULL
        .scores(
            base_lp.to_vec(),
            k_base,
            proposal,
            Reduction::LogScore,
            record,
        )
        .ok_or_else(|| "the log-linear mixture has no mass".into())
}

/// log q = log((1 - lam) exp(base) + lam max(other, floor)), elementwise (log-probabilities;
/// normalised when both inputs are).
pub fn linear(base_lp: &[f64], other_p: &[f64], lam: f64, floor: f64) -> Result<Vec<f64>, String> {
    check(base_lp, other_p, floor)?;
    if !(0.0..=1.0).contains(&lam) {
        return Err(format!("mixture weight {lam} outside [0, 1]"));
    }
    let a0 = (-lam).ln_1p();
    let b0 = lam.ln();
    // Flooring only the second distribution can increase total mass.
    // Preserve it here, just as the checkpoint's linear rule specifies.
    let mut row: Vec<_> = base_lp.iter().map(|&l| a0 + l).collect();
    let terms = other_p
        .iter()
        .enumerate()
        .map(|(i, &p)| (i, b0 + p.max(floor).ln()));
    Reduction::LogMass
        .accumulate(&mut row, terms, |_, _| {})
        .expect("checked row lengths");
    Ok(row)
}

/// log(e^a + e^b), as numpy's logaddexp.
pub fn log_add_exp(a: f64, b: f64) -> f64 {
    if a == b {
        return a + std::f64::consts::LN_2;
    }
    let m = a.max(b);
    if m == f64::NEG_INFINITY {
        return m;
    }
    m + (-(a - b).abs()).exp().ln_1p()
}

/// A context-dependent mixture weight λ = σ(bias + Σ_i coef_i · x_i).
#[derive(Clone, Debug, PartialEq)]
pub struct Gate {
    pub bias: f64,
    pub coef: Vec<f64>,
}

impl Gate {
    /// λ for features x (as many as coefficients).
    pub fn weight(&self, x: &[f64]) -> Result<f64, String> {
        if x.len() != self.coef.len() {
            return Err(format!(
                "{} features for {} coefficients",
                x.len(),
                self.coef.len()
            ));
        }
        let z = self.bias + self.coef.iter().zip(x).map(|(c, v)| c * v).sum::<f64>();
        if !z.is_finite() {
            return Err(format!("gate logit {z} is not finite"));
        }
        Ok(1.0 / (1.0 + (-z).exp()))
    }
}

/// A feature of the exact memory's evidence for a [`Gate`] (from
/// [`crate::ExactMemory::evidence`] at one context length).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateFeature {
    /// log(1 + total count) of the context of this length.
    LogTotal(usize),
    /// log(1 + number of distinct next tokens) of the context of this length.
    LogTypes(usize),
}

impl GateFeature {
    /// Its name: "log_total:L" or "log_types:L".
    pub fn name(&self) -> String {
        match self {
            GateFeature::LogTotal(l) => format!("log_total:{l}"),
            GateFeature::LogTypes(l) => format!("log_types:{l}"),
        }
    }

    /// The feature of a name ([`GateFeature::name`]).
    pub fn parse(s: &str) -> Result<GateFeature, String> {
        let len = |l: &str| {
            l.parse::<usize>()
                .map_err(|_| format!("gate feature {s:?}: length {l:?}"))
        };
        match s.split_once(':') {
            Some(("log_total", l)) => Ok(GateFeature::LogTotal(len(l)?)),
            Some(("log_types", l)) => Ok(GateFeature::LogTypes(len(l)?)),
            _ => Err(format!("gate feature {s:?}: log_total:L or log_types:L")),
        }
    }

    /// The feature's value from a history's evidence (0 for a length without evidence).
    pub fn value(&self, evidence: &[crate::ContextEvidence]) -> f64 {
        let (len, f): (usize, fn(&crate::ContextEvidence) -> f64) = match *self {
            GateFeature::LogTotal(l) => (l, |e| e.total as f64),
            GateFeature::LogTypes(l) => (l, |e| e.types as f64),
        };
        evidence
            .iter()
            .find(|e| e.length == len)
            .map(f)
            .unwrap_or(0.0)
            .ln_1p()
    }
}

/// How a model's distribution and the exact memory's compose.
#[derive(Clone, Debug, PartialEq)]
pub enum ExactMix {
    /// [`log_linear`] with these weights and floor.
    LogLinear { k_base: f64, w: f64, floor: f64 },
    /// [`linear`] with λ from a [`Gate`] over the memory's evidence features.
    Linear {
        floor: f64,
        gate: Gate,
        features: Vec<GateFeature>,
    },
}

impl ExactMix {
    pub fn check(&self) -> Result<(), String> {
        match self {
            ExactMix::LogLinear { k_base, w, floor } => {
                if !(k_base.is_finite() && w.is_finite()) {
                    return Err(format!("weights ({k_base}, {w}) must be finite"));
                }
                if !(*floor > 0.0 && floor.is_finite()) {
                    return Err(format!("floor {floor} must be finite and > 0"));
                }
            }
            ExactMix::Linear {
                floor,
                gate,
                features,
            } => {
                if !(*floor > 0.0 && floor.is_finite()) {
                    return Err(format!("floor {floor} must be finite and > 0"));
                }
                if gate.coef.len() != features.len() {
                    return Err(format!(
                        "{} gate coefficients for {} features",
                        gate.coef.len(),
                        features.len()
                    ));
                }
                if !gate.bias.is_finite() || gate.coef.iter().any(|c| !c.is_finite()) {
                    return Err("gate coefficients must be finite".into());
                }
            }
        }
        Ok(())
    }

    /// The composition of `base_lp` with the memory's distribution `other_p` after `history`.
    pub fn apply(
        &self,
        base_lp: &[f64],
        other_p: &[f64],
        memory: &crate::ExactMemory,
        history: &[u32],
    ) -> Result<Vec<f64>, String> {
        match self {
            ExactMix::LogLinear { k_base, w, floor } => {
                log_linear(base_lp, other_p, *k_base, *w, *floor)
            }
            ExactMix::Linear {
                floor,
                gate,
                features,
            } => {
                let ev = memory.evidence(history);
                let x: Vec<f64> = features.iter().map(|f| f.value(&ev)).collect();
                linear(base_lp, other_p, gate.weight(&x)?, *floor)
            }
        }
    }
}

/// A log-linear evidence term on a data mask, split by whether the token was already seen in
/// the document: lp + g_unseen · [mask ∧ ¬seen] + g_seen · [mask ∧ seen], normalised. With
/// `after_end`, the term is off until that token has been seen (e.g. the first sentence end).
///
/// Reference: `q-lm-arch/v6/entcons.py` (`_ES.next_log_probs`: the mask is the research's name
/// mask, an entity heuristic; here it is data). The composed session's stage is
/// [`crate::compose::MaskEvidence`], over this term.
#[derive(Clone, Debug, PartialEq)]
pub struct MaskTerm {
    pub mask: Vec<bool>,
    pub g_unseen: f64,
    pub g_seen: f64,
    pub after_end: Option<u32>,
}

impl MaskTerm {
    pub fn check(&self) -> Result<(), String> {
        if self.mask.is_empty() {
            return Err("an empty mask".into());
        }
        if !(self.g_unseen.is_finite() && self.g_seen.is_finite()) {
            return Err("mask term weights must be finite".into());
        }
        if self
            .after_end
            .is_some_and(|e| e as usize >= self.mask.len())
        {
            return Err("the activating token is outside the mask's vocabulary".into());
        }
        Ok(())
    }

    pub(crate) fn active(&self, seen: &[bool]) -> bool {
        self.after_end.is_none_or(|e| seen[e as usize])
    }

    /// The term applied to `lp` given the tokens seen so far (`seen[t]`; as long as the mask).
    pub fn apply(&self, lp: &[f64], seen: &[bool]) -> Result<Vec<f64>, String> {
        if lp.len() != self.mask.len() || seen.len() != self.mask.len() {
            return Err(format!(
                "lp, mask and seen cover {}, {} and {} tokens",
                lp.len(),
                self.mask.len(),
                seen.len()
            ));
        }
        let terms = self
            .mask
            .iter()
            .zip(seen)
            .enumerate()
            .filter_map(|(i, (&active, &known))| {
                active.then_some((i, if known { self.g_seen } else { self.g_unseen }))
            });
        let gate = f64::from(u8::from(self.active(seen)));
        let proposal =
            ReadProposal::ordered(gate, terms, Scale::Gate).map_err(|e| e.to_string())?;
        // An open all-false mask still normalises the parent.
        Selection {
            empty: crate::cycle::selection::Empty::Scale,
            ..Selection::POSITIVE
        }
        .scores(lp.to_vec(), 1., proposal, Reduction::LogScore, |_, _| {})
        .ok_or_else(|| "the mask term left no mass".into())
    }
}

/// How [`linear_in_probability`] keeps a probability away from zero before taking its logarithm.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Floor {
    /// None: `ln(p)` (a zero gives minus infinity).
    None,
    /// `ln(max(p, f))`.
    Max(f64),
    /// `ln(p + t)`.
    Add(f64),
}

/// log q with q_i = (1 - λ) exp(base_lp_i), then each addition `(i, x)` added to q_i in the order given, then the
/// floor. The caller computes each addition (its arithmetic is part of the model: λ q / s and λ (q / s) differ in
/// the last bit). Panics if an addition's index is outside `base_lp`.
pub fn linear_in_probability(
    base_lp: &[f64],
    lam: f64,
    additions: impl IntoIterator<Item = (usize, f64)>,
    floor: Floor,
) -> Vec<f64> {
    let base = base_lp.iter().map(|&l| (1.0 - lam) * l.exp()).collect();
    Reduction::Mass(floor)
        .apply(base, additions, None)
        .expect("probability additions do not renormalise")
}

pub(crate) fn log_term(probability: f64, floor: f64) -> f64 {
    probability.max(floor).ln()
}
