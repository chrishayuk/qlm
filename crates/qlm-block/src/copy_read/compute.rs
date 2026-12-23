//! The copy read's arithmetic, in the contract's order.

use super::CopyParams;
use crate::cycle::selection::{Empty, Opens, ReadProposal, Scale, Selection};
use crate::state_read::vec_mat;
use qlm_wgraph::linalg::pairwise_sum;
use qlm_wgraph::{occurrence::Runs, Graph};

/// What one read found (None from [`super::CopyRead::reading`] when no place may be copied from).
#[derive(Clone, Debug, PartialEq)]
pub struct Reading {
    /// The candidate places j, ascending.
    pub places: Vec<usize>,
    /// One weight per place.
    pub weights: Vec<f64>,
    /// The copy distribution: (word, mass), in order of first appearance among the followers.
    pub copy: Vec<(u32, f64)>,
    /// Before standardising.
    pub features: Vec<f64>,
    pub gate: f64,
    /// The words, by position and ascending, whose identity the match with the last two words needed and which have
    /// none. They match nothing: there is no other comparison to fall back to.
    pub unresolved: Vec<usize>,
}

impl Reading {
    /// The copy mass of a word (0 when no place is followed by it).
    pub fn mass(&self, word: u32) -> f64 {
        (self.copy.iter().find(|c| c.0 == word)).map_or(0.0, |c| c.1)
    }

    /// The place with the largest weight (the first of equals).
    pub fn best(&self) -> (usize, f64) {
        let b = crate::cycle::Selection::ranked(0..self.weights.len(), 1, |&i| self.weights[i])
            .pop()
            .expect("a copy reading has at least one place");
        (self.places[b], self.weights[b])
    }
}

/// z = (state − mean) · projection.
pub fn project(p: &CopyParams, state: &[f64]) -> Result<Vec<f64>, String> {
    if state.len() != p.state {
        return Err(format!(
            "a state of {} columns for a copy read over {}",
            state.len(),
            p.state
        ));
    }
    let c: Vec<f64> = state.iter().zip(&p.mean).map(|(s, m)| s - m).collect();
    Ok(vec_mat(&c, &p.projection, p.k))
}

/// q = [z, z_before] · L.
pub fn address(p: &CopyParams, z: &[f64], z_before: &[f64]) -> Result<Vec<f64>, String> {
    if z.len() != p.k || z_before.len() != p.k {
        return Err("copy read: an address needs two projections of k columns".into());
    }
    let both: Vec<f64> = z.iter().chain(z_before).copied().collect();
    Ok(vec_mat(&both, &p.address, p.a))
}

/// Each place addresses its actual follower on the same occurrence path.
/// The caller validates the token ids and provenance before scoring.
pub(super) fn from_scores(
    p: &CopyParams,
    g: &Graph,
    runs: &Runs<'_>,
    places: Vec<usize>,
    score: Vec<f64>,
    evidence: &[f64],
    running: &[f64],
) -> Result<Reading, String> {
    if evidence.len() != p.words || running.len() != p.rates.len() {
        return Err("copy read: incorrect evidence or running row width".into());
    }
    let nodes = runs.sources();
    let t = nodes.len() - 1;
    let compared: std::collections::BTreeSet<_> = places
        .iter()
        .chain([&t])
        .flat_map(|&j| [j - 1, j])
        .collect();
    let unresolved = compared
        .into_iter()
        .filter(|&i| nodes[i].form.is_none())
        .collect();
    let best = score.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let weights = crate::cycle::selection::Reduction::PairwiseProbability
        .apply(score, [], None)
        .ok_or("copy read: invalid address scores")?;
    // the copy mass per word, words in order of their first place; `at` indexes it (the sums are taken in place
    // order, as before)
    let mut copy: Vec<(u32, f64)> = Vec::new();
    let mut at: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
    for (&j, &w) in places.iter().zip(&weights) {
        let word = g
            .token(nodes[j + 1].token)
            .and_then(|x| u32::try_from(x).ok())
            .ok_or("a Token node without a word id")?;
        match at.get(&word) {
            Some(&i) => copy[i].1 += w,
            None => {
                at.insert(word, copy.len());
                copy.push((word, w));
            }
        }
    }
    let largest = copy.iter().map(|c| c.1).fold(f64::NEG_INFINITY, f64::max);
    let terms: Vec<f64> = (evidence.iter())
        .map(|&l| l.exp() * l.max(p.entropy_floor))
        .collect();
    let mut matched = 0.0;
    for (&j, &w) in places.iter().zip(&weights) {
        if runs.at(j + 1).expect("follower on the same path").1.forms == 2 {
            matched += w;
        }
    }
    let mut features = vec![best, largest.ln(), -pairwise_sum(&terms), matched];
    features.extend_from_slice(running);
    let mut logit = 0.0;
    for (i, f) in features.iter().enumerate() {
        logit += (f - p.feature_mean[i]) / p.feature_scale[i] * p.gate[i + 1];
    }
    let logit = (p.gate[0] + logit).clamp(-p.logit_clip, p.logit_clip);
    Ok(Reading {
        places,
        weights,
        copy,
        features,
        gate: 1.0 / (1.0 + (-logit).exp()),
        unresolved,
    })
}

/// The output row: (1 − g) p + g d in probabilities when the gate is above the threshold, else `row` as it is.
/// `row` may be wider than the words (tokens above them get no copy mass and are scaled by 1 − g).
pub fn mix(p: &CopyParams, r: Option<&Reading>, row: &[f64]) -> Result<Vec<f64>, String> {
    let sel = selection(p);
    let proposed = r.map(proposal).transpose().map_err(|e| e.to_string())?;
    let Some(r) = proposed.filter(|r| sel.applies(r)) else {
        return Ok(row.to_vec());
    };
    if row.len() < p.words {
        return Err(format!(
            "copy read: a distribution of {} for {} words",
            row.len(),
            p.words
        ));
    }
    sel.apply(row, Some(&r)).map_err(|e| e.to_string())
}

/// The copy read's selection: its gate opens above the section's threshold, `tiny` is added to every probability
/// before its logarithm, and an open read with no copy mass still scales the row.
pub fn selection(p: &CopyParams) -> Selection {
    Selection {
        opens: Opens::Above(p.threshold),
        floor: crate::mix::Floor::Add(p.tiny),
        empty: Empty::Scale,
    }
}

/// What the read proposes: its gate, and the copy mass per word (a gate that is not finite is refused).
pub(crate) fn proposal(r: &Reading) -> Result<ReadProposal, crate::cycle::SelectionError> {
    copy_proposal(r.gate, r.copy.iter().copied())
}

/// Shared projection after addressing. Keep occurrence terms in supplied order.
/// Summing equal symbols before gate scaling changes floating-point results.
pub(crate) fn copy_proposal(
    gate: f64,
    terms: impl Iterator<Item = (u32, f64)>,
) -> Result<ReadProposal, crate::cycle::SelectionError> {
    ReadProposal::new(
        gate,
        terms.map(|(word, mass)| (word as usize, mass)).collect(),
        Scale::Gate,
    )
}

/// The running evidences after `word` is known, given the read made before it and the evidence distribution it
/// used. With no reading (no place could be copied from) they do not move.
pub fn settle(
    p: &CopyParams,
    r: Option<&Reading>,
    word: u32,
    evidence: &[f64],
    running: &[f64],
) -> Result<Vec<f64>, String> {
    let Some(r) = r else {
        return Ok(running.to_vec());
    };
    let Some(&l) = evidence.get(word as usize) else {
        return Err(format!(
            "copy read: word {word} is outside the evidence distribution"
        ));
    };
    let delta = ((r.mass(word) + p.copy_floor).ln() - l).clamp(-p.delta_clip, p.delta_clip);
    Ok((running.iter().zip(&p.rates))
        .map(|(e, rate)| rate * e + delta)
        .collect())
}
