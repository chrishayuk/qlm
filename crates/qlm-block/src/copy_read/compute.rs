//! The copy read's arithmetic, in the contract's order.

use super::CopyParams;
use crate::cycle::selection::{Empty, Opens, ReadProposal, Scale, Selection};
use crate::evidence_read::History;
use crate::state_read::vec_mat;
use qlm_wgraph::linalg::pairwise_sum;

/// What one read found (None from [`read`] when no place may be copied from).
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

/// The read at the position after `h`'s last use. `q[j]` is the address row of place j (unused for j = 0);
/// `evidence` is the evidence distribution's log-probabilities; `running` the running evidences, one per rate.
/// `words[i]` identifies use i's word, as the caller tells words apart (a session: by lexical form); `None`: it is
/// unresolved.
pub fn read<R: AsRef<[f64]>, W: PartialEq>(
    p: &CopyParams,
    h: &History,
    words: &[Option<W>],
    q: &[R],
    evidence: &[f64],
    running: &[f64],
) -> Result<Option<Reading>, String> {
    let (y, n) = (&h.uses, h.uses.len());
    if q.len() != n || evidence.len() != p.words || running.len() != p.rates.len() {
        return Err(format!(
            "copy read: {} address rows for {n} words, an evidence row of {} for {}, {} running evidences for {}",
            q.len(),
            evidence.len(),
            p.words,
            running.len(),
            p.rates.len()
        ));
    }
    if n < 3 {
        return Ok(None);
    }
    let t = n - 1;
    let places: Vec<usize> = (1..t)
        .filter(|&j| y[j + 1].word != p.unknown && p.sources.contains(&y[j + 1].origin))
        .collect();
    if places.is_empty() {
        return Ok(None);
    }
    if (places.iter().chain([&t])).any(|&j| q[j].as_ref().len() != p.a) {
        return Err("copy read: a place has no address row".into());
    }
    let mut work = Vec::new();
    let score = places
        .iter()
        .map(|&j| {
            qlm_wgraph::policies::Kernel::NegSquaredDistance
                .score(q[t].as_ref(), q[j].as_ref(), &mut work)
                .map_err(|e| format!("{e:?}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if words.len() != n {
        return Err("copy read: one identity per word".into());
    }
    let matches = Matches::for_places(
        &places,
        t,
        |j| qlm_wgraph::occurrence::Span::resolved(words, j + 1, 2).is_some_and(|s| s.forms == 2),
        |i| words[i].is_none(),
    );
    from_scores(p, h, matches, places, score, evidence, running)
}

pub(super) struct Matches {
    pairs: Vec<bool>,
    unresolved: Vec<usize>,
}

impl Matches {
    pub(super) fn for_places(
        places: &[usize],
        t: usize,
        pair: impl Fn(usize) -> bool,
        missing: impl Fn(usize) -> bool,
    ) -> Self {
        let compared: std::collections::BTreeSet<usize> = places
            .iter()
            .chain([&t])
            .flat_map(|&j| [j - 1, j])
            .collect();
        Self {
            pairs: places.iter().copied().map(pair).collect(),
            unresolved: compared.into_iter().filter(|&i| missing(i)).collect(),
        }
    }
}

/// The two entry points (graph operator and row parity fixture) share every
/// operation after addressing, in the original position order.
pub(super) fn from_scores(
    p: &CopyParams,
    h: &History,
    matches: Matches,
    places: Vec<usize>,
    score: Vec<f64>,
    evidence: &[f64],
    running: &[f64],
) -> Result<Option<Reading>, String> {
    if evidence.len() != p.words || running.len() != p.rates.len() {
        return Err("copy read: incorrect evidence or running row width".into());
    }
    if places.is_empty() {
        return Ok(None);
    }
    let y = &h.uses;
    let best = score.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let weights = crate::cycle::selection::Reduction::PairwiseProbability
        .apply(score, [], None)
        .ok_or("copy read: invalid address scores")?;
    // the copy mass per word, words in order of their first place; `at` indexes it (the sums are taken in place
    // order, as before)
    let mut copy: Vec<(u32, f64)> = Vec::new();
    let mut at: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
    for (&j, &w) in places.iter().zip(&weights) {
        let word = y[j + 1].word;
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
    for (same, &w) in matches.pairs.into_iter().zip(&weights) {
        if same {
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
    Ok(Some(Reading {
        places,
        weights,
        copy,
        features,
        gate: 1.0 / (1.0 + (-logit).exp()),
        unresolved: matches.unresolved,
    }))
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
