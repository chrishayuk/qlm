//! The copy read's arithmetic, in the contract's order.

use super::CopyParams;
use crate::evidence_read::History;
use crate::readout::pairwise_sum;
use crate::state_read::vec_mat;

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
}

impl Reading {
    /// The copy mass of a word (0 when no place is followed by it).
    pub fn mass(&self, word: u32) -> f64 {
        (self.copy.iter().find(|c| c.0 == word)).map_or(0.0, |c| c.1)
    }

    /// The place with the largest weight (the first of equals).
    pub fn best(&self) -> (usize, f64) {
        let mut b = 0;
        for i in 1..self.weights.len() {
            if self.weights[i] > self.weights[b] {
                b = i;
            }
        }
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
pub fn read(
    p: &CopyParams,
    h: &History,
    q: &[Vec<f64>],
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
    if (places.iter().chain([&t])).any(|&j| q[j].len() != p.a) {
        return Err("copy read: a place has no address row".into());
    }
    let score: Vec<f64> = (places.iter())
        .map(|&j| {
            let sq: Vec<f64> = (q[j].iter().zip(&q[t]))
                .map(|(a, b)| (a - b) * (a - b))
                .collect();
            -pairwise_sum(&sq)
        })
        .collect();
    let best = score.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut weights: Vec<f64> = score.iter().map(|c| (c - best).exp()).collect();
    let total = pairwise_sum(&weights);
    weights.iter_mut().for_each(|w| *w /= total);
    let mut copy: Vec<(u32, f64)> = Vec::new();
    for (&j, &w) in places.iter().zip(&weights) {
        let word = y[j + 1].word;
        match copy.iter_mut().find(|c| c.0 == word) {
            Some(c) => c.1 += w,
            None => copy.push((word, w)),
        }
    }
    let largest = copy.iter().map(|c| c.1).fold(f64::NEG_INFINITY, f64::max);
    let terms: Vec<f64> = (evidence.iter())
        .map(|&l| l.exp() * l.max(p.entropy_floor))
        .collect();
    let mut matched = 0.0;
    for (&j, &w) in places.iter().zip(&weights) {
        if y[j].word == y[t].word && y[j - 1].word == y[t - 1].word {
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
    }))
}

/// The output row: (1 − g) p + g d in probabilities when the gate is above the threshold, else `row` as it is.
/// `row` may be wider than the words (tokens above them get no copy mass and are scaled by 1 − g).
pub fn mix(p: &CopyParams, r: Option<&Reading>, row: &[f64]) -> Result<Vec<f64>, String> {
    let Some(r) = r.filter(|r| r.gate > p.threshold) else {
        return Ok(row.to_vec());
    };
    if row.len() < p.words {
        return Err(format!(
            "copy read: a distribution of {} for {} words",
            row.len(),
            p.words
        ));
    }
    let mut pr: Vec<f64> = row.iter().map(|l| (1.0 - r.gate) * l.exp()).collect();
    for &(w, v) in &r.copy {
        pr[w as usize] += r.gate * v;
    }
    Ok(pr.iter().map(|x| (x + p.tiny).ln()).collect())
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
