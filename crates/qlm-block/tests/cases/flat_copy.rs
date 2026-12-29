//! Row oracle for the frozen copy contract, outside the engine.
//! No graph traversal, selection, position cache or model loading.
use qlm_block::copy_read::{CopyParams, Reading};
use qlm_block::evidence_read::History;
use qlm_block::maths::pairwise_sum;
/// exp(x − max) over its pairwise total: the reference's own shares, not the engine's reduction.
fn shares(scores: &[f64]) -> Option<Vec<f64>> {
    let m = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if scores.iter().any(|x| x.is_nan()) || !m.is_finite() {
        return None;
    }
    let e: Vec<f64> = scores.iter().map(|x| (x - m).exp()).collect();
    let total = pairwise_sum(&e);
    Some(e.into_iter().map(|w| w / total).collect())
}
pub(super) fn matched_forms<W: PartialEq>(
    words: &[Option<W>],
    at: usize,
    depth: usize,
) -> Option<usize> {
    let prefix = words.get(..at)?;
    words.get(at)?;
    Some(
        prefix
            .iter()
            .rev()
            .zip(words.iter().rev())
            .take(depth)
            .take_while(|(x, y)| x.is_some() && x == y)
            .count(),
    )
}
/// The read at the position after `h`'s last use. `q[j]` is the address row of place j (unused for j = 0);
/// `evidence` is the evidence distribution's log-probabilities; `running` the running evidences, one per rate.
/// `words[i]` identifies use i's word, as the caller tells words apart (a session: by lexical form); `None`: it is
/// unresolved.
pub(super) fn read<R: AsRef<[f64]>, W: PartialEq>(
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

    let score = places
        .iter()
        .map(|&j| {
            -pairwise_sum(
                &q[t]
                    .as_ref()
                    .iter()
                    .zip(q[j].as_ref())
                    .map(|(x, y)| (x - y) * (x - y))
                    .collect::<Vec<_>>(),
            )
        })
        .collect::<Vec<_>>();
    if words.len() != n {
        return Err("copy read: one identity per word".into());
    }

    let compared = places
        .iter()
        .chain([&t])
        .flat_map(|&j| [j - 1, j])
        .collect::<std::collections::BTreeSet<_>>();
    let unresolved = compared
        .into_iter()
        .filter(|&i| words[i].is_none())
        .collect();
    let pairs = places
        .iter()
        .map(|&j| matched_forms(words, j + 1, 2) == Some(2));
    let best = score.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let weights = shares(&score).ok_or("copy read: invalid address scores")?;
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
    for (same, &w) in pairs.zip(&weights) {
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
        unresolved,
    }))
}
