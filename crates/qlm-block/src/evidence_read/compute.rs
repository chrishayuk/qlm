//! The read's arithmetic, in the contract's order.

use super::{EvidenceParams, History};
use crate::cycle::selection::{Empty, Opens, ReadProposal, Reduction, Scale, Selection};
use crate::select::Decay;
use crate::state_read::vec_mat;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::linalg::pairwise_sum;
use qlm_wgraph::Graph;

/// Σ a[i]·b[i], left to right.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0;
    for (x, y) in a.iter().zip(b) {
        s += x * y;
    }
    s
}

/// `v[w] += dot(row w of vectors, t)` for every word: the same left-to-right sum per word as [`dot`], taken for
/// eight words at a time (eight independent sums, so the values are bit for bit those of one word at a time).
fn add_products(v: &mut [f64], vectors: &[f64], d: usize, t: &[f64], mut record: impl FnMut(f64)) {
    let mut rows = vectors.chunks_exact(d);
    let (eights, rest) = v.as_chunks_mut::<8>();
    for o in eights {
        let r: [&[f64]; 8] = std::array::from_fn(|_| rows.next().expect("a vector per word"));
        let mut s = [0.0f64; 8];
        for (k, &x) in t.iter().enumerate() {
            for j in 0..8 {
                s[j] += r[j][k] * x;
            }
        }
        for j in 0..8 {
            record(s[j]);
            o[j] += s[j];
        }
    }
    for o in rest {
        let x = dot(rows.next().expect("a vector per word"), t);
        record(x);
        *o += x;
    }
}

/// The state vector of a position: the read's [`crate::state_read::StateSpec`] over the position node's rows.
pub fn state(p: &EvidenceParams, g: &Graph, position: NodeId) -> Result<Vec<f64>, String> {
    let out = p.state.read(g, position)?;
    if out.len() != p.state_width() {
        return Err(format!(
            "the state has {} columns, the evidence read expects {}",
            out.len(),
            p.state_width()
        ));
    }
    Ok(out)
}

/// The evidence over the words at the position after `h`'s last use, given the position's state.
/// Refused if a use inside the window has an origin the read has no weights for.
pub fn evidence(p: &EvidenceParams, h: &History, state: &[f64]) -> Result<Vec<f64>, String> {
    evidence_recorded(p, h, state, |_, _, _| {}, |_| {})
}

pub(crate) fn evidence_recorded(
    p: &EvidenceParams,
    h: &History,
    state: &[f64],
    mut record: impl FnMut(usize, &str, f64),
    record_topic: impl FnMut(f64),
) -> Result<Vec<f64>, String> {
    if state.len() != p.state_width() {
        return Err(format!(
            "a state of {} columns for an evidence read over {}",
            state.len(),
            p.state_width()
        ));
    }
    let (d, y, n) = (p.d, &h.uses, h.uses.len());
    let e = |w: u32| &p.vectors[w as usize * d..(w as usize + 1) * d];
    let mut v = p.bias.clone();
    if n == 0 {
        return Ok(v);
    }
    if let Some(u) = y.iter().find(|u| u.word as usize >= p.words) {
        return Err(format!(
            "word {} is outside the evidence read's {}",
            u.word, p.words
        ));
    }
    let st: Vec<f64> = (state.iter().zip(&p.state_scale))
        .map(|(s, c)| s / c)
        .collect();
    let lo = n.saturating_sub(p.window);
    let bucket = |u: &super::Use| {
        let dist = (h.sentences - u.sentence) as i64;
        p.edges.iter().filter(|&&x| x < dist).count()
    };
    let trust = |u: &super::Use| {
        p.trust_of(u.origin).ok_or_else(|| {
            format!(
                "the evidence read has no weights for origin '{}'",
                u.origin.name()
            )
        })
    };

    // (a) recency: once per distinct word, at its latest use inside the window (not the sentence end)
    let gate = vec_mat(&st, &p.gate, p.buckets());
    let by_word = vec_mat(&st, &p.state_word, d);
    let mut taken = std::collections::HashSet::new();
    let mut latest: Vec<usize> = (lo..n).rev().filter(|&i| taken.insert(y[i].word)).collect();
    latest.reverse();
    for i in latest {
        let u = &y[i];
        if u.word == p.end {
            continue;
        }
        let (b, t, ln) = (bucket(u), trust(u)?, (u.count as f64).ln());
        let prod: Vec<f64> = (p.rec_word[b * d..(b + 1) * d].iter().zip(e(u.word)))
            .map(|(a, x)| a * x)
            .collect();
        let q = p.rec[b]
            + pairwise_sum(&prod)
            + p.word_free[u.word as usize]
            + p.count[b] * ln
            + gate[b]
            + dot(e(u.word), &by_word);
        let amount = q * (1.0 + t.recency[b]) + t.count[b] * ln;
        record(i, "recency", amount);
        v[u.word as usize] += amount;
    }

    // (b) match and context: every use inside the window after the first word, by what preceded it
    let now1 = y[n - 1].word;
    let one = dot(e(now1), &p.match1_word);
    let ctx = vec_mat(e(now1), &p.context, d);
    for i in lo.max(1)..n {
        let u = &y[i];
        let (b, t, pre) = (bucket(u), trust(u)?, y[i - 1].word);
        let m1 = pre == now1;
        let m2 = m1 && i >= 2 && n >= 2 && y[i - 2].word == y[n - 2].word;
        let a = (1.0 + t.match1[b]) * if m1 { p.match1[b] + one } else { 0.0 }
            + (1.0 + t.match2[b]) * if m2 { p.match2[b] } else { 0.0 }
            + (1.0 + t.context[b]) * dot(e(pre), &ctx);
        if u.word != p.end {
            record(i, "context", a);
            v[u.word as usize] += a;
        }
    }
    if lo == 0 {
        // the first word has no predecessor: no evidence, but its origin is still one the read must accept
        trust(&y[0])?;
    }

    // (c) topic: decayed sums of the last words' vectors, newest first (no origin weighting)
    let m = n - lo;
    let mut sums = Vec::with_capacity(p.fades.len() * d);
    for &fade in &p.fades {
        let k: Vec<f64> = (0..m)
            .map(|i| Decay::PerStep(fade).weight(i as u64))
            .collect();
        let mut t = vec![0.0; d];
        for (i, w) in k.iter().enumerate() {
            for (o, x) in t.iter_mut().zip(e(y[n - 1 - i].word)) {
                *o += w * x;
            }
        }
        let total = pairwise_sum(&k).max(1.0);
        sums.extend(t.into_iter().map(|x| x / total));
    }
    for (s, c) in sums.iter_mut().zip(&p.topic_scale) {
        *s /= c;
    }
    let topic = vec_mat(&sums, &p.topic, d);
    add_products(&mut v, &p.vectors, d, &topic, record_topic);
    Ok(v)
}

/// The distribution after the read: `lp` (raised to the floor) times 1 + scale, plus the evidence on the words
/// (cleared for the configured words), normalised. `lp` may be wider than the words: the rest get no evidence.
pub fn mix(p: &EvidenceParams, lp: &[f64], mut evidence: Vec<f64>) -> Result<Vec<f64>, String> {
    if lp.len() < p.words || evidence.len() != p.words {
        return Err(format!(
            "an evidence read over {} words on a distribution of {}",
            p.words,
            lp.len()
        ));
    }
    for &c in &p.cleared {
        evidence[c as usize] = 0.0;
    }
    let proposal = ReadProposal::ordered(1., evidence.into_iter().enumerate(), Scale::Gate)
        .map_err(|e| e.to_string())?;
    Selection {
        floor: p
            .floor
            .map_or(crate::mix::Floor::None, crate::mix::Floor::Max),
        ..Opens::Always.selection(Empty::Scale)
    }
    .apply_ordered(
        lp.to_vec(),
        1. + p.scale,
        proposal,
        Reduction::RunningLogScore,
        |_, _, _| {},
    )
    .ok_or_else(|| "the evidence read's distribution has no finite normaliser".into())
}

#[cfg(test)]
mod tests {
    use super::{add_products, dot};

    /// The eight-word kernel gives every word's product bit for bit as one word at a time, for word counts that
    /// are and are not a multiple of eight, values of mixed sign and scale.
    #[test]
    fn the_eight_word_products_are_bit_identical_to_one_word_at_a_time() {
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ((x >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 10f64.powi((x % 7) as i32 - 3)
        };
        for (words, d) in [(1, 3), (8, 5), (17, 128), (64, 1), (203, 64)] {
            let vectors: Vec<f64> = (0..words * d).map(|_| next()).collect();
            let t: Vec<f64> = (0..d).map(|_| next()).collect();
            let start: Vec<f64> = (0..words).map(|_| next()).collect();
            let mut fast = start.clone();
            add_products(&mut fast, &vectors, d, &t, |_| {});
            let slow: Vec<f64> = (start.iter().enumerate())
                .map(|(w, s)| s + dot(&vectors[w * d..(w + 1) * d], &t))
                .collect();
            assert_eq!(
                fast.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
                slow.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
                "{words} words of {d}"
            );
        }
    }
}
