//! Spelling arithmetic. Both session interfaces read the document through [`crate::compose::SpellStep`].
//!
//! Reference: `q-lm-arch/v6/openvocab.py` (`_OS`).

use super::{CharNgram, SpellParams, SpellVocab};
use crate::cycle::selection::Reduction;
use crate::maths::pairwise_sum;
use crate::select::Decay;

/// Word mode: the base distribution over its V ids with the unknown token's mass moved to SPELL (the unknown
/// token itself gets −∞); the other extended ids get −∞.
pub fn word_mode(v: &SpellVocab, lp: &[f64]) -> Result<Vec<f64>, String> {
    if lp.len() != v.base {
        return Err(format!(
            "{} base log-probabilities for {} ids",
            lp.len(),
            v.base
        ));
    }
    let mut out = vec![f64::NEG_INFINITY; v.len()];
    out[..v.base].copy_from_slice(lp);
    out[v.spell_id() as usize] = lp[v.unk as usize];
    out[v.unk as usize] = f64::NEG_INFINITY;
    Ok(out)
}

/// The key of a position: the square root of its base distribution, rounded to f32 (part of the model's
/// contract: the reference keeps keys as f32).
pub fn key_of(lp: &[f64]) -> Vec<f32> {
    lp.iter().map(|&l| l.exp().sqrt() as f32).collect()
}

/// The n-gram conditional at a prefix, EOW impossible (and renormalised) when it is empty.
pub fn ngram_at(v: &SpellVocab, ngram: &CharNgram, prefix: &[u16]) -> Vec<f64> {
    let mut ng = ngram.cond(prefix);
    if prefix.is_empty() {
        ng[v.eow_sym()] = 0.0;
        let z = pairwise_sum(&ng);
        for x in &mut ng {
            *x /= z;
        }
    }
    ng
}

/// One occurrence's copy weight: 2^(−age / half) · exp(β · key·query), the dot product of the two f32 vectors
/// accumulated in f64 in order and rounded to f32 (the reference's arithmetic). `key` and `query` yield the f32
/// values widened to f64.
pub fn occurrence_weight(
    p: &SpellParams,
    age: u64,
    key: impl Iterator<Item = f64>,
    query: impl Iterator<Item = f64>,
) -> f64 {
    let mut a = Decay::HalfLife(p.half).weight(age);
    if p.beta != 0.0 {
        let bc: f64 = key.zip(query).map(|(a, b)| a * b).sum();
        a *= (p.beta * (bc as f32) as f64).exp();
    }
    a
}

/// Spelling mode: the distribution over the character ids and EOW at prefix `cur`, the exact conditional of the
/// word-level mixture λ Copy + (1 − λ) Ngram. `words` are the remembered spellings in first-seen order with
/// their copy `weights`; `log_n` is the n-gram's log-probability of the prefix.
pub fn spelling_mode<W: AsRef<[u16]>>(
    v: &SpellVocab,
    ngram: &CharNgram,
    p: &SpellParams,
    cur: &[u16],
    log_n: f64,
    words: &[W],
    weights: &[f64],
) -> Result<Vec<f64>, String> {
    let mut out = vec![f64::NEG_INFINITY; v.len()];
    let nsym = v.n_sym();
    let eow = v.eow_sym();
    let mut sl = vec![f64::NEG_INFINITY; nsym];
    if cur.len() >= p.max_len {
        sl[eow] = 0.0;
    } else {
        let ng = ngram_at(v, ngram, cur);
        let tot = weights.iter().fold(0.0, |a, &x| a + x);
        let mut num = vec![0.0; nsym];
        for (w, &x) in words.iter().zip(weights) {
            let w = w.as_ref();
            if w.starts_with(cur) {
                let s = if w.len() == cur.len() {
                    eow
                } else {
                    w[cur.len()] as usize
                };
                num[s] += x;
            }
        }
        let lam = if tot > 0.0 { p.lam } else { 0.0 };
        let copy = num
            .into_iter()
            .map(|x| {
                let pc = if tot > 0.0 { x / tot } else { x };
                if lam > 0.0 {
                    (lam * pc).ln()
                } else {
                    f64::NEG_INFINITY
                }
            })
            .collect();
        let alternatives = ng.iter().enumerate().map(|(i, p)| {
            let x = if lam < 1.0 {
                (-lam).ln_1p() + log_n + p.ln()
            } else {
                f64::NEG_INFINITY
            };
            (i, x)
        });
        sl = Reduction::LogMass
            .apply(copy, alternatives, cur.is_empty().then_some(eow))
            .ok_or("the spelling mixture has no mass at this prefix")?;
    }
    let c0 = v.first_char_id() as usize;
    out[c0..c0 + eow].copy_from_slice(&sl[..eow]);
    out[v.eow_id() as usize] = sl[eow];
    Ok(out)
}

/// The largest size of β. A key is the square root of a distribution, so key·query is at most 1 and exp(β) bounds an
/// occurrence's weight: the sum over a document's occurrences stays finite.
const MOST_BETA: f64 = 700.0;

/// The parameters' checks (shared by the session and the step).
pub fn check(v: &SpellVocab, ngram: &CharNgram, p: &SpellParams) -> Result<(), String> {
    if ngram.n_sym() != v.n_sym() {
        return Err(format!(
            "the n-gram has {} symbols, the alphabet {}",
            ngram.n_sym(),
            v.n_sym()
        ));
    }
    if !(0.0..=1.0).contains(&p.lam) {
        return Err(format!("lam {} outside [0, 1]", p.lam));
    }
    if p.half.is_nan() || p.half <= 0.0 {
        return Err(format!("half {} is not above 0", p.half));
    }
    if p.beta.is_nan() || p.beta.abs() > MOST_BETA {
        return Err(format!(
            "beta {:e} outside [-{MOST_BETA}, {MOST_BETA}]",
            p.beta
        ));
    }
    Ok(())
}
