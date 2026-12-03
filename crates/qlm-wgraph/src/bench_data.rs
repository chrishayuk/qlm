//! Deterministic synthetic stories for benchmarks and tests (no corpus needed).
//!
//! Tokens are Zipf-distributed over a vocabulary; each story has a few topic tokens
//! (its "characters") that recur, so addressing finds real matches, as in TinyStories.

use crate::basics::{Token, Value};

/// A small deterministic generator (SplitMix64).
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// A synthetic corpus: stories of sentences, a class per token and a unigram.
pub struct Corpus {
    pub stories: Vec<Vec<Vec<Token>>>,
    pub cls: Vec<Value>,
    pub p_uni: Vec<f64>,
    pub end: Token,
}

/// `n_stories` stories of `sentences` sentences of 4 to 16 tokens over `vocab` words.
pub fn corpus(seed: u64, n_stories: usize, sentences: usize, vocab: usize) -> Corpus {
    let mut rng = Rng::new(seed);
    let cdf: Vec<f64> = {
        let w: Vec<f64> = (1..=vocab).map(|r| 1.0 / r as f64).collect();
        let z: f64 = w.iter().sum();
        let mut acc = 0.0;
        w.iter()
            .map(|x| {
                acc += x / z;
                acc
            })
            .collect()
    };
    let zipf = |rng: &mut Rng| cdf.partition_point(|&c| c < rng.unit()).min(vocab - 1) as Token;
    let mut counts = vec![0u64; vocab + 1];
    let mut stories = Vec::with_capacity(n_stories);
    for _ in 0..n_stories {
        let topics: Vec<Token> = (0..5)
            .map(|_| (vocab / 10 + (rng.next_u64() as usize % (vocab / 2))) as Token)
            .collect();
        let mut story = Vec::with_capacity(sentences);
        for _ in 0..sentences {
            let len = 4 + (rng.next_u64() % 13) as usize;
            let s: Vec<Token> = (0..len)
                .map(|_| {
                    if rng.unit() < 0.2 {
                        topics[(rng.next_u64() % 5) as usize]
                    } else {
                        zipf(&mut rng)
                    }
                })
                .collect();
            for &t in &s {
                counts[t as usize] += 1;
            }
            counts[vocab] += 1;
            story.push(s);
        }
        stories.push(story);
    }
    let total: u64 = counts.iter().sum();
    let p_uni = counts
        .iter()
        .map(|&c| (c as f64 + 0.01) / (total as f64 + 0.01 * (vocab + 1) as f64))
        .collect();
    let cls = (0..vocab).map(|t| (t % 64) as Value).collect();
    Corpus {
        stories,
        cls,
        p_uni,
        end: vocab as Token,
    }
}

impl Corpus {
    /// Each story as one flat token list, sentence ends included.
    pub fn flat(&self) -> Vec<Vec<Token>> {
        self.stories
            .iter()
            .map(|st| {
                st.iter()
                    .flat_map(|s| s.iter().copied().chain(std::iter::once(self.end)))
                    .collect()
            })
            .collect()
    }
    pub fn tokens(&self) -> usize {
        self.stories
            .iter()
            .map(|st| st.iter().map(|s| s.len() + 1).sum::<usize>())
            .sum()
    }
}
