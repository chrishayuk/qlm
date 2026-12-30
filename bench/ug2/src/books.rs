//! Raw text and conventional frequency / retrieval controls for evaluation.
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
pub type Vocab = BTreeMap<String, u32>;
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Slice {
    pub book: String,
    pub offset: usize,
    pub n: usize,
}
pub struct Book {
    pub tokens: Vec<u32>,
    pub width: usize,
}
impl Book {
    pub fn read(spec: &Slice, width: usize, vocab: &mut Vocab) -> Self {
        let path = format!("corpus/{}.txt", spec.book);
        let raw = std::fs::read_to_string(path).unwrap();
        let text = raw
            .split_once("*** START OF THE PROJECT GUTENBERG")
            .unwrap()
            .1
            .split_once('\n')
            .unwrap()
            .1
            .split_once("*** END OF THE PROJECT GUTENBERG")
            .unwrap()
            .0;
        assert!(spec.offset >= width);
        let tokens = text
            .split(|c: char| !c.is_alphabetic())
            .filter(|s| !s.is_empty())
            .skip(spec.offset - width)
            .take(spec.n + width)
            .map(|s| {
                let id = vocab.len() as u32 + 1;
                *vocab.entry(s.to_lowercase()).or_insert(id)
            })
            .collect::<Vec<_>>();
        assert_eq!(tokens.len(), spec.n + width);
        Self { tokens, width }
    }
    pub fn n(&self) -> usize {
        self.tokens.len() - self.width
    }
    pub fn x(&self, i: usize) -> &[u32] {
        &self.tokens[i..i + self.width]
    }
    pub fn labels(&self) -> &[u32] {
        &self.tokens[self.width..]
    }
}
pub fn mode(xs: &[u32]) -> u32 {
    let mut counts = BTreeMap::<u32, usize>::new();
    for &x in xs {
        *counts.entry(x).or_default() += 1
    }
    counts
        .into_iter()
        .max_by_key(|&(id, count)| (count, std::cmp::Reverse(id)))
        .unwrap()
        .0
}
#[derive(Serialize, Deserialize)]
pub struct Controls {
    pub prior: u32,
    pub bigram: BTreeMap<u32, u32>,
    pub trigrams: Vec<([u32; 2], u32)>,
    pub contexts: Vec<Vec<u32>>,
    pub next: Vec<u32>,
}
impl Controls {
    pub fn fit(data: &Book) -> Self {
        let mut bi = BTreeMap::<u32, Vec<u32>>::new();
        let mut tri = BTreeMap::<[u32; 2], Vec<u32>>::new();
        let mut all = BTreeMap::<Vec<u32>, Vec<u32>>::new();
        for (i, &y) in data.labels().iter().enumerate() {
            let x = data.x(i);
            let a = x[x.len() - 2];
            let b = x[x.len() - 1];
            bi.entry(b).or_default().push(y);
            tri.entry([a, b]).or_default().push(y);
            all.entry(x.to_vec()).or_default().push(y)
        }
        let (contexts, next) = all.into_iter().map(|(k, c)| (k, mode(&c))).unzip();
        Self {
            prior: mode(data.labels()),
            bigram: bi.into_iter().map(|(k, c)| (k, mode(&c))).collect(),
            trigrams: tri.into_iter().map(|(k, c)| (k, mode(&c))).collect(),
            contexts,
            next,
        }
    }
    pub fn controls(&self, x: &[u32]) -> [u32; 8] {
        let n = x.len();
        let key = [x[n - 2], x[n - 1]];
        let bi = self.bigram.get(&key[1]).copied().unwrap_or(self.prior);
        let tri = self
            .trigrams
            .binary_search_by_key(&key, |&(k, _)| k)
            .map_or(bi, |i| self.trigrams[i].1);
        let memo = self
            .contexts
            .binary_search_by(|row| row.as_slice().cmp(x))
            .map_or(self.prior, |i| self.next[i]);
        let nearest = |max: usize| {
            for k in (1..=max).rev() {
                if let Some(pos) = x[..n - 1].windows(k).rposition(|p| p == &x[n - k..]) {
                    return x[pos + k];
                }
            }
            self.prior
        };
        [
            self.prior,
            x[n - 1],
            mode(x),
            bi,
            tri,
            memo,
            nearest(1),
            nearest(n - 1),
        ]
    }
}
