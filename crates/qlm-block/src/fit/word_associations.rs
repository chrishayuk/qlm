//! Counting the word associations ([`crate::word_associations`]) of a text's stories, over a finished checkpoint.
//!
//! A pair of different words counts once for each story that holds both. The evidence is a word of the
//! declared forms that is not among the most frequent. Chance is the product of the two words' totals over the total of all pairs. The words'
//! classes come from the checkpoint's own embedding ([`super::word_classes`]), and the pair of classes takes the place
//! of counts that are not there. Entries are kept where they tell most: by expected count times the squared distance
//! from their classes' value.
//!
//! The table is model data keyed by vocabulary row, as the exact memory's counts are. It is not a relation of the model
//! graph. It does the job of the older story read and story memory, which are not ported to native checkpoints.
//!
//! The classes in a model come only from [`super::word_classes`]: `qlm fit` makes them with [`fit`], and no request can
//! name a file of classes. [`table`] takes classes from its caller so that a count can be compared outside the engine.
//!
//! One word's row is counted at a time, from the list of its stories, so memory follows the text and not the square of
//! the vocabulary.
use super::word_classes::{self, by_count, classes};
use crate::word_associations::{Invalid, Parts, Related, WordAssociations};
use qlm_format::Checkpoint;
use qlm_wgraph::linalg::Matrix;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

/// Rows counted between two questions to `cancel`.
const CHUNK: usize = 256;

/// The forms that can give evidence, by their characters.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Forms {
    /// Every form.
    Any,
    /// Forms of alphabetic characters only.
    Letters,
}

impl Forms {
    fn admits(self, form: &str) -> bool {
        match self {
            Self::Any => true,
            Self::Letters => !form.is_empty() && form.chars().all(char::is_alphabetic),
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    /// Which forms can give evidence.
    pub forms: Forms,
    /// This many of the most frequent words give no evidence.
    pub common: usize,
    /// How many stories the value of a pair's classes counts as.
    pub smoothing: f64,
    /// Added to the count and to the expected count of a pair of classes.
    pub class_smoothing: f64,
    pub classes: usize,
    /// The most rounds the classes are refined for.
    pub rounds: usize,
    pub limits: Limits,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Limits {
    pub stories: usize,
    /// Pairs counted, over all stories.
    pub pairs: u64,
    /// Entries the table keeps.
    pub entries: usize,
}

#[derive(Debug)]
pub enum Refusal {
    /// The parent has no embedding of its words.
    Embedding(qlm_format::Error),
    /// Its embedding has no row for each word.
    Vectors,
    /// A smoothing that is not positive and finite (named).
    Setting(&'static str),
    Stories {
        limit: usize,
        found: usize,
    },
    Pairs {
        limit: u64,
        found: u64,
    },
    /// Story `story` has word id `id`, outside the vocabulary.
    Word {
        story: usize,
        id: u32,
    },
    /// No story holds a word that gives evidence beside another word.
    NoPairs,
    Classes(word_classes::Refusal),
    Table(Invalid),
    Cancelled,
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Embedding(e) => write!(f, "parent: {e}"),
            Self::Vectors => write!(f, "parent: its embedding has no row for each word"),
            Self::Setting(k) => write!(f, "{k} is not positive and finite"),
            Self::Stories { limit, found } => write!(f, "{found} stories; the limit is {limit}"),
            Self::Pairs { limit, found } => write!(f, "{found} pairs; the limit is {limit}"),
            Self::Word { story, id } => {
                write!(f, "story {story}: word {id} is not in the vocabulary")
            }
            Self::NoPairs => write!(f, "no pair of words to count"),
            Self::Classes(e) => write!(f, "classes: {e}"),
            Self::Table(e) => write!(f, "table: {e}"),
            Self::Cancelled => write!(f, "cancelled"),
        }
    }
}
impl std::error::Error for Refusal {}
type Result<T> = std::result::Result<T, Refusal>;

/// A document's words, over a vocabulary of `v`: its tokens without the END after each sentence, whose id is `v`.
fn words(doc: &[u32], v: usize) -> impl Iterator<Item = u32> + '_ {
    doc.iter().copied().filter(move |&id| id as usize != v)
}

/// How often each row of a vocabulary of `v` words comes in the text.
pub fn occurrences(docs: &[&[u32]], v: usize) -> Result<Vec<u64>> {
    let mut counts = vec![0; v];
    for (story, doc) in docs.iter().enumerate() {
        for id in words(doc, v) {
            *(counts.get_mut(id as usize)).ok_or(Refusal::Word { story, id })? += 1;
        }
    }
    Ok(counts)
}

/// Which words give evidence: of the `forms` asked for, not the shared unknown row, and not among the `common` most
/// frequent.
pub fn evidence(vocab: &[String], occurrences: &[u64], forms: Forms, common: usize) -> Vec<bool> {
    let unknown = crate::spell::unknown_row(vocab);
    let mut gives: Vec<bool> = (vocab.iter().zip(0..))
        .map(|(w, row)| Some(row) != unknown && forms.admits(w))
        .collect();
    for &row in by_count(occurrences).iter().take(common) {
        gives[row] = false;
    }
    gives
}

/// The stories' distinct words, and each evidence word's stories.
pub struct Counted {
    words: Vec<Vec<u32>>,
    stories: Vec<Vec<u32>>,
    /// Pairs in which each word is the evidence, and in which it is the other word.
    given: Vec<u64>,
    received: Vec<u64>,
    pairs: u64,
}

impl Counted {
    /// Word ids must be below `evidence`'s length, as [`occurrences`] checks.
    pub fn new(
        docs: &[&[u32]],
        evidence: &[bool],
        limits: Limits,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Self> {
        let (v, found) = (evidence.len(), docs.len());
        if found > limits.stories || u32::try_from(found).is_err() {
            return Err(Refusal::Stories {
                limit: limits.stories.min(u32::MAX as usize),
                found,
            });
        }
        let mut c = Self {
            words: Vec::with_capacity(found),
            stories: vec![vec![]; v],
            given: vec![0; v],
            received: vec![0; v],
            pairs: 0,
        };
        for (story, doc) in docs.iter().enumerate() {
            if story % CHUNK == 0 && cancel() {
                return Err(Refusal::Cancelled);
            }
            let mut words: Vec<u32> = words(doc, v).collect();
            words.sort_unstable();
            words.dedup();
            let gives = |w: &u32| evidence[*w as usize];
            let givers = words.iter().filter(|w| gives(w)).count() as u64;
            for w in &words {
                let row = *w as usize;
                if gives(w) {
                    c.stories[row].push(story as u32);
                    c.given[row] += words.len() as u64 - 1;
                }
                c.received[row] += givers - u64::from(gives(w));
            }
            c.pairs += givers * (words.len() as u64).saturating_sub(1);
            c.words.push(words);
        }
        if c.pairs > limits.pairs {
            return Err(Refusal::Pairs {
                limit: limits.pairs,
                found: c.pairs,
            });
        }
        if c.pairs == 0 {
            return Err(Refusal::NoPairs);
        }
        Ok(c)
    }

    /// For each word, the stories that hold it and word `row`. All 0 for a word that gives no evidence.
    pub fn row(&self, row: usize) -> Vec<u32> {
        let mut counts = vec![0; self.stories.len()];
        for &story in &self.stories[row] {
            for &w in &self.words[story as usize] {
                counts[w as usize] += 1;
            }
        }
        counts[row] = 0;
        counts
    }

    pub fn pairs(&self) -> u64 {
        self.pairs
    }
}

/// What a count measured.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Measured {
    pub stories: usize,
    /// Words that give evidence.
    pub evidence: usize,
    /// Pairs counted, over all stories.
    pub pairs: u64,
    /// Different pairs that some story holds.
    pub different: u64,
    pub entries: usize,
}

struct Ranked {
    tells: f64,
    row: u32,
    entry: Related,
}

/// Keep the `limit` entries that tell most, ties by row.
fn keep(pool: &mut Vec<Ranked>, limit: usize) {
    if pool.len() > limit {
        if limit > 0 {
            pool.select_nth_unstable_by(limit - 1, |a, b| {
                (b.tells.total_cmp(&a.tells)).then((a.row, a.entry.row).cmp(&(b.row, b.entry.row)))
            });
        }
        pool.truncate(limit);
    }
}

/// The table of what was counted. `class` gives each word's class, below `settings.classes`.
pub fn table(
    counted: &Counted,
    evidence: Vec<bool>,
    unknown: Option<u32>,
    class: Vec<u16>,
    settings: &Settings,
    cancel: &dyn Fn() -> bool,
) -> Result<(WordAssociations, Measured)> {
    let positive = |name, x: f64| match x > 0.0 && x.is_finite() {
        true => Ok(x),
        false => Err(Refusal::Setting(name)),
    };
    let smoothing = positive("smoothing", settings.smoothing)?;
    let class_smoothing = positive("class_smoothing", settings.class_smoothing)?;
    let (v, k) = (evidence.len(), settings.classes);
    if class.len() != v || counted.given.len() != v {
        return Err(Refusal::Table(Invalid::Length("evidence")));
    }
    if let Some(row) = class.iter().position(|&c| usize::from(c) >= k) {
        return Err(Refusal::Table(Invalid::Class { row }));
    }
    let class_of = |row: usize| usize::from(class[row]);
    let givers: Vec<usize> = (0..v).filter(|&r| evidence[r]).collect();
    let total = counted.pairs as f64;

    // pairs of classes: whole counts, so the order of the sums does not matter
    let mut held = vec![0u64; k * k];
    let mut different = 0;
    for chunk in givers.chunks(CHUNK) {
        if cancel() {
            return Err(Refusal::Cancelled);
        }
        let rows: Vec<(u64, Vec<u64>)> = (chunk.par_iter())
            .map(|&a| {
                let (mut seen, mut sums) = (0, vec![0; k]);
                for (b, &n) in counted.row(a).iter().enumerate() {
                    seen += u64::from(n > 0);
                    sums[class_of(b)] += u64::from(n);
                }
                (seen, sums)
            })
            .collect();
        for (&a, (seen, sums)) in chunk.iter().zip(rows) {
            different += seen;
            let row = &mut held[class_of(a) * k..][..k];
            row.iter_mut().zip(sums).for_each(|(h, n)| *h += n);
        }
    }
    let (mut given, mut received) = (vec![0u64; k], vec![0u64; k]);
    for row in 0..v {
        given[class_of(row)] += counted.given[row];
        received[class_of(row)] += counted.received[row];
    }
    let class_ratio: Vec<f64> = (0..k * k)
        .map(|i| {
            let expected = given[i / k] as f64 * received[i % k] as f64 / total;
            (held[i] as f64 + class_smoothing) / (expected + class_smoothing)
        })
        .collect();

    let mut pool: Vec<Ranked> = vec![];
    for chunk in givers.chunks(CHUNK) {
        if cancel() {
            return Err(Refusal::Cancelled);
        }
        let rows: Vec<Vec<Ranked>> = (chunk.par_iter())
            .map(|&a| {
                let counts = counted.row(a);
                let others = (0..v).filter(|&b| b != a && Some(b as u32) != unknown);
                let mut row: Vec<Ranked> = others
                    .filter_map(|b| {
                        let like = class_ratio[class_of(a) * k + class_of(b)];
                        let expected = counted.given[a] as f64 * counted.received[b] as f64 / total;
                        let ratio =
                            (f64::from(counts[b]) + smoothing * like) / (expected + smoothing);
                        let entry = Related {
                            row: b as u32,
                            stories: counts[b],
                            lift: ratio.ln(),
                        };
                        let tells = expected * (entry.lift - like.ln()).powi(2);
                        // an entry equal to its classes' value says nothing more
                        (tells > 0.0).then_some(Ranked {
                            tells,
                            row: a as u32,
                            entry,
                        })
                    })
                    .collect();
                keep(&mut row, settings.limits.entries);
                row
            })
            .collect();
        pool.extend(rows.into_iter().flatten());
        keep(&mut pool, settings.limits.entries);
    }
    pool.sort_unstable_by_key(|r| (r.row, r.entry.row));
    let mut starts = vec![0u32; v + 1];
    for r in &pool {
        starts[r.row as usize + 1] += 1;
    }
    for row in 0..v {
        starts[row + 1] += starts[row];
    }
    let measured = Measured {
        stories: counted.words.len(),
        evidence: givers.len(),
        pairs: counted.pairs,
        different,
        entries: pool.len(),
    };
    let table = WordAssociations::new(Parts {
        limit: settings.limits.entries,
        unknown,
        class,
        class_lift: class_ratio.iter().map(|x| x.ln()).collect(),
        evidence,
        starts,
        entries: pool.into_iter().map(|r| r.entry).collect(),
    })
    .map_err(Refusal::Table)?;
    Ok((table, measured))
}

/// A counted table, with what the count and the classes measured.
#[derive(Clone, Debug)]
pub struct Fitted {
    pub table: WordAssociations,
    pub measured: Measured,
    /// Rounds the classes took, and whether they had settled.
    pub rounds: usize,
    pub settled: bool,
}

/// The associations of `docs` (encoded over the parent's vocabulary, one END after each sentence), with classes from the
/// parent's embedding.
pub fn fit(
    parent: &Checkpoint,
    docs: &[&[u32]],
    settings: &Settings,
    cancel: &dyn Fn() -> bool,
) -> Result<Fitted> {
    let v = parent.vocab.len();
    let words = parent.array("ein").map_err(Refusal::Embedding)?;
    // the words come first, then END and START
    let vectors = match words.shape.as_slice() {
        &[rows, d] if rows >= v => Matrix::new(v, d, words.data[..v * d].to_vec()).ok(),
        _ => None,
    }
    .ok_or(Refusal::Vectors)?;
    let counts = occurrences(docs, v)?;
    let gives = evidence(&parent.vocab, &counts, settings.forms, settings.common);
    let counted = Counted::new(docs, &gives, settings.limits, cancel)?;
    let of = classes(&vectors, &counts, settings.classes, settings.rounds, cancel)
        .map_err(Refusal::Classes)?;
    let unknown = crate::spell::unknown_row(&parent.vocab);
    let (table, measured) = table(&counted, gives, unknown, of.of, settings, cancel)?;
    Ok(Fitted {
        table,
        measured,
        rounds: of.rounds,
        settled: of.settled,
    })
}

impl Fitted {
    /// The count and the classes, as the progress log and provenance state them.
    pub fn measured(&self) -> Value {
        json!({"count": self.measured, "classes": {"rounds": self.rounds, "settled": self.settled}})
    }
}

#[cfg(test)]
#[path = "word_associations_tests.rs"]
mod tests;
