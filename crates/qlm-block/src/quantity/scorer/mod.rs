//! **A log-linear derivation scorer read from a checkpoint**: score(d) = Σ θ[hash(key)] over the
//! keys its [`Templates`] give for d, plus Σ W[op, role] · v(words) over its dense terms, v the
//! normalised mean of the words' normalised vectors. A derivation's score is the score of the
//! earlier result it extends plus its own terms.
//!
//! The facts come from the [`QuantityState`] and the derivations, never from the text again; the
//! templates, word lists, weights and vectors are the checkpoint's data.
//!
//! **Keys** are hashed as the fitted weights were: CRC-32 of the key written as a Python tuple
//! (`('neg', 1, False, True)`), modulo `buckets`. Two keys may share a weight.

mod document;
mod evidence;
mod templates;

use super::derive::{Derivation, Operand};
use super::QuantityState;
use crate::cycle::{DerivationPolicy, PolicyError, PolicyIdentity};
use document::Document;
use num_traits::ToPrimitive;
use std::collections::{HashMap, HashSet};
use std::fmt::Write;
use std::ops::Range;
use std::sync::Arc;

pub use evidence::{Evidence, EvidenceError, Term};
pub use templates::{Count, Cue, DenseBlock, Flag, Over, Part, Template, Templates, Words};

/// The fitted parameters, and the tables the templates read.
#[derive(Clone, Debug, PartialEq)]
pub struct ScorerParams {
    /// One weight per bucket.
    pub theta: Vec<f64>,
    /// One row per dense block, `dim` wide.
    pub dense: Vec<f64>,
    pub dim: usize,
    /// The class of each of the first words of the vocabulary.
    pub word_classes: Vec<i64>,
    /// The vector of each of those words, `dim` wide.
    pub word_vectors: Vec<f64>,
}

/// A scorer's data, checked; shared by the sessions that use it.
#[derive(Debug)]
pub struct ScorerData {
    /// Which policy these parameters are: a `read_policy` section's, or a caller's (given directly, untracked).
    policy: PolicyIdentity,
    templates: Templates,
    params: ScorerParams,
    words: HashMap<String, usize>,
    function_words: HashSet<String>,
    number_words: HashSet<String>,
}

impl ScorerData {
    /// Which policy these parameters are.
    pub fn policy(&self) -> PolicyIdentity {
        self.policy
    }

    /// `vocab` gives the word ids of the classes and vectors; `number_words` is the lexicon's. `policy` says which
    /// policy these parameters are (a loader states the section's content id; a caller states Caller): required, so
    /// none is untracked by default.
    pub fn new<'a>(
        policy: PolicyIdentity,
        templates: Templates,
        mut params: ScorerParams,
        vocab: &[String],
        number_words: impl IntoIterator<Item = &'a String>,
    ) -> Result<ScorerData, String> {
        templates.check()?;
        let (n, d) = (params.word_classes.len(), params.dim);
        let sizes = [
            ("theta", params.theta.len(), templates.buckets as usize),
            ("dense", params.dense.len(), templates.dense.len() * d),
            ("word_vectors", params.word_vectors.len(), n * d),
        ];
        if let Some((name, got, want)) = sizes.iter().find(|(_, a, b)| a != b) {
            return Err(format!(
                "read policy: {name} holds {got} values, not {want}"
            ));
        }
        if d == 0 || n > vocab.len() {
            return Err(format!(
                "read policy: {n} words of {d} values for a vocabulary of {}",
                vocab.len()
            ));
        }
        let all = [&params.theta, &params.dense, &params.word_vectors];
        if all.iter().any(|a| a.iter().any(|x| !x.is_finite())) {
            return Err("read policy: a parameter is not finite".into());
        }
        for v in params.word_vectors.chunks_exact_mut(d) {
            normalise(v);
        }
        Ok(ScorerData {
            policy,
            words: (vocab[..n].iter().cloned().zip(0..)).collect(),
            function_words: templates.function_words.iter().cloned().collect(),
            number_words: number_words.into_iter().cloned().collect(),
            templates,
            params,
        })
    }

    /// Alphabetic, and not a function word.
    fn content(&self, w: &str) -> bool {
        !w.is_empty() && w.chars().all(char::is_alphabetic) && !self.function_words.contains(w)
    }

    fn vector<'w>(&self, words: impl Iterator<Item = &'w str>) -> Vec<f64> {
        let d = self.params.dim;
        let (mut sum, mut n) = (vec![0.0; d], 0.0);
        for i in words.filter_map(|w| self.words.get(w)) {
            for (s, x) in sum.iter_mut().zip(&self.params.word_vectors[i * d..]) {
                *s += x;
            }
            n += 1.0;
        }
        if n > 0.0 {
            sum.iter_mut().for_each(|s| *s /= n);
            normalise(&mut sum);
        }
        sum
    }
}

/// v / max(|v|, 1e-9), as the weights were fitted.
fn normalise(v: &mut [f64]) {
    let n = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-9);
    v.iter_mut().for_each(|x| *x /= n);
}

/// Whose words a dense term reads: an operand's sentence, or the question's (`None`).
pub type DenseTerm = (usize, Option<usize>);

/// The terms a derivation adds to the result it extends.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Terms {
    /// The weights its keys hash to, with repeats.
    pub features: Vec<u32>,
    /// (block, whose words).
    pub dense: Vec<DenseTerm>,
}

/// Scores the derivations of one state at a time.
pub struct TemplateScorer {
    data: Arc<ScorerData>,
    doc: Option<Document>,
    /// The score of every item so far.
    scores: Vec<f64>,
    /// An operand's features, by (operation, role, record).
    operands: HashMap<(String, usize, usize), Vec<u32>>,
    dense: HashMap<DenseTerm, f64>,
    vectors: std::collections::BTreeMap<Option<usize>, Vec<f64>>,
}

/// What a template's parts are evaluated on.
struct Facts<'a> {
    state: &'a QuantityState,
    item: &'a Derivation,
    op: &'a str,
    role: &'a str,
    /// The operand's record.
    record: Option<usize>,
    /// The earlier result.
    from: Option<&'a Derivation>,
}

impl TemplateScorer {
    pub fn new(data: Arc<ScorerData>) -> TemplateScorer {
        TemplateScorer {
            data,
            doc: None,
            scores: Vec::new(),
            operands: HashMap::new(),
            dense: HashMap::new(),
            vectors: Default::default(),
        }
    }

    /// The scorer's data (shared).
    pub fn data(&self) -> Arc<ScorerData> {
        self.data.clone()
    }

    /// Start a state: its first level is scored next.
    pub fn begin(&mut self, state: &QuantityState) {
        self.doc = Some(Document::read(state, &self.data));
        self.scores.clear();
        self.operands.clear();
        self.dense.clear();
        self.vectors.clear();
    }

    /// The terms of `items[i]`, without those of the earlier result it extends.
    pub fn terms(
        &mut self,
        state: &QuantityState,
        items: &[Derivation],
        i: usize,
    ) -> Result<Terms, PolicyError> {
        let (data, item) = (self.data.clone(), &items[i]);
        let t = &data.templates;
        let op = match &item.op {
            None => "",
            Some(x) => (t.op_symbols.get(&x.name()))
                .ok_or_else(|| PolicyError::MissingSymbol { op: x.name() })?,
        };
        let mut facts = Facts {
            state,
            item,
            op,
            role: "",
            record: None,
            from: None,
        };
        let mut out = Terms::default();
        let mut records = Vec::with_capacity(2);
        for (k, o) in item.operands.iter().enumerate() {
            match *o {
                Operand::Record(r) => records.push((k, r)),
                Operand::Derived(j) => facts.from = Some(&items[j]),
            }
        }
        let group = match (item.op.is_some(), facts.from) {
            (false, _) => {
                facts.record = records.first().map(|r| r.1);
                &t.record
            }
            (true, None) => &t.pair,
            (true, Some(_)) => &t.chain,
        };
        self.add(group, &facts, &mut out.features)?;
        self.add(&t.value, &facts, &mut out.features)?;
        if item.op.is_none() {
            return Ok(out);
        }
        for &(role, r) in &records {
            let key = (op.to_string(), role, r);
            if !self.operands.contains_key(&key) {
                (facts.role, facts.record) = (&t.roles[role], Some(r));
                let mut f = Vec::new();
                self.add(&t.operand, &facts, &mut f)?;
                self.operands.insert(key.clone(), f);
            }
            out.features.extend(&self.operands[&key]);
            out.dense
                .extend(block(t, op, role).map(|b| (b, Some(state.records[r].sentence))));
        }
        if facts.from.is_none() {
            out.dense.extend(block(t, op, 2).map(|b| (b, None)));
        }
        Ok(out)
    }

    fn add(&self, group: &[Template], f: &Facts, out: &mut Vec<u32>) -> Result<(), PolicyError> {
        let doc = self.doc.as_ref().ok_or(PolicyError::NoState)?;
        let sentence = f.record.map_or(0, |r| f.state.records[r].sentence);
        for t in group {
            if t.role.as_ref().is_some_and(|r| r != f.role) {
                continue;
            }
            match t.words {
                None => out.push(self.hash(&t.key, f, doc, "")),
                Some(w) => {
                    let mut seen = HashSet::new();
                    for x in doc.words(w, sentence, f.state, &self.data) {
                        if seen.insert(x) {
                            out.push(self.hash(&t.key, f, doc, x));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// The bucket of a key: CRC-32 of it as a Python tuple.
    fn hash(&self, key: &[Part], f: &Facts, doc: &Document, word: &str) -> u32 {
        let mut s = String::from("(");
        for (i, p) in key.iter().enumerate() {
            if i > 0 {
                s.push_str(", ");
            }
            match p {
                Part::Text(t) => {
                    let t = (t.replace("{op}", f.op).replace("{role}", f.role))
                        .replace("{level}", &f.item.level.to_string())
                        .replace("{word}", word);
                    let _ = write!(s, "'{t}'");
                }
                Part::Flag(x) => s.push_str(if flag(*x, f, doc) { "True" } else { "False" }),
                Part::Count(x) => {
                    let n = match x {
                        Count::Level => f.item.level as i64,
                        Count::Unused => (f.state.records.len() - f.item.used.len())
                            .min(self.data.templates.max_unused)
                            as i64,
                        Count::WordClass => (self.data.words.get(word))
                            .map_or(-1, |&i| self.data.params.word_classes[i]),
                    };
                    let _ = write!(s, "{n}");
                }
            }
        }
        s.push_str(if key.len() == 1 { ",)" } else { ")" });
        crc32(s.as_bytes()) % self.data.templates.buckets
    }

    fn dense_value(&mut self, state: &QuantityState, term: DenseTerm) -> Result<f64, PolicyError> {
        if let Some(x) = self.dense.get(&term) {
            return Ok(*x);
        }
        let doc = self.doc.as_ref().ok_or(PolicyError::NoState)?;
        let words = Words {
            of: if term.1.is_some() {
                Over::Sentence
            } else {
                Over::Question
            },
            skip_shared_units: true,
        };
        let v = self.vectors.entry(term.1).or_insert_with(|| {
            self.data
                .vector(doc.words(words, term.1.unwrap_or(0), state, &self.data))
        });
        let w = &self.data.params.dense[term.0 * v.len()..];
        let x = v.iter().zip(w).map(|(a, b)| a * b).sum();
        self.dense.insert(term, x);
        Ok(x)
    }
}

impl TemplateScorer {
    /// The earlier item `items[i]` extends (its derived operand), if any; refused unless it comes before `i` (items are
    /// scored in order, so its score is known).
    fn earlier(&self, items: &[Derivation], i: usize) -> Result<Option<usize>, PolicyError> {
        let j = items[i].operands.iter().find_map(|o| match o {
            Operand::Derived(j) => Some(*j),
            _ => None,
        });
        match j {
            Some(j) if j >= i || j >= self.scores.len() => Err(PolicyError::ExtendsUnscored {
                item: i,
                operand: j,
            }),
            _ => Ok(j),
        }
    }

    /// Consume the vectors of a completed evidence pass. Only used on a discarded scorer.
    pub(crate) fn take_vectors(&mut self) -> std::collections::BTreeMap<Option<usize>, Vec<f64>> {
        std::mem::take(&mut self.vectors)
    }

    /// The evidence of every item of a state (S2.2e-2, req 40): each item's terms, with the values the score adds, in
    /// the scorer's order, scored from the first item as [`DerivationPolicy::score`] scores them. Each evidence's total
    /// is its item's score, bit for bit: both are [`evidence::combine`]. Resets scoring state. Only call on a fresh scorer.
    pub fn evidence(
        &mut self,
        state: &QuantityState,
        items: &[Derivation],
    ) -> Result<Vec<Evidence>, PolicyError> {
        self.begin(state);
        let mut out = Vec::with_capacity(items.len());
        for i in 0..items.len() {
            let t = self.terms(state, items, i)?;
            let mut terms = Vec::with_capacity(1 + t.features.len() + t.dense.len());
            if let Some(j) = self.earlier(items, i)? {
                terms.push(Term::Earlier {
                    item: j,
                    score: self.scores[j],
                });
            }
            let theta = &self.data.params.theta;
            terms.extend((t.features.iter()).map(|&f| Term::Bucket {
                bucket: f,
                weight: theta[f as usize],
            }));
            for &(block, sentence) in &t.dense {
                let value = self.dense_value(state, (block, sentence))?;
                terms.push(Term::Dense {
                    block,
                    sentence,
                    value,
                });
            }
            let e = Evidence { terms };
            // the terms are built in the scorer's order, so their total is the score
            let s = e.total().map_err(PolicyError::Evidence)?;
            self.scores.push(s);
            out.push(e);
        }
        Ok(out)
    }
}

fn block(t: &Templates, op: &str, role: usize) -> Option<usize> {
    (t.dense.iter()).position(|d| d.op == op && d.role == t.roles[role])
}

fn flag(x: Flag, f: &Facts, doc: &Document) -> bool {
    let s = f.state;
    let record = || f.record.map(|r| (r, &s.records[r]));
    // the two records of a pair, in operand order
    let pair = || match f.item.operands[..] {
        [Operand::Record(a), Operand::Record(b)] => Some((a, b)),
        _ => None,
    };
    // the record a chain step adds
    let new = || {
        (f.item.operands.iter()).find_map(|o| match o {
            Operand::Record(r) => Some(*r),
            _ => None,
        })
    };
    let subject = |r: usize| &doc.subjects[s.records[r].sentence];
    let value = || (f.item.value.as_rational().and_then(|r| r.to_f64())).unwrap_or(f64::NAN);
    match x {
        Flag::InQuestion => record().is_some_and(|(_, r)| Some(r.sentence) == s.question),
        Flag::AsWord => record().is_some_and(|(_, r)| r.word),
        Flag::InLastButOne => record().is_some_and(|(_, r)| r.sentence + 2 == s.sentences.len()),
        Flag::UnitIsQuestionUnit => record().is_some_and(|(i, _)| {
            !doc.question_unit.is_empty() && doc.units[i] == doc.question_unit
        }),
        Flag::SubjectIsEntity => record().is_some_and(|(i, _)| *subject(i) == doc.question_entity),
        Flag::SubjectIsNamedEntity => record()
            .is_some_and(|(i, _)| !subject(i).is_empty() && *subject(i) == doc.question_entity),
        Flag::InOrder => pair().is_some_and(|(a, b)| a < b),
        Flag::SameSentence => {
            pair().is_some_and(|(a, b)| s.records[a].sentence == s.records[b].sentence)
        }
        Flag::SameSubject => pair().is_some_and(|(a, b)| subject(a) == subject(b)),
        Flag::ResultFirst => matches!(f.item.operands.first(), Some(Operand::Derived(_))),
        Flag::AfterUsed => (f.from.zip(new())).is_some_and(|(d, r)| d.used.iter().all(|u| *u < r)),
        Flag::SentenceInOrder => {
            (f.from.zip(new())).is_some_and(|(d, r)| d.last_sentence <= s.records[r].sentence)
        }
        Flag::Whole => (value() - value().round()).abs() < 1e-9,
        Flag::Negative => value() < 0.0,
        Flag::SeveralSentences => s.sentences.len() > 1,
    }
}

/// CRC-32 (IEEE), as zlib's.
fn crc32(bytes: &[u8]) -> u32 {
    !bytes.iter().fold(!0u32, |c, b| {
        (0..8).fold(c ^ *b as u32, |c, _| {
            (c >> 1) ^ (0xEDB8_8320 & (c & 1).wrapping_neg())
        })
    })
}

impl DerivationPolicy for TemplateScorer {
    fn identity(&self) -> PolicyIdentity {
        self.data.policy
    }

    /// A state's items, level by level from the first.
    fn score(
        &mut self,
        state: &QuantityState,
        items: &[Derivation],
        new: Range<usize>,
    ) -> Result<Vec<f64>, PolicyError> {
        if new.start == 0 {
            self.begin(state);
        }
        if new.start != self.scores.len() {
            return Err(PolicyError::LevelOrder {
                start: new.start,
                scored: self.scores.len(),
            });
        }
        for i in new.clone() {
            let t = self.terms(state, items, i)?;
            let from = self.earlier(items, i)?.map(|j| self.scores[j]);
            let dense = (t.dense.iter())
                .map(|&d| self.dense_value(state, d))
                .collect::<Result<Vec<f64>, _>>()?;
            let theta = &self.data.params.theta;
            let s = evidence::combine(from, t.features.iter().map(|f| theta[*f as usize]), dense);
            self.scores.push(s);
        }
        Ok(self.scores[new].to_vec())
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn crc32_is_zlibs() {
        assert_eq!(super::crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(super::crc32(b""), 0);
    }
}
