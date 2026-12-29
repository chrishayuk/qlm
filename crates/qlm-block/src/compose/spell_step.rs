//! **The open vocabulary as a step of the cycle.** Word mode and spelling mode ([`crate::spell::kernel`]) as the
//! operator of a distribution step from the base vocabulary's distribution to the extended vocabulary's. It
//! keeps no state: everything it reads is on the working graph.
//!
//! **What it reads.**
//! - The remembered spellings: every Token node of a spelled word carries its symbols (`spell.word.<n>`, n the
//!   word's length, with `spell.length` holding n) and its key (`spell.key`: the square root of the base
//!   distribution where the word was read, f32 values held exactly in f64). A word's age is counted in Token
//!   nodes.
//! - The word being spelled: a Goal node in a region held open from SPELL to the word's end, carrying the
//!   position's key (`spell.query`) and the remembered spellings' copy weights (`spell.weights.<m>`, fixed for
//!   the word), followed by one Result node per accepted symbol (`spell.symbol`), chained by
//!   `spell.next` edges. The n-gram likelihood is derived from this chain when a read needs it.
//!
//! **What it writes.** At SPELL the Goal ([`SpellStep::begin`]); at each character its node
//! ([`SpellStep::push_symbol`]); when the word ends, the word's rows on its new Token ([`Operator::settle`]),
//! after which the caller discards the region. A word that is never finished leaves nothing behind.
//!
//! SPELL, EOW and moving the unknown word's mass to SPELL are mechanics of the vocabulary, not decisions about
//! language.

use crate::cycle::{
    apply_writes, AppliedWrites, GraphWrite, Operator, Output, Physical, Place, Settlement,
};
use crate::spell::{kernel, CharNgram, SpellParams, SpellVocab};
use crate::state::NodeId;
use crate::state::{Graph, Mode, NodeKind, Provenance, Region, StateBudgets};
use qlm_program::capability::Id;
use qlm_program::template::ContentHasher;
use std::sync::Arc;

/// The version of what a spelling step's content means. Part of its id.
pub const SPELL_STEP_SEMANTICS: &str = "qlm-block/spell-step/1";

/// Rows on a spelled word's Token node.
/// The family of the open vocabulary's rows and relations: every name of it starts with this.
pub const SPELL_PREFIX: &str = "spell.";
pub const SPELL_KEY: &str = "spell.key";
pub const SPELL_LENGTH: &str = "spell.length";
/// Rows and the relation of the word being spelled (inside its region).
pub const SPELL_QUERY: &str = "spell.query";
pub const SPELL_SYMBOL: &str = "spell.symbol";
/// The operation a spelled word's Goal records as its provenance.
pub const SPELL_OP: &str = "spell";
pub const SPELL_NEXT: &str = "spell.next";

const WORD_ROWS: &str = "spell.word.";

/// The dense type of a spelled word of `n` symbols.
pub fn spell_word(n: usize) -> String {
    format!("{WORD_ROWS}{n}")
}

fn spell_weights(m: usize) -> String {
    format!("spell.weights.{m}")
}

/// The spelling read with its data, and the content id of all of it.
#[derive(Clone, Debug)]
pub struct SpellStep {
    vocab: SpellVocab,
    ngram: Arc<CharNgram>,
    params: SpellParams,
    /// The most spelled words a document may remember (the checkpoint's declared budget), if declared.
    max_words: Option<usize>,
    id: Id,
}

/// One remembered spelling: its symbols and the Token indices of its occurrences, in order.
struct Remembered {
    word: Vec<u16>,
    at: Vec<(usize, NodeId)>,
}

impl SpellStep {
    pub fn new(
        vocab: SpellVocab,
        ngram: Arc<CharNgram>,
        params: SpellParams,
        max_words: Option<usize>,
    ) -> Result<Self, String> {
        kernel::check(&vocab, &ngram, &params)?;
        let mut h = ContentHasher::new(SPELL_STEP_SEMANTICS);
        h.n(vocab.base as u64);
        h.n(vocab.unk as u64);
        h.n(vocab.fallback as u64);
        h.n(vocab.symbols.len() as u64);
        vocab.symbols.iter().for_each(|&c| h.n(c as u64));
        for x in [params.lam, params.half, params.beta] {
            h.f64(x);
        }
        h.n(params.max_len as u64);
        match max_words {
            None => h.n(0),
            Some(n) => {
                h.n(1);
                h.n(n as u64);
            }
        }
        ngram.content_into(&mut h);
        Ok(SpellStep {
            vocab,
            ngram,
            params,
            max_words,
            id: h.finish(),
        })
    }

    pub fn vocab(&self) -> &SpellVocab {
        &self.vocab
    }
    pub fn ngram(&self) -> &CharNgram {
        &self.ngram
    }
    pub fn params(&self) -> SpellParams {
        self.params
    }

    /// The room a document of at most `max_tokens` ids needs on its graph for the spelled words' rows: every
    /// spelled word takes at least three ids (SPELL, a character, EOW), keeps a key and its length, and all the
    /// words' symbols together are fewer than the ids. A declared budget of words ([`SpellStep::max_words`])
    /// lowers it.
    pub fn document_room(&self, max_tokens: usize) -> usize {
        let words = max_tokens / 3;
        (self.max_words.map_or(words, |n| n.min(words)))
            .saturating_mul(self.vocab.base + 1)
            .saturating_add(max_tokens)
    }

    /// The declared budget of spelled words, if any.
    pub fn max_words(&self) -> Option<usize> {
        self.max_words
    }

    /// Whether the document may begin another spelled word: refused, with its cause, when the declared budget
    /// of remembered words is spent.
    pub fn room(&self, g: &Graph) -> Result<(), String> {
        let Some(max) = self.max_words else {
            return Ok(());
        };
        let held = (g.types.get(SPELL_LENGTH)).map_or(0, |t| g.dense_nodes(t).len());
        match held < max {
            true => Ok(()),
            false => Err(format!(
                "SPELL refused: the checkpoint's budget of {max} spelled words is spent"
            )),
        }
    }

    /// The Goal node of the word being spelled, if one is.
    pub fn open(&self, g: &Graph) -> Option<NodeId> {
        let t = g.types.get(SPELL_QUERY)?;
        g.dense_nodes(t).last().copied()
    }

    /// Walk the current edges once. A symbol carries no probability from an earlier
    /// path. The node count bounds a malformed cycle even for a low-level graph caller.
    pub(super) fn symbols(&self, g: &Graph, goal: NodeId) -> Result<(Vec<u16>, NodeId), String> {
        if self.open(g) != Some(goal) {
            return Err("missing active spelling goal".into());
        }
        let next = g.types.get(SPELL_NEXT).ok_or("missing spelling relation")?;
        let sym = g.types.get(SPELL_SYMBOL).ok_or("missing symbol type")?;
        let mut word = Vec::new();
        let mut at = goal;
        for _ in 0..g.len() {
            let mut edges = g.relation_edges(at, next);
            let Some(edge) = edges.next() else {
                return Ok((word, at));
            };
            if edges.next().is_some() {
                return Err("ambiguous spelling successor".into());
            }
            at = edge.dst;
            let Some([k]) = g.dense(at, sym) else {
                return Err("missing spelling symbol".into());
            };
            word.push(self.symbol(*k)?);
        }
        Err("cyclic spelling prefix".into())
    }

    /// Symbols and n-gram log probability under the current path, in push order.
    pub fn prefix(&self, g: &Graph, goal: NodeId) -> Result<(Vec<u16>, f64), String> {
        let (word, _) = self.symbols(g, goal)?;
        let log_n = self.likelihood(&word);
        Ok((word, log_n))
    }

    fn likelihood(&self, word: &[u16]) -> f64 {
        let mut log_n = 0.0;
        for (i, &k) in word.iter().enumerate() {
            let p = if i == 0 {
                kernel::ngram_at(&self.vocab, &self.ngram, &[])[k as usize]
            } else {
                self.ngram.probability(&word[..i], k)
            };
            log_n += p.ln();
        }
        log_n
    }

    /// The word being spelled, as text.
    pub fn text(&self, g: &Graph, goal: NodeId) -> Result<String, String> {
        let (w, _) = self.symbols(g, goal)?;
        Ok(w.iter().map(|&k| self.vocab.symbols[k as usize]).collect())
    }

    fn symbol(&self, k: f64) -> Result<u16, String> {
        let symbol = k as u16;
        if f64::from(symbol) != k || symbol as usize >= self.vocab.symbols.len() {
            return Err("invalid spelling symbol".into());
        }
        Ok(symbol)
    }

    fn written_row<'g>(&self, g: &'g Graph, n: NodeId) -> Result<Option<&'g [f64]>, String> {
        let Some(length) = g.types.get(SPELL_LENGTH).and_then(|t| g.dense(n, t)) else {
            return Ok(None);
        };
        let [l] = length else {
            return Err("invalid spelling length".into());
        };
        let width = *l as usize;
        if width == 0 || width as f64 != *l {
            return Err("invalid spelling length".into());
        }
        let row = g
            .types
            .get(&spell_word(width))
            .and_then(|t| g.dense(n, t))
            .filter(|r| r.len() == width)
            .ok_or("missing spelling sequence")?;
        Ok(Some(row))
    }

    fn written(&self, g: &Graph, n: NodeId) -> Result<Option<Vec<u16>>, String> {
        let Some(row) = self.written_row(g, n)? else {
            return Ok(None);
        };
        row.iter()
            .map(|&k| self.symbol(k))
            .collect::<Result<Vec<_>, _>>()
            .map(Some)
    }

    /// Validate a closed spelling even when a consumer only needs its occurrence.
    pub(super) fn written_bytes(&self, g: &Graph, n: NodeId) -> Result<Option<usize>, String> {
        let Some(row) = self.written_row(g, n)? else {
            return Ok(None);
        };
        let mut bytes = 0;
        for &k in row {
            bytes += self.vocab.symbols[self.symbol(k)? as usize].len_utf8();
        }
        Ok(Some(bytes))
    }

    /// A spelled Token's text. Missing or invalid declared symbols refuse.
    pub fn token_word(&self, g: &Graph, n: NodeId) -> Result<Option<String>, String> {
        let Some(bytes) = self.written_bytes(g, n)? else {
            return Ok(None);
        };
        let mut word = String::with_capacity(bytes);
        for &k in self.written_row(g, n)?.ok_or("missing spelling length")? {
            word.push(self.vocab.symbols[self.symbol(k)? as usize]);
        }
        Ok(Some(word))
    }

    fn candidates(g: &Graph) -> Option<crate::spell::remembered::Sequences<'static>> {
        Some(crate::spell::remembered::Sequences {
            length: g.types.get(SPELL_LENGTH)?,
            rows: WORD_ROWS,
        })
    }

    /// Occurrences are grouped by the same graph policy that reads the Goal.
    fn remembered_nodes(&self, g: &Graph) -> Result<Vec<Remembered>, String> {
        let Some(candidates) = Self::candidates(g) else {
            return Ok(vec![]);
        };
        let groups = candidates
            .occurrences(g)
            .map_err(|e| format!("spelling candidates: {e:?}"))?;
        groups
            .into_iter()
            .map(|group| {
                let n = group[0].1;
                let word = self.written(g, n)?.ok_or("missing spelling length")?;
                Ok(Remembered { word, at: group })
            })
            .collect()
    }

    /// The spellings remembered, with their occurrence counts, in first-seen order.
    pub fn remembered(&self, g: &Graph) -> Result<Vec<(String, usize)>, String> {
        Ok(self
            .remembered_nodes(g)?
            .iter()
            .map(|r| {
                let w = r.word.iter().map(|&k| self.vocab.symbols[k as usize]);
                (w.collect(), r.at.len())
            })
            .collect())
    }

    /// SPELL: opens the word's region and writes its Goal, with the position's key (from the base distribution
    /// `lp` here) and the remembered spellings' copy weights. `origin` is where the SPELL id came from. The
    /// region is bounded by what a word of at most `max_symbols` symbols needs.
    pub fn begin(
        &self,
        g: &mut Graph,
        lp: &[f64],
        origin: Option<Mode>,
        max_symbols: usize,
    ) -> Result<(Region, NodeId, AppliedWrites), String> {
        self.begin_key(g, self.key(lp)?, origin, max_symbols)
    }

    pub(super) fn key(&self, lp: &[f64]) -> Result<Vec<f64>, String> {
        if lp.len() != self.vocab.base {
            return Err("SPELL needs the base log-probabilities here".into());
        }
        let key: Vec<_> = kernel::key_of(lp).into_iter().map(f64::from).collect();
        if key.iter().any(|x| !x.is_finite()) {
            return Err("non-finite spelling key".into());
        }
        Ok(key)
    }

    pub(super) fn begin_key(
        &self,
        g: &mut Graph,
        query: Vec<f64>,
        origin: Option<Mode>,
        max_symbols: usize,
    ) -> Result<(Region, NodeId, AppliedWrites), String> {
        let e = |e: crate::state::StateError| format!("the spelled word's state: {e:?}");
        let now = g.token_nodes().len() as u64;
        let key = g.types.get(SPELL_KEY);
        let weights: Vec<f64> = (self.remembered_nodes(g)?.iter())
            .map(|r| {
                r.at.iter().fold(0.0, |x, &(i, n)| {
                    let k = key.and_then(|t| g.dense(n, t)).unwrap_or(&[]);
                    let (k, q) = (k.iter().copied(), query.iter().copied());
                    x + kernel::occurrence_weight(&self.params, now - i as u64, k, q)
                })
            })
            .collect();
        let tq = g.declare_dense(SPELL_QUERY, query.len()).map_err(e)?;
        g.declare_dense(SPELL_SYMBOL, 1).map_err(e)?;
        let tw = match weights.is_empty() {
            true => None,
            false => Some(
                g.declare_dense(&spell_weights(weights.len()), weights.len())
                    .map_err(e)?,
            ),
        };
        g.types.id(SPELL_NEXT);
        let region = g
            .open_region(StateBudgets {
                max_nodes: max_symbols + 1,
                max_edges: 1,
                // one value more: a step above may keep one value on the word in progress
                max_dense_values: query.len() + weights.len() + max_symbols + 1,
            })
            .map_err(e)?;
        let goal = Place::New(0);
        let mut writes = vec![GraphWrite::Node {
            kind: NodeKind::Goal,
            provenance: Provenance {
                mode: origin.unwrap_or(Mode::Observed),
                by: None,
                op: SPELL_OP.into(),
            },
        }];
        writes.push(GraphWrite::Row {
            at: goal.clone(),
            name: g.types.name(tq).into(),
            values: query,
        });
        if let Some(tw) = tw {
            writes.push(GraphWrite::Row {
                at: goal,
                name: g.types.name(tw).into(),
                values: weights,
            });
        }
        match apply_writes(g, None, &writes) {
            Ok(applied) => Ok((region, applied.nodes[0].1, applied)),
            Err(x) => {
                g.discard_region(&region).map_err(e)?;
                Err(format!("the spelled word's state: {x}"))
            }
        }
    }

    /// Append one character to the current chain. The symbol and its edge are atomic.
    pub fn push_symbol(
        &self,
        g: &mut Graph,
        goal: NodeId,
        tok: u32,
        origin: Option<Mode>,
    ) -> Result<AppliedWrites, String> {
        let k = (self.vocab.char_symbol(tok)).ok_or_else(|| {
            format!("token {tok} is not a character or EOW inside a spelled word")
        })?;
        let (_, last) = self.symbols(g, goal)?;
        // one list: the symbol's node, its row and the edge from the last (room for all is checked first)
        let symbol = Place::New(0);
        let writes = [
            GraphWrite::Node {
                kind: NodeKind::Result,
                provenance: Provenance {
                    mode: origin.unwrap_or(Mode::Observed),
                    by: None,
                    op: SPELL_SYMBOL.into(),
                },
            },
            GraphWrite::Row {
                at: symbol.clone(),
                name: SPELL_SYMBOL.into(),
                values: vec![k as f64],
            },
            GraphWrite::Edge {
                from: Place::Node(last),
                relation: SPELL_NEXT.into(),
                to: symbol,
                weight: 1.0,
            },
        ];
        apply_writes(g, None, &writes).map_err(|x| format!("the spelled word's state: {x}"))
    }

    /// Bound the extra multiply-adds for the complete word-start row and
    /// one observed outcome per later prefix at each context level.
    fn read_work(&self, scored: usize) -> u64 {
        let base = (self.vocab.len() + 4 * self.vocab.n_sym()) as u64;
        let levels = self.ngram.order().min(scored.saturating_add(1)) as u64;
        if scored == 0 {
            return base;
        }
        let start = self.ngram.order().min(2) as u64 * self.vocab.n_sym() as u64;
        base.saturating_add(start)
            .saturating_add((scored as u64 - 1).saturating_mul(levels))
    }

    /// The distribution over the extended vocabulary at the graph's position, from the base distribution `lp`
    /// (read in word mode only), with the Token nodes it visited.
    fn read(&self, g: &Graph, lp: &[f64]) -> Result<(Vec<f64>, usize, usize), String> {
        let Some(goal) = self.open(g) else {
            return Ok((kernel::word_mode(&self.vocab, lp)?, 0, 0));
        };
        let (cur, _) = self.symbols(g, goal)?;
        let memory = self.remembered_nodes(g)?;
        let words: Vec<&[u16]> = memory.iter().map(|r| r.word.as_slice()).collect();
        use crate::reads::Address;
        use crate::spell::remembered::Typed;
        let mut weights = Vec::new();
        if !memory.is_empty() {
            let policy = Typed {
                candidates: Self::candidates(g).ok_or("missing spelling type")?,
                row: g
                    .types
                    .get(&spell_weights(words.len()))
                    .ok_or("missing spelling weights")?,
            };
            // Scores are ranked. Join by occurrence, then reduce in the
            // same directed order as the spelling rows on the Goal.
            let mut scores: std::collections::BTreeMap<_, _> = policy
                .scores(g, goal)
                .map_err(|e| format!("spelling address: {e:?}"))?
                .into_iter()
                .collect();
            for group in &memory {
                weights.push(
                    scores
                        .remove(&group.at[0].1)
                        .ok_or("missing spelling anchor")?,
                );
            }
        }
        let (v, p) = (&self.vocab, &self.params);
        // At the length cap only EOW has support. No prefix likelihood is consumed.
        let scored = if cur.len() < p.max_len { cur.len() } else { 0 };
        let log_n = self.likelihood(&cur[..scored]);
        let out = kernel::spelling_mode(v, &self.ngram, p, &cur, log_n, &words, &weights)?;
        Ok((out, g.token_nodes().len() + cur.len() + 1, scored))
    }
}

impl Operator for SpellStep {
    fn content(&self) -> Id {
        self.id
    }
    fn apply(&self, g: &Graph, _: NodeId, _: NodeId, row: &[f64]) -> Result<Output, String> {
        let (out, nodes_read, scored) = self.read(g, row)?;
        Ok(Output {
            row: out,
            work: self.read_work(scored),
            counted: Physical {
                nodes_read: nodes_read as u64,
                held: self.vocab.len() as u64,
            },
        })
    }
    fn out_width(&self, _: usize) -> usize {
        self.vocab.len()
    }
    /// At the length cap the read no longer evaluates the prefix.
    fn work(&self) -> u64 {
        self.read_work(self.params.max_len.saturating_sub(1))
    }
    fn physical(&self, g: &Graph) -> Physical {
        let word = self.open(g).map_or(0, |n| {
            self.symbols(g, n).map_or(g.len(), |(w, _)| w.len() + 1)
        });
        Physical {
            nodes_read: (g.token_nodes().len() + word) as u64,
            held: self.vocab.len() as u64,
        }
    }
    /// At the end of a spelled word (the word is the unknown word and a spelling is open): its symbols, its
    /// length and its key, for its Token.
    fn settle(&self, g: &Graph, _: NodeId, word: u32) -> Result<Option<Settlement>, String> {
        let Some(goal) = self.open(g).filter(|_| word == self.vocab.unk) else {
            return Ok(None);
        };
        let (symbols, _) = self.symbols(g, goal)?;
        let query = (g.types.get(SPELL_QUERY))
            .and_then(|t| g.dense(goal, t))
            .ok_or("a spelled word without its key")?;
        if symbols.is_empty() {
            return Err("an empty spelled word".into());
        }
        Ok(Some(Settlement {
            rows: vec![
                (
                    spell_word(symbols.len()),
                    symbols.iter().map(|&k| k as f64).collect(),
                ),
                (SPELL_LENGTH.to_string(), vec![symbols.len() as f64]),
                (SPELL_KEY.to_string(), query.to_vec()),
            ],
            writes: Vec::new(),
        }))
    }
}
