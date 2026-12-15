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
//!   the word), followed by one Result node per accepted symbol (`spell.symbol`: the symbol and the n-gram's
//!   running log-probability of the prefix), chained by `spell.next` edges.
//!
//! **What it writes.** At SPELL the Goal ([`SpellStep::begin`]); at each character its node
//! ([`SpellStep::push_symbol`]); when the word ends, the word's rows on its new Token ([`Operator::settle`]),
//! after which the caller discards the region. A word that is never finished leaves nothing behind.
//!
//! SPELL, EOW and moving the unknown word's mass to SPELL are mechanics of the vocabulary, not decisions about
//! language.

use crate::cycle::{Operator, Output, Physical, Settlement};
use crate::spell::{kernel, CharNgram, SpellParams, SpellVocab};
use qlm_program::capability::Id;
use qlm_program::template::ContentHasher;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Graph, Mode, NodeKind, Provenance, Region, StateBudgets};
use std::sync::Arc;

/// The version of what a spelling step's content means. Part of its id.
pub const SPELL_STEP_SEMANTICS: &str = "qlm-block/spell-step/1";

/// Rows on a spelled word's Token node.
pub const SPELL_KEY: &str = "spell.key";
pub const SPELL_LENGTH: &str = "spell.length";
/// Rows and the relation of the word being spelled (inside its region).
pub const SPELL_QUERY: &str = "spell.query";
pub const SPELL_SYMBOL: &str = "spell.symbol";
pub const SPELL_NEXT: &str = "spell.next";

/// The dense type of a spelled word of `n` symbols.
pub fn spell_word(n: usize) -> String {
    format!("spell.word.{n}")
}

/// The dense type of the characters of a spelled word of `n` characters that keeps one outside the alphabet (open
/// symbols only): every character's code point, the word as it was written.
pub fn spell_literal(n: usize) -> String {
    format!("spell.literal.{n}")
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
        // hashed only when on: a step without open symbols keeps its id
        if vocab.open {
            h.n(2);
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
        // open symbols: a word that keeps a character outside the alphabet also keeps its characters as written
        let symbols = max_tokens * (1 + self.vocab.open as usize);
        (self.max_words.map_or(words, |n| n.min(words)))
            .saturating_mul(self.vocab.base + 1)
            .saturating_add(symbols)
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

    /// The symbols accepted so far in the word at `goal`, with the n-gram's log-probability of that prefix.
    pub fn prefix(&self, g: &Graph, goal: NodeId) -> (Vec<u16>, f64) {
        let (mut word, mut log_n, mut at) = (Vec::new(), 0.0, goal);
        let (Some(next), Some(sym)) = (g.types.get(SPELL_NEXT), g.types.get(SPELL_SYMBOL)) else {
            return (word, log_n);
        };
        while let Some(e) = g.out_edges(at).iter().find(|e| e.rel == next) {
            at = e.dst;
            let Some(&[k, l]) = g.dense(at, sym).and_then(|r| <&[f64; 2]>::try_from(r).ok()) else {
                break;
            };
            // a character outside the alphabet (open symbols) is kept as -(code point + 1); prediction reads its fallback
            word.push(if k < 0.0 {
                self.vocab.fallback as u16
            } else {
                k as u16
            });
            log_n = l;
        }
        (word, log_n)
    }

    /// The characters of the word being spelled, as written (open symbols keep the ones outside the alphabet).
    fn prefix_chars(&self, g: &Graph, goal: NodeId) -> Vec<char> {
        let (mut out, mut at) = (Vec::new(), goal);
        let (Some(next), Some(sym)) = (g.types.get(SPELL_NEXT), g.types.get(SPELL_SYMBOL)) else {
            return out;
        };
        while let Some(e) = g.out_edges(at).iter().find(|e| e.rel == next) {
            at = e.dst;
            let Some(&[k, _]) = g.dense(at, sym).and_then(|r| <&[f64; 2]>::try_from(r).ok()) else {
                break;
            };
            out.push(match k < 0.0 {
                true => char::from_u32((-k - 1.0) as u32)
                    .unwrap_or(self.vocab.symbols[self.vocab.fallback]),
                false => self.vocab.symbols[k as usize],
            });
        }
        out
    }

    /// The word being spelled, as text.
    pub fn text(&self, g: &Graph, goal: NodeId) -> String {
        self.prefix_chars(g, goal).into_iter().collect()
    }

    /// The spelled word Token `n` stands for, if it is one.
    pub fn token_word(&self, g: &Graph, n: NodeId) -> Option<String> {
        let len = g.types.get(SPELL_LENGTH)?;
        let &[l] = <&[f64; 1]>::try_from(g.dense(n, len)?).ok()?;
        if let Some(lit) = (g.types.get(&spell_literal(l as usize))).and_then(|t| g.dense(n, t)) {
            return Some(
                lit.iter()
                    .filter_map(|&c| char::from_u32(c as u32))
                    .collect(),
            );
        }
        let row = g.dense(n, g.types.get(&spell_word(l as usize))?)?;
        Some((row.iter().map(|&k| self.vocab.symbols[k as usize])).collect())
    }

    /// The remembered spellings in first-seen order, each with its occurrences.
    fn remembered_nodes(&self, g: &Graph) -> Vec<Remembered> {
        let mut out: Vec<Remembered> = Vec::new();
        let Some(len) = g.types.get(SPELL_LENGTH) else {
            return out;
        };
        for (i, &n) in g.token_nodes().iter().enumerate() {
            let Some(&[l]) = g.dense(n, len).and_then(|r| <&[f64; 1]>::try_from(r).ok()) else {
                continue;
            };
            let Some(row) = (g.types.get(&spell_word(l as usize))).and_then(|t| g.dense(n, t))
            else {
                continue;
            };
            let word: Vec<u16> = row.iter().map(|&k| k as u16).collect();
            match out.iter_mut().find(|r| r.word == word) {
                Some(r) => r.at.push((i, n)),
                None => out.push(Remembered {
                    word,
                    at: vec![(i, n)],
                }),
            }
        }
        out
    }

    /// The spellings remembered, with their occurrence counts, in first-seen order.
    pub fn remembered(&self, g: &Graph) -> Vec<(String, usize)> {
        (self.remembered_nodes(g).iter())
            .map(|r| {
                let w = r.word.iter().map(|&k| self.vocab.symbols[k as usize]);
                (w.collect(), r.at.len())
            })
            .collect()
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
    ) -> Result<(Region, NodeId), String> {
        let e = |e: qlm_wgraph::StateError| format!("the spelled word's state: {e:?}");
        if lp.len() != self.vocab.base {
            return Err("SPELL needs the base log-probabilities here".into());
        }
        let query: Vec<f64> = kernel::key_of(lp).iter().map(|&x| x as f64).collect();
        let now = g.token_nodes().len() as u64;
        let key = g.types.get(SPELL_KEY);
        let weights: Vec<f64> = (self.remembered_nodes(g).iter())
            .map(|r| {
                r.at.iter().fold(0.0, |x, &(i, n)| {
                    let k = key.and_then(|t| g.dense(n, t)).unwrap_or(&[]);
                    let (k, q) = (k.iter().copied(), query.iter().copied());
                    x + kernel::occurrence_weight(&self.params, now - i as u64, k, q)
                })
            })
            .collect();
        let tq = g.declare_dense(SPELL_QUERY, query.len()).map_err(e)?;
        g.declare_dense(SPELL_SYMBOL, 2).map_err(e)?;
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
                max_dense_values: query.len() + weights.len() + 2 * max_symbols + 1,
            })
            .map_err(e)?;
        let written = (|| {
            let prov = Provenance {
                mode: origin.unwrap_or(Mode::Observed),
                by: None,
                op: "spell".into(),
            };
            let goal = g.add_node(NodeKind::Goal, prov).map_err(e)?;
            g.set_dense(goal, tq, &query).map_err(e)?;
            if let Some(tw) = tw {
                g.set_dense(goal, tw, &weights).map_err(e)?;
            }
            Ok(goal)
        })();
        match written {
            Ok(goal) => Ok((region, goal)),
            Err(x) => {
                g.discard_region(&region).map_err(e)?;
                Err(x)
            }
        }
    }

    /// A character of the word at `goal`: one node after the last, with the symbol and the n-gram's running
    /// log-probability. All or nothing: room for the node and its edge is checked before anything is written
    /// (the region [`SpellStep::begin`] opened holds two values for every node it allows).
    pub fn push_symbol(
        &self,
        g: &mut Graph,
        goal: NodeId,
        tok: u32,
        origin: Option<Mode>,
        literal: Option<char>,
    ) -> Result<(), String> {
        let e = |e: qlm_wgraph::StateError| format!("the spelled word's state: {e:?}");
        let k = (self.vocab.char_symbol(tok)).ok_or_else(|| {
            format!("token {tok} is not a character or EOW inside a spelled word")
        })?;
        let (prefix, log_n) = self.prefix(g, goal);
        let ng = kernel::ngram_at(&self.vocab, &self.ngram, &prefix);
        let (sym, next) = (g.types.get(SPELL_SYMBOL), g.types.get(SPELL_NEXT));
        let (sym, next) = sym.zip(next).ok_or("a spelled word that was not begun")?;
        let mut last = goal;
        while let Some(e) = g.out_edges(last).iter().find(|e| e.rel == next) {
            last = e.dst;
        }
        g.room_for(1, &[(last, 1)]).map_err(e)?;
        let prov = Provenance {
            mode: origin.unwrap_or(Mode::Observed),
            by: None,
            op: "spell.symbol".into(),
        };
        let n = g.add_node(NodeKind::Result, prov).map_err(e)?;
        let kept = literal.map_or(k as f64, |c| -(c as u32 as f64) - 1.0);
        g.set_dense(n, sym, &[kept, log_n + ng[k].ln()])
            .map_err(e)?;
        g.add_edge(last, next, n, 1.0).map_err(e)
    }

    /// The distribution over the extended vocabulary at the graph's position, from the base distribution `lp`
    /// (read in word mode only), with the Token nodes it visited.
    fn read(&self, g: &Graph, lp: &[f64]) -> Result<(Vec<f64>, usize), String> {
        let Some(goal) = self.open(g) else {
            return Ok((kernel::word_mode(&self.vocab, lp)?, 0));
        };
        let (cur, log_n) = self.prefix(g, goal);
        let memory = self.remembered_nodes(g);
        let words: Vec<&[u16]> = memory.iter().map(|r| r.word.as_slice()).collect();
        let weights = (g.types.get(&spell_weights(words.len())))
            .and_then(|t| g.dense(goal, t))
            .unwrap_or(&[]);
        if weights.len() != words.len() {
            return Err(
                "the spelled word's copy weights do not match the remembered spellings".into(),
            );
        }
        let (v, p) = (&self.vocab, &self.params);
        let out = kernel::spelling_mode(v, &self.ngram, p, &cur, log_n, &words, weights)?;
        Ok((out, g.token_nodes().len() + cur.len() + 1))
    }
}

impl Operator for SpellStep {
    fn content(&self) -> Id {
        self.id
    }
    fn apply(&self, g: &Graph, _: NodeId, _: NodeId, row: &[f64]) -> Result<Output, String> {
        let (out, nodes_read) = self.read(g, row)?;
        Ok(Output {
            row: out,
            work: self.work(),
            counted: Physical {
                nodes_read: nodes_read as u64,
                held: self.vocab.len() as u64,
            },
        })
    }
    fn out_width(&self, _: usize) -> usize {
        self.vocab.len()
    }
    /// One pass over the extended vocabulary, and the mixture over the alphabet.
    fn work(&self) -> u64 {
        (self.vocab.len() + 4 * self.vocab.n_sym()) as u64
    }
    fn physical(&self, g: &Graph) -> Physical {
        let word = self.open(g).map_or(0, |n| self.prefix(g, n).0.len() + 1);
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
        let (symbols, _) = self.prefix(g, goal);
        let query = (g.types.get(SPELL_QUERY))
            .and_then(|t| g.dense(goal, t))
            .ok_or("a spelled word without its key")?;
        if symbols.is_empty() {
            return Err("an empty spelled word".into());
        }
        // the word as written, only when it keeps a character outside the alphabet (open symbols)
        let chars = self.prefix_chars(g, goal);
        let literal = (chars.iter().zip(&symbols))
            .any(|(&c, &k)| self.vocab.symbols[k as usize] != c)
            .then(|| {
                (
                    spell_literal(chars.len()),
                    chars.iter().map(|&c| c as u32 as f64).collect(),
                )
            });
        Ok(Some(Settlement {
            rows: literal
                .into_iter()
                .chain([
                    (
                        spell_word(symbols.len()),
                        symbols.iter().map(|&k| k as f64).collect(),
                    ),
                    (SPELL_LENGTH.to_string(), vec![symbols.len() as f64]),
                    (SPELL_KEY.to_string(), query.to_vec()),
                ])
                .collect(),
            writes: Vec::new(),
        }))
    }
}
