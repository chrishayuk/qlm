//! The frame's records, addressed on the graph (T3): a quantity is written once, as a **mention** node, the first time a
//! read needs the closed segment that holds it, and every later read addresses that node. Nothing parses a closed
//! segment twice. A segment's mentions are its quantities in order. Each mention is a Quantity node: its value, whether
//! it is a number word, whether the question filter leaves it out, and its token offset in its word. A `mentions` edge
//! from the Token of the word that says it reaches it. A mention whose words are a span that says a committed Result
//! has an `is` edge to that Result, and the read's operand is the Result: identity, not a match by value.
//!
//! **Text-authoritative, still** (named and counted):
//! - the trailing segment of a frame, not yet closed, is parsed for each read and not written;
//! - the truncated first segment of a frame that has no label (a window), likewise;
//! - the tokens around a record, which the scorer's templates read (until T2).
//!
//! A frame whose words do not split into its tokens one by one is refused ([`FrameRefusal::Split`]): no read is made
//! from text the graph cannot place (T1.2c-b; the whole-frame parse it replaces fired 0 times on the gate texts).
//!
//! **Assumption (T4 removes it):** segments end at a sentence end or at a frame label pair (`label sep`), the QA
//! frame's own boundary, so that a labelled frame starts on a segment boundary.
//!
//! The frame's records equal the whole-frame parse of the frame's tokens (same records, same order), shown over every
//! prefix of the gate texts (tests/t3_segments.rs). Edits to the graph take effect at the next read: a word start is
//! read once.

use super::*;
use crate::cycle::identity::{self, IdentityReason};
use crate::cycle::{apply_writes, GraphWrite, Place, WriteRefusal};
use crate::quantity::graph::QuantityOp;
use crate::quantity::mention::{frame_records, parse_segment, question, FrameSegment, Mention};
use crate::quantity::{QuantityLexicon, Record};
use qlm_wgraph::basics::TypeId;
use std::ops::Range;

/// Edge: Token → each quantity mention its word says.
pub const MENTIONS: &str = "numeric.mentions";
/// Boolean attribute of a mention: written as a number word.
/// The family of a quantity mention's attributes: every name of it starts with this.
pub const MENTION_PREFIX: &str = "mention/";
pub const MENTION_WORD: &str = "mention/word";
/// Boolean attribute of a mention: left out when its segment is the frame's question.
pub const MENTION_SKIP: &str = "mention/skip_in_question";
/// Integer attribute of a mention: its token's offset in its word.
pub const MENTION_OFFSET: &str = "mention/offset";
/// Integer attribute of a segment's last Token: a bit for each segment ending in that word whose mentions are written
/// (bit `offset`, the token offset of the segment's last token in the word). Keyed per segment, so several segments
/// that end in one word (a word with two sentence-end tokens) each keep their mark. An attribute takes no state
/// budget.
pub const SEGMENT: &str = "numeric.segment";

/// The mention types, interned once (names declared above, nowhere else).
#[derive(Clone, Copy, Debug)]
pub struct MentionTypes {
    pub mentions: TypeId,
    pub word: TypeId,
    pub skip: TypeId,
    pub offset: TypeId,
}

impl MentionTypes {
    pub fn intern(g: &mut Graph) -> MentionTypes {
        MentionTypes {
            mentions: g.types.id(MENTIONS),
            word: g.types.id(MENTION_WORD),
            skip: g.types.id(MENTION_SKIP),
            offset: g.types.id(MENTION_OFFSET),
        }
    }
    pub fn lookup(g: &Graph) -> Option<MentionTypes> {
        let t = |n: &str| g.types.get(n);
        Some(MentionTypes {
            mentions: t(MENTIONS)?,
            word: t(MENTION_WORD)?,
            skip: t(MENTION_SKIP)?,
            offset: t(MENTION_OFFSET)?,
        })
    }
}

/// A token of the frame: its word (index in the document) and its offset in that word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct At {
    word: usize,
    offset: usize,
}

/// Why a frame's read is refused (typed; the request boundary reports it as its message).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FrameRefusal {
    /// The frame's words, each split alone, do not give the frame's tokens one by one (from token `at` on, or in
    /// number: `placed` of `tokens`), so its records cannot be placed on the graph.
    Split {
        at: usize,
        placed: usize,
        tokens: usize,
    },
    /// A closed segment's mentions do not fit the graph's budgets (`mentions` nodes, or their edges on the Tokens),
    /// or its last token's offset `offset` is past the segment mark. Never read from the text instead (plan #218: no
    /// silent fallbacks).
    Room {
        word: usize,
        mentions: usize,
        offset: usize,
    },
    /// The saying that covers word `word` expresses Results with that value, and every one of them has zero (or no
    /// finite) weight: nothing supports it, and no weight is invented (deferred-commitment.md, minimum semantics 2).
    Unsupported { word: usize },
    /// A Token names mention `mention`, which is no longer current (a mention edit re-points the Token in the list
    /// that supersedes it, so the graph is damaged): never read as what the Token says now.
    NotCurrent {
        mention: NodeId,
        cause: crate::slots::NotCurrentCause,
    },
    /// Whether a mention's Result is current could not be decided: the read is refused, never given either answer.
    Eligibility(crate::cycle::selection::EligibilityError),
}

impl From<crate::cycle::selection::EligibilityError> for FrameRefusal {
    fn from(e: crate::cycle::selection::EligibilityError) -> Self {
        FrameRefusal::Eligibility(e)
    }
}

impl std::fmt::Display for FrameRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FrameRefusal::Split { at, placed, tokens } => write!(
                f,
                "{SPLIT_REFUSED}: placed {placed} of {tokens} tokens, the first difference at token {at}"
            ),
            FrameRefusal::Eligibility(e) => write!(f, "the numeric read: {e}"),
            FrameRefusal::Room {
                word,
                mentions,
                offset,
            } => write!(
                f,
                "{ROOM_REFUSED}: {mentions} mentions of the segment ending at word {word} (offset {offset})"
            ),
            FrameRefusal::NotCurrent { mention, cause } => {
                write!(f, "{HISTORY_REFUSED}: mention {mention} is {cause}")
            }
            FrameRefusal::Unsupported { word } => write!(f, "{UNSUPPORTED_REFUSED}: at word {word}"),
        }
    }
}

impl From<FrameRefusal> for String {
    fn from(r: FrameRefusal) -> String {
        r.to_string()
    }
}

/// The message of [`FrameRefusal::Room`].
pub const ROOM_REFUSED: &str =
    "a closed segment's mentions do not fit the graph's budgets; no numeric read is made";
/// The message of [`FrameRefusal::Unsupported`].
pub const UNSUPPORTED_REFUSED: &str =
    "a saying whose every explanation has zero weight; no numeric read is made";
/// The message of [`FrameRefusal::NotCurrent`].
pub const HISTORY_REFUSED: &str =
    "a Token names a mention that is no longer current; no numeric read is made";
/// The message of [`FrameRefusal::Split`].
pub const SPLIT_REFUSED: &str =
    "the frame's words do not split into its tokens one by one; no numeric read is made";

/// Each of `tokens` placed at its word and offset: the words of `range` (`end_word` left out), each split alone by
/// `split`, must give `tokens` one by one, else the frame is refused.
pub(crate) fn split_words(
    words: &[String],
    range: Range<usize>,
    end_word: &str,
    tokens: &[String],
    split: impl Fn(&str) -> Vec<String>,
) -> Result<Vec<At>, FrameRefusal> {
    let mut at = Vec::with_capacity(tokens.len());
    let refuse = |placed: usize| FrameRefusal::Split {
        at: placed,
        placed,
        tokens: tokens.len(),
    };
    for i in range.filter(|&i| words[i] != end_word) {
        for (offset, t) in split(&words[i]).into_iter().enumerate() {
            if tokens.get(at.len()) != Some(&t) {
                return Err(refuse(at.len()));
            }
            at.push(At { word: i, offset });
        }
    }
    match at.len() == tokens.len() {
        true => Ok(at),
        false => Err(refuse(at.len())),
    }
}

/// The most token offsets a word's segment mark holds (one bit each in an i64): a segment ending past it is not
/// marked, so it stays parsed for its read.
const MARK_BITS: usize = 62;

/// The segment mark of a word with the bit for token offset `offset` set (None: the offset is past the mark).
fn with_bit(mark: Option<&Value>, offset: usize) -> Result<Option<Value>, String> {
    if offset > MARK_BITS {
        return Ok(None);
    }
    let bit = 1i64 << offset;
    match mark {
        None => Ok(Some(Value::int(bit))),
        Some(Value::Int(m)) => {
            let m = num_traits::ToPrimitive::to_i64(m).ok_or("a segment mark out of range")?;
            Ok(Some(Value::int(m | bit)))
        }
        Some(v) => Err(format!("a segment mark that is not an integer: {v}")),
    }
}

/// Whether a word's segment mark has the bit for token offset `offset`.
fn has_bit(mark: Option<&Value>, offset: usize) -> bool {
    match mark {
        Some(Value::Int(m)) if offset <= MARK_BITS => {
            num_traits::ToPrimitive::to_i64(m).is_some_and(|m| m >> offset & 1 == 1)
        }
        _ => false,
    }
}

/// Where a segment's mentions come from.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Source {
    /// Written on the graph: read from the mention nodes.
    Graph,
    /// Closed but not yet written: parsed here, written by [`NumericStep::write_mentions`].
    Pending,
    /// Not closed (the trailing segment, or a window's truncated first one): parsed for this read only.
    Text,
}

#[derive(Clone, Copy)]
struct Binding {
    mention: NodeId,
    operand: NodeId,
}

struct Segment {
    range: Range<usize>,
    source: Source,
    mentions: Vec<Mention>,
    /// The mention and the operand it currently supplies, in segment order.
    nodes: Vec<Option<Binding>>,
}

/// A frame's state as a read takes it: the frame's words, its text and tokens, its records, and each record's node on
/// the graph (None: parsed for this read; [`write_records_bound`] writes it in the read's region).
pub(crate) struct FrameState {
    pub range: Range<usize>,
    pub text: String,
    pub state: QuantityState,
    pub nodes: Vec<Option<NodeId>>,
    /// Each record's word in the document.
    pub words: Vec<usize>,
    tokens_at: Vec<At>,
    segments: Vec<Segment>,
    /// Each record's (segment, mention).
    from: Vec<(usize, usize)>,
}

impl FrameState {
    /// Preserve record order, including repeated uses. An open segment has no
    /// written binding. Only a resolved identity replaces its mention as input.
    pub(crate) fn resolved_uses(&self) -> impl Iterator<Item = NodeId> + '_ {
        self.from.iter().filter_map(|&(s, m)| {
            let b = self.segments[s].nodes[m]?;
            (b.operand != b.mention).then_some(b.mention)
        })
    }
}

impl NumericStep {
    /// The frame of `words` (the document's, to the word start read) and its records, addressed on `g` where its
    /// segments' mentions are written. Reads the graph only.
    pub(super) fn frame_state(
        &self,
        g: &Graph,
        words: &[String],
        anchors: &[NodeId],
    ) -> Result<FrameState, String> {
        let lex: &QuantityLexicon = &self.bound.lexicon;
        let range = frame(words, lex);
        let text = frame_text(&words[range.clone()], &self.cfg.end_word);
        let tokens = self.cfg.tokens.split(&text);
        let tokens_at = split_words(words, range.clone(), &self.cfg.end_word, &tokens, |w| {
            self.cfg.tokens.split(w)
        })?;
        let types = MentionTypes::lookup(g);
        let sentences = crate::quantity::mention::sentences(&tokens, lex);
        let mut segments = Vec::with_capacity(sentences.len());
        for s in sentences {
            let closed = lex.sentence_end.contains(&tokens[s.end - 1])
                && (s.start > 0 || self.starts_segment(words, range.start));
            let written =
                closed && types.is_some() && self.segment_written(g, anchors, tokens_at[s.end - 1]);
            let seg = match (closed, written) {
                (true, true) => {
                    let t = types.expect("looked up");
                    let found = self.mentions_of(g, anchors, &t, &tokens_at, s.clone())?;
                    let (mentions, nodes) = found.into_iter().unzip();
                    Segment {
                        range: s,
                        source: Source::Graph,
                        mentions,
                        nodes,
                    }
                }
                (closed, _) => {
                    let mentions = parse_segment(&tokens[s.clone()], lex, &self.alu)?;
                    let nodes = vec![None; mentions.len()];
                    let source = if closed {
                        Source::Pending
                    } else {
                        Source::Text
                    };
                    Segment {
                        range: s,
                        source,
                        mentions,
                        nodes,
                    }
                }
            };
            segments.push(seg);
        }
        let views: Vec<FrameSegment> = (segments.iter())
            .map(|s| FrameSegment {
                tokens: &tokens[s.range.clone()],
                mentions: &s.mentions,
            })
            .collect();
        let q = question(&views, lex);
        let recs = frame_records(&views, lex);
        let from: Vec<(usize, usize)> = recs.iter().map(|r| (r.segment, r.mention)).collect();
        let nodes = from
            .iter()
            .map(|&(s, m)| segments[s].nodes[m].map(|b| b.operand))
            .collect();
        let record_words = (recs.iter())
            .map(|r| tokens_at[segments[r.segment].range.start + r.record.position].word)
            .collect();
        let state = QuantityState {
            sentences: segments.iter().map(|s| s.range.clone()).collect(),
            question: q,
            records: recs.into_iter().map(|r| r.record).collect::<Vec<Record>>(),
            tokens,
        };
        Ok(FrameState {
            range,
            text,
            state,
            nodes,
            words: record_words,
            tokens_at,
            segments,
            from,
        })
    }

    /// Writes the mentions of the frame's closed segments that are not yet written (once: each segment's last Token
    /// is then marked), and gives their records those nodes. A segment the graph has no room for stays parsed for
    /// this read (nothing of it is written). Outside any region: the caller has checked that none is open.
    pub(super) fn write_mentions(
        &self,
        g: &mut Graph,
        nodes: &[NodeId],
        f: &mut FrameState,
    ) -> Result<(), String> {
        if !f.segments.iter().any(|s| s.source == Source::Pending) {
            return Ok(());
        }
        let qt = QuantityTypes::intern(g);
        let mt = MentionTypes::intern(g);
        let seg_t = g.types.id(SEGMENT);
        for si in 0..f.segments.len() {
            if f.segments[si].source != Source::Pending {
                continue;
            }
            let s = &f.segments[si];
            let last = f.tokens_at[s.range.end - 1];
            let anchors: Vec<At> = (s.mentions.iter())
                .map(|m| f.tokens_at[s.range.start + m.position])
                .collect();
            if last.word >= nodes.len() || anchors.iter().any(|a| a.word >= nodes.len()) {
                return Err("a segment's token beyond the document's Token nodes".into());
            }
            // each mention's identity: every Result its saying holds (D2: none, one, or an unresolved set)
            let mut used: Vec<NodeId> = Vec::new();
            let mut identities: Vec<Vec<(NodeId, f64)>> = Vec::with_capacity(anchors.len());
            for (m, a) in s.mentions.iter().zip(&anchors) {
                let held = self.said_results(g, nodes, &qt, a.word, &m.value, &used)?;
                used.extend(held.iter().map(|r| r.0));
                identities.push(held);
            }
            let mark = with_bit(g.attr(nodes[last.word], seg_t), last.offset)?;
            let room = FrameRefusal::Room {
                word: last.word,
                mentions: s.mentions.len(),
                offset: last.offset,
            };
            let Some(mark) = mark else {
                return Err(room.into());
            };
            let segment: Vec<MentionWrite> = (s.mentions.iter().zip(&anchors).zip(&identities))
                .map(|((m, a), held)| MentionWrite {
                    value: m.value.clone(),
                    word: m.word,
                    skip: m.skip_in_question,
                    offset: a.offset,
                    anchor: nodes[a.word],
                    held,
                })
                .collect();
            let types = (&qt, &mt, seg_t);
            let written: Vec<Option<Binding>> =
                write_segment(g, types, &segment, nodes[last.word], mark)
                    .map_err(|e| match e {
                        WriteRefusal::Budget(_) => String::from(room),
                        e => format!("the quantity mentions: {e}"),
                    })?
                    .into_iter()
                    .map(|n| binding(g, n).map(Some))
                    .collect::<Result<_, _>>()?;
            let seg = &mut f.segments[si];
            seg.source = Source::Graph;
            seg.nodes = written;
        }
        for (i, &(s, m)) in f.from.iter().enumerate() {
            f.nodes[i] = f.segments[s].nodes[m].map(|b| b.operand);
        }
        Ok(())
    }

    /// Whether the frame starting at word `start` starts a segment: at the document's start, after a frame label
    /// pair, or after a sentence end (the last token of the nearest earlier word that has tokens).
    fn starts_segment(&self, words: &[String], start: usize) -> bool {
        let lex = &self.bound.lexicon;
        if start == 0 {
            return true;
        }
        if start >= 2
            && lex.frame_labels.contains(&words[start - 2])
            && words[start - 1] == lex.label_sep
        {
            return true;
        }
        let earlier = (words[..start].iter().rev())
            .filter(|w| **w != self.cfg.end_word)
            .map(|w| self.cfg.tokens.split(w))
            .find(|t| !t.is_empty());
        earlier.is_some_and(|t| t.last().is_some_and(|x| lex.sentence_end.contains(x)))
    }

    /// Whether the segment ending at token `last` has its mentions written (its last Token's mark has its bit).
    fn segment_written(&self, g: &Graph, nodes: &[NodeId], last: At) -> bool {
        let (Some(t), Some(&n)) = (g.types.get(SEGMENT), nodes.get(last.word)) else {
            return false;
        };
        has_bit(g.attr(n, t), last.offset)
    }

    /// A written segment's mentions, in order, read from the graph (values from the nodes: what the graph holds is
    /// what is read), each with its node (the Result it is, when it has an `is` edge).
    fn mentions_of(
        &self,
        g: &Graph,
        nodes: &[NodeId],
        t: &MentionTypes,
        tokens_at: &[At],
        s: Range<usize>,
    ) -> Result<Vec<(Mention, Option<Binding>)>, String> {
        let qt = QuantityTypes::lookup(g).ok_or("mentions without quantity types")?;
        let (first, last) = (tokens_at[s.start].word, tokens_at[s.end - 1].word);
        let mut out: Vec<(usize, Mention, Option<Binding>)> = Vec::new();
        for w in first..=last {
            for e in g.edges(nodes[w], t.mentions) {
                let m = e.dst;
                let offset = match g.attr(m, t.offset) {
                    Some(Value::Int(o)) => {
                        num_traits::ToPrimitive::to_usize(o).ok_or("a bad mention offset")?
                    }
                    _ => return Err("a mention without its offset".into()),
                };
                let at = At { word: w, offset };
                let Some(k) = s.clone().find(|&k| tokens_at[k] == at) else {
                    continue; // a mention of another segment of this word
                };
                if let Some(cause) = crate::slots::not_current(g, m) {
                    return Err(FrameRefusal::NotCurrent { mention: m, cause }.into());
                }
                let node = binding(g, m)?.operand;
                let value = g
                    .attr(node, qt.value)
                    .cloned()
                    .ok_or("a mention without a value")?;
                let flag = |ty| g.attr(m, ty) == Some(&Value::Bool(true));
                let mention = Mention {
                    value,
                    position: k - s.start,
                    word: flag(t.word),
                    skip_in_question: flag(t.skip),
                };
                out.push((
                    k,
                    mention,
                    Some(Binding {
                        mention: m,
                        operand: node,
                    }),
                ));
            }
        }
        out.sort_by_key(|x| x.0);
        if out.windows(2).any(|w| w[0].0 == w[1].0) {
            return Err("two mentions of one token".into());
        }
        Ok(out.into_iter().map(|(_, m, n)| (m, n)).collect())
    }

    /// The Results the words at `word` say with `value`, each with the saying's (unnormalised) evidence weight: `word` lies in
    /// a said span (the earliest covering it) that the session produced, whose saying has that value; the Results
    /// are those it expresses with that value that are neither rejected nor expired nor already `used` by an earlier
    /// mention of the segment, in the saying's edge order. Several is the normal case under deferred commitment
    /// (D2): nothing is chosen among them. A span lies in one segment, so this is per frame too. Words stated in the
    /// input text, or pushed without an origin, are never a Result: an equal value is not the same quantity.
    fn said_results(
        &self,
        g: &Graph,
        nodes: &[NodeId],
        t: &QuantityTypes,
        word: usize,
        value: &Value,
        used: &[NodeId],
    ) -> Result<Vec<(NodeId, f64)>, FrameRefusal> {
        let yes = Some(&Value::Bool(true));
        let Some(author) = g.types.get(super::author::SAID_AUTHOR) else {
            return Ok(vec![]);
        };
        let saying = (0..=word).find_map(|i| {
            let n = nodes[i];
            g.attr(n, t.said_value)?;
            if !(g.attr(n, author).and_then(super::author::decode))
                .is_some_and(super::author::produced)
            {
                return None;
            }
            let len = match g.attr(n, t.length) {
                Some(Value::Int(l)) => num_traits::ToPrimitive::to_usize(l)?,
                _ => return None,
            };
            (word < i + len && g.attr(n, t.said_value) == Some(value)).then_some(n)
        });
        let Some(saying) = saying else {
            return Ok(vec![]);
        };
        let mut held: Vec<(NodeId, f64)> = Vec::new();
        for e in g.edges(saying, t.expresses) {
            // an expressed Result explains the saying whether or not it was committed
            let candidate = g.attr(e.dst, t.rejected) != yes
                && g.attr(e.dst, t.expired) != yes
                && g.attr(e.dst, t.value) == Some(value)
                && !used.contains(&e.dst);
            // history (computed from a version an edit has since superseded) is never an operand (C6)
            if candidate && crate::cycle::selection::is_eligible(g, e.dst)? {
                held.push((e.dst, e.weight));
            }
        }
        if held.is_empty() {
            return Ok(held);
        }
        // the saying's weights are the evidence, kept unnormalised (identity::resolve is the one normaliser). A
        // Result with no evidence (a weight not finite and above zero) is no candidate; with none left nothing
        // supports any of them, and the read is refused rather than given invented weights
        let held: Vec<(NodeId, f64)> = (held.into_iter())
            .filter(|r| r.1.is_finite() && r.1 > 0.0)
            .collect();
        if held.is_empty() {
            return Err(FrameRefusal::Unsupported { word });
        }
        Ok(held)
    }
}

/// The node a mention stands for as an operand, given its identities: the one Result it is when its identity is
/// resolved (T3: identity is the node), else the mention itself, whose weighted `is` edges keep every Result its
/// saying holds (D2: an unresolved identity waits; nothing is chosen among equal-valued witnesses), or that has none.
/// One mention of a closed segment, as written ([`write_segment`]).
struct MentionWrite<'a> {
    value: Value,
    word: bool,
    skip: bool,
    offset: usize,
    /// The Token whose `mentions` edge names it.
    anchor: NodeId,
    /// Its identity: every Result its saying holds (D2: none, one, or an unresolved set).
    held: &'a [(NodeId, f64)],
}

/// Writes a closed segment's mentions as one checked list (C1): each mention node with its value, word, skip and
/// offset attributes, its anchor Token's `mentions` edge and its identity set, then `mark` on the segment's last
/// Token `last`. Budgets are the list's own exact check: each mentions edge counts on its anchor and each identity
/// edge on its new mention, at every point of the list. A refusal writes nothing. Returns the mention nodes in order.
fn write_segment(
    g: &mut Graph,
    (qt, mt, seg_t): (&QuantityTypes, &MentionTypes, TypeId),
    segment: &[MentionWrite],
    last: NodeId,
    mark: Value,
) -> Result<Vec<NodeId>, WriteRefusal> {
    let name = |t: TypeId| g.types.name(t).to_string();
    let mut w = Vec::with_capacity(segment.len() * 7 + 1);
    for (i, m) in segment.iter().enumerate() {
        let at = Place::New(i);
        let attr = |t: TypeId, value: Value| GraphWrite::Attr {
            at: at.clone(),
            name: name(t),
            value,
        };
        w.push(GraphWrite::Node {
            kind: NodeKind::Quantity,
            provenance: QuantityOp::Mention.observed(),
        });
        w.push(attr(qt.value, m.value.clone()));
        w.push(attr(mt.word, Value::Bool(m.word)));
        w.push(attr(mt.skip, Value::Bool(m.skip)));
        w.push(attr(mt.offset, Value::int(m.offset as i64)));
        w.push(GraphWrite::Edge {
            from: Place::Node(m.anchor),
            relation: name(mt.mentions),
            to: at.clone(),
            weight: 1.0,
        });
        if !m.held.is_empty() {
            let candidates = (m.held.iter())
                .map(|&(r, w)| (Place::Node(r), w, IdentityReason::Said))
                .collect();
            w.push(GraphWrite::Identity {
                mention: at,
                candidates,
            });
        }
    }
    w.push(GraphWrite::Attr {
        at: Place::Node(last),
        name: name(seg_t),
        value: mark,
    });
    let applied = apply_writes(g, None, &w)?;
    Ok(applied.nodes.iter().map(|&(_, n)| n).collect())
}

/// Freshly written and reconstructed mentions both use the same retained
/// graph revision. Equal alternatives remain a mention, never a tie break.
fn binding(g: &Graph, mention: NodeId) -> Result<Binding, String> {
    let mut operand = mention;
    if let Some(pin) = identity::revision(g, mention).map_err(|e| e.to_string())? {
        let set = identity::revision_candidates(g, mention, pin).map_err(|e| e.to_string())?;
        if set.len() == 1 {
            operand = identity::reference::target(g, pin)
                .map_err(|e| format!("identity demand {e:?}"))?;
        } else {
            let qt = QuantityTypes::lookup(g).ok_or("mentions without quantity types")?;
            // Eligibility cannot resolve an identity set. In particular,
            // losing the last alternative must not turn a derived value
            // into an independent observation.
            for c in set {
                if !crate::cycle::selection::is_eligible(g, c.node).map_err(|e| e.to_string())? {
                    return Err(format!(
                        "ineligible identity {} for mention {mention}",
                        c.node
                    ));
                }
                if g.attr(c.node, qt.value) != g.attr(mention, qt.value) {
                    return Err("a mention whose identities differ in value from it".into());
                }
            }
        }
    }
    Ok(Binding { mention, operand })
}

#[cfg(test)]
#[path = "frame_state_tests.rs"]
mod tests;
