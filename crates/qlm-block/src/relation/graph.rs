//! The relation read on the working graph.
//!
//! **Written** when a word is accepted, one Token at a time ([`settle`]): a numeral's mention (a Quantity node), and
//! the weighted role edges between a quantity and the words of its sentence. Every edge leaves the new Token
//! ([`AFTER`]: the word stands after the quantity) or the new mention ([`BEFORE`]), so the room it takes is known then.
//! No edge joins two quantities: a quantity is never at the end of a link. What is written does not depend on whether
//! anything is asked.
//!
//! **Read** ([`observe`]): the current mentions, their edges and the words the edges reach. A word is its lexical form
//! ([`crate::lexical::form_of`]); an occurrence without one is no evidence, and is counted.
//!
//! An edited mention is a new version. It holds the edges that left the old one, and the edges that reached any
//! version of it stay its own ([`versions`]).

use super::links::{edge_weight, quantity_link, Anchor, Side};
use super::table::{Link, RelationTable};
use super::{candidates, numeral};
use crate::compose::{MENTIONS, MENTION_OFFSET, MENTION_SKIP, MENTION_WORD};
use crate::cycle::{GraphWrite, Place};
use crate::effects::state::names::VERSION_OF;
use crate::lexical::{form_of, vocabulary_entry};
use crate::quantity::graph::{names::VALUE, QuantityOp};
use crate::slots::versions::is_current;
use qlm_alu::Value;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Graph, ModelRef, NodeKind};
use std::collections::HashMap;

/// Edge: a quantity mention → a word before it in its sentence.
pub const BEFORE: &str = "relation.before";
/// Edge: a word → a quantity mention before it in its sentence.
pub const AFTER: &str = "relation.after";

/// The vocabulary as the read uses it: which entry is which word, and which is the sentence end.
#[derive(Clone, Debug)]
pub struct Words {
    words: Vec<String>,
    entries: HashMap<ModelRef, u32>,
    end: u32,
}

impl Words {
    /// The base vocabulary's words in id order. `end` is the id that closes a sentence.
    pub fn new(words: Vec<String>, end: u32) -> Self {
        let entries = (0..words.len() as u32)
            .map(|i| (vocabulary_entry(i), i))
            .collect();
        Words {
            words,
            entries,
            end,
        }
    }
    pub fn id(&self, word: &str) -> Option<u32> {
        self.words.iter().position(|w| w == word).map(|i| i as u32)
    }
    /// The words in id order.
    pub(super) fn all(&self) -> &[String] {
        &self.words
    }
    pub(super) fn len(&self) -> usize {
        self.words.len()
    }
    fn is_end(&self, g: &Graph, token: NodeId) -> bool {
        g.token(token) == Some(self.end.into())
    }
    /// The word of an occurrence, by its lexical form.
    fn of<'a>(&'a self, g: &'a Graph, token: NodeId) -> Option<&'a str> {
        let form = form_of(g, token).ok()?;
        match g.model_ref(form) {
            Some(entry) => self
                .words
                .get(*self.entries.get(&entry)? as usize)
                .map(String::as_str),
            None => g.surface(form),
        }
    }
}

fn targets(g: &Graph, n: NodeId, relation: &str) -> Vec<(NodeId, f64)> {
    (g.types.get(relation)).map_or(vec![], |r| {
        g.edges(n, r).iter().map(|e| (e.dst, e.weight)).collect()
    })
}

/// The current mention Token `t` makes, if it says a quantity.
fn mention_of(g: &Graph, t: NodeId) -> Option<NodeId> {
    (targets(g, t, MENTIONS).into_iter().map(|e| e.0)).find(|&m| is_current(g, m))
}

/// A sentence's Tokens without the one that closes it, each with its mention.
fn sentence(
    g: &Graph,
    token: NodeId,
    words: &Words,
) -> Result<Vec<(NodeId, Option<NodeId>)>, String> {
    let s = g.sentence_of(token).map_err(|e| format!("{e:?}"))?;
    let order = g.sentence_order(s).map_err(|e| format!("{e:?}"))?;
    Ok((order.into_iter())
        .filter(|&t| !words.is_end(g, t))
        .map(|t| (t, mention_of(g, t)))
        .collect())
}

/// What accepting base word `word` writes, from the graph before it is there.
pub(super) fn settle(
    g: &Graph,
    table: &RelationTable,
    words: &Words,
    word: u32,
) -> Result<Vec<GraphWrite>, String> {
    if word == words.end {
        return Ok(vec![]);
    }
    let earlier = match g.token_nodes().last() {
        Some(&t) if !words.is_end(g, t) => sentence(g, t, words)?,
        _ => vec![],
    };
    let at = earlier.len();
    let value = words.words.get(word as usize).and_then(|w| numeral(w));
    let mut marks: Vec<bool> = earlier.iter().map(|t| t.1.is_some()).collect();
    marks.push(value.is_some());
    let weight = |quantity, other| {
        let link = quantity_link(quantity, other, &marks, &table.config);
        edge_weight(&table.weights.quantity, &link, table.config.linking)
    };
    let edge = |from, relation: &str, to, weight| GraphWrite::Edge {
        from,
        relation: relation.into(),
        to,
        weight,
    };
    let Some(value) = value else {
        return Ok((earlier.iter().enumerate())
            .filter_map(|(q, t)| Some(edge(Place::Token, AFTER, Place::Node(t.1?), weight(q, at))))
            .collect());
    };
    let mention = Place::New(0);
    let attr = |name: &str, value| GraphWrite::Attr {
        at: Place::New(0),
        name: name.into(),
        value,
    };
    let mut writes = vec![
        GraphWrite::Node {
            kind: NodeKind::Quantity,
            provenance: QuantityOp::Mention.observed(),
        },
        attr(VALUE, value),
        attr(MENTION_OFFSET, Value::int(0)),
        attr(MENTION_WORD, Value::Bool(false)),
        attr(MENTION_SKIP, Value::Bool(false)),
        edge(Place::Token, MENTIONS, mention.clone(), 1.0),
    ];
    for (j, t) in earlier.iter().enumerate().filter(|t| t.1 .1.is_none()) {
        writes.push(edge(
            mention.clone(),
            BEFORE,
            Place::Node(t.0),
            weight(at, j),
        ));
    }
    Ok(writes)
}

/// What the read of a position takes from the graph.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Observed {
    /// The Goal's links to the words of the newest Token's sentence.
    pub goal: Vec<Link>,
    /// The document's current mentions, in order, with their values and links.
    pub mentions: Vec<NodeId>,
    pub values: Vec<Value>,
    pub links: Vec<Vec<Link>>,
    /// Linked occurrences whose word is not resolved: no evidence was taken from them.
    pub unresolved: usize,
    /// Tokens that write a number and have no mention (a spelled numeral): the quantities are not all known.
    pub unmentioned: usize,
}

/// `m` and every earlier version of it.
fn versions(g: &Graph, m: NodeId) -> Vec<NodeId> {
    let mut out = vec![m];
    while let Some(&(old, _)) = targets(g, out[out.len() - 1], VERSION_OF).first() {
        if out.contains(&old) {
            break;
        }
        out.push(old);
    }
    out
}

/// The links of mention `m`, read from its edges.
fn mention_links(g: &Graph, m: NodeId, words: &Words) -> Vec<Link> {
    let link = |token, side, weight| Link {
        word: words.of(g, token).map(str::to_string),
        side,
        weight,
    };
    let mut out: Vec<Link> = (targets(g, m, BEFORE).into_iter())
        .map(|(t, w)| link(t, Side::Before, w))
        .collect();
    let Some(after) = g.types.get(AFTER) else {
        return out;
    };
    for v in versions(g, m) {
        for t in g.incoming(v, after) {
            let to = |e: &&qlm_wgraph::Edge| e.dst == v;
            out.extend(
                (g.edges(t, after).iter().filter(to)).map(|e| link(t, Side::After, e.weight)),
            );
        }
    }
    out
}

/// Reads the graph at its newest Token. None: the document is empty.
pub fn observe(
    g: &Graph,
    table: &RelationTable,
    words: &Words,
) -> Result<Option<Observed>, String> {
    let Some(&newest) = g.token_nodes().last() else {
        return Ok(None);
    };
    let mut out = Observed::default();
    for t in g.token_sequence().map_err(|e| format!("{e:?}"))? {
        let Some(m) = mention_of(g, t) else {
            out.unmentioned += usize::from(words.of(g, t).is_some_and(|w| numeral(w).is_some()));
            continue;
        };
        let value = (g.types.get(VALUE)).and_then(|v| g.attr(m, v));
        out.values.push(
            value
                .cloned()
                .ok_or_else(|| format!("mention {m} has no value"))?,
        );
        out.mentions.push(m);
        out.links.push(mention_links(g, m, words));
    }
    let asked = sentence(g, newest, words)?;
    let marks: Vec<bool> = asked.iter().map(|t| t.1.is_some()).collect();
    out.goal = (candidates(Anchor::Goal, &marks, &table.config).iter())
        .map(|c| Link {
            word: words.of(g, asked[c.position].0).map(str::to_string),
            side: c.side,
            weight: edge_weight(&table.weights.goal, c, table.config.linking),
        })
        .collect();
    let linked = out.links.iter().flatten().chain(&out.goal);
    out.unresolved = linked.filter(|l| l.word.is_none()).count();
    Ok(Some(out))
}
