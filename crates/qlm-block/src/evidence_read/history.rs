//! The read's view of the working graph: the pushed words, read from the Token nodes each time.

use qlm_wgraph::{Graph, Mode};
use std::collections::HashMap;

/// One use of a word: a Token node.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Use {
    pub word: u32,
    /// Sentence ends pushed before this use (an end carries the number of the sentence it closes).
    pub sentence: usize,
    /// Uses of this word up to and including this one (every use counts, whatever its origin).
    pub count: usize,
    /// The Token node's provenance mode.
    pub origin: Mode,
}

/// The Token nodes in order, and the sentence ends among them.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct History {
    pub uses: Vec<Use>,
    pub sentences: usize,
}

/// Reads the graph's Token nodes, oldest first. Refused if a Token has no provenance (a word with no origin).
pub fn history(g: &Graph, end: u32) -> Result<History, String> {
    let nodes = g
        .token_sequence()
        .map_err(|e| format!("evidence sequence: {e:?}"))?;
    let mut uses = Vec::with_capacity(nodes.len());
    let mut seen: HashMap<u32, usize> = HashMap::new();
    let mut k = 0;
    for n in nodes {
        let (word, origin) = observation(g, n)?;
        let c = seen.entry(word).or_insert(0);
        *c += 1;
        uses.push(Use {
            word,
            sentence: k,
            count: *c,
            origin,
        });
        k += usize::from(word == end);
    }
    Ok(History { uses, sentences: k })
}

/// Validate an observed Token, even when its origin excludes it from a later address.
pub(crate) fn observation(g: &Graph, n: qlm_wgraph::basics::NodeId) -> Result<(u32, Mode), String> {
    let word =
        (g.token(n).and_then(|t| u32::try_from(t).ok())).ok_or("a Token node without a word id")?;
    let origin = (g.provenance(n).map(|p| p.mode))
        .ok_or("a word with no origin on the graph: the evidence read refuses it")?;
    Ok((word, origin))
}
