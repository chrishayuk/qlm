//! Exact source occurrences before lexical interpretation. A standalone
//! Document is the entire state. Token values are sparse scalar labels,
//! shifted by one because the standalone graph reserves zero for END.
//! They must never index a base model's vocabulary or dense parameters.

use super::Document;
use qlm_wgraph::{basics::NodeId, Graph, StateBudgets, StateError};
use std::cell::Ref;

#[derive(Debug, PartialEq, Eq)]
pub enum SourceError {
    InvalidUtf8(std::str::Utf8Error),
    Limit { max_bytes: usize },
    Append(String),
    Sequence(StateError),
    InvalidScalar(NodeId),
    MissingEndpoint(NodeId),
    ReversedRange,
}

/// Immutable source. A repeated scalar has the same label and a different
/// occurrence. Overlapping lexical alternatives can name the same nodes.
#[derive(Debug)]
pub struct SourceText(Document);

impl SourceText {
    /// Validate the entire input before constructing the document. Its byte
    /// budget also bounds the number of Tokens. No partial document escapes.
    pub fn from_utf8(bytes: &[u8], max_bytes: usize) -> Result<Self, SourceError> {
        if bytes.len() > max_bytes {
            return Err(SourceError::Limit { max_bytes });
        }
        let text = std::str::from_utf8(bytes).map_err(SourceError::InvalidUtf8)?;
        // A chain requires only one outgoing edge per non-final occurrence.
        let mut document = Document::new(StateBudgets {
            max_nodes: 0,
            max_edges: 1,
            max_dense_values: 0,
        });
        for symbol in text.chars() {
            document
                .push(u32::from(symbol) + 1)
                .map_err(SourceError::Append)?;
        }
        Ok(Self(document))
    }

    /// Occurrence handles belong to this graph only.
    pub fn graph(&self) -> Ref<'_, Graph> {
        self.0.graph()
    }

    pub fn decode(&self) -> Result<String, SourceError> {
        self.read(None)
    }

    /// Copy both endpoints and everything between them in directed order.
    pub fn copy_span(&self, first: NodeId, last: NodeId) -> Result<String, SourceError> {
        self.read(Some((first, last)))
    }

    fn read(&self, span: Option<(NodeId, NodeId)>) -> Result<String, SourceError> {
        let graph = self.graph();
        let order = graph.token_sequence().map_err(SourceError::Sequence)?;
        let nodes = match span {
            Some((first, last)) => {
                let index = |node| {
                    order
                        .iter()
                        .position(|&n| n == node)
                        .ok_or(SourceError::MissingEndpoint(node))
                };
                let (start, end) = (index(first)?, index(last)?);
                if start > end {
                    return Err(SourceError::ReversedRange);
                }
                &order[start..=end]
            }
            None => &order[..],
        };
        nodes
            .iter()
            .map(|&n| {
                graph
                    .token(n)
                    .and_then(|t| u32::try_from(t).ok())
                    .and_then(|v| v.checked_sub(1))
                    .and_then(char::from_u32)
                    .ok_or(SourceError::InvalidScalar(n))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qlm_wgraph::sequence::PRECEDES;

    fn source(text: &str) -> SourceText {
        SourceText::from_utf8(text.as_bytes(), text.len()).unwrap()
    }

    #[test]
    fn lossless_scalars_rebuild_the_same_graph() {
        for text in [
            "",
            "\0\u{10ffff}",
            "\u{feff}A\r\n\t  x\u{a0}y\n",
            "Lily has 3+5 apples.  − × ÷ = π [()]",
            "C++: if (a[i] != 3.14159) { s += \"\\n\"; }",
            "Zorvik Elmina 你好 İ Σ e\u{301} é 👩🏾‍💻",
        ] {
            let doc = source(text);
            let decoded = doc.decode().unwrap();
            assert_eq!(decoded.as_bytes(), text.as_bytes());
            assert_eq!(
                doc.graph().token_sequence().unwrap().len(),
                text.chars().count()
            );
            assert!(doc
                .graph()
                .first_difference(&source(&decoded).graph(), &|_| false)
                .is_none());
        }
    }

    #[test]
    fn overlapping_spans_and_repeated_names_keep_their_endpoints() {
        let doc = source("New York Times New");
        let n = doc.graph().token_sequence().unwrap();
        assert_ne!(n[0], n[15]);
        assert_eq!(doc.copy_span(n[0], n[7]).unwrap(), "New York");
        assert_eq!(doc.copy_span(n[0], n[13]).unwrap(), "New York Times");
        assert_eq!(doc.copy_span(n[15], n[17]).unwrap(), "New");
        assert_eq!(doc.copy_span(n[1], n[0]), Err(SourceError::ReversedRange));
        assert_eq!(
            doc.copy_span(n[0], usize::MAX),
            Err(SourceError::MissingEndpoint(usize::MAX))
        );
    }

    #[test]
    fn decode_follows_relationships_and_refuses_a_broken_chain() {
        let doc = source("a+b");
        let n = doc.graph().token_sequence().unwrap();
        let rel = doc.graph().types.get(PRECEDES).unwrap();
        {
            let mut g = doc.0.graph_mut();
            g.remove_edges(n[0], rel).unwrap();
            g.remove_edges(n[1], rel).unwrap();
        }
        assert!(matches!(doc.decode(), Err(SourceError::Sequence(_))));
        {
            let mut g = doc.0.graph_mut();
            g.add_edge(n[2], rel, n[1], 1.).unwrap();
            g.add_edge(n[1], rel, n[0], 1.).unwrap();
        }
        assert_eq!(doc.decode().unwrap(), "b+a");
        assert_eq!(doc.copy_span(n[2], n[1]).unwrap(), "b+");
    }

    #[test]
    fn no_truncation_or_replacement_character() {
        assert!(matches!(
            SourceText::from_utf8(&[b'a', 0xff], 2),
            Err(SourceError::InvalidUtf8(_))
        ));
        assert_eq!(
            SourceText::from_utf8("π".as_bytes(), 1).unwrap_err(),
            SourceError::Limit { max_bytes: 1 }
        );
    }
}
