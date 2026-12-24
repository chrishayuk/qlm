//! **Inspecting a position**: the next position's reads with the addressing behind them (engine
//! requirement 16). Read-only: it runs the session's own code path over the session's own reads
//! (the token graph's nodes, or the token array) once more, recording, and changes nothing.

use super::Session;
use crate::model::Model;
use crate::read_parts::{ReadParts, ReadSource};
use crate::route::START_NODE;
use qlm_wgraph::basics::NodeId;
use std::ops::Deref;

/// A read candidate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InspectedCandidate {
    /// What a route's slot calls it: its position in the sentence ([`START_NODE`] for START), or
    /// its index among the story's candidates.
    pub index: usize,
    pub token: usize,
    /// Its node in the working graph, whose kind and provenance the graph holds (`None` on the
    /// array path).
    pub node: Option<NodeId>,
    /// Its unnormalised score under the model's fitted addressing.
    pub score: f64,
}

/// One addressing: the eligible candidates and their scores. The weights are in the route of the
/// parts it supplies ([`crate::ReadPart::route`]; [`ReadSource::addressed_by`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Addressed {
    pub source: ReadSource,
    pub candidates: Vec<InspectedCandidate>,
}

/// The next position, inspected.
#[derive(Clone, Debug, PartialEq)]
pub struct Inspection {
    /// Current first-pass state, before it is stored when the next token is accepted.
    pub first: Vec<f64>,
    /// Its position in the sentence.
    pub position: usize,
    /// Per read with its own addressing, in reading order.
    pub addressed: Vec<Addressed>,
    pub reads: ReadParts,
    /// The readout input, equal to [`Session::next_state`].
    pub x: Vec<f64>,
}

impl<M: Deref<Target = Model>> Session<M> {
    /// The next position's addressing, reads and states. Under a matched policy the primary
    /// scores are still the fitted addressing's, which set the slot weights. Story candidates
    /// carry no node here: [`crate::StorySession::inspect`] fills them.
    pub fn inspect(&self) -> Inspection {
        self.with_reads(|prefix| self.inspect_prefix(prefix))
    }

    fn inspect_prefix(&self, prefix: crate::token_graph::Reads<'_>) -> Inspection {
        let m = &*self.model;
        let t = prefix.len();
        let mut reads = ReadParts::default();
        let super::Position { x, first, .. } = self.position_state(&self.route(), Some(&mut reads));
        let mut addressed = Vec::new();
        for source in m.read_sources() {
            let (rel, cfg) = match source {
                ReadSource::Primary => (&m.relevance, &m.attention),
                ReadSource::Head(i) => (&m.heads[i].relevance, &m.heads[i].attention),
                ReadSource::PrimaryContext | ReadSource::HeadContext(_) => continue,
                ReadSource::Story => {
                    let candidates = match (&m.story_read, &self.story) {
                        (Some(r), Some(c)) => (r.scores(&first, c).into_iter())
                            .zip(c.tokens())
                            .enumerate()
                            .map(|(index, (score, &token))| InspectedCandidate {
                                index,
                                token,
                                node: None,
                                score,
                            })
                            .collect(),
                        _ => Vec::new(),
                    };
                    addressed.push(Addressed { source, candidates });
                    continue;
                }
            };
            let scored: Vec<(usize, Option<NodeId>, f64)> = match &self.prefix {
                #[cfg(feature = "reconstruct-fault")]
                super::Prefix::Array { tokens, .. } => {
                    (m.candidates_with(tokens, t, rel, cfg).into_iter())
                        .map(|(p, s)| (p, None, s))
                        .collect()
                }
                super::Prefix::Graph(tg) => {
                    let g = tg.graph_ref();
                    let at = m.graph_attention(tg, rel, cfg.candidates);
                    let c = (at.scored(&g, tg.query())).expect("a session's graph is well formed");
                    let pos = tg.positions_of(&g, c.iter().map(|x| x.0));
                    (c.iter().zip(pos))
                        .map(|(&(n, s), p)| (p, Some(n), s))
                        .collect()
                }
            };
            let candidates = (scored.into_iter())
                .map(|(index, node, score)| InspectedCandidate {
                    index,
                    token: prefix.word(index, m.start()),
                    node,
                    score,
                })
                .collect();
            addressed.push(Addressed { source, candidates });
        }
        Inspection {
            position: t,
            first,
            addressed,
            reads,
            x,
        }
    }
}

impl InspectedCandidate {
    pub fn is_start(&self) -> bool {
        self.index == START_NODE
    }
}
