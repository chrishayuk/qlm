//! The copy read as the operator of a distribution step ([`crate::cycle::DistributionSteps`]): the input row is
//! the complete distribution, the places and their address rows come from the graph's Token nodes, the evidence
//! distribution from a named row of the position node, and what it keeps (address rows, the running evidences,
//! the gate and the place read when it acted) is written on Token nodes by the caller.

use super::params::{ADDRESS, GATE, PROJECTION, READ, RUNNING};
use super::{address, mix, project, settle, CopyParams, Reading};
use crate::cycle::{GraphWrite, Operator, Output, Physical, Place, Settlement};
use crate::occurrence::{witness::sequence_in, ReadError};
use qlm_program::capability::Id;
use qlm_program::template::ContentHasher;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::occurrence::Runs;
use qlm_wgraph::occurrence::RUN_VALUES;
use qlm_wgraph::Graph;
use std::sync::Arc;

/// The version of what a copy read's content means. Part of its id. Version 2 matches words by lexical form: an
/// unknown word matches its own form, never another word that shares the unknown id.
pub const COPY_READ_SEMANTICS: &str = "qlm-block/copy-read/2";

/// A copy read with its content id (SHA-256 over [`COPY_READ_SEMANTICS`] and every item of its model data).
#[derive(Clone, Debug)]
pub struct CopyRead {
    params: Arc<CopyParams>,
    id: Id,
}

/// What a read gathered from the graph.
struct Gathered<'g> {
    len: usize,
    reading: Option<(Reading, Runs<'g>)>,
    evidence: Vec<f64>,
    running: Vec<f64>,
}

impl CopyRead {
    /// Checks the model data and takes its content id.
    pub fn new(params: Arc<CopyParams>) -> Result<CopyRead, String> {
        params.check()?;
        let mut h = ContentHasher::new(COPY_READ_SEMANTICS);
        params.content_into(&mut h);
        Ok(CopyRead {
            id: h.finish(),
            params,
        })
    }

    pub fn params(&self) -> &CopyParams {
        &self.params
    }

    fn dense<'g>(&self, g: &'g Graph, n: NodeId, name: &str) -> Option<&'g [f64]> {
        g.types.get(name).and_then(|t| g.dense(n, t))
    }

    /// Inspect the pending position through its configured evidence row,
    /// the ordered Tokens with provenance and their prepared address rows.
    /// The newest Token supplies the running row (initially zero).
    /// Missing form edges are unresolved. This inspection never writes to
    /// the graph or fills in missing preparation.
    /// A missing or stale projection returns
    /// `ReadError::Graph(qlm_wgraph::StateError::OccurrenceNotPrepared)`.
    pub fn reading(&self, g: &Graph, position: NodeId) -> Result<Option<Reading>, ReadError> {
        Ok(self.gather(g, position)?.reading.map(|(r, _)| r))
    }

    fn gather<'g>(&self, g: &'g Graph, position: NodeId) -> Result<Gathered<'g>, ReadError> {
        let p = &*self.params;
        let path = sequence_in(g, p.words, p.max_words, usize::MAX)?;
        let nodes = path.sources();
        let len = nodes.len();
        // A filtered-out origin must not hide a damaged Token.
        for node in nodes {
            crate::evidence_read::observation(g, node.token)?;
        }
        let evidence = (self.dense(g, position, &p.evidence_row))
            .ok_or_else(|| format!("copy read: the position has no row {}", p.evidence_row))?
            .to_vec();
        use qlm_wgraph::policies::{Bias, Bilinear, Candidates, Kernel, Keys, Query, ReadAddress};
        let mut pairs = Vec::new();
        if nodes.len() >= 3 {
            let kind = g
                .types
                .get(&p.row(ADDRESS))
                .ok_or("copy read: missing address type")?;
            if g.dense_width(kind) != Some(p.a) {
                return Err("copy read: wrong address width".into());
            }
            let policy = Bilinear {
                query: Query::Dense(kind),
                keys: Keys::Dense(kind),
                candidates: Candidates::Successors {
                    except: p.unknown.into(),
                    modes: &p.sources,
                },
                bias: Bias::None,
                kernel: Kernel::NegSquaredDistance,
            };
            pairs = policy
                .scores(g, nodes[nodes.len() - 1].token)
                .map_err(|e| format!("copy address: {e:?}"))?;
        }
        // Score order is independent of occurrence order. Restore the latter
        // for the reduction and for its settlement witness.
        let mut by_node: std::collections::HashMap<_, _> = pairs.into_iter().collect();
        let (places, scores): (Vec<_>, Vec<_>) = nodes
            .iter()
            .enumerate()
            .filter_map(|(i, n)| by_node.remove(&n.token).map(|score| (i, score)))
            .unzip();
        let running = (nodes.last())
            .and_then(|n| self.dense(g, n.token, &p.row(RUNNING)))
            .map_or(vec![0.0; p.rates.len()], <[f64]>::to_vec);
        let reading = if places.is_empty() {
            None
        } else {
            let runs = path.runs(2).map_err(ReadError::Graph)?;
            let result =
                super::compute::from_scores(p, g, &runs, places, scores, &evidence, &running)?;
            Some((result, runs))
        };
        Ok(Gathered {
            len,
            reading,
            evidence,
            running,
        })
    }
}

impl Operator for CopyRead {
    fn occurrences(&self) -> Option<qlm_wgraph::occurrence::Demand> {
        Some(qlm_wgraph::occurrence::Demand {
            width: self.params.words,
            input_width: usize::MAX,
            limit: self.params.max_words,
            depth: 2,
        })
    }
    fn requirements(&self) -> (crate::compose::StepAllowance, u64) {
        use crate::compose::StepAllowance;
        (
            StepAllowance {
                nodes_per_token: 5,
                held_per_token: self.params.a as u64 + 7 + RUN_VALUES as u64,
                ..StepAllowance::STANDARD
            },
            0,
        )
    }

    fn content(&self) -> Id {
        self.id
    }

    fn derived_types(&self) -> Vec<String> {
        self.params.written()
    }

    fn apply(
        &self,
        g: &Graph,
        position: NodeId,
        _newest: NodeId,
        row: &[f64],
    ) -> Result<Output, String> {
        let p = &*self.params;
        let x = self.gather(g, position)?;
        let n = x.len as u64;
        Ok(Output {
            row: mix(p, x.reading.as_ref().map(|(r, _)| r), row)?,
            // charged at its declared bound: the read does not count its own multiply-adds
            work: self.work(),
            // every Token node, its form, and the position; per word its use, form and address row, the evidence
            // and the row
            counted: Physical {
                nodes_read: 5 * n + 1,
                held: n * (p.a as u64 + 5 + RUN_VALUES as u64) + p.words as u64 + row.len() as u64,
            },
        })
    }

    /// Preparing and validating reads Tokens and forms twice and scans the previous links. Held: per word its use, form, address row and weight; the evidence distribution, its
    /// entropy terms, and an input row of up to twice the words.
    fn physical(&self, g: &Graph) -> Physical {
        let p = &*self.params;
        let n = g.token_nodes().len() as u64;
        Physical {
            nodes_read: 5 * n + 1,
            held: n * (p.a as u64 + 7 + RUN_VALUES as u64) + 4 * p.words as u64,
        }
    }

    /// Multiply-adds of one application, at most: one dependency comparison, two span comparisons and one squared distance per word, the entropy terms, the gate and
    /// the mixture over a row of up to twice the words.
    fn work(&self) -> u64 {
        let p = &*self.params;
        p.max_words as u64 * (p.a as u64 + 5) + 3 * p.words as u64 + p.features() as u64
    }

    /// The read admits places by origin: a word without one is refused before it is pushed.
    fn accepts(&self, origin: Option<qlm_wgraph::Mode>) -> Result<(), String> {
        (origin.map(|_| ())).ok_or_else(|| "copy read: a word needs its origin".to_string())
    }

    /// The newest Token's projection and address rows, from the position's state row (once).
    fn prepare(
        &self,
        g: &Graph,
        rows: &[(String, Vec<f64>)],
    ) -> Result<Vec<(String, Vec<f64>)>, String> {
        let p = &*self.params;
        let nodes = g
            .token_sequence()
            .map_err(|e| format!("copy sequence: {e:?}"))?;
        let Some(&newest) = nodes.last() else {
            return Ok(Vec::new());
        };
        let name = p.row(PROJECTION);
        if self.dense(g, newest, &name).is_some() {
            return Ok(Vec::new());
        }
        let state = (rows.iter().find(|r| r.0 == p.state_row))
            .ok_or_else(|| format!("copy read: the position offers no row {}", p.state_row))?;
        let z = project(p, &state.1)?;
        let mut out = Vec::with_capacity(2);
        if let Some(&before) = nodes.len().checked_sub(2).and_then(|i| nodes.get(i)) {
            let zb = (self.dense(g, before, &name)).ok_or(
                "copy read: the word before has no projection row (a position was skipped)",
            )?;
            out.push((p.row(ADDRESS), address(p, &z, zb)?));
        }
        out.push((name, z));
        Ok(out)
    }

    /// The running evidences after `word`, on its Token; and, when the gate opened, the gate and one edge to
    /// the word read at the place with the largest weight.
    fn settle(&self, g: &Graph, position: NodeId, word: u32) -> Result<Option<Settlement>, String> {
        let p = &*self.params;
        let x = self.gather(g, position)?;
        let running = settle(
            p,
            x.reading.as_ref().map(|(r, _)| r),
            word,
            &x.evidence,
            &x.running,
        )?;
        let mut out = Settlement {
            rows: vec![(p.row(RUNNING), running)],
            writes: Vec::new(),
        };
        let sel = super::compute::selection(p);
        let opened = match x.reading {
            Some((r, runs)) => {
                let proposed = super::compute::proposal(&r).map_err(|e| e.to_string())?;
                sel.applies(&proposed).then_some((r, runs))
            }
            None => None,
        };
        if let Some((r, runs)) = opened {
            let (place, weight) = r.best();
            out.rows.push((p.row(GATE), vec![r.gate]));
            out.writes.push(GraphWrite::Edge {
                from: Place::Token,
                relation: p.row(READ),
                to: Place::Node(runs.sources()[place + 1].token),
                weight,
            });
        }
        Ok(Some(out))
    }

    /// Per Token: the projection, the address, the running evidences and the gate; one edge.
    fn token_room(&self) -> (usize, usize) {
        let p = &*self.params;
        (p.k + p.a + p.rates.len() + 1, 1)
    }
}
