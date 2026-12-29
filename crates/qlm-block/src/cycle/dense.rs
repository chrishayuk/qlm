//! The dense transform: a statistical map ([`Matrix`]) from one dense type to another as a step kind. Applied to an
//! operand node's row `x` of the input type, it writes a NEW Result node carrying `x · M` as its row of the output
//! type (never in place), with a `derived_from` edge to the operand, so a later step addresses it.

use super::selection::EligibilityError;
use super::template::Hasher;
use super::types::*;
use super::writes::{apply_checked, GraphWrite, Place, WriteRefusal};
use super::{is_rejected, normalise, score_checked, Scored, Scorer, Selection};
use super::{Defined, DefinitionError, LimitError, TransformError};
use crate::maths::Matrix;
use crate::state::NodeId;
use crate::state::{Graph, Mode, ModelRef, NodeKind, Provenance};
use qlm_program::capability::Id;

/// The version of what a dense map's content means. Part of every map id.
pub const DENSE_MAP_SEMANTICS: &str = "qlm-cycle/dense-map/1";

/// A content-addressed map from dense type `from` (width `matrix.rows()`) to dense type `to` (width
/// `matrix.cols()`). Its numbers are supplied data (a fit, a factorisation, a fixture); nothing here learns.
///
/// **Identity.** `id` is SHA-256 over [`DENSE_MAP_SEMANTICS`], the two type names, the dimensions and every entry's
/// IEEE-754 bits in row-major order. The name is a label and not part of it; two maps with equal content have one id.
#[derive(Clone, Debug, PartialEq)]
pub struct DenseMap {
    pub name: String,
    pub from: String,
    pub to: String,
    pub matrix: Matrix,
    pub id: Id,
}

impl DenseMap {
    pub fn new(name: &str, from: &str, to: &str, matrix: Matrix) -> DenseMap {
        DenseMap {
            id: DenseMap::content_id(from, to, &matrix),
            name: name.to_string(),
            from: from.to_string(),
            to: to.to_string(),
            matrix,
        }
    }

    /// The content id of a map (see [`DenseMap`]).
    pub fn content_id(from: &str, to: &str, m: &Matrix) -> Id {
        let mut h = Hasher::new(DENSE_MAP_SEMANTICS);
        h.text(from);
        h.text(to);
        h.n(m.rows() as u64);
        h.n(m.cols() as u64);
        m.data().iter().for_each(|&x| h.f64(x));
        h.finish()
    }

    /// Checks that `id` is the map's content id.
    pub fn check(&self) -> Result<(), DefinitionError> {
        if DenseMap::content_id(&self.from, &self.to, &self.matrix) != self.id {
            return Err(DefinitionError::ContentId {
                name: self.name.clone(),
                of: Defined::Map,
            });
        }
        Ok(())
    }

    /// The input and output types, when the graph declares both with the map's widths.
    fn types(&self, g: &Graph) -> Option<(u16, u16)> {
        let (f, o) = (g.types.get(&self.from)?, g.types.get(&self.to)?);
        let fits = g.dense_width(f) == Some(self.matrix.rows())
            && g.dense_width(o) == Some(self.matrix.cols());
        fits.then_some((f, o))
    }
}

/// Dense maps as a step kind. `score` scores `maps` (one log-score each, −∞ masks). A map is offered on every
/// operand (input, constant or own Result, not rejected) carrying a row of its input type; each map's proposals
/// share its score uniformly. A map whose types the graph does not declare with its widths is not proposed.
pub struct DenseTransform<'a> {
    pub maps: &'a [DenseMap],
    pub score: &'a dyn Scorer,
}

impl Transform for DenseTransform<'_> {
    fn kind(&self) -> Kind {
        Kind::Dense
    }

    fn scorer(&self) -> &dyn Scorer {
        self.score
    }

    fn propose(
        &self,
        g: &Graph,
        t: &CycleTypes,
        at: &Partial,
        b: &StepBounds,
        _allowance: u64,
    ) -> Result<Proposed, TransformError> {
        let what = Scored::Proposal {
            at,
            ops: self.maps.len(),
        };
        let scores = score_checked(self.score, g, t, what)?;
        for m in self.maps {
            m.check()?;
        }
        let mut refs: Vec<(Ref, NodeId)> = Vec::new();
        refs.extend(
            at.inputs
                .iter()
                .enumerate()
                .map(|(k, &n)| (Ref::Input(k), n)),
        );
        refs.extend(
            at.constants
                .iter()
                .enumerate()
                .map(|(c, &n)| (Ref::Constant(c), n)),
        );
        refs.extend(at.results());
        let mut out = Vec::new();
        let mut taken = 0;
        for i in Selection::operations(&scores) {
            if taken >= b.dense.top_maps {
                break;
            }
            let Some((from, _)) = self.maps[i].types(g) else {
                continue;
            };
            let mine: Vec<Ref> = (refs.iter())
                .filter(|&&(_, n)| g.dense(n, from).is_some() && !is_rejected(g, n))
                .map(|&(r, _)| r)
                .collect();
            if mine.len() > b.dense.max_operands {
                return Err(LimitError::MapOperands {
                    found: mine.len(),
                    from: self.maps[i].from.clone(),
                    limit: b.dense.max_operands,
                }
                .into());
            }
            if mine.is_empty() {
                continue;
            }
            taken += 1;
            let each = scores[i] - (mine.len() as f64).ln();
            out.extend(mine.into_iter().map(|r| Proposal {
                offer: None,
                kind: Kind::Dense,
                op: self.maps[i].id,
                operands: vec![r],
                log_prob: each,
            }));
        }
        let mut lp: Vec<f64> = out.iter().map(|p| p.log_prob).collect();
        normalise(&mut lp);
        for (p, l) in out.iter_mut().zip(lp) {
            p.log_prob = l;
        }
        Ok(Proposed::free(out))
    }

    fn apply(
        &self,
        g: &mut Graph,
        t: &CycleTypes,
        at: &Partial,
        p: &Proposal,
        _b: &StepBounds,
        allowance: u64,
    ) -> Result<Applied, StepRefusal> {
        let invalid = StepRefusal::invalid;
        let map = (self.maps.iter())
            .find(|m| m.id == p.op)
            .ok_or_else(|| invalid("no dense map with the proposal's id"))?;
        let (from, _) = map
            .types(g)
            .ok_or_else(|| invalid("the map's types are not declared with its widths"))?;
        let [r] = p.operands[..] else {
            return Err(invalid("a dense step reads one operand"));
        };
        let src = at
            .node(&r)
            .ok_or_else(|| invalid("an operand the derivation does not have"))?;
        let x = (g.dense(src, from))
            .ok_or_else(|| invalid("an operand without the map's input type"))?
            .to_vec();
        let work = (map.matrix.rows() * map.matrix.cols()) as u64;
        if work > allowance {
            return Err(StepRefusal::new(RefusalReason::Spent));
        }
        let y =
            (map.matrix.row_times(&x)).map_err(|e| StepRefusal::new(RefusalReason::State(e)))?;
        let result = Place::New(0);
        let writes = [
            GraphWrite::Node {
                kind: NodeKind::Result,
                provenance: Provenance {
                    mode: Mode::Statistical,
                    by: Some(ModelRef(map.id.bytes())),
                    op: map.name.clone(),
                },
            },
            GraphWrite::Edge {
                from: result.clone(),
                relation: g.types.name(t.quantity.derived_from).to_string(),
                to: Place::Node(src),
                weight: 1.0,
            },
            GraphWrite::Row {
                at: result,
                name: map.to.clone(),
                values: y,
            },
        ];
        // the writer's reads of the operand's identity are paid from what the product left
        let mut work = work;
        let mut pay = |reads: u64, _| {
            work = work.saturating_add(reads);
            (work <= allowance)
                .then_some(())
                .ok_or(EligibilityError::Budget)
        };
        let written = apply_checked(g, None, &writes, &mut pay, None).map_err(|e| {
            StepRefusal::new(match e {
                WriteRefusal::Traversal(EligibilityError::Budget) => RefusalReason::Spent,
                other => RefusalReason::Write(other),
            })
        })?;
        let n = written.nodes[0].1;
        Ok(Applied {
            results: vec![n],
            event: None,
            work,
            reused: false,
        })
    }
}
