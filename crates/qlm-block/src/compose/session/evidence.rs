//! As-of inspection. Reuse the transition log, graph inspection and numeric scorer.
//! A position counts pushed ids, including END and spelling pieces.
mod steps;
use super::*;
use crate::compose::reconstruct::{LoggedEdit, ReconstructError};
use crate::compose::{CandidateEvidence, RowsRefusal};
use crate::token_graph::Table;
use crate::ReadSource;
use serde_json::{json, Value};
pub use steps::DecisionRecord;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    Block,
    Story,
    Numeric,
    Copy,
    Value,
    Boolean,
    AfterAnswer,
    InWord,
    Slot,
    Exact,
    Evidence,
    BaseReadout,
    MaskEvidence,
    Spell,
    Other,
}

impl Family {
    pub fn name(self) -> &'static str {
        match self {
            Self::Block => "block",
            Self::Story => "story",
            Self::Numeric => "numeric",
            Self::Copy => "copy",
            Self::Value => "value",
            Self::Boolean => "boolean",
            Self::AfterAnswer => "after_answer",
            Self::InWord => "in_word",
            Self::Slot => "slot",
            Self::Exact => "exact",
            Self::Evidence => "evidence",
            Self::BaseReadout => "base_readout",
            Self::MaskEvidence => "mask_evidence",
            Self::Spell => "spell",
            Self::Other => "operator",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum EvidenceRefusal {
    /// The current stack was already evaluated without an observer.
    AlreadyRead,
    Position {
        requested: usize,
        pushed: usize,
    },
    Reconstruction(ReconstructError),
    NotCovered(Family),
    StepSum {
        family: Family,
        column: usize,
    },
    NotAtPosition(Family),
    MissingValue(ReadSource),
    Sum {
        source: ReadSource,
        column: usize,
    },
    Numeric(RowsRefusal),
    Unusable,
}

/// A raw value and its addressed weight. Terms are in route order, not candidate score order.
#[derive(Debug, Clone, PartialEq)]
pub struct ValueTerm {
    pub node: NodeId,
    pub token: usize,
    pub score: f64,
    pub value: Vec<f64>,
    /// Offset in the retrieved row. Story retrieval accumulates separately per distance.
    pub offset: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ReadEvidence {
    pub source: ReadSource,
    pub candidates: Vec<ValueTerm>,
    pub terms: Vec<(usize, f64)>,
    pub policy: Value,
    pub retrieved: Vec<f64>,
    /// The actual contribution after any context projection or distance maps.
    pub contribution: Vec<f64>,
}

impl ReadEvidence {
    /// Check in route order, before the read's projection. Redistributing a projection
    /// over terms can change the last bit, so never use a redistributed sum.
    pub fn check(&self) -> Result<(), EvidenceRefusal> {
        let mut sum = vec![0.; self.retrieved.len()];
        for &(i, weight) in &self.terms {
            let t = self
                .candidates
                .get(i)
                .ok_or(EvidenceRefusal::MissingValue(self.source))?;
            let end = t
                .offset
                .checked_add(t.value.len())
                .ok_or(EvidenceRefusal::MissingValue(self.source))?;
            let slice = sum
                .get_mut(t.offset..end)
                .ok_or(EvidenceRefusal::MissingValue(self.source))?;
            for (s, x) in slice.iter_mut().zip(&t.value) {
                *s += weight * x;
            }
        }
        if let Some(column) = sum
            .iter()
            .zip(&self.retrieved)
            .position(|(a, b)| a.to_bits() != b.to_bits())
        {
            return Err(EvidenceRefusal::Sum {
                source: self.source,
                column,
            });
        }
        Ok(())
    }
}

/// Nodes refer to this reconstruction's epoch. Nothing is retained on the session.
#[derive(Debug, Clone, PartialEq)]
pub struct PositionEvidence {
    pub position: usize,
    pub epoch: usize,
    pub provenance: Value,
    pub tokens: Vec<(NodeId, u32)>,
    pub reads: Vec<ReadEvidence>,
    pub decisions: Vec<DecisionRecord>,
    /// Executed steps without verified terms, in execution order. A family
    /// refusal alone cannot distinguish multiple instances of an operator.
    pub uncovered_steps: Vec<DecisionRecord>,
    pub numeric: Option<(NodeId, CandidateEvidence)>,
    pub covered: Vec<Family>,
    pub refused: Vec<EvidenceRefusal>,
}

impl<M: Deref<Target = Model> + Clone> ComposedSession<M> {
    /// At a past id use the prefix immediately before its push, including edits already made.
    /// At the current boundary use the full log. Neither pass folds in later Token edits.
    pub fn evidence(&self, position: usize) -> Result<PositionEvidence, EvidenceRefusal> {
        self.usable().map_err(|_| EvidenceRefusal::Unusable)?;
        let mut pushed = 0;
        let mut epoch = 0;
        let mut end = self.log.len();
        for (at, c) in self.log.iter().enumerate() {
            match c.transition {
                Transition::Push { .. } if pushed == position => {
                    end = at;
                    break;
                }
                Transition::Push { .. } => pushed += 1,
                Transition::Intervention {
                    edit: LoggedEdit::TokenSet { .. },
                    ..
                } => epoch += 1,
                _ => {}
            }
        }
        if pushed != position {
            return Err(EvidenceRefusal::Position {
                requested: position,
                pushed,
            });
        }
        let mut side = self
            .replay_prefix(end, None)
            .map_err(EvidenceRefusal::Reconstruction)?;
        if !side.spelling() {
            side.forget_position();
        } else {
            // Replay may have cached a Next inside a spelled word. Keep the
            // lower stack frozen but observe the spelling step itself again.
            side.extended = None;
        }
        side.observed_read(position, epoch, end)
            .map(|(_, report)| report)
    }

    /// Perform one ordinary Next transition and observe it in the same pass.
    /// Call before requesting the distribution. Historical evidence remains
    /// available for already evaluated positions. Nothing is retained for
    /// the next token apart from the normal read's state and transition.
    pub fn next_with_evidence(&mut self) -> Result<(Vec<f64>, PositionEvidence), EvidenceRefusal> {
        self.usable().map_err(|_| EvidenceRefusal::Unusable)?;
        if self.extended.is_some() || (!self.spelling() && self.cache.is_some()) {
            return Err(EvidenceRefusal::AlreadyRead);
        }
        let start = self.transition_start();
        let out = self.checked_transition(true, |s| {
            s.observed_read(s.pushed(), s.epoch().0 as usize, s.log.len())
        })?;
        self.commit(Transition::Read(ReadKind::Next), start);
        Ok(out)
    }

    fn observed_read(
        &mut self,
        position: usize,
        epoch: usize,
        end: usize,
    ) -> Result<(Vec<f64>, PositionEvidence), EvidenceRefusal> {
        let records = std::cell::RefCell::new(Vec::new());
        let mismatch = std::cell::RefCell::new(None);
        let observe = |g: &crate::state::Graph,
                       pos,
                       index,
                       step: &crate::compose::steps::PlacedStep,
                       input: &[f64],
                       output: &[f64],
                       inspection: &crate::cycle::Traversal<'_>| {
            steps::observe(
                g,
                pos,
                (index, step, inspection),
                input,
                output,
                &mut records.borrow_mut(),
                &mut mismatch.borrow_mut(),
            )
        };
        let replay = |message| {
            mismatch
                .borrow_mut()
                .take()
                .unwrap_or(EvidenceRefusal::Reconstruction(ReconstructError::Replay {
                    at: end,
                    message,
                }))
        };
        let lp = self
            .read_recorded(Some(&observe), &|| false)
            .map_err(replay)?;
        let mut out = self.inspect_position(position, epoch)?;
        out.decisions = records.into_inner();
        for f in [
            Family::Copy,
            Family::Value,
            Family::Boolean,
            Family::AfterAnswer,
            Family::InWord,
            Family::Slot,
            Family::Exact,
            Family::Evidence,
            Family::MaskEvidence,
            Family::Spell,
            Family::Other,
        ] {
            if out.decisions.iter().any(|r| r.family == f) {
                if out
                    .decisions
                    .iter()
                    .any(|r| r.family == f && r.terms.is_null())
                {
                    out.refused.push(EvidenceRefusal::NotCovered(f));
                } else {
                    out.covered.push(f)
                }
            } else {
                out.refused.push(EvidenceRefusal::NotAtPosition(f))
            }
        }
        (out.uncovered_steps, out.decisions) =
            out.decisions.into_iter().partition(|r| r.terms.is_null());
        Ok((lp, out))
    }

    fn inspect_position(
        &self,
        position: usize,
        epoch: usize,
    ) -> Result<PositionEvidence, EvidenceRefusal> {
        use Family::*;
        let g = self.doc.graph();
        let tokens = if self.occurrence_read().is_some() {
            g.token_sequence()
                .map_err(|_| EvidenceRefusal::Unusable)?
                .into_iter()
                .map(|n| {
                    g.token(n)
                        .and_then(|v| u32::try_from(v).ok())
                        .map(|w| (n, w))
                        .ok_or(EvidenceRefusal::Unusable)
                })
                .collect::<Result<Vec<_>, _>>()?
        } else {
            g.token_nodes()
                .iter()
                .copied()
                .zip(self.doc.tokens())
                .collect()
        };
        let mut out = PositionEvidence {
            position,
            epoch,
            tokens,
            provenance: self.record(),
            reads: vec![],
            decisions: vec![],
            uncovered_steps: vec![],
            numeric: None,
            covered: vec![],
            refused: vec![],
        };
        // Prefix replay rebuilds node identities without adopting live
        // epoch tables. Stamp the report using its as-of edit count.
        if epoch > 0 {
            out.provenance[RECORD_EPOCH] = epoch.into();
        }
        // Inside a spelling the lower distribution is cached. It is not a fresh read.
        if self.spelling() {
            out.refused
                .extend([Block, Story, Numeric, BaseReadout].map(EvidenceRefusal::NotAtPosition));
            return Ok(out);
        }
        // Route terms cover retrieved vectors, not the final logit projection,
        // optional readout rows, filters and normalisation of the base distribution.
        out.refused.push(EvidenceRefusal::NotCovered(BaseReadout));
        let inspection = self.base.inspect();
        for part in inspection.reads.parts {
            let family = if part.source == ReadSource::Story {
                Story
            } else {
                Block
            };

            let src = part.source;
            // F0 has no attention route. Its empty primary block cannot supply values.
            if src == ReadSource::Primary && !self.base.model().arm.attention {
                if self.occurrence_read().is_some() {
                    continue;
                }
                if self
                    .order
                    .iter()
                    .any(|s| s.op.operator().needs_declaration())
                    && part.route.is_empty()
                    && part
                        .retrieved
                        .iter()
                        .chain(&part.contribution)
                        .all(|x| x.to_bits() == 0)
                {
                    continue;
                }
            }
            let missing = || EvidenceRefusal::MissingValue(src);
            let tg = self.base.token_graph_ref().ok_or_else(missing)?;
            let addressed = inspection
                .addressed
                .iter()
                .find(|a| a.source == src.addressed_by())
                .ok_or_else(missing)?;
            if addressed.candidates.is_empty() {
                continue;
            }
            let mut candidates = Vec::new();
            let mut by_index = std::collections::BTreeMap::new();
            for candidate in &addressed.candidates {
                by_index.insert(candidate.index, candidates.len());
                let node = candidate.node.ok_or_else(missing)?;
                let dense = |table| {
                    tg.table_type(table)
                        .and_then(|t| g.dense(node, t))
                        .ok_or_else(missing)
                };
                let (value, offset) = match src {
                    ReadSource::Story => {
                        let r = self.base.model().story_read.as_ref().ok_or_else(missing)?;
                        let distance = self
                            .base
                            .story_distances()
                            .get(candidate.index)
                            .ok_or_else(missing)?;
                        let row = r.table_row(candidate.token);
                        (row, (distance - 1) * row.len())
                    }
                    ReadSource::Primary => (dense(Table::Values)?, 0),
                    ReadSource::Head(i) => (dense(Table::Head(i))?, 0),
                    ReadSource::PrimaryContext | ReadSource::HeadContext(_) => {
                        if candidate.is_start() {
                            candidates.push(ValueTerm {
                                node,
                                token: candidate.token,
                                score: candidate.score,
                                value: Vec::new(),
                                offset: 0,
                            });
                            continue;
                        }
                        if candidate.index + 1 == inspection.position {
                            (inspection.first.as_slice(), 0)
                        } else {
                            let t = g.types.get(crate::token_graph::FIRST).ok_or_else(missing)?;
                            (g.dense(node, t).ok_or_else(missing)?, 0)
                        }
                    }
                };
                candidates.push(ValueTerm {
                    node,
                    token: candidate.token,
                    score: candidate.score,
                    value: value.to_vec(),
                    offset,
                });
            }
            let terms = part
                .route
                .iter()
                .map(|slot| Ok((*by_index.get(&slot.node).ok_or_else(missing)?, slot.weight)))
                .collect::<Result<Vec<_>, EvidenceRefusal>>()?;
            let model = self.base.model();
            let policy = match src.addressed_by() {
                ReadSource::Primary => model.attention.to_json(),
                ReadSource::Head(i) => model.heads[i].attention.to_json(),
                ReadSource::Story => {
                    json!({"weighting":"softmax","window":model.story_read.as_ref().ok_or_else(missing)?.window()})
                }
                _ => return Err(missing()),
            };
            let ev = ReadEvidence {
                source: src,
                candidates,
                terms,
                policy,
                retrieved: part.retrieved,
                contribution: part.contribution,
            };
            ev.check()?;
            out.reads.push(ev);
            if !out.covered.contains(&family) {
                out.covered.push(family);
            }
        }
        for f in [Block, Story] {
            if !out.covered.contains(&f) {
                out.refused.push(EvidenceRefusal::NotAtPosition(f));
            }
        }
        match (&self.numeric, self.policy.as_deref()) {
            (Some(n), Some(p)) if !self.spelling() => match n.offer_terms(&g, p) {
                Ok(Some(ev)) => {
                    out.numeric = Some(ev);
                    out.covered.push(Numeric)
                }
                Ok(None) => out.refused.push(EvidenceRefusal::NotAtPosition(Numeric)),
                Err(RowsRefusal::NoEvidence) => {
                    out.refused.push(EvidenceRefusal::NotCovered(Numeric))
                }
                Err(e) => return Err(EvidenceRefusal::Numeric(e)),
            },
            _ => out.refused.push(EvidenceRefusal::NotAtPosition(Numeric)),
        }
        Ok(out)
    }
}

impl PositionEvidence {
    pub fn to_json(&self) -> Value {
        let reads:Vec<_>=self.reads.iter().map(|r|{
            let candidates:Vec<_>=r.candidates.iter().map(|c|json!({"node":c.node,"token":c.token,"value":c.value,"offset":c.offset,"score":c.score})).collect();
            let terms:Vec<_>=r.terms.iter().map(|&(candidate,weight)|json!({"candidate":candidate,"weight":weight})).collect();
            json!({"source":r.source.to_string(),"policy":r.policy,"candidates":candidates,"terms":terms,"retrieved":r.retrieved,"contribution":r.contribution})
        }).collect();
        let numeric = self.numeric.as_ref().map(|(goal, ev)| {
            let candidates: Vec<_> = ev.candidates.iter().map(|c| c.to_json()).collect();
            let vectors: Vec<_> = ev
                .vectors
                .iter()
                .map(|(sentence, v)| json!({"sentence":sentence,"vector":v}))
                .collect();
            json!({"goal":goal,"chosen":ev.chosen,"policy_id":ev.policy.content_id().map(|id|id.to_string()),"terms":candidates,"vectors":vectors})
        });
        let refused: Vec<_> = self
            .refused
            .iter()
            .map(|r| match r {
                EvidenceRefusal::NotCovered(f) => json!({"family":f.name(),"reason":"not_covered"}),
                EvidenceRefusal::NotAtPosition(f) => {
                    json!({"family":f.name(),"reason":"not_at_position"})
                }
                other => json!({"reason":format!("{other:?}")}),
            })
            .collect();
        let decisions:Vec<_>=self.decisions.iter().map(|r|json!({"family":r.family.name(),"step":r.step,"index":r.index,"substage":r.substage,"policy_id":r.policy_id,"terms":r.terms})).collect();
        let gaps: Vec<_> = self.uncovered_steps.iter().map(|r| json!({
            "family":r.family.name(), "step":r.step,"index":r.index,"substage":r.substage, "policy_id":r.policy_id, "reason":"not_covered"
        })).collect();
        json!({"uncovered_steps":gaps,"decisions":decisions,"position":self.position,"epoch":self.epoch,"provenance":self.provenance,"tokens":self.tokens,
        "reads":reads,"numeric":numeric,"covered":self.covered.iter().map(|f|f.name()).collect::<Vec<_>>(),"refused":refused})
    }
}
