//! A parent checkpoint opened for the fit, the unfitted read over it, and what the text shows of both.

use super::super::{corpus, corpus::Documents, native};
use super::{Control, Position, Refusal, Request, Result, Split};
use crate::clause_read::{ClauseRead, Cuts, Data, Origin, Reading, VERSION};
use crate::compose::StepAllowance;
use crate::occurrence::reuse::Weighted;
use crate::occurrence::ReadError;
use crate::{ComposedSession, Composition, Model, Policy, Sections};
use qlm_format::Checkpoint;
use qlm_wgraph::Mode;
use rayon::prelude::*;
use std::sync::atomic::{AtomicUsize, Ordering};

pub struct Parent {
    pub(super) checkpoint: Checkpoint,
    pub(super) sections: Sections,
    model: Model,
    composition: Composition,
    pub read: ClauseRead,
}

fn session(e: ReadError) -> Refusal {
    Refusal::Session(e.to_string())
}

fn unfitted<T: Copy>(s: &super::Scaled<T>) -> Weighted<T> {
    Weighted {
        evidence: s.evidence,
        scale: s.scale,
        weight: 0.0,
    }
}

impl Parent {
    pub fn open(request: &Request, cancel: &dyn Fn() -> bool) -> Result<Self> {
        let checkpoint = Checkpoint::open(&request.parent)?;
        if checkpoint.id != request.parent_id {
            return Err(Refusal::Parent {
                expected: request.parent_id.clone(),
                found: checkpoint.id,
            });
        }
        let sections = Sections::from_checkpoint(&checkpoint)?;
        if sections.clauses.is_some() {
            return Err(Refusal::Composition("it already has a clause read"));
        }
        let vocab = &checkpoint.vocab;
        let row = |w: &String| {
            let at = vocab.iter().position(|v| v == w);
            at.map(|i| i as u32).ok_or_else(|| Refusal::Cut(w.clone()))
        };
        let mut read = ClauseRead {
            version: VERSION,
            semantics: crate::clause_read::SEMANTICS.into(),
            text: crate::spell::SENTENCES_1.into(),
            width: vocab.len() + 1,
            unknown: crate::spell::unknown_row(vocab),
            max_tokens: request.max_tokens,
            cuts: Cuts {
                words: request.cuts.clone(),
                rows: request.cuts.iter().map(row).collect::<Result<_>>()?,
                origin: Origin::Supplied,
            },
            clause: request.clause.iter().map(unfitted).collect(),
            word: unfitted(&request.word),
            data: Self::words(vocab, request, cancel)?.into(),
            rows: Default::default(),
        };
        // the rows of the composition the read joins, through the one resolver
        let mut joint = sections.clone();
        joint.clauses = Some(read.clone());
        read.rows = joint.rows_for(vocab)?;
        read.check(vocab.len() + 1).map_err(session)?;
        let composition =
            Composition::from_sections(sections.clone(), vocab).map_err(Refusal::Session)?;
        let model = Model::from_checkpoint_base_only(&checkpoint)?;
        Ok(Self {
            checkpoint,
            sections,
            model,
            composition,
            read,
        })
    }

    /// Which words can link clauses (letters only), and which of them are among the request's common words.
    fn words(vocab: &[String], request: &Request, cancel: &dyn Fn() -> bool) -> Result<Data> {
        let c = &request.common;
        let docs = corpus::documents(&c.text.source(), vocab, cancel).map_err(Refusal::Corpus)?;
        let mut counts = vec![0u64; vocab.len()];
        for doc in docs {
            if cancel() {
                return Err(Refusal::Fit(native::Refusal::Cancelled));
            }
            for id in doc.into_iter().flatten() {
                *counts
                    .get_mut(id as usize)
                    .ok_or_else(|| Refusal::Words(format!("unknown row {id}")))? += 1;
            }
        }
        let unknown = crate::spell::unknown_row(vocab);
        let links: Vec<_> = vocab
            .iter()
            .enumerate()
            .map(|(i, w)| {
                Some(i as u32) != unknown && !w.is_empty() && w.chars().all(char::is_alphabetic)
            })
            .collect();
        let mut rows: Vec<_> = (0..counts.len()).collect();
        rows.sort_by_key(|&r| (std::cmp::Reverse(counts[r]), r));
        let mut common = vec![false; counts.len()];
        for i in rows.into_iter().take(c.words) {
            common[i] = links[i];
        }
        Ok(Data { links, common })
    }

    pub fn vocab(&self) -> &[String] {
        &self.checkpoint.vocab
    }

    pub fn documents(
        &self,
        split: &Split,
        skip: usize,
        take: usize,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Documents> {
        let docs = corpus::documents(&split.source(), &self.checkpoint.vocab, cancel)
            .map_err(Refusal::Corpus)?;
        let found = docs.len();
        let docs: Documents = docs.into_iter().skip(skip).take(take).collect();
        if docs.len() < take {
            return Err(Refusal::TooFewStories {
                asked: skip + take,
                found,
            });
        }
        Ok(docs)
    }

    fn session(&self, tokens: usize) -> Result<ComposedSession<&Model>> {
        let below = self.sections.occurrences.as_ref();
        let base = below.map_or(StepAllowance::STANDARD, |f| f.allowance());
        // the session the fitted read will run in
        let allowance = self.read.allowance(base);
        let s = self
            .composition
            .session(&self.model, Policy::Threshold, tokens);
        Ok(s.map_err(Refusal::Session)?.with_allowance(allowance))
    }

    /// Every position of `docs` whose next word stands in exactly one earlier clause, in document order, as the
    /// parent's session and the read see it.
    pub fn observe(
        &self,
        docs: &Documents,
        control: Control,
        values: usize,
    ) -> Result<Vec<Position>> {
        let held = AtomicUsize::new(0);
        let rows: Result<Vec<Vec<Position>>> = (docs.par_iter().enumerate())
            .map(|(document, doc)| self.document(document, doc, control, &held, values))
            .collect();
        Ok(rows?.into_iter().flatten().collect())
    }

    fn document(
        &self,
        document: usize,
        doc: &[Vec<u32>],
        control: Control,
        held: &AtomicUsize,
        limit: usize,
    ) -> Result<Vec<Position>> {
        let end = self.model.end() as u32;
        let mut s = self.session(doc.iter().map(|s| s.len() + 1).sum())?;
        let mut out = vec![];
        for t in doc.iter().flat_map(|s| s.iter().copied().chain([end])) {
            let found = self.found(&s, document, control)?;
            if let Some(m) = found.members.iter().find(|m| m.word == t) {
                let clause = m.clause;
                let row = s.next_log_probs().map_err(Refusal::Session)?;
                let mut members = vec![];
                let mut hit = None;
                for m in &found.members {
                    let base = row[m.word as usize];
                    if base.is_finite() {
                        hit = hit.or((m.word == t).then_some(members.len()));
                        members.push((base, m.clause));
                    }
                }
                let evidence = found.values.concat();
                let added = evidence.len() + members.len();
                if held.fetch_add(added, Ordering::Relaxed) + added > limit {
                    return Err(Refusal::Fit(native::Refusal::Limit));
                }
                // a word the row rules out is no choice the read has
                if let Some(hit) = hit {
                    out.push(Position {
                        document,
                        weight: 1.0,
                        values: evidence,
                        clause,
                        members,
                        hit,
                    });
                }
            }
            s.push_unscored_from(t, Mode::Observed)
                .map_err(Refusal::Session)?;
        }
        Ok(out)
    }

    fn found(
        &self,
        s: &ComposedSession<&Model>,
        document: usize,
        control: Control,
    ) -> Result<Reading> {
        let place = |t, own, clauses| control.place(document, t, own, clauses);
        let g = s.document().graph();
        self.read.read_placed(&g, &place).map_err(session)
    }

    /// The parent's own row after `tokens` (END included as its id), and what the read finds there. `document` keys a
    /// control's draws.
    pub fn after(
        &self,
        tokens: &[u32],
        document: usize,
        control: Control,
    ) -> Result<(Vec<f64>, Reading)> {
        let mut s = self.session(tokens.len() + 1)?;
        for &t in tokens {
            s.push_unscored_from(t, Mode::Observed)
                .map_err(Refusal::Session)?;
        }
        let row = s.next_log_probs().map_err(Refusal::Session)?;
        Ok((row, self.found(&s, document, control)?))
    }
}
