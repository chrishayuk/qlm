//! What a model says comes next in a text. Every step reads the commit it is given and returns numbers. The one that
//! chooses Clauses writes its choice, and the step after it reads what was written.
use super::clauses;
use super::features::{scaled, Features, Subject};
use super::seen::{form, named, row_of, targets, Seen};
use super::{last_words, words, Lexis, Text, HOLDS, IS, SELECTS};
use crate::clause_read::ClauseRead;
use crate::compose::steps::StepOperator;
use crate::compose::{Composition, Stop};
use crate::cycle::selection::Members;
use crate::cycle::Selection;
use crate::exact::ExactMixStep;
use crate::lexical::Rows;
use crate::occurrence::reuse::Reuse;
use crate::occurrence::{paths, Form, ReadError};
use crate::selected_read::{Predicate, SelectedRead};
use crate::state::Mode;
use crate::Model;
use knotrail::ordered2::Graph;
use knotrail::Id;
use std::cell::RefCell;
use std::ops::Deref;

/// A text and the model that reads it.
pub struct Session<M> {
    model: M,
    steps: Vec<StepOperator>,
    lexis: Lexis,
    limits: Limits,
    pushed: usize,
    pub text: Text,
}

/// What a session may hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub max_tokens: usize,
    /// Past this, the commits before the present one are let go; a text that is larger on its own takes no more words.
    pub max_bytes: usize,
}

fn said(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}

impl<M: Deref<Target = Model>> Session<M> {
    /// Refuses a composition with a step that this runtime does not have, rather than leaving the step out.
    pub fn new(
        model: M,
        composition: &Composition,
        vocab: &[String],
        limits: Limits,
    ) -> Result<Self, String> {
        Self::with_candidate(model, composition, vocab, limits, None)
    }

    /// The same, written as `candidate` cuts Clauses: a read being fitted, whose step the composition does not have.
    pub(crate) fn with_candidate(
        model: M,
        composition: &Composition,
        vocab: &[String],
        limits: Limits,
        candidate: Option<&ClauseRead>,
    ) -> Result<Self, String> {
        let (below, complete) = composition.order();
        let mut lexis = Lexis {
            named: vec![],
            cuts: vec![],
            end: model.end(),
        };
        let mut steps = vec![];
        for step in below.into_iter().chain(complete) {
            let rows: Option<&Rows> = match &step.op {
                StepOperator::ExactMix(_) => None,
                StepOperator::Occurrences(read) => match &**read {
                    Form::Reuse(r) if r.features().is_empty() && r.gate_features().is_empty() => {
                        Some(&r.rows)
                    }
                    _ => return Err("this occurrence read is not in the text runtime".into()),
                },
                StepOperator::Clauses(c) => {
                    lexis.cuts = c.cuts.rows.clone();
                    Some(&c.rows)
                }
                StepOperator::Selected(s) => {
                    reads_the_choice(s)?;
                    Some(&s.rows)
                }
                other => return Err(format!("step {} is not in the text runtime", other.kind())),
            };
            if let (Some(rows), true) = (rows, lexis.named.is_empty()) {
                lexis.named = named(rows, vocab);
            }
            steps.push(step.op);
        }
        if let Some(read) = candidate {
            lexis.cuts = read.cuts.rows.clone();
            lexis.named = named(&read.rows, vocab);
        }
        let text = Text::new().map_err(said)?;
        Ok(Session {
            model,
            steps,
            lexis,
            limits,
            pushed: 0,
            text,
        })
    }

    /// Adds a word, with how it came to be here.
    pub fn push(&mut self, word: usize, mode: Mode) -> Result<(), String> {
        crate::token_graph::token_origin(Some(mode))?;
        if word > self.lexis.end {
            return Err(format!("word {word} outside the vocabulary"));
        }
        if self.pushed >= self.limits.max_tokens {
            return Err(format!(
                "the text is at its limit of {} words",
                self.limits.max_tokens
            ));
        }
        let most = self.limits.max_bytes;
        if self.text.held() > most {
            self.text.forget_history().map_err(said)?;
            if self.text.held() > most {
                return Err(format!("the text alone holds more than its {most} bytes"));
            }
        }
        self.text.push(word, mode, &self.lexis).map_err(said)?;
        self.pushed += 1;
        Ok(())
    }

    /// The most probable word each time, until `stop`.
    pub fn generate_greedy(&mut self, stop: Stop) -> Result<Vec<usize>, String> {
        let (mut out, mut ends) = (vec![], 0);
        while out.len() < stop.max_tokens && stop.end.is_none_or(|(_, n)| ends < n) {
            let word = crate::sample::greedy(&self.next_log_probs()?);
            self.push(word, Mode::Statistical)?;
            ends += usize::from(stop.end.is_some_and(|(e, _)| e as usize == word));
            out.push(word);
        }
        Ok(out)
    }

    /// The words of the open Sentence, which are all that the base model reads.
    fn sentence(&self) -> Result<Vec<usize>, String> {
        let open = self.text.open().map_err(said)?;
        words(&self.text.graph().map_err(said)?, open.sentence).map_err(said)
    }

    /// The whole text as the next prediction reads it.
    pub(crate) fn seen(&self) -> Result<Seen, String> {
        Seen::read(&self.text.graph().map_err(said)?).map_err(said)
    }

    /// What the base model's readout multiplies at the next position.
    pub fn readout_input(&self) -> Result<Vec<f64>, String> {
        Ok(self.model.state_after(&self.sentence()?))
    }

    /// The base model's own log-probability of each word next.
    pub fn base_log_probs(&self) -> Result<Vec<f64>, String> {
        let mut row = self.model.logits_after(&self.sentence()?);
        crate::cycle::selection::normalise_log(&mut row);
        Ok(row)
    }

    /// What the exact memory says of each word next.
    pub fn exact_memory(&self, step: &ExactMixStep) -> Result<Vec<f64>, String> {
        exact(step, &self.text.graph().map_err(said)?)
    }

    /// The log-probability of each word next.
    pub fn next_log_probs(&mut self) -> Result<Vec<f64>, String> {
        let mut row = self.base_log_probs()?;
        let reads = |s: &StepOperator| !matches!(s, StepOperator::ExactMix(_));
        let seen = match self.steps.iter().any(reads) {
            true => Some(self.seen()?),
            false => None,
        };
        for i in 0..self.steps.len() {
            row = match (self.steps[i].clone(), &seen) {
                (StepOperator::ExactMix(x), _) => {
                    let (memory, p) = (self.exact_memory(&x)?, x.params());
                    crate::mix::log_linear(&row, &memory, p.k_base, p.w, p.floor)?
                }
                (StepOperator::Occurrences(read), Some(seen)) => match &*read {
                    Form::Reuse(r) => reuse(r, seen, &row)?,
                    _ => return Err("this occurrence read is not in the text runtime".into()),
                },
                (StepOperator::Clauses(c), Some(seen)) => {
                    if self.text.choice().map_err(said)?.is_none() && !seen.clauses.is_empty() {
                        let weights = clauses::choose(&c, seen)?;
                        self.text.choose(&weights).map_err(said)?;
                    }
                    row
                }
                (StepOperator::Selected(s), Some(seen)) => self.selected(&s, seen, &row)?,
                (other, _) => return Err(format!("step {}", other.kind())),
            };
        }
        Ok(row)
    }

    /// The words that one Clause of the choice on the graph holds, each with what the choice gives that Clause, in the
    /// order of the vocabulary.
    pub(crate) fn found(&self, read: &SelectedRead) -> Result<Vec<(u32, f64)>, String> {
        reads_the_choice(read)?;
        let g = self.text.graph().map_err(said)?;
        let mut held = Members::new(read.unknown);
        let Some(choice) = self.text.choice().map_err(said)? else {
            return Ok(vec![]);
        };
        let rows = g.rows().map_err(said)?;
        let row = rows.row(choice).map_err(said)?;
        for used in row.uses().iter().filter(|u| u.record.label == SELECTS) {
            let weight = crate::occurrence::witness::selection_weight(used.weight).map_err(said)?;
            let clause = rows.row(used.target).map_err(said)?;
            for token in targets(clause.uses(), HOLDS) {
                let token = rows.row(token).map_err(said)?;
                let form = targets(token.uses(), IS).next();
                if let Some(word) = form.and_then(row_of) {
                    held.offer(word, used.target, || weight, |_| {});
                }
            }
        }
        Ok(held.eligible().map(|(word, _, w)| (word, w)).collect())
    }

    fn selected(&self, read: &SelectedRead, seen: &Seen, row: &[f64]) -> Result<Vec<f64>, String> {
        let found = self.found(read)?;
        let mixed = read.member_row(row, &found).map_err(said)?;
        let Some(policy) = &read.contribution else {
            return Ok(mixed);
        };
        let settled = read.resolved(policy, |p| cell(read, p, seen, &mixed, &found));
        settled.and_then(|c| c.settle(&mixed, &found)).map_err(said)
    }
}

/// The selected read names its relations as data. The text has one choice and one way that a Clause holds its words, so
/// any other name is refused, never read as these.
fn reads_the_choice(read: &SelectedRead) -> Result<(), String> {
    use crate::clause_read::{MEMBER, SELECTS};
    match (&read.selects[..], &read.members[..]) {
        ([s], [m]) if s == SELECTS && m == MEMBER => Ok(()),
        _ => Err("the selected read follows relations that a text does not have".into()),
    }
}

/// Which case of `predicates` the present text is.
pub(crate) fn cell(
    read: &SelectedRead,
    predicates: &[Predicate],
    seen: &Seen,
    row: &[f64],
    found: &[(u32, f64)],
) -> Result<usize, ReadError> {
    read.cell(predicates, row, found, |id, tokens| {
        let mut last = seen.tokens.iter().rev().take(tokens);
        Ok(last.any(|t| t.form == Some(form(id))))
    })
}

fn exact(step: &ExactMixStep, g: &Graph<'_>) -> Result<Vec<f64>, String> {
    let reach = step.memory().config().order.saturating_sub(1);
    let last = last_words(g, reach).map_err(said)?;
    let prefix = &step.params().prefix;
    let from_prefix = (reach - last.len()).min(prefix.len());
    let mut context = prefix[prefix.len() - from_prefix..].to_vec();
    context.extend(last.iter().map(|&w| w as u32));
    step.memory().dist(&context)
}

/// The words the text has used, each weighed by what its uses say of it.
fn reuse(read: &Reuse, seen: &Seen, base: &[f64]) -> Result<Vec<f64>, String> {
    if base.len() != read.width || read.rarity.len() != read.width {
        return Err("reuse row or rarity width".into());
    }
    let (plan, gate_plan) = (read.plan(), read.gate_plan());
    let uses = seen.uses();
    let features = Features {
        seen,
        uses: &uses,
        depth: read.run_limit.unwrap_or(0),
        open: paths::open_sentence(),
        later: paths::sentences_after(),
        picked: RefCell::new(None),
    };
    // a control reads its value at the next word in order of first use, the first after the last
    let mut forms: Vec<Id> = uses.keys().copied().collect();
    if read.reads_runs() {
        forms.sort_unstable_by_key(|f| uses[f][0]);
    }
    let mut scores = vec![];
    for (i, &form) in forms.iter().enumerate() {
        let word = row_of(form).ok_or("a form of another vocabulary")?;
        let at = word as usize;
        if !base[at].is_finite() || read.unknown == Some(word) {
            continue;
        }
        let subject = Subject {
            form: Some(form),
            rarity: Some(read.rarity[at]),
            base: Some(base[at]),
            native_odds: None,
        };
        let neighbour = Subject {
            form: Some(forms[(i + 1) % forms.len()]),
            ..subject
        };
        let each = plan.iter().map(|p| {
            let of = if p.control { &neighbour } else { &subject };
            Ok(scaled(features.value(&p.feature, of)?, p.scale))
        });
        let values = each
            .collect::<Result<Vec<f64>, crate::occurrence::ReadError>>()
            .map_err(said)?;
        scores.push((at, read.score(&values)));
    }
    scores.sort_unstable_by_key(|s| s.0);
    let support = Selection::support(base, scores.into_iter(), Some(&read.kept())).map_err(said)?;
    let odds = match support.branches().native_odds() {
        None => None,
        Some(native_odds) => {
            let at = Subject {
                native_odds: Some(native_odds),
                ..Subject::default()
            };
            let each = gate_plan
                .iter()
                .map(|p| Ok(scaled(features.value(&p.feature, &at)?, p.scale)));
            let values = each.collect::<Result<Vec<f64>, crate::occurrence::ReadError>>();
            Some(read.log_odds(&values.map_err(said)?))
        }
    };
    Selection::partition(support, odds).map_err(said)
}
