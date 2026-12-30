//! What a model says comes next in a text. Every step reads the commit it is given and returns numbers. The one that
//! chooses Clauses writes its choice, and the step after it reads what was written.
use super::features::{scaled, Features, Subject};
use super::seen::{form, named, row_of, Seen};
use super::{last_words, words, Lexis, Text, SELECTS};
use crate::clause_read::evidence::{values, Link};
use crate::clause_read::ClauseRead;
use crate::compose::steps::StepOperator;
use crate::compose::{Composition, Stop};
use crate::cycle::selection::Members;
use crate::cycle::Selection;
use crate::exact::ExactMixStep;
use crate::lexical::Rows;
use crate::occurrence::reuse::{total, Reuse};
use crate::occurrence::{paths, Form};
use crate::selected_read::SelectedRead;
use crate::state::Mode;
use crate::Model;
use knotrail::ordered2::Graph;
use std::cell::RefCell;
use std::collections::BTreeSet;
use std::sync::Arc;

/// A text and the model that reads it.
pub struct Session {
    model: Arc<Model>,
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

impl Session {
    /// Refuses a composition with a step that this runtime does not have, rather than leaving the step out.
    pub fn new(
        model: Arc<Model>,
        composition: &Composition,
        vocab: &[String],
        limits: Limits,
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
                    Form::Reuse(r) if r.plan().iter().all(|p| !p.control) => Some(&r.rows),
                    _ => return Err("this occurrence read is not in the text runtime".into()),
                },
                StepOperator::Clauses(c) => {
                    lexis.cuts = c.cuts.rows.clone();
                    Some(&c.rows)
                }
                StepOperator::Selected(s) => Some(&s.rows),
                other => return Err(format!("step {} is not in the text runtime", other.kind())),
            };
            if let (Some(rows), true) = (rows, lexis.named.is_empty()) {
                lexis.named = named(rows, vocab);
            }
            steps.push(step.op);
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

    /// The log-probability of each word next.
    pub fn next_log_probs(&mut self) -> Result<Vec<f64>, String> {
        let open = self.text.open().map_err(said)?;
        let held = words(&self.text.graph().map_err(said)?, open.sentence).map_err(said)?;
        let mut row = self.model.logits_after(&held);
        crate::cycle::selection::normalise_log(&mut row);
        let reads = |s: &StepOperator| !matches!(s, StepOperator::ExactMix(_));
        let seen = match self.steps.iter().any(reads) {
            true => Some(Seen::read(&self.text.graph().map_err(said)?).map_err(said)?),
            false => None,
        };
        for i in 0..self.steps.len() {
            row = match (self.steps[i].clone(), &seen) {
                (StepOperator::ExactMix(x), _) => {
                    exact(&x, &self.text.graph().map_err(said)?, &row)?
                }
                (StepOperator::Occurrences(read), Some(seen)) => match &*read {
                    Form::Reuse(r) => reuse(r, seen, &row)?,
                    _ => return Err("this occurrence read is not in the text runtime".into()),
                },
                (StepOperator::Clauses(c), Some(seen)) => {
                    if self.text.choice().map_err(said)?.is_none() && !seen.clauses.is_empty() {
                        let weights = choose(&c, seen)?;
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

    /// The words of the Clauses that the choice on the graph takes from.
    fn selected(&self, read: &SelectedRead, seen: &Seen, row: &[f64]) -> Result<Vec<f64>, String> {
        let g = self.text.graph().map_err(said)?;
        let mut held = Members::new(read.unknown);
        if let Some(choice) = self.text.choice().map_err(said)? {
            let rows = g.rows().map_err(said)?;
            for used in rows.row(choice).map_err(said)?.uses() {
                if used.record.label != SELECTS {
                    continue;
                }
                let weight =
                    crate::occurrence::witness::selection_weight(used.weight).map_err(said)?;
                let clause = rows.row(used.target).map_err(said)?;
                for token in super::seen::targets(clause.uses(), super::HOLDS) {
                    let token = rows.row(token).map_err(said)?;
                    let word = super::seen::targets(token.uses(), super::IS)
                        .next()
                        .and_then(row_of);
                    if let Some(word) = word {
                        held.offer(word, used.target, || weight, |_| {});
                    }
                }
            }
        }
        let found: Vec<(u32, f64)> = held.eligible().map(|(word, _, w)| (word, w)).collect();
        let mixed = read.member_row(row, &found).map_err(said)?;
        let Some(policy) = &read.contribution else {
            return Ok(mixed);
        };
        let recent = |id: u32, tokens: usize| {
            let mut last = seen.tokens.iter().rev().take(tokens);
            Ok(last.any(|t| t.form == Some(form(id))))
        };
        let settled = read.resolved(policy, |p| read.cell(p, &mixed, &found, recent));
        settled.and_then(|c| c.settle(&mixed, &found)).map_err(said)
    }
}

fn exact(step: &ExactMixStep, g: &Graph<'_>, row: &[f64]) -> Result<Vec<f64>, String> {
    let reach = step.memory().config().order.saturating_sub(1);
    let last = last_words(g, reach).map_err(said)?;
    let prefix = &step.params().prefix;
    let from_prefix = (reach - last.len()).min(prefix.len());
    let mut context = prefix[prefix.len() - from_prefix..].to_vec();
    context.extend(last.iter().map(|&w| w as u32));
    let memory = step.memory().dist(&context)?;
    let p = step.params();
    crate::mix::log_linear_recorded(row, &memory, p.k_base, p.w, p.floor, |_, _| {})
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
    let mut scores = vec![];
    for &form in uses.keys() {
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
        let each = plan
            .iter()
            .map(|p| Ok(scaled(features.value(&p.feature, &subject)?, p.scale)));
        let values = each
            .collect::<Result<Vec<f64>, crate::occurrence::ReadError>>()
            .map_err(said)?;
        scores.push((at, read.score(&values)));
    }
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

/// How much of the next word comes from each Clause: by where it stands and which words of the open Sentence it has.
fn choose(read: &ClauseRead, seen: &Seen) -> Result<Vec<(knotrail::Id, f64)>, String> {
    let mut asked = BTreeSet::new();
    let mut links = vec![];
    let held: Vec<BTreeSet<_>> = {
        let form_of: std::collections::BTreeMap<_, _> =
            seen.tokens.iter().map(|t| (t.id, t.form)).collect();
        let forms = |c: &(_, Vec<_>)| {
            c.1.iter()
                .filter_map(|t| form_of.get(t).copied().flatten())
                .collect()
        };
        seen.clauses.iter().map(forms).collect()
    };
    for token in &seen.tokens[seen.open..] {
        let Some((form, word)) = token.form.and_then(|f| Some((f, row_of(f)? as usize))) else {
            continue;
        };
        if !read.data.links[word] || !asked.insert(form) {
            continue;
        }
        let clauses: Vec<usize> = (0..held.len())
            .filter(|&c| held[c].contains(&form))
            .collect();
        if !clauses.is_empty() {
            links.push(Link {
                common: read.data.common[word],
                held_by: clauses.len(),
                clauses,
            });
        }
    }
    let types: Vec<_> = read.clause.iter().map(|w| (w.evidence, w.scale)).collect();
    let scores = values(held.len(), &links, &types)
        .iter()
        .map(|v| total(&read.clause, v))
        .collect();
    let chosen = crate::cycle::selection::Reduction::LogScore.apply(scores, [], None);
    let chosen = chosen.ok_or("the clause scores leave no mass")?;
    let ids = seen.clauses.iter().map(|c| c.0);
    Ok(ids.zip(chosen.into_iter().map(f64::exp)).collect())
}
