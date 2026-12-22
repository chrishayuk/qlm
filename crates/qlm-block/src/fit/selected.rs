//! Local maximum likelihood for the last read of an immutable parent. No task labels.
//! A position is measured before its observed id is added to the session graph.
mod fitted;

use super::{base::decimals, clauses::Text, corpus};
use crate::clause_read::Origin;
use crate::compose::StepAllowance;
use crate::occurrence::reuse::Weighted;
use crate::selected_read::{needs_slots, predicates_valid, Form, Predicate, SlotTable};
use crate::selected_read::{
    Conditions, Contribution, Evidence, Real, SelectedRead, Source, VERSION,
};
use crate::{Composition, Model, Policy, Sections};
use qlm_format::Checkpoint;
use qlm_wgraph::Mode;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub parent: PathBuf,
    pub parent_id: String,
    pub texts: Vec<Text>,
    pub threads: usize,
    pub max_positions: usize,
    pub max_members: usize,
    pub stage: Stage,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Stage {
    /// Learn the exponent of the within-pool redistribution over a graph writer.
    Redistribution {
        selects: Vec<String>,
        members: Vec<String>,
        upper: f64,
        iterations: usize,
    },
    /// Choose one contribution from the supplied strengths (the first is none).
    Additive { strengths: Vec<Real> },
    /// Learn one strength code per cell of the supplied conditions, which the section keeps. The protected population
    /// index is used only in fitting.
    Conditional {
        protected: usize,
        budget: f64,
        minimum: usize,
        charge: f64,
        penalties: Vec<f64>,
        conditions: Conditions,
    },
    /// Fit a strength in `[0, limit]` for each cell of supplied predicates (`form` table), or the comparator, one
    /// coefficient per predicate and a constant, clipped to `[0, limit]` (`form` linear). Cells with fewer than
    /// `minimum` positions get none, `ridge` pulls every strength (or coefficient) toward none, and the loss of the
    /// population at index `protected` counts `1 + penalty` times. Only the fit reads `protected` and `penalty`.
    Fitted {
        protected: usize,
        penalty: f64,
        minimum: usize,
        ridge: f64,
        limit: Real,
        form: FitForm,
        origin: Origin,
        predicates: Vec<Predicate>,
        /// The comparator's iteration budget and gradient tolerance; the table is solved exactly.
        iterations: usize,
        gtol: f64,
    },
}

/// Which form [`Stage::Fitted`] fits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FitForm {
    Table,
    Linear,
}

impl Stage {
    /// The strengths a contribution stage chooses among; none for the redistribution.
    fn strengths(&self) -> &[Real] {
        match self {
            Stage::Redistribution { .. } | Stage::Fitted { .. } => &[],
            Stage::Additive { strengths } => strengths,
            Stage::Conditional { conditions, .. } => &conditions.strengths,
        }
    }
    /// The cells a contribution stage's losses are kept in.
    fn cells(&self) -> usize {
        match self {
            Stage::Conditional { conditions, .. } => conditions.cells(),
            _ => 1,
        }
    }
}
/// Why the selected read's fit refused, typed. Nothing is written after a refusal.
#[derive(Debug)]
pub enum Refusal {
    /// The request is not a fit of this read: its populations, shares, limits or stage.
    Request(&'static str),
    /// The parent on disk is not the one the request names.
    Parent {
        expected: String,
        found: String,
    },
    /// The parent cannot be the input of this stage (no clause writer, or the stage order).
    Composition(&'static str),
    Format(qlm_format::Error),
    Corpus(corpus::Refusal),
    /// A caller-supplied budget is exhausted: documents, positions or members.
    Budget(&'static str),
    /// A population in which the read finds no eligible observation of the observed word.
    NoObservations,
    /// A score or loss that is not a finite number.
    NotFinite(&'static str),
    /// The model's embedding cannot give the slot fit a predicate needs.
    Slots(crate::selected_read::SlotRefusal),
    /// A step of the live session, the read or the thread pool refused.
    Session(String),
    /// The caller asked to stop.
    Cancelled,
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Request(e) => write!(f, "request: {e}"),
            Self::Parent { expected, found } => {
                write!(f, "parent: expected {expected}, found {found}")
            }
            Self::Composition(e) => write!(f, "parent: {e}"),
            Self::Format(e) => write!(f, "{e}"),
            Self::Corpus(e) => write!(f, "corpus: {e:?}"),
            Self::Budget(e) => write!(f, "budget: {e}"),
            Self::NoObservations => write!(f, "a population has no eligible observations"),
            Self::NotFinite(e) => write!(f, "not finite: {e}"),
            Self::Slots(e) => write!(f, "slot fit: {e}"),
            Self::Session(e) => write!(f, "session: {e}"),
            Self::Cancelled => write!(f, "cancelled"),
        }
    }
}

impl std::error::Error for Refusal {}

impl From<qlm_format::Error> for Refusal {
    fn from(e: qlm_format::Error) -> Self {
        Self::Format(e)
    }
}

type Result<T> = std::result::Result<T, Refusal>;
fn session(e: impl std::fmt::Display) -> Refusal {
    Refusal::Session(e.to_string())
}

impl Request {
    fn check(&self) -> Result<()> {
        if self.threads == 0
            || self.max_positions == 0
            || self.max_members == 0
            || self.texts.is_empty()
            || self
                .texts
                .iter()
                .any(|t| t.take == 0 || !t.share.is_finite() || t.share <= 0.)
            || (self.texts.iter().map(|t| t.share).sum::<f64>() - 1.).abs() > 1e-12
        {
            return Err(Refusal::Request(
                "invalid populations, shares or fit limits",
            ));
        }
        let ok = match &self.stage {
            Stage::Redistribution {
                selects,
                members,
                upper,
                iterations,
            } => {
                *iterations > 0
                    && upper.is_finite()
                    && *upper > 0.
                    && !selects.is_empty()
                    && !members.is_empty()
                    && selects.iter().chain(members).all(|s| !s.is_empty())
            }
            Stage::Additive { strengths } => crate::selected_read::strengths_valid(strengths),
            Stage::Conditional {
                protected,
                budget,
                minimum,
                charge,
                penalties,
                conditions,
            } => {
                conditions.valid()
                    && *protected < self.texts.len()
                    && *minimum > 0
                    && [*budget, *charge]
                        .iter()
                        .chain(penalties)
                        .all(|v| v.is_finite() && *v >= 0.)
                    && !penalties.is_empty()
            }
            Stage::Fitted {
                protected,
                penalty,
                minimum,
                ridge,
                limit,
                predicates,
                iterations,
                gtol,
                ..
            } => {
                predicates_valid(predicates)
                    && *protected < self.texts.len()
                    && *minimum > 0
                    && *iterations > 0
                    && [*penalty, *ridge, *gtol]
                        .iter()
                        .all(|v| v.is_finite() && *v >= 0.)
                    && limit.0.is_finite()
                    && limit.0 > 0.
            }
        };
        if !ok {
            return Err(Refusal::Request("invalid selected fit stage"));
        }
        Ok(())
    }
}

type Label = (Vec<f64>, Vec<f64>, usize);
#[derive(Default)]
struct Sample {
    positions: usize,
    labels: Vec<Label>,
    /// The positions a fitted stage needs, in corpus order.
    points: Vec<fitted::Point>,
    // Sufficient statistics of local observed loss. Keep the reduction order within each population.
    losses: Vec<(usize, Vec<f64>)>,
}
struct Population {
    share: f64,
    positions: usize,
    labels: Vec<Label>,
    counts: Vec<usize>,
    loss: Vec<Vec<f64>>,
    points: Vec<fitted::Point>,
}

impl Population {
    /// `cells` and `strengths`: the sizes of the stage's table.
    fn collect(share: f64, docs: Vec<Sample>, cells: usize, strengths: usize) -> Self {
        let mut p = Self {
            share,
            positions: 0,
            labels: vec![],
            counts: vec![0; cells],
            loss: vec![vec![0.; strengths]; cells],
            points: vec![],
        };
        for d in docs {
            p.positions += d.positions;
            p.labels.extend(d.labels);
            p.points.extend(d.points);
            for (k, deltas) in d.losses {
                p.counts[k] += 1;
                for (sum, v) in p.loss[k].iter_mut().zip(deltas) {
                    *sum += v;
                }
            }
        }
        p
    }
    fn delta(&self, k: usize, i: usize) -> f64 {
        self.loss[k][i] / self.positions as f64
    }
}

fn likelihood(labels: &[Label], beta: f64) -> f64 {
    let lse = |x: &[f64]| {
        let m = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        m + x.iter().map(|v| (v - m).exp()).sum::<f64>().ln()
    };
    let mut total = 0.;
    for (b, lw, t) in labels {
        let scored: Vec<_> = b.iter().zip(lw).map(|(p, w)| p + beta * w).collect();
        total += lse(b) + b[*t] + beta * lw[*t] - lse(&scored);
    }
    total / labels.len() as f64
}

fn choose(
    read: &mut SelectedRead,
    stage: &Stage,
    pops: &[Population],
    cancel: &dyn Fn() -> bool,
) -> Result<Value> {
    let mean = |k, i| pops.iter().map(|p| p.share * p.delta(k, i)).sum::<f64>();
    match stage {
        Stage::Redistribution {
            upper, iterations, ..
        } => {
            if pops.iter().any(|p| p.labels.is_empty()) {
                return Err(Refusal::NoObservations);
            }
            let score = |beta| {
                pops.iter()
                    .map(|p| likelihood(&p.labels, beta) * p.share)
                    .sum::<f64>()
            };
            let (mut lo, mut hi) = (0., *upper);
            let r = (5f64.sqrt() - 1.) / 2.;
            for _ in 0..*iterations {
                if cancel() {
                    return Err(Refusal::Cancelled);
                }
                let (a, b) = (hi - r * (hi - lo), lo + r * (hi - lo));
                if score(a) < score(b) {
                    lo = a
                } else {
                    hi = b
                }
            }
            let beta = (lo + hi) / 2.;
            let value = score(beta);
            if !value.is_finite() {
                return Err(Refusal::NotFinite("redistribution score"));
            }
            read.word.weight = beta;
            Ok(json!({"beta":beta,"score":value}))
        }
        Stage::Fitted {
            protected,
            penalty,
            minimum,
            ridge,
            limit,
            form,
            origin,
            predicates,
            iterations,
            gtol,
        } => {
            let mut cells = fitted::Cells::new(1 << predicates.len());
            for (i, p) in pops.iter().enumerate() {
                let weight = if i == *protected { 1. + penalty } else { 1. };
                cells.add(
                    p.share * weight / p.positions.max(1) as f64,
                    p.points.iter().cloned(),
                );
            }
            let counts = cells.counts();
            let (form, detail) = match form {
                FitForm::Table => {
                    let s = fitted::table(&cells, *minimum, *ridge, limit.0);
                    let moved = s.iter().filter(|v| **v > 0.).count();
                    let detail = json!({"cells_moved": moved,
                        "objective": fitted::objective(&cells, *minimum, &s)});
                    let strengths = s.into_iter().map(Real).collect();
                    (Form::Table { strengths }, detail)
                }
                FitForm::Linear => {
                    let l = fitted::linear(
                        &cells,
                        predicates.len(),
                        *minimum,
                        *ridge,
                        limit.0,
                        (*iterations, *gtol),
                        cancel,
                    )
                    .map_err(|e| match e {
                        fitted::LinearRefusal::Cancelled => Refusal::Cancelled,
                        fitted::LinearRefusal::Stalled => {
                            Refusal::NotFinite("the comparator's line search")
                        }
                    })?;
                    // beside the table's objective on the same cells, so a comparator that did not move is visible
                    let table = fitted::table(&cells, *minimum, *ridge, limit.0);
                    let detail = json!({"iterations": l.iterations, "converged": l.converged,
                        "objective_with_ridge": l.objective,
                        "table_objective": fitted::objective(&cells, *minimum, &table)});
                    let form = Form::Linear {
                        constant: Real(l.theta[0]),
                        coefficients: l.theta[1..].iter().copied().map(Real).collect(),
                    };
                    (form, detail)
                }
            };
            let fitted = crate::selected_read::Fitted {
                origin: *origin,
                predicates: predicates.clone(),
                limit: *limit,
                form,
            };
            let strengths: Vec<f64> = (0..fitted.cells()).map(|k| fitted.strength(k)).collect();
            let mut detail = detail;
            detail["objective_without_ridge"] =
                json!(fitted::objective(&cells, *minimum, &strengths));
            detail["ridge_on"] = json!(match fitted.form {
                Form::Table { .. } => "each cell's strength",
                Form::Linear { .. } => "the constant and coefficients",
            });
            let moved = (0..strengths.len())
                .filter(|&k| strengths[k] > 0.)
                .map(|k| json!({"cell": k, "count": counts[k], "strength": strengths[k]}))
                .collect::<Vec<_>>();
            read.contribution = Some(Contribution {
                evidence: Evidence::Fitted(fitted),
                weight: 1.,
                scale: 1.,
            });
            Ok(json!({"counts": counts, "moved": moved, "detail": detail,
                "provenance": "strengths fitted on the request's texts; no benchmark split read"}))
        }
        Stage::Additive { strengths } => {
            let mut best = 0;
            for i in 1..strengths.len() {
                if mean(0, i) < mean(0, best) {
                    best = i;
                }
            }
            read.contribution = Some(Contribution::additive(strengths[best].0));
            Ok(json!({"strength":strengths[best].0,"delta":mean(0,best)}))
        }
        Stage::Conditional {
            protected,
            budget,
            minimum,
            charge,
            penalties,
            conditions,
        } => {
            let n = pops.iter().map(|p| p.positions).sum::<usize>() as f64;
            let (cells_of, strengths) = (conditions.cells(), conditions.strengths.len());
            let mut chosen = vec![0; cells_of];
            let mut best = 0.;
            let mut chosen_penalty = None;
            let mut curve = vec![];
            for &penalty in penalties {
                if cancel() {
                    return Err(Refusal::Cancelled);
                }
                let mut cells = vec![0; cells_of];
                let mut delta = vec![0.; pops.len()];
                for k in 0..cells_of {
                    if pops.iter().map(|p| p.counts[k]).sum::<usize>() < *minimum {
                        continue;
                    }
                    let (mut cost, mut win) = (0., 0);
                    for i in 1..strengths {
                        let objective =
                            mean(k, i) + penalty * pops[*protected].delta(k, i) + charge / n;
                        if !objective.is_finite() {
                            return Err(Refusal::NotFinite("penalty"));
                        }
                        if objective < cost {
                            cost = objective;
                            win = i;
                        }
                    }
                    cells[k] = win as u8;
                    for (d, p) in delta.iter_mut().zip(pops) {
                        *d += p.delta(k, win);
                    }
                }
                let score = delta
                    .iter()
                    .zip(pops)
                    .map(|(d, p)| p.share * d)
                    .sum::<f64>();
                curve.push(json!({"penalty":penalty,"delta":delta}));
                if delta[*protected] <= *budget && score < best {
                    best = score;
                    chosen_penalty = Some(penalty);
                    chosen = cells;
                }
            }
            read.contribution = Some(Contribution {
                evidence: Evidence::Conditional {
                    conditions: conditions.clone(),
                    cells: chosen,
                },
                weight: 1.,
                scale: 1.,
            });
            Ok(json!({"penalty":chosen_penalty,"curve":curve}))
        }
    }
}

/// A fit retains the exact checkpoint it observed, including all upstream stages.
pub struct Fitted {
    parent: Checkpoint,
    read: SelectedRead,
    record: Value,
}
impl Fitted {
    pub fn read(&self) -> &SelectedRead {
        &self.read
    }
    pub fn record(&self) -> &Value {
        &self.record
    }
    pub fn save(&self, out: &Path, engine: String, created: &str) -> Result<String> {
        crate::sections::write_selected(
            &self.parent,
            self.read.clone(),
            self.record.clone(),
            engine,
            out,
            created,
        )
        .map_err(Refusal::Format)
    }
}

/// Score only the existing reader's own observed-token loss. Corpus order is retained across threads.
pub fn fit(request: Request, cancel: &(dyn Fn() -> bool + Sync)) -> Result<Fitted> {
    request.check()?;
    if cancel() {
        return Err(Refusal::Cancelled);
    }
    let parent = Checkpoint::open(&request.parent)?;
    if parent.id != request.parent_id {
        return Err(Refusal::Parent {
            expected: request.parent_id.clone(),
            found: parent.id.clone(),
        });
    }
    let sections = Sections::from_checkpoint(&parent)?;
    let writer = (sections.clauses.as_ref()).ok_or(Refusal::Composition("no clause writer"))?;
    let mut read = match (&request.stage, &sections.selected) {
        (
            Stage::Redistribution {
                selects, members, ..
            },
            None,
        ) => SelectedRead {
            version: VERSION,
            width: writer.width,
            unknown: writer.unknown,
            max_tokens: writer.max_tokens,
            selects: selects.clone(),
            members: members.clone(),
            word: Weighted {
                evidence: Source::SelectionLogWeight,
                scale: 1.,
                weight: 0.,
            },
            contribution: None,
            rows: writer.rows.clone(),
            slots: None,
        },
        (Stage::Conditional { .. } | Stage::Additive { .. } | Stage::Fitted { .. }, Some(r))
            if r.contribution.is_none() =>
        {
            r.clone()
        }
        _ => {
            return Err(Refusal::Composition(
                "fit redistribution once, then contribution once",
            ))
        }
    };
    read.check(parent.vocab.len() + 1).map_err(session)?;
    if let Stage::Fitted { predicates, .. } = &request.stage {
        if needs_slots(predicates) {
            let table = SlotTable::of(&parent, read.width).map_err(Refusal::Slots)?;
            read.slots = Some(Arc::new(table));
        }
    }
    let allowance = writer.allowance(
        sections
            .occurrences
            .as_ref()
            .map_or(StepAllowance::STANDARD, |r| r.allowance()),
    );
    let model = Model::from_checkpoint_base_only(&parent)?;
    let composition = Composition::from_sections(sections, &parent.vocab).map_err(session)?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(request.threads)
        .build()
        .map_err(session)?;
    let end = parent.vocab.len() as u32;
    let mut populations = vec![];
    let mut remaining = request.max_positions;
    let members = std::sync::atomic::AtomicUsize::new(request.max_members);
    for text in &request.texts {
        let all = corpus::documents(&text.split.source(), &parent.vocab, cancel)
            .map_err(Refusal::Corpus)?;
        let docs = all
            .get(..text.take)
            .ok_or(Refusal::Budget("too few documents"))?;
        let sizes: Vec<_> = docs
            .iter()
            .map(|doc| doc.iter().map(|s| s.len() + 1).sum::<usize>())
            .collect();
        for &size in &sizes {
            if size > read.max_tokens || size == 0 {
                return Err(Refusal::Budget("a document outside the reader's budget"));
            }
            remaining = (remaining.checked_sub(size)).ok_or(Refusal::Budget("positions"))?;
        }
        let samples: Result<Vec<Sample>> = pool.install(|| {
            docs.par_iter()
                .zip(&sizes)
                .map(|(doc, &n)| {
                    let mut session = composition
                        .session(&model, Policy::Threshold, n + 2)
                        .map_err(session)?
                        .with_allowance(allowance);
                    let mut sample = Sample {
                        positions: n,
                        ..Sample::default()
                    };
                    for target in doc.iter().flat_map(|s| s.iter().copied().chain([end])) {
                        if cancel() {
                            return Err(Refusal::Cancelled);
                        }
                        let row = session.next_log_probs().map_err(self::session)?;
                        let found =
                            (read.found(&session.document().graph())).map_err(self::session)?;
                        if !found.is_empty() {
                            use std::sync::atomic::Ordering::Relaxed;
                            members
                                .try_update(Relaxed, Relaxed, |m| m.checked_sub(found.len()))
                                .map_err(|_| Refusal::Budget("members"))?;
                            if matches!(request.stage, Stage::Redistribution { .. }) {
                                if let Some(i) = found.iter().position(|f| f.0 == target) {
                                    sample.labels.push((
                                        found.iter().map(|e| row[e.0 as usize]).collect(),
                                        found.iter().map(|e| e.1.ln()).collect(),
                                        i,
                                    ));
                                }
                            } else if let Stage::Fitted { predicates, .. } = &request.stage {
                                let g = session.document().graph();
                                let k = (read.condition(predicates, &g, &row, &found))
                                    .map_err(self::session)?;
                                sample
                                    .points
                                    .push(fitted::Point::new(k, &row, &found, target));
                            } else {
                                let k = match &request.stage {
                                    Stage::Conditional { conditions, .. } => read
                                        .condition(
                                            &conditions.predicates,
                                            &session.document().graph(),
                                            &row,
                                            &found,
                                        )
                                        .map_err(self::session)?,
                                    _ => 0,
                                };
                                let strengths = request.stage.strengths();
                                let mut deltas = vec![0.; strengths.len()];
                                for (i, strength) in strengths.iter().enumerate().skip(1) {
                                    let scored = Contribution::additive(strength.0)
                                        .settle(&row, &found)
                                        .map_err(self::session)?;
                                    let delta = (row[target as usize] - scored[target as usize])
                                        / std::f64::consts::LN_2;
                                    if !delta.is_finite() {
                                        return Err(Refusal::NotFinite("loss"));
                                    }
                                    deltas[i] = delta;
                                }
                                sample.losses.push((k, deltas));
                            }
                        }
                        (session.push_unscored_from(target, Mode::Observed))
                            .map_err(self::session)?;
                    }
                    Ok(sample)
                })
                .collect()
        });
        let (cells, strengths) = (request.stage.cells(), request.stage.strengths().len());
        populations.push(Population::collect(text.share, samples?, cells, strengths));
    }
    if cancel() {
        return Err(Refusal::Cancelled);
    }
    let outcome = choose(&mut read, &request.stage, &populations, cancel)?;
    let sources: Vec<_> = request.texts.iter().map(|t| t.split.record()).collect();
    let populations:Vec<_>=populations.iter().zip(&request.texts).map(|(p,t)|json!({"positions":p.positions,"labels":p.labels.len(),"share":p.share,"take":t.take,"role":t.split.role})).collect();
    let record = decimals(
        json!({"sources":sources,"stage":request.stage,"populations":populations,"outcome":outcome,
       "threads":request.threads,"max_positions":request.max_positions,"max_members":request.max_members}),
    );
    Ok(Fitted {
        parent,
        read,
        record,
    })
}
