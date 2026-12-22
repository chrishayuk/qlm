//! Local maximum likelihood for the last read of an immutable parent. No task labels.
//! A position is measured before its observed id is added to the session graph.
use super::{base::decimals, clauses::Text, corpus};
use crate::compose::StepAllowance;
use crate::occurrence::reuse::Weighted;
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
}

impl Stage {
    /// The strengths a contribution stage chooses among; none for the redistribution.
    fn strengths(&self) -> &[Real] {
        match self {
            Stage::Redistribution { .. } => &[],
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
type Result<T> = std::result::Result<T, String>;
fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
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
            return Err("invalid populations, shares or fit limits".into());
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
        };
        if !ok {
            return Err("invalid selected fit stage".into());
        }
        Ok(())
    }
}

type Label = (Vec<f64>, Vec<f64>, usize);
#[derive(Default)]
struct Sample {
    positions: usize,
    labels: Vec<Label>,
    // Sufficient statistics of local observed loss. Keep the reduction order within each population.
    losses: Vec<(usize, Vec<f64>)>,
}
struct Population {
    share: f64,
    positions: usize,
    labels: Vec<Label>,
    counts: Vec<usize>,
    loss: Vec<Vec<f64>>,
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
        };
        for d in docs {
            p.positions += d.positions;
            p.labels.extend(d.labels);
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
                return Err("no eligible observations".into());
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
                    return Err("cancelled".into());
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
                return Err("nonfinite redistribution score".into());
            }
            read.word.weight = beta;
            Ok(json!({"beta":beta,"score":value}))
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
                    return Err("cancelled".into());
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
                            return Err("nonfinite penalty".into());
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
        .map_err(err)
    }
}

/// Score only the existing reader's own observed-token loss. Corpus order is retained across threads.
pub fn fit(request: Request, cancel: &(dyn Fn() -> bool + Sync)) -> Result<Fitted> {
    request.check()?;
    if cancel() {
        return Err("cancelled".into());
    }
    let parent = Checkpoint::open(&request.parent).map_err(err)?;
    if parent.id != request.parent_id {
        return Err("selected fit parent ID mismatch".into());
    }
    let sections = Sections::from_checkpoint(&parent).map_err(err)?;
    let writer = sections.clauses.as_ref().ok_or("missing graph writer")?;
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
        },
        (Stage::Conditional { .. } | Stage::Additive { .. }, Some(r))
            if r.contribution.is_none() =>
        {
            r.clone()
        }
        _ => return Err("fit redistribution once, then contribution once".into()),
    };
    read.check(parent.vocab.len() + 1).map_err(err)?;
    let allowance = writer.allowance(
        sections
            .occurrences
            .as_ref()
            .map_or(StepAllowance::STANDARD, |r| r.allowance()),
    );
    let model = Model::from_checkpoint_base_only(&parent).map_err(err)?;
    let composition = Composition::from_sections(sections, &parent.vocab)?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(request.threads)
        .build()
        .map_err(err)?;
    let end = parent.vocab.len() as u32;
    let mut populations = vec![];
    let mut remaining = request.max_positions;
    let members = std::sync::atomic::AtomicUsize::new(request.max_members);
    for text in &request.texts {
        let all = corpus::documents(&text.split.source(), &parent.vocab, cancel)
            .map_err(|e| format!("{e:?}"))?;
        let docs = all.get(..text.take).ok_or("too few documents")?;
        let sizes: Vec<_> = docs
            .iter()
            .map(|doc| doc.iter().map(|s| s.len() + 1).sum::<usize>())
            .collect();
        for &size in &sizes {
            if size > read.max_tokens || size == 0 {
                return Err("document outside reader budget".into());
            }
            remaining = remaining.checked_sub(size).ok_or("position budget")?;
        }
        let samples: Result<Vec<Sample>> = pool.install(|| {
            docs.par_iter()
                .zip(&sizes)
                .map(|(doc, &n)| {
                    let mut session = composition
                        .session(&model, Policy::Threshold, n + 2)?
                        .with_allowance(allowance);
                    let mut sample = Sample {
                        positions: n,
                        ..Sample::default()
                    };
                    for target in doc.iter().flat_map(|s| s.iter().copied().chain([end])) {
                        if cancel() {
                            return Err("cancelled".into());
                        }
                        let row = session.next_log_probs()?;
                        let found = read.found(&session.document().graph()).map_err(err)?;
                        if !found.is_empty() {
                            use std::sync::atomic::Ordering::Relaxed;
                            members
                                .try_update(Relaxed, Relaxed, |m| m.checked_sub(found.len()))
                                .map_err(|_| "member budget")?;
                            if matches!(request.stage, Stage::Redistribution { .. }) {
                                if let Some(i) = found.iter().position(|f| f.0 == target) {
                                    sample.labels.push((
                                        found.iter().map(|e| row[e.0 as usize]).collect(),
                                        found.iter().map(|e| e.1.ln()).collect(),
                                        i,
                                    ));
                                }
                            } else {
                                let k = match &request.stage {
                                    Stage::Conditional { conditions, .. } => read
                                        .condition(
                                            conditions,
                                            &session.document().graph(),
                                            &row,
                                            &found,
                                        )
                                        .map_err(err)?,
                                    _ => 0,
                                };
                                let strengths = request.stage.strengths();
                                let mut deltas = vec![0.; strengths.len()];
                                for (i, strength) in strengths.iter().enumerate().skip(1) {
                                    let scored = Contribution::additive(strength.0)
                                        .settle(&row, &found)
                                        .map_err(err)?;
                                    let delta = (row[target as usize] - scored[target as usize])
                                        / std::f64::consts::LN_2;
                                    if !delta.is_finite() {
                                        return Err("nonfinite loss".into());
                                    }
                                    deltas[i] = delta;
                                }
                                sample.losses.push((k, deltas));
                            }
                        }
                        session.push_unscored_from(target, Mode::Observed)?;
                    }
                    Ok(sample)
                })
                .collect()
        });
        let (cells, strengths) = (request.stage.cells(), request.stage.strengths().len());
        populations.push(Population::collect(text.share, samples?, cells, strengths));
    }
    if cancel() {
        return Err("cancelled".into());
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
