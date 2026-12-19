//! Frozen graph observations for the native linear readout and exact mixture.
//! One document owns one composed session. Rows are observations before a
//! push, never an alternative execution path. Only local parameters vary.
use super::values::optim::{dot, sub, Lbfgs};
use crate::compose::{ExactMixConfig, StageConfig};
use crate::{ComposeConfig, ComposeData, ComposedSession, Composition, ExactMemory, Model, Policy};
use std::sync::Arc;

#[derive(Debug, PartialEq)]
pub enum Refusal {
    Empty,
    Token {
        document: usize,
        sentence: usize,
        offset: usize,
    },
    Limit,
    Cancelled,
    InvalidSettings,
    Execution(String),
    NonFinite,
    LineSearch,
    Iterations,
}

#[derive(Clone, Copy, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Limits {
    pub positions: usize,
    /// Number of cached dense f64 values, excluding optimizer workspace.
    pub values: usize,
    pub iterations: usize,
    pub trials: usize,
    pub memory: usize,
    pub gtol: f64,
    pub ftol: f64,
}

#[derive(Debug)]
pub struct Estimate {
    pub parameters: Vec<f64>,
    pub loss: f64,
    pub iterations: usize,
    pub positions: usize,
}

type Documents = [Vec<Vec<u32>>];

impl Limits {
    fn validate(self) -> Result<(), Refusal> {
        if self.trials == 0
            || self.iterations == 0
            || self.memory == 0
            || !self.gtol.is_finite()
            || !self.ftol.is_finite()
            || self.gtol < 0.
            || self.ftol < 0.
        {
            return Err(Refusal::InvalidSettings);
        }
        Ok(())
    }
}

// Validate all documents before invoking any consumer. END is a real
// target once per sentence. Tokens never imply a document reset.
fn walk(
    model: &Model,
    stages: Vec<StageConfig>,
    data: ComposeData,
    docs: &Documents,
    budget: (Limits, usize),
    cancel: &dyn Fn() -> bool,
    mut observe: impl FnMut(&mut ComposedSession<&Model>, usize) -> Result<(), String>,
) -> Result<(), Refusal> {
    let (limits, width) = budget;
    limits.validate()?;
    let end = u32::try_from(model.end()).map_err(|_| Refusal::Limit)?;
    if docs.is_empty() {
        return Err(Refusal::Empty);
    }
    let mut count = 0usize;
    let mut sizes = Vec::new();
    for (document, doc) in docs.iter().enumerate() {
        if cancel() {
            return Err(Refusal::Cancelled);
        }
        if doc.is_empty() {
            return Err(Refusal::Empty);
        }
        let before = count;
        for (sentence, s) in doc.iter().enumerate() {
            if s.is_empty() {
                return Err(Refusal::Empty);
            }
            if let Some(offset) = s.iter().position(|&t| t >= end) {
                return Err(Refusal::Token {
                    document,
                    sentence,
                    offset,
                });
            }
            count = count.checked_add(s.len() + 1).ok_or(Refusal::Limit)?;
            if count > limits.positions
                || count.checked_mul(width).ok_or(Refusal::Limit)? > limits.values
            {
                return Err(Refusal::Limit);
            }
        }
        sizes.push(count - before);
    }
    let config = ComposeConfig {
        end,
        unk: None,
        stages,
        spell: None,
        top: vec![],
    };
    let composition = Composition::new(config, data, model.v1()).map_err(Refusal::Execution)?;
    for (doc, size) in docs.iter().zip(sizes) {
        let mut session = composition
            .session(model, Policy::Threshold, size)
            .map_err(Refusal::Execution)?;
        for sentence in doc {
            for t in sentence.iter().copied().chain(std::iter::once(end)) {
                if cancel() {
                    return Err(Refusal::Cancelled);
                }
                observe(&mut session, t as usize).map_err(Refusal::Execution)?;
                session
                    .push_unscored_from(t, qlm_wgraph::Mode::Observed)
                    .map_err(Refusal::Execution)?;
            }
        }
    }
    Ok(())
}

fn minimize(
    mut x: Vec<f64>,
    limits: Limits,
    positions: usize,
    cancel: &dyn Fn() -> bool,
    loss_and_gradient: impl Fn(&[f64]) -> Result<(f64, Vec<f64>), Refusal>,
) -> Result<Estimate, Refusal> {
    limits.validate()?;
    let eval = |x: &[f64]| {
        if cancel() {
            return Err(Refusal::Cancelled);
        }
        let (loss, g) = loss_and_gradient(x)?;
        if !loss.is_finite() || g.len() != x.len() || g.iter().any(|v| !v.is_finite()) {
            return Err(Refusal::NonFinite);
        }
        Ok((loss, g))
    };
    let (mut loss, mut g) = eval(&x)?;
    let mut hist = Lbfgs::new(limits.memory);
    let mut small_change = false;
    for iterations in 0..=limits.iterations {
        if small_change || g.iter().all(|a| a.abs() <= limits.gtol) {
            return Ok(Estimate {
                parameters: x,
                loss,
                iterations,
                positions,
            });
        }
        if iterations == limits.iterations {
            return Err(Refusal::Iterations);
        }
        let direction = hist.direction(&g);
        let slope = dot(&direction, &g);
        if !slope.is_finite() || slope >= 0. {
            return Err(Refusal::LineSearch);
        }
        let mut scale = 1.;
        let mut accepted = None;
        for _ in 0..limits.trials {
            let trial: Vec<_> = x
                .iter()
                .zip(&direction)
                .map(|(a, b)| a + scale * b)
                .collect();
            let (f, grad) = eval(&trial)?;
            if f < loss && f <= loss + 1e-4 * scale * slope {
                accepted = Some((trial, f, grad));
                break;
            }
            scale *= 0.5;
        }
        let (next, f, grad) = accepted.ok_or(Refusal::LineSearch)?;
        hist.push(sub(&next, &x), sub(&grad, &g));
        small_change = loss - f <= limits.ftol * loss.abs().max(f.abs()).max(1.);
        (x, loss, g) = (next, f, grad);
    }
    Err(Refusal::Iterations)
}

/// Estimate the penalised linear head over a frozen native base.
pub fn readout(
    model: &Model,
    docs: &Documents,
    penalties: [f64; 2],
    limits: Limits,
    cancel: &dyn Fn() -> bool,
) -> Result<Estimate, Refusal> {
    let (d, v) = (model.width(), model.v1());
    if penalties.iter().any(|x| !x.is_finite() || *x < 0.) {
        return Err(Refusal::InvalidSettings);
    }
    let mut x = Vec::new();
    let mut y = Vec::new();
    walk(
        model,
        vec![],
        ComposeData::default(),
        docs,
        (limits, d),
        cancel,
        |session, target| {
            let row = session.base().readout_input();
            if row.len() != d {
                return Err("unexpected graph readout width".into());
            }
            x.extend(row);
            y.push(target);
            Ok(())
        },
    )?;
    minimize(vec![0.; (d + 1) * v], limits, y.len(), cancel, |theta| {
        Ok(crate::readout::linear::nll_grad_l2(
            &x,
            &y,
            d,
            theta,
            v,
            penalties[0],
            penalties[1],
        ))
    })
}

struct Row {
    base: Vec<f64>,
    memory: Vec<f64>,
    target: usize,
}

fn rows(
    model: &Model,
    mem: Arc<ExactMemory>,
    params: &ExactMixConfig,
    docs: &Documents,
    limits: Limits,
    cancel: &dyn Fn() -> bool,
) -> Result<Vec<Row>, Refusal> {
    let mut rows = vec![];
    let data = ComposeData {
        exact: Some(mem),
        ..Default::default()
    };
    walk(
        model,
        vec![StageConfig::Exact(params.clone())],
        data,
        docs,
        (limits, 2 * model.v1()),
        cancel,
        |s, target| {
            let (base, memory) = s.exact_inputs()?;
            rows.push(Row {
                base,
                memory,
                target,
            });
            Ok(())
        },
    )?;
    Ok(rows)
}

fn objective(
    rows: &[Row],
    floor: f64,
    x: &[f64],
    cancel: &dyn Fn() -> bool,
) -> Result<(f64, Vec<f64>), Refusal> {
    if rows.is_empty() {
        return Err(Refusal::Empty);
    }
    let mut loss = 0.;
    let mut g = [0., 0.];
    for Row {
        base,
        memory,
        target,
    } in rows
    {
        if cancel() {
            return Err(Refusal::Cancelled);
        }
        let lp =
            crate::mix::log_linear(base, memory, x[0], x[1], floor).map_err(Refusal::Execution)?;
        loss -= lp[*target];
        for (i, l) in lp.iter().enumerate() {
            let delta = l.exp() - f64::from(i == *target);
            g[0] += delta * base[i];
            g[1] += delta * crate::mix::log_term(memory[i], floor);
        }
    }
    let n = rows.len() as f64;
    Ok((loss / n, vec![g[0] / n, g[1] / n]))
}

/// Fit only the two local weights. Drop the fitting rows before replaying
/// disjoint validation documents through the fitted composition.
pub fn mixture(
    model: &Model,
    mem: Arc<ExactMemory>,
    mut params: ExactMixConfig,
    fit: &Documents,
    check: &Documents,
    limits: Limits,
    cancel: &dyn Fn() -> bool,
) -> Result<(Estimate, f64, f64, f64), Refusal> {
    let train = rows(model, mem.clone(), &params, fit, limits, cancel)?;
    let loss_and_gradient = |x: &[f64]| objective(&train, params.floor, x, cancel);
    let baseline = loss_and_gradient(&[1., 0.])?.0;
    let estimate = minimize(
        vec![params.k_base, params.w],
        limits,
        train.len(),
        cancel,
        loss_and_gradient,
    )?;
    drop(train);
    params.k_base = estimate.parameters[0];
    params.w = estimate.parameters[1];
    let holdout = rows(model, mem, &params, check, limits, cancel)?;
    let loss = objective(&holdout, params.floor, &estimate.parameters, cancel)?.0;
    let control = objective(&holdout, params.floor, &[1., 0.], cancel)?.0;
    if ![loss, control, baseline].iter().all(|f| f.is_finite()) {
        return Err(Refusal::NonFinite);
    }
    Ok((estimate, baseline, loss, control))
}

#[cfg(test)]
#[path = "native_tests.rs"]
mod tests;
