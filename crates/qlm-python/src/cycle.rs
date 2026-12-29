//! Bindings for `qlm_block::cycle`: the bounded cycle driver over invoke, effect and dense steps. `DenseMap`,
//! `run_cycle`.

use crate::capability_address::PyCapabilityAddress;
use crate::effects::PyEffect;
use crate::graph::PyGraph;
use crate::graph_dense::matrix;
use crate::graph_state::{kind as node_kind, kind_name, to_py};
use crate::invoke::{parse_bindings, PyBindTable, PyInvocable};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use qlm_alu::{Alu, Limits};
use qlm_block::capability_address::CapabilityAddress;
use qlm_block::cycle as cy;
use qlm_block::effects::EffectCapability;
use qlm_block::invoke::Invocable;
use qlm_block::state::NodeId;
use qlm_block::state::{Graph, StateBudgets};
use qlm_program::effect::MAX_ROLES;
use qlm_program::modes::Mode as Execution;
use std::cell::RefCell;

/// A content-addressed dense map from dense type `from_type` (width = rows) to `to_type` (width = cols); `matrix`
/// a 2-D float array or list of rows. `id` is the content hash of the matrix and the two type names (the name is a
/// label only).
#[pyclass(name = "DenseMap", module = "qlm", frozen, skip_from_py_object)]
pub(crate) struct PyDenseMap {
    inner: cy::DenseMap,
}

#[pymethods]
impl PyDenseMap {
    #[new]
    #[pyo3(signature = (name, from_type, to_type, matrix))]
    fn new(
        name: &str,
        from_type: &str,
        to_type: &str,
        matrix: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        Ok(PyDenseMap {
            inner: cy::DenseMap::new(name, from_type, to_type, self::matrix(matrix)?),
        })
    }
    #[getter]
    fn id(&self) -> String {
        self.inner.id.to_string()
    }
    #[getter]
    fn name(&self) -> &str {
        &self.inner.name
    }
}

fn err(s: impl Into<String>) -> PyErr {
    PyValueError::new_err(s.into())
}

fn get<'py, T: FromPyObjectOwned<'py>>(
    d: &Bound<'py, PyDict>,
    key: &str,
    what: &str,
) -> PyResult<T> {
    let v = (d.get_item(key)?).ok_or_else(|| err(format!("{what}: {key} is required")))?;
    v.extract::<T>()
        .map_err(|e| err(format!("{what}: {key}: {}", Into::<PyErr>::into(e))))
}

fn budgets(d: &Bound<'_, PyDict>, what: &str) -> PyResult<StateBudgets> {
    Ok(StateBudgets {
        max_nodes: get(d, "max_nodes", what)?,
        max_edges: get(d, "max_edges", what)?,
        max_dense_values: get(d, "max_dense_values", what)?,
    })
}

fn ref_json<'py>(py: Python<'py>, r: &cy::Ref) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    match *r {
        cy::Ref::Input(k) => d.set_item("input", k)?,
        cy::Ref::Constant(c) => d.set_item("constant", c)?,
        cy::Ref::Step { step, output } => {
            d.set_item("step", step)?;
            d.set_item("output", output)?;
        }
        cy::Ref::State { entity, version } => {
            d.set_item("state", entity)?;
            match version {
                cy::Version::Initial => d.set_item("version", "initial")?,
                cy::Version::Step { step, output } => {
                    let v = PyDict::new(py);
                    v.set_item("step", step)?;
                    v.set_item("output", output)?;
                    d.set_item("version", v)?;
                }
            }
        }
    }
    Ok(d)
}

fn template_json<'py>(py: Python<'py>, steps: &[cy::TemplateStep]) -> PyResult<Bound<'py, PyList>> {
    let l = PyList::empty(py);
    for s in steps {
        let d = PyDict::new(py);
        d.set_item("kind", s.kind.name())?;
        d.set_item("op", s.op.to_string())?;
        let ops = PyList::empty(py);
        for r in &s.operands {
            ops.append(ref_json(py, r)?)?;
        }
        d.set_item("operands", ops)?;
        l.append(d)?;
    }
    Ok(l)
}

fn value_of(py: Python<'_>, g: &Graph, t: &cy::CycleTypes, n: NodeId) -> PyResult<Py<PyAny>> {
    match g.attr(n, t.quantity.value) {
        Some(v) => to_py(py, v),
        None => Ok(py.None()),
    }
}

/// What a Python scorer or goal test sees of a derivation (the graph itself is borrowed by the engine).
fn partial_json<'py>(
    py: Python<'py>,
    g: &Graph,
    t: &cy::CycleTypes,
    at: &cy::Partial,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("depth", at.depth())?;
    let steps: Vec<cy::TemplateStep> = at.steps.iter().map(|s| s.step.clone()).collect();
    d.set_item("template", template_json(py, &steps)?)?;
    let results: Vec<Vec<NodeId>> = at.steps.iter().map(|s| s.results.clone()).collect();
    d.set_item("results", results)?;
    let values = PyList::empty(py);
    for s in &at.steps {
        let vs = PyList::empty(py);
        for &n in &s.results {
            vs.append(value_of(py, g, t, n)?)?;
        }
        values.append(vs)?;
    }
    d.set_item("values", values)?;
    d.set_item("branches", at.branches())?;
    d.set_item("connected", at.is_connected())?;
    Ok(d)
}

/// A scorer: a callable(partial) -> list of log-scores, per-depth score lists (the last reused beyond), or (for
/// the invoke kind only) a fitted `CapabilityAddress`, which reads the graph and the derivation itself.
enum PyScorer {
    Table(Vec<Vec<f64>>),
    Call(Py<PyAny>),
    Address(CapabilityAddress),
}

/// One kind's scorer as the cycle's [`cy::Scorer`] (at proposal). It names its model data: a `CapabilityAddress`
/// is the fitted table's content id; a score table or a Python callable is the caller's own scores, so Caller
/// (untracked). The invoke kind carries the capabilities and goal the address scores.
struct KindScorer<'a> {
    scorer: Option<&'a PyScorer>,
    invoke: Option<(&'a [Invocable], Option<NodeId>)>,
}

impl cy::Scorer for KindScorer<'_> {
    fn when(&self) -> cy::StepScore {
        cy::StepScore::Proposal
    }

    fn score(
        &self,
        g: &Graph,
        t: &cy::CycleTypes,
        what: cy::Scored<'_>,
    ) -> Result<Vec<f64>, cy::ScorerError> {
        let cy::Scored::Proposal { at, .. } = what else {
            return Err(cy::ScorerError::WrongCall {
                scores: cy::StepScore::Proposal,
                called: cy::StepScore::Executed,
            });
        };
        let scores = match (self.scorer, self.invoke) {
            (None, _) => Ok(Vec::new()),
            (Some(s), Some((caps, goal))) => s.score_invoke(g, t, at, caps, goal),
            (Some(s), None) => s.score(g, t, at),
        };
        scores.map_err(|message| cy::ScorerError::Caller { message })
    }

    fn identity(&self) -> qlm_block::PolicyIdentity {
        match self.scorer {
            Some(PyScorer::Address(a)) => a.policy_identity(),
            _ => qlm_block::PolicyIdentity::Caller,
        }
    }
}

impl PyScorer {
    fn new(v: &Bound<'_, PyAny>) -> PyResult<PyScorer> {
        if let Ok(a) = v.cast::<PyCapabilityAddress>() {
            return Ok(PyScorer::Address(a.get().inner.clone()));
        }
        if v.is_callable() {
            return Ok(PyScorer::Call(v.clone().unbind()));
        }
        let t: Vec<Vec<f64>> = v
            .extract()
            .map_err(|_| err("a scorer is a callable or a list of per-depth score lists"))?;
        if t.is_empty() {
            return Err(err("a score table with no rows"));
        }
        Ok(PyScorer::Table(t))
    }
    /// The invoke kind's scores: a `CapabilityAddress` scores `caps` for the derivation and `goal`.
    fn score_invoke(
        &self,
        g: &Graph,
        t: &cy::CycleTypes,
        at: &cy::Partial,
        caps: &[Invocable],
        goal: Option<NodeId>,
    ) -> Result<Vec<f64>, String> {
        match self {
            PyScorer::Address(a) => a
                .score_partial(g, &t.quantity, goal, at, caps)
                .map_err(String::from),
            _ => self.score(g, t, at),
        }
    }

    fn score(&self, g: &Graph, t: &cy::CycleTypes, at: &cy::Partial) -> Result<Vec<f64>, String> {
        match self {
            PyScorer::Address(_) => Err("a CapabilityAddress scores the invoke kind only".into()),
            PyScorer::Table(rows) => Ok(rows[at.depth().min(rows.len() - 1)].clone()),
            PyScorer::Call(f) => Python::attach(|py| {
                let p = partial_json(py, g, t, at).map_err(|e| e.to_string())?;
                (f.call1(py, (p,)).and_then(|r| r.extract::<Vec<f64>>(py)))
                    .map_err(|e| e.to_string())
            }),
        }
    }
}

/// The goal test: a callable(info) -> "accept" | "continue" | "reject" or (verdict, stop_log_prob), or a type goal
/// {"kind": node kind, "carries": attribute or dense type name or None}.
struct PyGoal {
    call: Option<Py<PyAny>>,
    typed: Option<cy::TypeGoal>,
    error: RefCell<Option<PyErr>>,
}

fn verdict(s: &str) -> PyResult<cy::Verdict> {
    match s {
        "accept" => Ok(cy::Verdict::Accept),
        "continue" => Ok(cy::Verdict::Continue),
        "reject" => Ok(cy::Verdict::Reject),
        s => Err(err(format!(
            "unknown verdict {s:?} (accept, continue, reject)"
        ))),
    }
}

impl PyGoal {
    fn decide(
        &self,
        g: &Graph,
        t: &cy::CycleTypes,
        goal: Option<NodeId>,
        results: &[NodeId],
        at: &cy::Partial,
    ) -> PyResult<cy::Decision> {
        if let Some(tg) = &self.typed {
            return cy::GoalTest::test(tg, g, t, goal, results, at).map_err(|e| err(e.to_string()));
        }
        let f = self.call.as_ref().expect("a callable or a type goal");
        Python::attach(|py| {
            let d = partial_json(py, g, t, at)?;
            d.set_item("goal", goal)?;
            d.set_item("step_results", results.to_vec())?;
            let vals = PyList::empty(py);
            let kinds = PyList::empty(py);
            for &n in results {
                vals.append(value_of(py, g, t, n)?)?;
                kinds.append(g.kind(n).map(kind_name))?;
            }
            d.set_item("step_values", vals)?;
            d.set_item("step_kinds", kinds)?;
            let r = f.call1(py, (d,))?;
            let r = r.bind(py);
            if let Ok(s) = r.extract::<String>() {
                return Ok(verdict(&s)?.into());
            }
            let (s, lp): (String, Option<f64>) = r
                .extract()
                .map_err(|_| err("a goal test returns a verdict, or (verdict, stop_log_prob)"))?;
            Ok(cy::Decision {
                verdict: verdict(&s)?,
                stop_log_prob: lp,
            })
        })
    }
}

impl cy::GoalTest for PyGoal {
    fn test(
        &self,
        g: &Graph,
        t: &cy::CycleTypes,
        goal: Option<NodeId>,
        results: &[NodeId],
        at: &cy::Partial,
    ) -> Result<cy::Decision, cy::GoalTestError> {
        // an exception stops the cycle (an error), and is re-raised as itself after it returns
        self.decide(g, t, goal, results, at).map_err(|e| {
            let msg = e.to_string();
            *self.error.borrow_mut() = Some(e);
            cy::GoalTestError::Caller(msg)
        })
    }
}

fn alu_of(d: &Bound<'_, PyDict>, what: &str) -> PyResult<Alu> {
    Ok(Alu::new(Limits::bounded(
        get(d, "result_bits", what)?,
        get(d, "work_bits", what)?,
    )))
}

fn kinds3(v: [u64; 3]) -> [(&'static str, u64); 3] {
    [("invoke", v[0]), ("effect", v[1]), ("dense", v[2])]
}

/// The bounded cycle (`qlm_block::cycle::run_cycle`; docs/architecture/cycle.md) over `inputs` and caller-declared
/// `constants`, toward `goal` (optional node). One dict per step kind used, every bound required:
/// - `invoke`: caps (Invocables), address (scorer), bind (BindTable), top_caps, max_operands, max_bindings,
///   bindings ("distinct" / "with_repetition"), result_bits, work_bits;
/// - `effect`: effects (Effects; applied as acquired when `acquire_effect` returned them, else supplied), score,
///   top_effects, max_bindings, max_versions, store_bits, work, region {max_nodes, max_edges, max_dense_values},
///   result_bits, work_bits;
/// - `dense`: maps (DenseMaps), score, top_maps, max_operands.
///
/// A scorer is a callable(partial) -> one log-score per op, or a list of per-depth score lists; the invoke kind's
/// `address` may instead be a fitted `CapabilityAddress` (it scores `caps` from the graph and the derivation, toward
/// `goal`). `goal_test` is a
/// callable(info) -> "accept" | "continue" | "reject" | (verdict, stop_log_prob), or {"kind", "carries"} (the type
/// goal, a minimal baseline). At inference a goal test never reads a gold answer; a value oracle is an evaluation
/// control only. `max_expansions`, `max_work`, `kind_log_prior` are [invoke, effect, dense].
///
/// `max_work` charges every execution of a kind: proposing (definedness tests) and applying, refusals included,
/// each capped at what is left. A goal test that raises stops the cycle and the exception is re-raised (steps
/// already applied stay committed). Status "reached" stops after the FIRST depth where any derivation was accepted:
/// later depths are not explored, so an oracle used as a control must accept only at its target depth. A Continue
/// at the last depth is stored like a rejection (a `rejected` record with verdict "continue"). "full": the graph
/// refused to commit an accepted or continued step, and the cycle stopped.
///
/// `scope` = {"keep": n, "region": {max_nodes, max_edges, max_dense_values}} runs the whole cycle inside one outer
/// region and commits only the best n accepted chains (their Results, Event nodes and state versions); everything
/// else is released, and only the kept chains are reported. Without it every step stays in the graph (sibling state
/// versions of an entity then make its current state refused as branched).
///
/// The search is the cycle's proposal search ([`cy::Search::PROPOSAL`]). The exhaustive search is not offered here: it
/// needs a scorer called after execution (a [`cy::Scorer`] whose `when` is `Executed`), which no Python scorer form
/// is; its one caller is the numeric read (qlm.derive and a composed session's read).
///
/// Returns {status, chains, rejected, completeness ({complete, cuts: [{by, count}]}), expansions_by_kind, work_by_kind, refused_by_kind, bound_refused_by_kind (of
/// the refusals, those a caller's execution bound made)}; each chain {template
/// (steps of kind, op id hex, operand refs), template_id, results, events (per step, the Event node of an effect
/// update or None), step_log_scores ([raw, combined]), stop_log_probs, log_score, verdict}.
#[pyfunction]
#[pyo3(signature = (graph, inputs, constants, *, goal_test, max_steps, beam, max_branches, max_rejected_nodes, max_expansions, max_work, kind_log_prior, region, goal = None, invoke = None, effect = None, dense = None, scope = None))]
#[allow(clippy::too_many_arguments)]
fn run_cycle<'py>(
    py: Python<'py>,
    graph: &mut PyGraph,
    inputs: Vec<NodeId>,
    constants: Vec<NodeId>,
    goal_test: &Bound<'py, PyAny>,
    max_steps: usize,
    beam: usize,
    max_branches: usize,
    max_rejected_nodes: usize,
    max_expansions: [u64; 3],
    max_work: [u64; 3],
    kind_log_prior: [f64; 3],
    region: &Bound<'py, PyDict>,
    goal: Option<NodeId>,
    invoke: Option<&Bound<'py, PyDict>>,
    effect: Option<&Bound<'py, PyDict>>,
    dense: Option<&Bound<'py, PyDict>>,
    scope: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let scope = match scope {
        Some(d) => {
            let reg: Bound<'py, PyDict> = get(d, "region", "scope")?;
            Some(cy::Scope {
                keep: get(d, "keep", "scope")?,
                region: budgets(&reg, "scope region")?,
            })
        }
        None => None,
    };

    let mut step = cy::StepBounds {
        region: budgets(region, "region")?,
        invoke: cy::InvokeBounds {
            top_caps: 0,
            max_operands: 0,
            max_bindings: 0,
            bindings: qlm_block::invoke::Bindings::Distinct,
        },
        effect: cy::EffectBounds {
            top_effects: 0,
            max_bindings: 0,
            max_versions: 0,
            store_bits: 0,
            work: 0,
            region: StateBudgets {
                max_nodes: 0,
                max_edges: 0,
                max_dense_values: 0,
            },
        },
        dense: cy::DenseBounds {
            top_maps: 0,
            max_operands: 0,
        },
    };
    // invoke
    let mut caps = Vec::new();
    let mut inv_parts = None;
    if let Some(d) = invoke {
        let w = "invoke";
        let cs: Vec<PyRef<'py, PyInvocable>> = get(d, "caps", w)?;
        caps = cs.iter().map(|c| c.inner.clone()).collect();
        let bind: PyRef<'py, PyBindTable> = get(d, "bind", w)?;
        let address = PyScorer::new(
            &(d.get_item("address")?).ok_or_else(|| err("invoke: address is required"))?,
        )?;
        step.invoke = cy::InvokeBounds {
            top_caps: get(d, "top_caps", w)?,
            max_operands: get(d, "max_operands", w)?,
            max_bindings: get(d, "max_bindings", w)?,
            bindings: parse_bindings(&get::<String>(d, "bindings", w)?)?,
        };
        inv_parts = Some((bind.inner.clone(), address, alu_of(d, w)?));
    }
    // effect
    let mut effects = Vec::new();
    let mut eff_parts = None;
    if let Some(d) = effect {
        let w = "effect";
        let es: Vec<PyRef<'py, PyEffect>> = get(d, "effects", w)?;
        for e in &es {
            let mode = if e.acquired {
                Execution::Acquired
            } else {
                Execution::Supplied
            };
            effects.push(
                EffectCapability::new(e.effect.clone(), mode).map_err(|r| err(format!("{r:?}")))?,
            );
        }
        let score = PyScorer::new(
            &(d.get_item("score")?).ok_or_else(|| err("effect: score is required"))?,
        )?;
        let reg: Bound<'py, PyDict> = get(d, "region", w)?;
        step.effect = cy::EffectBounds {
            top_effects: get(d, "top_effects", w)?,
            max_bindings: get(d, "max_bindings", w)?,
            max_versions: get(d, "max_versions", w)?,
            store_bits: get(d, "store_bits", w)?,
            work: get(d, "work", w)?,
            region: budgets(&reg, "effect region")?,
        };
        eff_parts = Some((score, alu_of(d, w)?));
    }
    // dense
    let mut maps = Vec::new();
    let mut dense_score = None;
    if let Some(d) = dense {
        let w = "dense";
        let ms: Vec<PyRef<'py, PyDenseMap>> = get(d, "maps", w)?;
        maps = ms.iter().map(|m| m.inner.clone()).collect();
        dense_score = Some(PyScorer::new(
            &(d.get_item("score")?).ok_or_else(|| err("dense: score is required"))?,
        )?);
        step.dense = cy::DenseBounds {
            top_maps: get(d, "top_maps", w)?,
            max_operands: get(d, "max_operands", w)?,
        };
    }
    let (kind, carries): (_, Option<String>) = if let Ok(d) = goal_test.cast::<PyDict>() {
        let kind = node_kind(&get::<String>(d, "kind", "goal_test")?)?;
        (
            Some(kind),
            d.get_item("carries")?
                .map(|c| c.extract())
                .transpose()?
                .flatten(),
        )
    } else if goal_test.is_callable() {
        (None, None)
    } else {
        return Err(err(r#"goal_test is a callable or {"kind", "carries"}"#));
    };
    let (t, carries) = crate::graph_state::declare(&mut graph.inner, |w| {
        let t = cy::CycleTypes::declare_in(w, MAX_ROLES)?;
        Ok((
            t,
            carries.as_deref().map(|name| w.intern(name)).transpose()?,
        ))
    })?;
    let test = if let Some(kind) = kind {
        PyGoal {
            call: None,
            typed: Some(cy::TypeGoal { kind, carries }),
            error: RefCell::new(None),
        }
    } else {
        PyGoal {
            call: Some(goal_test.clone().unbind()),
            typed: None,
            error: RefCell::new(None),
        }
    };
    let cfg = cy::CycleConfig {
        search: cy::Search::PROPOSAL,
        max_steps,
        beam,
        max_branches,
        max_rejected_nodes,
        max_expansions,
        max_work,
        kind_log_prior,
        step,
    };
    let inv_score = KindScorer {
        scorer: inv_parts.as_ref().map(|(_, s, _)| s),
        invoke: Some((&caps, goal)),
    };
    let eff_score = KindScorer {
        scorer: eff_parts.as_ref().map(|(s, _)| s),
        invoke: None,
    };
    let den_score = KindScorer {
        scorer: dense_score.as_ref(),
        invoke: None,
    };
    let inv = inv_parts
        .as_ref()
        .map(|(bind, _, alu)| cy::InvokeTransform {
            caps: &caps,
            binding: cy::Binding::Counted {
                address: &inv_score,
                bind,
                extra: None,
            },
            alu,
        });
    let eff = eff_parts.as_ref().map(|(_, alu)| cy::EffectTransform {
        effects: &effects,
        score: &eff_score,
        alu,
    });
    let den = dense_score.as_ref().map(|_| cy::DenseTransform {
        maps: &maps,
        score: &den_score,
    });
    let mut transforms: Vec<&dyn cy::Transform> = Vec::new();
    if let Some(x) = &inv {
        transforms.push(x);
    }
    if let Some(x) = &eff {
        transforms.push(x);
    }
    if let Some(x) = &den {
        transforms.push(x);
    }
    let g = &mut graph.inner;
    let out = match scope {
        None => cy::run_cycle(
            g,
            &t,
            goal,
            &inputs,
            &constants,
            &transforms,
            &test,
            &cfg,
            None,
        ),
        Some(sc) => cy::run_cycle_scoped(
            g,
            &t,
            goal,
            &inputs,
            &constants,
            &transforms,
            &test,
            &cfg,
            None,
            sc,
        ),
    };
    if let Some(e) = test.error.borrow_mut().take() {
        return Err(e);
    }
    let out = out.map_err(|e| err(e.to_string()))?;
    let d = PyDict::new(py);
    d.set_item(
        "status",
        match out.status {
            cy::Status::Reached => "reached",
            cy::Status::Exhausted => "exhausted",
            cy::Status::Spent => "spent",
            cy::Status::Cancelled => "cancelled",
            cy::Status::Full => "full",
        },
    )?;
    let verdict_name = |v: cy::Verdict| match v {
        cy::Verdict::Accept => "accept",
        cy::Verdict::Continue => "continue",
        cy::Verdict::Reject => "reject",
    };
    let chains = PyList::empty(py);
    for c in &out.chains {
        let e = PyDict::new(py);
        e.set_item("template", template_json(py, &c.template.steps)?)?;
        e.set_item("template_id", c.template_id.to_string())?;
        e.set_item("results", c.results.clone())?;
        e.set_item("events", c.events.clone())?;
        let scores: Vec<[f64; 2]> = c.step_log_scores.iter().map(|&(a, b)| [a, b]).collect();
        e.set_item("step_log_scores", scores)?;
        e.set_item("stop_log_probs", c.stop_log_probs.clone())?;
        e.set_item("log_score", c.log_score)?;
        e.set_item("verdict", verdict_name(c.verdict))?;
        chains.append(e)?;
    }
    d.set_item("chains", chains)?;
    let rejected = PyList::empty(py);
    for r in &out.rejected {
        let e = PyDict::new(py);
        e.set_item("template", template_json(py, &r.template.steps)?)?;
        e.set_item("template_id", r.template_id.to_string())?;
        e.set_item("step", r.step)?;
        e.set_item("kind", r.kind.name())?;
        e.set_item("op", r.op.to_string())?;
        e.set_item("verdict", verdict_name(r.verdict))?;
        e.set_item("step_log_score", [r.step_log_score.0, r.step_log_score.1])?;
        e.set_item("log_score", r.log_score)?;
        e.set_item("results", r.results.clone())?;
        rejected.append(e)?;
    }
    d.set_item("rejected", rejected)?;
    let completeness = PyDict::new(py);
    completeness.set_item("complete", out.completeness.is_complete())?;
    let cuts = PyList::empty(py);
    if let cy::Completeness::Cut(cs) = &out.completeness {
        for c in cs {
            let e = PyDict::new(py);
            e.set_item("by", c.name())?;
            e.set_item("count", c.count())?;
            cuts.append(e)?;
        }
    }
    completeness.set_item("cuts", cuts)?;
    d.set_item("completeness", completeness)?;
    for (name, v) in [
        ("expansions_by_kind", out.expansions_by_kind),
        ("work_by_kind", out.work_by_kind),
        ("refused_by_kind", out.refused_by_kind),
        ("bound_refused_by_kind", out.bound_refused_by_kind),
    ] {
        let k = PyDict::new(py);
        for (kn, x) in kinds3(v) {
            k.set_item(kn, x)?;
        }
        d.set_item(name, k)?;
    }
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyDenseMap>()?;
    m.add_function(wrap_pyfunction!(run_cycle, m)?)?;
    Ok(())
}
