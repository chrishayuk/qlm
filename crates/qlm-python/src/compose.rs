//! Bindings for the native composition (qlm_block::compose): `Composition` (configuration and
//! data, shared by its sessions) and `ComposedSession` (one document over a `BlockModel`'s story
//! session, the stages and the open vocabulary).
//!
//! Python supplies data (tables, masks, coefficients) and the configuration; every prediction
//! is computed by the engine.

use crate::args::{err, parse_policy};
use crate::block::PyBlockModel;
use crate::compare::{PyAnswerTable, PyComparison, PyCountedGate};
use crate::compose_numeric::numeric_data;
use crate::exact::PyExactMemory;
use crate::quantity::PyQuantityLexicon;
use crate::slots::PySlotTables;
use crate::spell::PyCharNgram;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use qlm_block as b;
use qlm_block::compose::{ComposeConfig, ComposeData, Composition, SlotData};
use std::sync::Arc;

pyo3::create_exception!(_engine, MissingDerivationPolicy, PyValueError);

fn ids(v: &[i64], what: &str) -> PyResult<Vec<u32>> {
    v.iter()
        .map(|&t| {
            u32::try_from(t)
                .map_err(|_| PyValueError::new_err(format!("{what}: id {t} out of range")))
        })
        .collect()
}

/// A composition: its configuration (a dict, the JSON form of
/// `qlm_block::compose::ComposeConfig`) and the data of each configured stage:
/// - `exact`: an `ExactMemory` (stage `exact_log_linear`);
/// - `evidence_mask`: a bool array over the base vocabulary (stage `mask_evidence`);
/// - `slot_of`, `slot_value`, `slot_addressable`, `slot_tables`: the slot classes, the content
///   (value) and entity (addressable) masks and the learned read's `SlotTables` (stage `slots`);
/// - `char_ngram`: a `CharNgram` over the configured alphabet (the open vocabulary);
/// - `words`: the base vocabulary's words in id order (the word stream of the stages above the
///   open vocabulary);
/// - `quantity_lexicon`, `value_gate` (stage `numeric_read`), and for its Boolean read
///   `bool_gate`, `comparison`, `answer_table`.
#[pyclass(name = "Composition", module = "qlm", frozen)]
pub struct PyComposition {
    pub(crate) inner: Arc<Composition>,
}

#[pymethods]
impl PyComposition {
    #[new]
    #[pyo3(signature = (config, v1, *, exact=None, evidence_mask=None, slot_of=None,
        slot_value=None, slot_addressable=None, slot_tables=None, char_ngram=None, words=None,
        quantity_lexicon=None, value_gate=None, bool_gate=None, comparison=None,
        answer_table=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        config: &Bound<'_, PyAny>,
        v1: usize,
        exact: Option<PyRef<'_, PyExactMemory>>,
        evidence_mask: Option<PyReadonlyArray1<'_, bool>>,
        slot_of: Option<PyReadonlyArray1<'_, i64>>,
        slot_value: Option<PyReadonlyArray1<'_, bool>>,
        slot_addressable: Option<PyReadonlyArray1<'_, bool>>,
        slot_tables: Option<PyRef<'_, PySlotTables>>,
        char_ngram: Option<PyRef<'_, PyCharNgram>>,
        words: Option<Vec<String>>,
        quantity_lexicon: Option<PyRef<'_, PyQuantityLexicon>>,
        value_gate: Option<PyRef<'_, PyCountedGate>>,
        bool_gate: Option<PyRef<'_, PyCountedGate>>,
        comparison: Option<PyRef<'_, PyComparison>>,
        answer_table: Option<PyRef<'_, PyAnswerTable>>,
    ) -> PyResult<Self> {
        let cfg = ComposeConfig::from_json(&crate::from_py_json(py, config)?).map_err(err)?;
        let slots =
            match (slot_of, slot_value, slot_addressable, slot_tables) {
                (None, None, None, None) => None,
                (Some(c), Some(v), Some(a), Some(t)) => Some(SlotData {
                    slots: b::SlotConfig {
                        slot_of: ids(c.as_slice().map_err(err)?, "slot_of")?,
                        value: v.as_slice().map_err(err)?.to_vec(),
                        addressable: a.as_slice().map_err(err)?.to_vec(),
                        // the read parameters come from the stage's configuration
                        recency: 0.0,
                        rho: 0.0,
                        carry: false,
                        consume: false,
                    },
                    tables: Arc::new(t.inner.clone().resolve().map_err(err)?),
                }),
                _ => return Err(PyValueError::new_err(
                    "the slot stage needs slot_of, slot_value, slot_addressable and slot_tables",
                )),
            };
        let data = ComposeData {
            exact: exact.map(|e| e.inner.clone()),
            evidence_mask: evidence_mask
                .map(|m| m.as_slice().map(|s| Arc::new(s.to_vec())))
                .transpose()
                .map_err(err)?,
            slots,
            char_ngram: char_ngram.map(|n| Arc::new(n.inner.clone())),
            words: words.map(Arc::new),
            numeric: numeric_data(
                quantity_lexicon,
                value_gate,
                bool_gate,
                comparison,
                answer_table,
            )?,
            scorer: None,
            order: Vec::new(),
        };
        Ok(PyComposition {
            inner: Arc::new(Composition::new(cfg, data, v1).map_err(err)?),
        })
    }

    /// The same composition with the numeric read's address table (minimal native E3; model data): the value and
    /// Boolean reads' weights keyed by graph features instead of words. `families` in key order (of "R", "Q", "P",
    /// "K", "c1", "c2"), `bins` one list per family (edges strictly increasing from 0 for R, Q and P; empty for the
    /// others), `classes` an acquired class per base id (-1: no class), `value_gate` and `boolean_gate` CountedGates
    /// keyed by the families' strings (qlm_block::compose::AddressTable). Write it with `write_sections(compose=...)`.
    #[pyo3(signature = (families, bins, classes, value_gate, boolean_gate=None))]
    fn with_address(
        &self,
        families: Vec<String>,
        bins: Vec<Vec<u64>>,
        classes: Vec<i64>,
        value_gate: PyRef<'_, PyCountedGate>,
        boolean_gate: Option<PyRef<'_, PyCountedGate>>,
    ) -> PyResult<PyComposition> {
        let classes: Vec<u32> = (classes.iter())
            .map(|&k| match k {
                -1 => Ok(0),
                k if (0..u32::MAX as i64 - 1).contains(&k) => Ok(k as u32 + 1),
                k => Err(PyValueError::new_err(format!(
                    "class {k}: -1 or a class index"
                ))),
            })
            .collect::<PyResult<_>>()?;
        let a = b::compose::AddressTable::new(
            families,
            bins,
            Arc::new(classes),
            Arc::new(value_gate.inner.clone()),
            boolean_gate.map(|g| Arc::new(g.inner.clone())),
            self.inner.v1(),
        )
        .map_err(err)?;
        Ok(PyComposition {
            inner: Arc::new(self.inner.with_address(Some(a)).map_err(err)?),
        })
    }

    /// The configuration (its JSON form).
    #[getter]
    fn config(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::to_py_json(py, &self.inner.config().to_json())
    }

    /// Size of the base vocabulary.
    #[getter]
    fn v1(&self) -> usize {
        self.inner.v1()
    }

    /// Size of the vocabulary the sessions predict (extended with the open vocabulary).
    #[getter]
    fn n_vocab(&self) -> usize {
        self.inner.vocab().map_or(self.inner.v1(), |v| v.len())
    }

    /// A document over `model`'s story session (policy as `BlockModel.story_session`), at most
    /// `max_tokens` ids. Numeric reads require the checkpoint's native templates.
    /// `admission` (as `BlockModel.story_session`) says which earlier sentences the base model's
    /// story read and story memory see; the composed stages read the whole document.
    #[pyo3(signature = (model, max_tokens, policy=None, *, admission=None, allowance=None))]
    fn session(
        &self,
        model: &PyBlockModel,
        max_tokens: usize,
        policy: Option<&Bound<'_, PyAny>>,
        admission: Option<&Bound<'_, PyDict>>,
        allowance: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PyComposedSession> {
        let pol = parse_policy(policy, model.inner.address.q1)?;
        let admission = crate::story::admission(admission)?;
        let s = (self.inner)
            .try_session(model.inner.clone(), pol, max_tokens)
            .map_err(|e| match e {
                b::compose::NumericConfigError::MissingDerivationPolicy => {
                    MissingDerivationPolicy::new_err(e.to_string())
                }
                e => err(e.to_string()),
            })?;
        let own = s.allowance();
        let s = s.with_allowance(step_allowance(own, allowance)?);
        Ok(PyComposedSession {
            inner: match admission {
                None => s,
                Some(a) => s.with_admission(a).map_err(err)?,
            },
        })
    }
}

/// The step allowance a caller gives as a dict of [`b::compose::StepAllowance`]'s fields (`nodes_per_token`,
/// `nodes_per_token_in_word`, `held_per_token`, `held_per_row_value`, `held_per_width`): each field given
/// replaces the session's own (`own`, what its graph reads need); none given keeps it. An unknown key is refused.
fn step_allowance(
    own: b::compose::StepAllowance,
    d: Option<&Bound<'_, PyDict>>,
) -> PyResult<b::compose::StepAllowance> {
    let mut a = own;
    let Some(d) = d else {
        return Ok(a);
    };
    for (k, v) in d.iter() {
        let k: String = k.extract()?;
        let v: u64 = v.extract()?;
        match k.as_str() {
            "nodes_per_token" => a.nodes_per_token = v,
            "nodes_per_token_in_word" => a.nodes_per_token_in_word = v,
            "held_per_token" => a.held_per_token = v,
            "held_per_row_value" => a.held_per_row_value = v,
            "held_per_width" => a.held_per_width = v,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown step allowance field '{k}'"
                )))
            }
        }
    }
    Ok(a)
}

/// One document through a composition: `next_log_probs` over the session's vocabulary,
/// `push` (scored) and `push_unscored` (a prompt) of ids of that vocabulary.
#[pyclass(name = "ComposedSession", module = "qlm", unsendable)]
pub struct PyComposedSession {
    inner: b::ComposedSession<Arc<b::Model>>,
}

#[pymethods]
impl PyComposedSession {
    /// Read once with a live observer. This opens the same read as next_log_probs.
    fn next_with_evidence<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyArray1<f64>>, Py<PyAny>)> {
        let (lp, report) = self
            .inner
            .next_with_evidence()
            .map_err(|e| err(format!("evidence: {e:?}")))?;
        Ok((
            lp.into_pyarray(py),
            crate::to_py_json(py, &report.to_json())?,
        ))
    }

    /// As-of read evidence before a pushed id or at the current boundary.
    fn evidence(&self, py: Python<'_>, position: usize) -> PyResult<Py<PyAny>> {
        let report = self
            .inner
            .evidence(position)
            .map_err(|e| err(format!("evidence: {e:?}")))?;
        crate::to_py_json(py, &report.to_json())
    }

    /// What produced this session's results, for a run's record: {"model_id", "derivation" (None: the
    /// checkpoint as it is), "engine_revision", "admission" (the policy, or "off"), "routes" ("model"),
    /// "composition" (the id of the checkpoint it was read from), "read_policy" ("composition": its own
    /// scorer, "none": no numeric read)}. Caller-supplied configuration can be untracked.
    fn record(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let r = crate::to_py_json(py, &self.inner.record())?;
        crate::compose_graph::stamp_record(py, r.bind(py), self.inner.epoch())?;
        Ok(r)
    }

    /// The id of the engine's supplied operation set (SHA-256 of its entries' content ids, in operation order), in
    /// which this session's supplied Results name their entries.
    fn supplied_set(&self) -> PyResult<String> {
        (self.inner.supplied_set().map(String::from)).map_err(PyValueError::new_err)
    }

    /// A copy of the session's working graph now (a `qlm.Graph`; writing to it does not reach the session).
    fn graph(&self) -> PyResult<crate::graph::PyGraph> {
        crate::compose_graph::snapshot(&self.inner)
    }

    /// The mentions the numeric read wrote: [{node, token, value, is}] in Token order.
    fn mentions<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        crate::compose_graph::mentions(py, &self.inner)
    }

    /// Every numeric read that kept a Goal (reads that kept none are not listed): [{step, goal, operands, results,
    /// committed, said}].
    fn reads<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        crate::compose_graph::reads(py, &self.inner)
    }

    /// Intervention: applies a typed graph edit (a qlm.observe request: TokenSet, MentionValue, MentionRepoint, SlotSet,
    /// SlotMove, SlotClear, ControlEdge), named in `record()["interventions"]`; refused with nothing changed, raising what the edit's
    /// family raises (crate::compose_edit). The one graph-edit entry point.
    fn apply_graph_edit(&mut self, py: Python<'_>, edit: Bound<'_, PyAny>) -> PyResult<()> {
        crate::compose_edit::apply_graph_edit(&mut self.inner, &edit, py)
    }

    fn next_log_probs<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(self.inner.next_log_probs().map_err(err)?.into_pyarray(py))
    }

    /// The story's stores at the current position, for diagnosis (one entry point: the index check, the replay check
    /// and the split together), keyed by `STORY_DIAGNOSTICS_KEYS`:
    /// - "indexes": None when every store the story keeps beside its Token nodes is their index (check_indexes), else
    ///   {"store", "error"} for the first that is not;
    /// - "replay": None when the session is its own reconstruction (its committed transitions run again from
    ///   construction give the same graph, every node, row and edge bit for bit at the same ids, and the same story
    ///   stores); else {"refused": the reconstruction's refusal kind} or {"where": "graph" or "store", "difference":
    ///   the first difference}. It runs the whole log again: a check for the end of a story, not for every position;
    /// - "unclassified": the type names on the document graph in neither category (authoritative or derived): a store
    ///   with hidden authority; empty for a compliant composition;
    /// - "split": {"block": the block's own logits, "terms": [{"kind": "lookup" or "decayed", "contribution"}] in order
    ///   (block plus the contributions, added in order, is base bit for bit), "base": the base logits, "corrected":
    ///   the story corrections applied to base}.
    ///
    /// Transitional: it folds into the unified observation surface (INTROSPECT) by 2026-12-23; until then the only new
    /// Python method of the unification branch.
    fn story_diagnostics<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        use diagnostics_keys as k;
        let story = self.inner.base();
        let out = PyDict::new(py);
        match story.check_indexes() {
            Ok(()) => out.set_item(k::INDEXES, py.None())?,
            Err(e) => {
                let d = PyDict::new(py);
                d.set_item(k::STORE, e.store())?;
                d.set_item(k::ERROR, e.to_string())?;
                out.set_item(k::INDEXES, d)?;
            }
        }
        match self.inner.replay_difference() {
            Ok(None) => out.set_item(k::REPLAY, py.None())?,
            Ok(Some(diff)) => {
                let d = PyDict::new(py);
                let at = match diff {
                    b::compose::reconstruct::ReplayDifference::Graph(_) => k::IN_GRAPH,
                    b::compose::reconstruct::ReplayDifference::Store(_) => k::IN_STORE,
                };
                d.set_item(k::WHERE, at)?;
                d.set_item(k::DIFFERENCE, diff.to_string())?;
                out.set_item(k::REPLAY, d)?;
            }
            Err(e) => {
                let d = PyDict::new(py);
                d.set_item(k::REFUSED, e.kind())?;
                out.set_item(k::REPLAY, d)?;
            }
        }
        out.set_item(k::UNCLASSIFIED, self.inner.unclassified_types())?;
        let s = story.story_split();
        let split = PyDict::new(py);
        split.set_item(k::BLOCK, s.block.into_pyarray(py))?;
        let terms = (s.terms.into_iter())
            .map(|t| {
                let d = PyDict::new(py);
                d.set_item(k::KIND, t.kind.name())?;
                d.set_item(k::CONTRIBUTION, t.contribution.into_pyarray(py))?;
                Ok(d)
            })
            .collect::<PyResult<Vec<_>>>()?;
        split.set_item(k::TERMS, terms)?;
        split.set_item(k::BASE, s.base.into_pyarray(py))?;
        split.set_item(k::CORRECTED, s.corrected.into_pyarray(py))?;
        out.set_item(k::SPLIT, split)?;
        Ok(out)
    }

    /// The stack's distribution over the base vocabulary at the current position (before the
    /// open vocabulary).
    fn base_log_probs<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(self.inner.base_log_probs().map_err(err)?.into_pyarray(py))
    }

    /// Push an id; returns its log-probability (nats). `origin`: what produced it, a provenance
    /// mode, as `StorySession.push`; required under an admission policy.
    #[pyo3(signature = (tok, origin=None))]
    fn push(&mut self, tok: i64, origin: Option<&str>) -> PyResult<f64> {
        let t = ids(&[tok], "token")?[0];
        match origin.map(crate::graph_state::mode).transpose()? {
            None => self.inner.push(t),
            Some(m) => self.inner.push_from(t, m),
        }
        .map_err(err)
    }

    #[pyo3(signature = (tok, origin=None))]
    fn push_unscored(&mut self, tok: i64, origin: Option<&str>) -> PyResult<()> {
        let t = ids(&[tok], "token")?[0];
        match origin.map(crate::graph_state::mode).transpose()? {
            None => self.inner.push_unscored(t),
            Some(m) => self.inner.push_unscored_from(t, m),
        }
        .map_err(err)
    }

    /// Greedy continuation: up to `n` ids, each the most probable (lowest id on ties), pushed;
    /// with `stop`, it ends after pushing that id.
    #[pyo3(signature = (n, stop=None))]
    fn greedy(&mut self, n: usize, stop: Option<u32>) -> PyResult<Vec<u32>> {
        let stop = b::compose::Stop {
            max_tokens: n,
            end: stop.map(|e| (e, 1)),
        };
        let (out, end) = self.inner.generate_greedy(stop);
        end.map_err(err).map(|_| out)
    }

    /// Draw one id and push it: log-probabilities over `temperature`, the `top` most probable
    /// ids (ties kept), and the first whose cumulative probability reaches `u` in [0, 1)
    /// (`qlm_block::sample`).
    #[pyo3(signature = (u, temperature=1.0, top=None))]
    fn sample(&mut self, u: f64, temperature: f64, top: Option<usize>) -> PyResult<u32> {
        let stop = b::compose::Stop {
            max_tokens: 1,
            end: None,
        };
        let s = b::sample::Sampler { temperature, top };
        let (out, end) = self.inner.generate_sampled(stop, s, &[u]);
        end.map_err(err).map(|_| out[0])
    }

    /// True inside a spelled word.
    #[getter]
    fn spelling(&self) -> bool {
        self.inner.spelling()
    }
    /// The word stream read by the stages above the open vocabulary ("\n" for the end token).
    #[getter]
    fn words(&self) -> PyResult<Vec<String>> {
        self.inner.words().map_err(err)
    }
    /// The stack's slot memory {key: {slot: (value, time)}}, or None without a slots stage.
    fn slot_state<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(entries) = self.inner.slot_entries().map_err(err)? else {
            return Ok(None);
        };
        let d = PyDict::new(py);
        for (k, slots) in entries {
            let s = PyDict::new(py);
            for (c, f) in slots {
                s.set_item(c, (f.value, f.time))?;
            }
            d.set_item(k, s)?;
        }
        Ok(Some(d))
    }
    #[getter]
    fn n_vocab(&self) -> usize {
        self.inner.n_vocab()
    }
    /// Ids pushed so far.
    #[getter]
    fn pushed(&self) -> usize {
        self.inner.pushed()
    }
    /// Whether the session has ended: a request failed and could not be rolled back (an engine fault). Every other
    /// failed read, push or edit is rolled back to the committed transitions, and the session goes on.
    #[getter]
    fn broken(&self) -> bool {
        self.inner.broken()
    }
    /// The document's BASE token stream, in order (the engine's own record): the base-vocabulary ids that reached
    /// the base story session. Not every id pushed: with the open vocabulary, a spelled word's SPELL, character and
    /// EOW ids are one base token (the unknown token), so `len(tokens())` can be less than `pushed`.
    fn tokens(&self) -> Vec<u32> {
        self.inner.document().tokens().to_vec()
    }
    /// Row `name` of the pending position, as the distribution steps read it: one of the block's rows ("block.x",
    /// "block.base", "block.read.<source>") or a distribution a step reads by name. None: no such row. Read-only.
    fn position_row(&mut self, name: &str) -> PyResult<Option<Vec<f64>>> {
        self.inner.position_row(name).map_err(err)
    }
    /// Dense row `name` of each Token node of the document's working graph, in order (None where a Token has
    /// none): what the session's mechanisms keep on the graph, read as it stands.
    fn token_rows(&self, name: &str) -> Vec<Option<Vec<f64>>> {
        let g = self.inner.document().graph();
        let t = g.types.get(name);
        (g.token_nodes().iter())
            .map(|&n| t.and_then(|t| g.dense(n, t)).map(<[f64]>::to_vec))
            .collect()
    }
    /// The `rel` edges out of each Token node, in order: [(index of the Token it points at, weight)]. An edge
    /// to a node that is not a Token has index None.
    fn token_edges(&self, rel: &str) -> Vec<Vec<(Option<usize>, f64)>> {
        let g = self.inner.document().graph();
        let nodes = g.token_nodes();
        let Some(r) = g.types.get(rel) else {
            return vec![Vec::new(); nodes.len()];
        };
        (nodes.iter())
            .map(|&n| {
                (g.edges(n, r).iter())
                    .map(|e| (nodes.iter().position(|&m| m == e.dst), e.weight))
                    .collect()
            })
            .collect()
    }
    /// The accounts of the values the numeric read emitted (values scored or generated after
    /// `next_log_probs`), in order: a list of dicts with the value's `position` in `words`,
    /// `value`, the gate's `lam`, the read's `posterior` [(value, p)], `p_value` (its
    /// derivations' total probability), the `frame` text and its `records`, every
    /// `derivation` ({value, level, op, operands [("record" | "derivation", index)], p}), the
    /// `support` (indices of the value's derivations, most probable first) and `top`, the most
    /// probable one as a tree ({op, value, level, args} or {record, value, sentence,
    /// position}) with its `expression`.
    fn trace<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.inner
            .traces()
            .into_iter()
            .map(|t| crate::compose_numeric::trace_dict(py, t))
            .collect()
    }

    /// The stages' kinds in stack order ("spell" last when the open vocabulary is on).
    #[getter]
    fn stages(&self) -> Vec<&'static str> {
        self.inner.stage_kinds()
    }

    /// The computation reads' rows over `ids` (pushed as observed text), for fitting outside the engine
    /// (INVOKE-001 §2): one dict per chosen word start, the engine's own computation (see
    /// `qlm_block::compose::InvokeRow`): `t`, `word`, `y`, raw `features` (R, Q, K, w1, w2, c1, c2, M, P),
    /// `log_p_lang` (below the reads), `log_p_v1` (today's composition), `answered`, `continues`, `min_lam`, and
    /// per read (`value`, `boolean`) its `lam`, `l` (the target's probability under the read), `count`,
    /// `sayable` and `top` [{node, value, q, c_res}]. `positions`: "all", "numbers" (target word is a number) or
    /// a list of word indices. `every`: run the derivations at every word start, whatever today's gate.
    /// `classes`: an acquired word-class table (model data). `evidence` (req 40): `(max_rows, max_candidates)`, the
    /// caller's caps; the value read then also carries `terms`: every candidate with its scorer terms
    /// and vectors keyed by sentence (None for the question). Ops carry names and optional capability ids.
    /// With no derivations, terms is {none: boolean | across_sign | no_goal}. Otherwise it is
    /// [{item, node, level, ops, score, terms: [{earlier, score} | {bucket, weight} | {dense, sentence, value}]}],
    /// checked by the engine to make the read's probabilities bit for bit; past a cap, or under a caller's policy
    /// (no terms), refused. No defaults hide a bound: all but `classes` and `evidence` are given.
    #[pyo3(signature = (ids, top_k, every, positions, classes=None, evidence=None))]
    fn invoke_rows(
        &mut self,
        ids: Vec<i64>,
        top_k: usize,
        every: bool,
        positions: &Bound<'_, PyAny>,
        classes: Option<std::collections::HashMap<String, String>>,
        evidence: Option<(usize, usize)>,
    ) -> PyResult<Vec<Py<PyAny>>> {
        let py = positions.py();
        let ids = self::ids(&ids, "invoke_rows")?;
        let positions = match positions.extract::<String>() {
            Ok(s) if s == "all" => b::compose::RowPositions::All,
            Ok(s) if s == "numbers" => b::compose::RowPositions::Numbers,
            Ok(s) => {
                return Err(PyValueError::new_err(format!(
                    "positions '{s}': \"all\", \"numbers\" or word indices"
                )))
            }
            Err(_) => b::compose::RowPositions::Words(positions.extract()?),
        };
        let cfg = b::compose::InvokeRowsConfig {
            top_k,
            every,
            positions,
            classes,
            evidence: evidence.map(|(max_rows, max_candidates)| b::compose::EvidenceCaps {
                max_rows,
                max_candidates,
            }),
        };
        let rows = self.inner.invoke_rows(&ids, &cfg).map_err(err)?;
        rows.iter()
            .map(|r| crate::to_py_json(py, &r.to_json()))
            .collect()
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add(
        "MissingDerivationPolicy",
        m.py().get_type::<MissingDerivationPolicy>(),
    )?;
    m.add_class::<PyComposition>()?;
    m.add_class::<PyComposedSession>()?;
    // the names story_diagnostics reports: the stores of check_indexes, the kinds of readout terms
    use b::story::index_names as names;
    let stores = [
        names::STORE_COUNTS,
        names::STORE_MEMORY,
        names::STORE_TERMS,
        names::STORE_STORY_READ,
        names::STORE_DECAY,
        names::STORE_ROLE_FILTER,
    ];
    m.add("STORY_INDEX_STORES", stores.to_vec())?;
    m.add("STORY_TERM_LOOKUP", b::story::TERM_LOOKUP)?;
    m.add("STORY_TERM_DECAYED", b::story::TERM_DECAYED)?;
    let keys = PyDict::new(m.py());
    for (name, key) in diagnostics_keys::ALL {
        keys.set_item(name, key)?;
    }
    m.add("STORY_DIAGNOSTICS_KEYS", keys)?;
    m.add("RECORD_EPOCH", b::compose::RECORD_EPOCH)?;
    crate::compose_graph::register(m)?;
    Ok(())
}

/// The keys and values of `ComposedSession.story_diagnostics`'s dict (Python: `STORY_DIAGNOSTICS_KEYS`, by name).
mod diagnostics_keys {
    pub const INDEXES: &str = "indexes";
    pub const STORE: &str = "store";
    pub const ERROR: &str = "error";
    pub const REPLAY: &str = "replay";
    pub const REFUSED: &str = "refused";
    pub const WHERE: &str = "where";
    pub const DIFFERENCE: &str = "difference";
    pub const IN_GRAPH: &str = "graph";
    pub const IN_STORE: &str = "store";
    pub const SPLIT: &str = "split";
    pub const BLOCK: &str = "block";
    pub const TERMS: &str = "terms";
    pub const KIND: &str = "kind";
    pub const CONTRIBUTION: &str = "contribution";
    pub const BASE: &str = "base";
    pub const CORRECTED: &str = "corrected";
    pub const UNCLASSIFIED: &str = "unclassified";
    /// (name, key), for Python.
    pub const ALL: [(&str, &str); 17] = [
        ("indexes", INDEXES),
        ("store", STORE),
        ("error", ERROR),
        ("replay", REPLAY),
        ("refused", REFUSED),
        ("where", WHERE),
        ("difference", DIFFERENCE),
        ("in_graph", IN_GRAPH),
        ("in_store", IN_STORE),
        ("split", SPLIT),
        ("block", BLOCK),
        ("terms", TERMS),
        ("kind", KIND),
        ("contribution", CONTRIBUTION),
        ("base", BASE),
        ("corrected", CORRECTED),
        ("unclassified", UNCLASSIFIED),
    ];
}
