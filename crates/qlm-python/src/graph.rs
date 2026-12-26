//! Bindings for the working graph (`qlm-wgraph`): `LiftTable`, `Graph`, `Program`, `count_lift`.
//! The graph's typed state and the addressing contract are bound in [`crate::graph_state`].

use crate::graph_state::{
    exact, kind, kind_name, mode_name, model_ref, model_ref_text, provenance, state_err, to_py,
    write_err, PyNodeRef,
};
use indexmap::IndexMap;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use qlm_block::cycle::WriteRefusal;
use qlm_wgraph as g;
use qlm_wgraph::basics::NodeId;

/// Refused: a relation or attribute only the lexical writer writes ([`qlm_block::lexical`]). A graph copied from a
/// session keeps the forms the session gave it.
fn unreserved(name: &str) -> PyResult<()> {
    match qlm_block::lexical::RESERVED.contains(&name) {
        true => Err(write_err(WriteRefusal::ReservedLexical)),
        false => Ok(()),
    }
}

fn parse_ops(ops: Vec<Vec<String>>) -> PyResult<Vec<g::Op>> {
    ops.into_iter()
        .map(|o| {
            let v = match o.get(2).map(String::as_str) {
                None | Some("w") => g::ValueKind::Word,
                Some("succ") => g::ValueKind::Successor,
                Some("c") => g::ValueKind::Class,
                Some(x) => {
                    return Err(PyValueError::new_err(format!(
                        "unknown value kind {x:?} (w or succ)"
                    )))
                }
            };
            if o.len() < 2 || o.len() > 3 {
                return Err(PyValueError::new_err("an op is (q, k) or (q, k, v)"));
            }
            Ok(g::Op::new(&o[0], &o[1], v))
        })
        .collect()
}

fn parse_predict(p: &str) -> PyResult<g::Predict> {
    match p {
        "final" => Ok(g::Predict::Final),
        "all" => Ok(g::Predict::All),
        "id" => Ok(g::Predict::Identity),
        x => Err(PyValueError::new_err(format!(
            "unknown predict {x:?} (final, all or id)"
        ))),
    }
}

/// A learned lift table: {(query value, key value): lift}, in insertion order.
#[pyclass(name = "LiftTable", module = "qlm", skip_from_py_object)]
#[derive(Clone)]
pub(crate) struct PyLiftTable {
    pub(crate) inner: g::LiftTable,
}

#[pymethods]
impl PyLiftTable {
    #[new]
    #[pyo3(signature = (table=None))]
    fn new(table: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut map = IndexMap::new();
        if let Some(t) = table {
            for (k, v) in t.iter() {
                let (a, b): (i64, i64) = k.extract()?;
                map.insert((a, b), v.extract::<f64>()?);
            }
        }
        Ok(PyLiftTable {
            inner: g::LiftTable { map },
        })
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (&(a, b), &l) in &self.inner.map {
            d.set_item(PyTuple::new(py, [a, b])?, l)?;
        }
        Ok(d)
    }

    fn get(&self, q: i64, k: i64) -> Option<f64> {
        self.inner.get(q, k)
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }
}

impl PyGraph {
    /// Refuses a token pass while a region is open (the passes and token additions write outside it).
    fn no_open_region(&self, what: &str) -> PyResult<()> {
        if self.inner.open_regions() > 0 {
            return Err(PyValueError::new_err(format!(
                "{what} while a region is open"
            )));
        }
        Ok(())
    }
}

/// The working graph of one story prefix.
///
/// ops: [(q, k)] or [(q, k, v)] with v "w" or "succ"; lifts: one LiftTable per op;
/// cls: the class of each token id (tokens beyond it have class -1); end: the end token;
/// predict: "final", "all" or "id"; p_uni: the unigram over tokens (needed for dist).
impl PyGraph {
    /// Node `n` as this graph hands it out: stamped with a session copy's epoch, else bare.
    fn id(&self, py: Python<'_>, n: NodeId) -> PyResult<Py<PyAny>> {
        crate::stamped::node_out(py, n, self.epoch)
    }

    fn ids(&self, py: Python<'_>, ns: &[NodeId]) -> PyResult<Vec<Py<PyAny>>> {
        ns.iter().map(|&n| self.id(py, n)).collect()
    }

    /// A node argument read in this graph: a session copy reads a `StampedNode` of its own epoch as its node, and
    /// refuses one of another epoch (`StaleNodeId`: take the id again from this copy) and a bare int once its
    /// epoch is past 0 (`UnstampedId`); any other graph reads bare ints only.
    fn node(&self, v: &Bound<'_, PyAny>) -> PyResult<NodeId> {
        crate::stamped::in_epoch(v, self.epoch)
    }
}

#[pyclass(name = "Graph", module = "qlm", unsendable)]
pub(crate) struct PyGraph {
    pub(crate) inner: g::Graph,
    pub(crate) p_uni: std::sync::Arc<Vec<f64>>,
    /// Open regions, innermost last (closed in that order).
    pub(crate) regions: Vec<g::Region>,
    /// A composed session's copy: the reconstruction epoch its node ids are of. Its methods return node ids as
    /// `StampedNode`s of that epoch (`crate::stamped`); `None` (any other graph): bare ids.
    pub(crate) epoch: Option<qlm_block::compose::reconstruct::Epoch>,
}

#[pymethods]
impl PyGraph {
    #[new]
    #[pyo3(signature = (ops, lifts, cls, end, frozen=false, predict="final", p_uni=None))]
    fn new(
        ops: Vec<Vec<String>>,
        lifts: Vec<PyRef<'_, PyLiftTable>>,
        cls: Vec<i64>,
        end: i64,
        frozen: bool,
        predict: &str,
        p_uni: Option<Vec<f64>>,
    ) -> PyResult<Self> {
        let ops = parse_ops(ops)?;
        if ops.len() != lifts.len() {
            return Err(PyValueError::new_err("one lift table per op"));
        }
        let lifts = lifts.iter().map(|l| l.inner.clone()).collect();
        Ok(PyGraph {
            inner: g::Graph::new(&ops, lifts, cls, end, frozen, parse_predict(predict)?),
            p_uni: std::sync::Arc::new(p_uni.unwrap_or_default()),
            regions: Vec::new(),
            epoch: None,
        })
    }

    /// Adds a token node and returns its node id (refused while a region is open: a region holds typed nodes
    /// only). Token and typed nodes share one id space, so the id is the only reliable handle on the token node.
    fn add(&mut self, tok: i64) -> PyResult<usize> {
        if !self.regions.is_empty() {
            return Err(PyValueError::new_err(
                "a token added while a region is open",
            ));
        }
        self.inner.add(tok);
        Ok(self.inner.current().expect("a token was just added"))
    }

    /// The current (latest) token node's id, or None before the first token.
    fn current(&self) -> Option<usize> {
        self.inner.current()
    }

    /// Apply every pass at the current position; the last pass's addressed nodes [(node, score)]. Raises
    /// ValueError while a region is open (the passes write the current token, outside the region).
    fn run(&mut self) -> PyResult<Vec<(usize, f64)>> {
        self.no_open_region("run")?;
        Ok(self.inner.run())
    }

    /// The next-token distribution: ({token: probability}, rest), rest the unigram weight. Raises ValueError while
    /// a region is open.
    fn dist(&mut self) -> PyResult<(IndexMap<i64, f64>, f64)> {
        self.no_open_region("dist")?;
        if self.p_uni.is_empty() {
            return Err(PyValueError::new_err(
                "construct the graph with p_uni to use dist",
            ));
        }
        let d = self.inner.dist(&self.p_uni);
        Ok((d.explicit, d.rest))
    }

    /// Probability of every token of a story (a flat token list, sentence ends included),
    /// predicting each from the graph built so far; the graph grows as it goes. Raises ValueError while a region
    /// is open.
    fn story_probs(&mut self, py: Python<'_>, toks: Vec<i64>) -> PyResult<Vec<f64>> {
        self.no_open_region("story_probs")?;
        if self.p_uni.is_empty() {
            return Err(PyValueError::new_err(
                "construct the graph with p_uni to use story_probs",
            ));
        }
        let (inner, p_uni) = (&mut self.inner, &self.p_uni);
        Ok(py.detach(|| inner.story_probs(&toks, p_uni)))
    }

    fn features(&self, n: &Bound<'_, PyAny>, t: &str) -> PyResult<IndexMap<i64, f64>> {
        let n = self.node(n)?;
        Ok(self.inner.features(n, t))
    }

    fn discarded(&self, n: &Bound<'_, PyAny>, t: &str) -> PyResult<f64> {
        let n = self.node(n)?;
        Ok(self.inner.discarded(n, t))
    }

    fn successor(&self, n: &Bound<'_, PyAny>) -> PyResult<Option<i64>> {
        let n = self.node(n)?;
        Ok(self.inner.successor(n))
    }

    /// The Trace level: when true, every pass records what it did (take_trace()).
    #[getter]
    fn get_tracing(&self) -> bool {
        self.inner.tracing
    }
    #[setter]
    fn set_tracing(&mut self, on: bool) {
        self.inner.tracing = on;
    }

    /// The passes recorded since the last call, as dicts (native trace semantics).
    fn take_trace<'py>(&mut self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let mut out = Vec::new();
        for p in self.inner.take_trace() {
            let d = PyDict::new(py);
            d.set_item("node", p.node)?;
            d.set_item("pass", p.pass)?;
            d.set_item("q", p.q)?;
            d.set_item("k", p.k)?;
            d.set_item(
                "v",
                match p.v {
                    g::ValueKind::Word => "w",
                    g::ValueKind::Successor => "succ",
                    g::ValueKind::Class => "c",
                },
            )?;
            d.set_item("query", p.query)?;
            d.set_item("matches", p.matches)?;
            d.set_item("total", p.total)?;
            d.set_item("strength", p.strength)?;
            d.set_item("read", p.read)?;
            d.set_item("written", p.written)?;
            d.set_item("revised", p.revised)?;
            out.push(d);
        }
        Ok(out)
    }

    /// The token (word) of node n.
    fn token(&self, n: &Bound<'_, PyAny>) -> PyResult<Option<i64>> {
        let n = self.node(n)?;
        Ok(self.inner.token(n))
    }

    #[getter]
    fn lookups(&self) -> u64 {
        self.inner.lookups
    }

    // --- typed state (`qlm_wgraph::state`; conversions in `graph_state`). Typed writes need budgets
    // first (`set_state_budgets`); there are no defaults, except `max_dense_values=0`, which refuses every dense
    // write until a budget is stated.
    /// An empty graph (no token passes) for typed state alone, with its budgets set.
    #[staticmethod]
    #[pyo3(signature = (*, max_nodes, max_edges, max_dense_values=0))]
    fn typed(max_nodes: usize, max_edges: usize, max_dense_values: usize) -> PyGraph {
        let mut inner = g::Graph::new(&[], vec![], vec![], 0, true, g::Predict::Final);
        inner.set_state_budgets(g::StateBudgets {
            max_nodes,
            max_edges,
            max_dense_values,
        });
        PyGraph {
            inner,
            p_uni: std::sync::Arc::new(Vec::new()),
            regions: Vec::new(),
            epoch: None,
        }
    }

    /// Opens a region (`qlm_wgraph::region`) bounded by its own `max_nodes` (nodes made in it), `max_edges`
    /// (edges out of one of its nodes) and `max_dense_values` (dense values on its nodes; 0, the default, refuses
    /// dense writes in it). While it is open only its nodes can be written. Returns its start id.
    #[pyo3(signature = (*, max_nodes, max_edges, max_dense_values=0))]
    fn open_region(
        &mut self,
        max_nodes: usize,
        max_edges: usize,
        max_dense_values: usize,
    ) -> PyResult<NodeId> {
        let r = (self.inner)
            .open_region(g::StateBudgets {
                max_nodes,
                max_edges,
                max_dense_values,
            })
            .map_err(state_err)?;
        let start = r.start();
        self.regions.push(r);
        Ok(start)
    }

    /// Closes the innermost region, keeping `keep` and what they reach inside it; the rest is released.
    /// Returns {old id: new id} for the kept nodes. A refusal leaves the graph and the region unchanged.
    fn commit_region(&mut self, keep: Vec<NodeId>) -> PyResult<IndexMap<NodeId, NodeId>> {
        let r = self
            .regions
            .last()
            .ok_or_else(|| PyValueError::new_err("no region is open"))?;
        let (start, end) = (r.start(), self.inner.len());
        let m = self.inner.commit_region(r, &keep).map_err(state_err)?;
        self.regions.pop();
        Ok((start..end)
            .filter_map(|n| m.get(n).map(|k| (n, k)))
            .collect())
    }

    /// Releases every node of the innermost region.
    fn discard_region(&mut self) -> PyResult<()> {
        self.commit_region(Vec::new()).map(|_| ())
    }

    /// Sets typed node `n`'s statistical features of type `t` ({value: weight}, replacing earlier ones of that type),
    /// so `LiftTyped` can address it. Token prediction never reads them.
    fn set_features(
        &mut self,
        n: &Bound<'_, PyAny>,
        t: &str,
        feats: IndexMap<i64, f64>,
    ) -> PyResult<()> {
        let n = self.node(n)?;
        let t = self.tid(t)?;
        let f: Vec<(i64, f64)> = feats.into_iter().collect();
        self.inner.set_features(n, t, &f).map_err(state_err)
    }

    /// How many regions are open.
    fn open_regions(&self) -> usize {
        self.inner.open_regions()
    }

    // --- dense node features (`qlm_wgraph::dense`; conversions in `graph_dense`).
    /// Declares dense type `name` with `width` values per vector (the same width again is accepted; another is
    /// refused).
    fn declare_dense(&mut self, name: &str, width: usize) -> PyResult<()> {
        self.declare_dense_(name, width)
    }

    /// Sets node `n`'s vector of dense type `t` (a list of floats or a 1-D array; any node kind, token nodes
    /// included). Needs `max_dense_values` room in the current scope.
    fn set_dense(&mut self, n: &Bound<'_, PyAny>, t: &str, v: &Bound<'_, PyAny>) -> PyResult<()> {
        let n = self.node(n)?;
        self.set_dense_(n, t, v)
    }

    /// Node `n`'s vector of dense type `t`, or None.
    fn dense(&self, n: &Bound<'_, PyAny>, t: &str) -> PyResult<Option<Vec<f64>>> {
        let n = self.node(n)?;
        Ok(self.dense_(n, t))
    }

    /// Bilinear addressing by dense features: `(q_from · Q) · (k_j · K) + beta[bucket_j]` for every node carrying
    /// type `k` other than `from_node` (with `causal`, only those before it), highest first, ties by node id. The
    /// bucket is the candidate's integer attribute `bias_attr`; a candidate without one in range gets no bias.
    #[pyo3(signature = (from_node, q, k, Q, K, bias_attr=None, beta=None, causal=false))]
    #[allow(non_snake_case, clippy::too_many_arguments)]
    fn address_dense(
        &mut self,
        from_node: &Bound<'_, PyAny>,
        q: &str,
        k: &str,
        Q: &Bound<'_, PyAny>,
        K: &Bound<'_, PyAny>,
        bias_attr: Option<&str>,
        beta: Option<&Bound<'_, PyAny>>,
        causal: bool,
    ) -> PyResult<Vec<(NodeId, f64)>> {
        let from_node = self.node(from_node)?;
        self.address_dense_(from_node, q, k, Q, K, bias_attr, beta, causal)
    }

    /// `Σ w_j x_j` over `[(node, weight)]` (weights as given: normalise first) of the nodes' type-`t` vectors.
    fn read_dense(&self, weights: Vec<(NodeId, f64)>, t: &str) -> PyResult<Vec<f64>> {
        self.read_dense_(weights, t)
    }

    /// Writes `x · M` as node `n`'s vector of dense type `out`.
    #[allow(non_snake_case)]
    fn set_dense_transformed(
        &mut self,
        n: &Bound<'_, PyAny>,
        out: &str,
        M: &Bound<'_, PyAny>,
        x: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let n = self.node(n)?;
        self.set_dense_transformed_(n, out, M, x)
    }

    /// Sets the typed-state budgets: `max_nodes` nodes other than tokens, `max_edges` edges out of
    /// one node, `max_dense_values` dense values stored (0, the default, refuses every dense write).
    #[pyo3(signature = (*, max_nodes, max_edges, max_dense_values=0))]
    fn set_state_budgets(&mut self, max_nodes: usize, max_edges: usize, max_dense_values: usize) {
        self.inner.set_state_budgets(g::StateBudgets {
            max_nodes,
            max_edges,
            max_dense_values,
        });
    }

    /// Adds a node of `kind` (not "token": tokens enter with `add`) with its provenance: `mode`
    /// ("statistical", "supplied", "acquired", "verified", "observed"), `op` (the operation's name)
    /// and `by` (the producing model-graph object's 64-hex id, or None). Returns its id.
    #[pyo3(signature = (kind, *, mode, op, by=None))]
    fn add_node(&mut self, kind: &str, mode: &str, op: &str, by: Option<&str>) -> PyResult<NodeId> {
        let prov = provenance(mode, op, by)?;
        if self::kind(kind)? == g::NodeKind::Form {
            return Err(write_err(WriteRefusal::ReservedLexical));
        }
        self.inner
            .add_node(self::kind(kind)?, prov)
            .map_err(state_err)
    }

    /// The kind of node `n` (None outside the graph).
    fn kind(&self, n: &Bound<'_, PyAny>) -> PyResult<Option<&'static str>> {
        let n = self.node(n)?;
        Ok(self.inner.kind(n).map(kind_name))
    }

    /// The nodes of a kind, in id order.
    fn nodes_of(&self, py: Python<'_>, kind: &str) -> PyResult<Vec<Py<PyAny>>> {
        self.ids(py, &self.inner.nodes_of(self::kind(kind)?))
    }

    /// What produced node `n`: {"mode", "op", "by" (64-hex id or None)}, or None.
    fn provenance<'py>(
        &self,
        py: Python<'py>,
        n: &Bound<'_, PyAny>,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        let n = self.node(n)?;
        let Some(p) = self.inner.provenance(n) else {
            return Ok(None);
        };
        let d = PyDict::new(py);
        d.set_item("mode", mode_name(p.mode))?;
        d.set_item("op", &p.op)?;
        d.set_item("by", p.by.map(model_ref_text))?;
        Ok(Some(d))
    }

    /// Records provenance on an existing node (e.g. a token node a read wrote state onto).
    #[pyo3(signature = (n, *, mode, op, by=None))]
    fn set_provenance(
        &mut self,
        n: &Bound<'_, PyAny>,
        mode: &str,
        op: &str,
        by: Option<&str>,
    ) -> PyResult<()> {
        let n = self.node(n)?;
        let prov = provenance(mode, op, by)?;
        self.inner.set_provenance(n, prov).map_err(state_err)
    }

    /// Sets the model-graph object node `n` stands for (a capability occurrence; 64-hex id).
    fn set_model_ref(&mut self, n: &Bound<'_, PyAny>, id: &str) -> PyResult<()> {
        let n = self.node(n)?;
        let m = model_ref(id)?;
        if self.inner.kind(n) == Some(g::NodeKind::Form) {
            return Err(write_err(WriteRefusal::ReservedLexical));
        }
        self.inner.set_model_ref(n, m).map_err(state_err)
    }

    fn model_ref(&self, n: &Bound<'_, PyAny>) -> PyResult<Option<String>> {
        let n = self.node(n)?;
        Ok(self.inner.model_ref(n).map(model_ref_text))
    }

    /// The word that lexical form `n` is, as written (None: not a form, or one that is no text).
    fn surface(&self, n: &Bound<'_, PyAny>) -> PyResult<Option<String>> {
        let n = self.node(n)?;
        Ok(self.inner.surface(n).map(str::to_string))
    }

    /// Sets attribute `t` of node `n` to the exact value `v` (replacing a previous one).
    fn set_attr(&mut self, n: &Bound<'_, PyAny>, t: &str, v: &Bound<'_, PyAny>) -> PyResult<()> {
        let n = self.node(n)?;
        let v = exact(v)?;
        unreserved(t)?;
        let t = self.tid(t)?;
        self.inner.set_attr(n, t, v).map_err(state_err)
    }

    /// Attribute `t` of node `n` (None if unset).
    fn attr(&self, py: Python<'_>, n: &Bound<'_, PyAny>, t: &str) -> PyResult<Option<Py<PyAny>>> {
        let n = self.node(n)?;
        match self.known(t).and_then(|t| self.inner.attr(n, t)) {
            Some(v) => Ok(Some(to_py(py, v)?)),
            None => Ok(None),
        }
    }

    /// The nodes whose attribute `t` equals `v`, in id order (exact addressing's index).
    fn with_attr(&self, py: Python<'_>, t: &str, v: &Bound<'_, PyAny>) -> PyResult<Vec<Py<PyAny>>> {
        let v = exact(v)?;
        let ns = (self.known(t))
            .map(|t| self.inner.with_attr(t, &v))
            .unwrap_or_default();
        self.ids(py, &ns)
    }

    /// Adds an edge `src --rel--> dst` of a finite weight.
    #[pyo3(signature = (src, rel, dst, weight=1.0))]
    fn add_edge(
        &mut self,
        src: &Bound<'_, PyAny>,
        rel: &str,
        dst: &Bound<'_, PyAny>,
        weight: f64,
    ) -> PyResult<()> {
        let src = self.node(src)?;
        let dst = self.node(dst)?;
        unreserved(rel)?;
        let rel = self.tid(rel)?;
        self.inner
            .add_edge(src, rel, dst, weight)
            .map_err(state_err)
    }

    /// Replaces every `rel` edge out of `src` by one edge to `dst` (an overwrite, as a slot).
    #[pyo3(signature = (src, rel, dst, weight=1.0))]
    fn set_edge(
        &mut self,
        src: &Bound<'_, PyAny>,
        rel: &str,
        dst: &Bound<'_, PyAny>,
        weight: f64,
    ) -> PyResult<()> {
        let src = self.node(src)?;
        let dst = self.node(dst)?;
        unreserved(rel)?;
        let rel = self.tid(rel)?;
        self.inner
            .set_edge(src, rel, dst, weight)
            .map_err(state_err)
    }

    /// Removes every `rel` edge out of `src`; returns how many were removed.
    fn remove_edges(&mut self, src: &Bound<'_, PyAny>, rel: &str) -> PyResult<usize> {
        let src = self.node(src)?;
        unreserved(rel)?;
        match self.known(rel) {
            Some(rel) => self.inner.remove_edges(src, rel).map_err(state_err),
            None => Ok(0),
        }
    }

    /// The `rel` edges out of `n`: [(target, weight)], in insertion order.
    fn edges(
        &self,
        py: Python<'_>,
        n: &Bound<'_, PyAny>,
        rel: &str,
    ) -> PyResult<Vec<(Py<PyAny>, f64)>> {
        let n = self.node(n)?;
        let es: Vec<(NodeId, f64)> = (self.known(rel))
            .map(|r| {
                (self.inner.edges(n, r).iter())
                    .map(|e| (e.dst, e.weight))
                    .collect()
            })
            .unwrap_or_default();
        (es.into_iter())
            .map(|(d, w)| Ok((self.id(py, d)?, w)))
            .collect()
    }

    /// The sources of `rel` edges into `n`, in insertion order.
    fn incoming(
        &self,
        py: Python<'_>,
        n: &Bound<'_, PyAny>,
        rel: &str,
    ) -> PyResult<Vec<Py<PyAny>>> {
        let n = self.node(n)?;
        let ns = (self.known(rel))
            .map(|r| self.inner.incoming(n, r))
            .unwrap_or_default();
        self.ids(py, &ns)
    }

    /// Node `n` as the computation crates see it (`NodeRef`), or None outside the graph.
    fn node_ref(&self, n: &Bound<'_, PyAny>) -> PyResult<Option<PyNodeRef>> {
        let n = self.node(n)?;
        Ok(self.inner.node_ref(n).map(|inner| PyNodeRef { inner }))
    }

    /// The node a `NodeRef` denotes, if it is in this graph.
    fn resolve(&self, py: Python<'_>, r: &PyNodeRef) -> PyResult<Option<Py<PyAny>>> {
        (self.inner.resolve(r.inner))
            .map(|n| self.id(py, n))
            .transpose()
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }
}

/// A working-graph program: ops, their lift tables, token classes and the prediction rule,
/// shared read-only by every story's graph.
#[pyclass(name = "Program", module = "qlm", skip_from_py_object)]
struct PyProgram {
    inner: std::sync::Arc<g::Program>,
    p_uni: std::sync::Arc<Vec<f64>>,
}

#[pymethods]
impl PyProgram {
    #[new]
    /// max_addr: the result budget for addressed nodes per operation (default 64).
    #[pyo3(signature = (ops, lifts, cls, end, frozen=false, predict="final", p_uni=None, max_addr=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        ops: Vec<Vec<String>>,
        lifts: Vec<PyRef<'_, PyLiftTable>>,
        cls: Vec<i64>,
        end: i64,
        frozen: bool,
        predict: &str,
        p_uni: Option<Vec<f64>>,
        max_addr: Option<usize>,
    ) -> PyResult<Self> {
        let ops = parse_ops(ops)?;
        if ops.len() != lifts.len() {
            return Err(PyValueError::new_err("one lift table per op"));
        }
        let lifts = lifts.iter().map(|l| l.inner.clone()).collect();
        let mut prog = g::Program::new(&ops, lifts, cls, end, frozen, parse_predict(predict)?);
        if let Some(m) = max_addr {
            prog = prog.with_budgets(qlm_wgraph::basics::Budgets {
                max_addr: m,
                ..qlm_wgraph::basics::Budgets::default()
            });
        }
        Ok(PyProgram {
            inner: prog,
            p_uni: std::sync::Arc::new(p_uni.unwrap_or_default()),
        })
    }

    /// A fresh working graph sharing this program's tables (and its unigram, if given).
    fn graph(&self) -> PyGraph {
        PyGraph {
            inner: g::Graph::from_program(std::sync::Arc::clone(&self.inner)),
            p_uni: std::sync::Arc::clone(&self.p_uni),
            regions: Vec::new(),
            epoch: None,
        }
    }

    /// Token probabilities for many stories (flat token lists), in parallel; identical to
    /// running each story's graph sequentially.
    #[pyo3(signature = (stories, p_uni=None))]
    fn story_probs(
        &self,
        py: Python<'_>,
        stories: Vec<Vec<i64>>,
        p_uni: Option<Vec<f64>>,
    ) -> PyResult<Vec<Vec<f64>>> {
        let prog = std::sync::Arc::clone(&self.inner);
        let p_uni = match p_uni {
            Some(p) => std::sync::Arc::new(p),
            None if !self.p_uni.is_empty() => std::sync::Arc::clone(&self.p_uni),
            None => return Err(PyValueError::new_err("give p_uni here or to Program")),
        };
        Ok(py.detach(|| g::story_probs_many(&prog, &stories, &p_uni)))
    }
}

/// The lift table for a new pass (q, k) after ops, counted on stories (lists of sentences,
/// each a token list without the end token). As wgraph.count_lift.
#[pyfunction]
#[pyo3(signature = (stories, ops, lifts, q, k, cls, end, frozen=false, parallel=false))]
#[allow(clippy::too_many_arguments)]
fn count_lift(
    py: Python<'_>,
    stories: Vec<Vec<Vec<i64>>>,
    ops: Vec<Vec<String>>,
    lifts: Vec<PyRef<'_, PyLiftTable>>,
    q: &str,
    k: &str,
    cls: Vec<i64>,
    end: i64,
    frozen: bool,
    parallel: bool,
) -> PyResult<PyLiftTable> {
    let ops = parse_ops(ops)?;
    let lifts: Vec<g::LiftTable> = lifts.iter().map(|l| l.inner.clone()).collect();
    let (q, k) = (q.to_string(), k.to_string());
    // parallel: deterministic, the reference's key order, sums grouped by story (last-bit
    // differences from the sequential reference); sequential: bit-identical to the reference.
    let inner = py.detach(|| {
        if parallel {
            g::count_lift_parallel(&stories, &ops, &lifts, &q, &k, &cls, end, frozen)
        } else {
            g::count_lift(&stories, &ops, &lifts, &q, &k, &cls, end, frozen)
        }
    });
    Ok(PyLiftTable { inner })
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyLiftTable>()?;
    m.add_class::<PyGraph>()?;
    m.add_class::<PyProgram>()?;
    m.add_function(wrap_pyfunction!(count_lift, m)?)?;
    Ok(())
}
