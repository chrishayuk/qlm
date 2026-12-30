//! Test harness for caller-driven transitions from 345a495e.
//! SlotView is the subject under test. Independent expectations come from
//! fixtures/slot_state.json and fixtures/slot_commit_refusals.jsonl.
//! It has no model writer or production entry point.
#![allow(dead_code)]
use super::slots;
use qlm_block::compose::IdentityPolicy;
use qlm_block::cycle::apply_writes;
use qlm_block::slots::{
    read::Key, versions, Fact, ReadTables, SlotConfig, SlotView, SlotWriteError, VERSION_EDGES,
};
use qlm_block::state::{shared_graph, Graph, SharedGraph, StateBudgets};
use std::collections::BTreeMap;
use std::sync::Arc;

// Independent arithmetic for the former caller-supplied mixture. It
// cannot consult a compiled weight, a production proposal or Selection.
fn reference_mix(
    t: &ReadTables,
    base: &[f64],
    offers: &[(u32, f64)],
    classes: &[u32],
    key: &Key,
    cond: Option<u32>,
) -> Vec<f64> {
    let gate = t.lam.get(key).copied().unwrap_or_else(|| {
        let hits = t.hit.get(key).copied().unwrap_or(0.);
        let count = t.n.get(key).copied().unwrap_or(0.);
        (hits + t.a) / (count + t.a + t.b)
    });
    let counts = [cond, None]
        .into_iter()
        .find_map(|c| t.classes.get(&(key.clone(), c)).filter(|v| !v.is_empty()));
    let total = counts.into_iter().flat_map(|m| m.values()).sum::<f64>();
    let mut weights: Vec<_> = offers
        .iter()
        .filter_map(|&(word, w)| {
            let i = word as usize;
            let lp = *base.get(i)?;
            let class = classes.get(i).copied().unwrap_or(u32::MAX);
            let n = counts.and_then(|m| m.get(&class)).copied().unwrap_or(0.);
            Some((
                i,
                w * ((n + 1. / t.n_classes as f64) / (total + 1.)),
                t.beta * lp,
            ))
        })
        .collect();
    if t.beta != 0. {
        let peak = weights
            .iter()
            .map(|x| x.2)
            .fold(f64::NEG_INFINITY, f64::max);
        for (_, w, z) in &mut weights {
            *w *= (*z - peak).exp();
        }
    }
    let normalizer = weights.iter().map(|x| x.1).sum::<f64>();
    if normalizer <= 0. {
        return base.to_vec();
    }
    let mut out: Vec<_> = base.iter().map(|lp| (1. - gate) * lp.exp()).collect();
    for (i, w, _) in weights {
        out[i] += gate * (w / normalizer);
    }
    out.iter_mut().for_each(|p| *p = p.max(1e-300).ln());
    out
}

/// A document's slot memory and read state.
#[derive(Clone, Debug)]
pub struct SlotReference {
    cfg: SlotConfig,
    tables: Option<Arc<ReadTables>>,
    end: u32,
    max_tokens: usize,
    mem: SlotMemory,
    pushed: usize,
    recent: Vec<u32>,
    span: Vec<u32>,
    used: Vec<u32>,
    carry_focus: Vec<u32>,
    read_key: Option<Key>,
    awaiting_commit: bool,
}

impl SlotReference {
    /// A session over at most `max_tokens` tokens, each mention's referent constructed under `identity` (declared;
    /// an invalid policy is refused), each slot keeping at most `max_versions` live versions (declared;
    /// 0 is refused); `tables` enable the learned read ([`SlotReference::next_log_probs`]); without them only
    /// [`SlotReference::boost`] reads.
    pub fn new(
        cfg: SlotConfig,
        tables: Option<ReadTables>,
        end: u32,
        max_tokens: usize,
        (max_versions, identity): (u32, IdentityPolicy),
    ) -> Result<Self, String> {
        Self::shared(
            cfg,
            tables.map(Arc::new),
            end,
            max_tokens,
            (max_versions, identity),
        )
    }

    /// As [`SlotReference::new`], reading tables shared with other sessions.
    pub fn shared(
        cfg: SlotConfig,
        tables: Option<Arc<ReadTables>>,
        end: u32,
        max_tokens: usize,
        (max_versions, identity): (u32, IdentityPolicy),
    ) -> Result<Self, String> {
        if let Some(t) = &tables {
            t.check()?;
        }
        Self::with_checked_tables(cfg, tables, end, max_tokens, (max_versions, identity))
    }

    /// As [`SlotReference::shared`], for tables the caller has already checked
    /// ([`ReadTables::check`] walks every key: a composition checks its tables once, not per
    /// session).
    pub fn with_checked_tables(
        cfg: SlotConfig,
        tables: Option<Arc<ReadTables>>,
        end: u32,
        max_tokens: usize,
        (max_versions, identity): (u32, IdentityPolicy),
    ) -> Result<Self, String> {
        // Entities: at most every pushed token and every committed subject. Versions: at most two slot writes per
        // pushed token (its value and its reverse link), each one version node, retired ones included. Edges per
        // node: one slot per class on a holder, and a version's holder, value, predecessor and retirement.
        let budgets = StateBudgets {
            max_nodes: max_tokens.saturating_mul(4).saturating_add(1),
            max_edges: (cfg.slot_of.iter().max().map_or(1, |&c| c as usize + 1)).max(VERSION_EDGES),
            max_dense_values: 0,
        };
        Self::on_graph(
            cfg,
            tables,
            end,
            max_tokens,
            (max_versions, identity),
            qlm_block::state::shared_graph(budgets),
        )
    }

    /// As [`SlotReference::with_checked_tables`], with the memory in the working graph `g` (a
    /// document's, shared with its other mechanisms; its budgets bound the memory's writes).
    pub fn on_graph(
        cfg: SlotConfig,
        tables: Option<Arc<ReadTables>>,
        end: u32,
        max_tokens: usize,
        (max_versions, identity): (u32, IdentityPolicy),
        g: qlm_block::state::SharedGraph,
    ) -> Result<Self, String> {
        cfg.check()?;
        identity.check().map_err(|e| e.to_string())?;
        if max_versions == 0 {
            return Err(SlotWriteError::Bound { limit: 0 }.to_string());
        }
        if end as usize >= cfg.slot_of.len() {
            return Err(format!("end token {end} outside the vocabulary"));
        }
        let declared = cfg.declared();
        Ok(SlotReference {
            cfg,
            tables,
            end,
            max_tokens,
            mem: SlotMemory::on(g, max_versions, identity, declared),
            pushed: 0,
            recent: Vec::new(),
            span: Vec::new(),
            used: Vec::new(),
            carry_focus: Vec::new(),
            read_key: None,
            awaiting_commit: false,
        })
    }

    pub fn memory(&self) -> &SlotMemory {
        &self.mem
    }
    pub fn config(&self) -> &SlotConfig {
        &self.cfg
    }
    /// The end token (closes a span).
    pub fn end(&self) -> u32 {
        self.end
    }
    pub fn tables(&self) -> Option<&ReadTables> {
        self.tables.as_deref()
    }
    /// Tokens of the current span.
    pub fn span(&self) -> &[u32] {
        &self.span
    }
    /// The key of the last pushed token's read, if it was a value read from the memory.
    pub fn read_key(&self) -> Option<&Key> {
        self.read_key.as_ref()
    }
    pub fn awaiting_commit(&self) -> bool {
        self.awaiting_commit
    }

    /// The focus in effect: the current span's, or (with carry) the previous span's when the
    /// current one has none.
    pub fn focus(&self, current: &[u32]) -> Vec<u32> {
        if current.is_empty() {
            self.carry_focus.clone()
        } else {
            current.to_vec()
        }
    }

    /// The memory's read weights for the current span's focus.
    pub fn weights(&self, focus: &[u32]) -> Vec<(u32, f64)> {
        let exclude: &[u32] = if self.cfg.consume { &self.used } else { &[] };
        self.mem.weights(&self.focus(focus), &self.cfg, exclude)
    }

    fn key(&self) -> Option<Key> {
        self.tables.as_ref().map(|t| t.key(&self.recent))
    }

    fn ready(&self) -> Result<(), String> {
        if self.awaiting_commit {
            Err("the span has ended: commit it first".into())
        } else {
            Ok(())
        }
    }

    /// The learned read of `lp` (needs tables): the mixture with the memory's values at the
    /// current key and condition `cond`, then the post-read continuation if the last token was
    /// a value read.
    pub fn next_log_probs(
        &self,
        lp: &[f64],
        focus: &[u32],
        cond: Option<u32>,
    ) -> Result<Vec<f64>, String> {
        self.ready()?;
        let t = self
            .tables
            .as_ref()
            .ok_or("the learned read needs tables; use boost")?;
        let key = t.key(&self.recent);
        let wt = self.weights(focus);
        let out = reference_mix(t, lp, &wt, &self.cfg.slot_of, &key, cond);
        Ok(match &self.read_key {
            Some(k) => t.post(&out, k).map_err(|e| e.to_string())?,
            None => out,
        })
    }

    /// The fixed-strength read: lp + gamma · weight, renormalised (unchanged with no weights).
    pub fn boost(&self, lp: &[f64], focus: &[u32], gamma: f64) -> Result<Vec<f64>, String> {
        self.ready()?;
        if !gamma.is_finite() {
            return Err(format!("gamma {gamma} must be finite"));
        }
        let wt = self.weights(focus);
        if wt.is_empty() || gamma == 0.0 {
            return Ok(lp.to_vec());
        }
        let mut out = lp.to_vec();
        let terms = wt
            .into_iter()
            .map(|(v, w)| (v as usize, gamma * w))
            .filter(|(i, _)| *i < lp.len());
        for (i, x) in terms {
            out[i] += x;
        }
        let z = qlm_block::maths::logsumexp(&out);
        for x in &mut out {
            *x -= z;
        }
        Ok(out)
    }

    /// Push a token, with the focus in effect before it. With tables, a token that was one of
    /// the memory's values records its read key (and, with consume, is not read again in this
    /// span). After the end token, [`SlotReference::commit`] must follow.
    pub fn push(&mut self, tok: u32, focus: &[u32]) -> Result<(), String> {
        self.ready()?;
        if tok as usize >= self.cfg.slot_of.len() {
            return Err(format!("token {tok} outside the vocabulary"));
        }
        if self.pushed >= self.max_tokens {
            return Err(format!(
                "the session is limited to {} tokens",
                self.max_tokens
            ));
        }
        if let Some(key) = self.key() {
            let hit = self.weights(focus).iter().any(|&(v, _)| v == tok);
            self.read_key = hit.then_some(key);
            if hit {
                self.used.push(tok);
            }
        }
        self.pushed += 1;
        if let Some(t) = &self.tables {
            self.recent.push(tok);
            if self.recent.len() > t.context {
                self.recent.remove(0);
            }
        }
        if tok == self.end {
            self.awaiting_commit = true;
        } else {
            self.span.push(tok);
        }
        Ok(())
    }

    /// Close the span after its end token: if `write`, the span is not empty and there is a
    /// subject, one transition writes it (see [`SlotMemory::commit`]); `carry_focus` becomes
    /// the focus carried into the next span (with carry on). Consumed values are released.
    pub fn commit(
        &mut self,
        subject: Option<u32>,
        write: bool,
        carry_focus: &[u32],
    ) -> Result<(), String> {
        if !self.awaiting_commit {
            return Err("commit follows an end token".into());
        }
        let span = std::mem::take(&mut self.span);
        self.used.clear();
        self.carry_focus = if self.cfg.carry {
            carry_focus.to_vec()
        } else {
            Vec::new()
        };
        self.awaiting_commit = false;
        match subject {
            Some(s) if write && !span.is_empty() => {
                self.mem.commit(s, &span, &self.cfg).map_err(String::from)
            }
            _ => Ok(()),
        }
    }
}

/// key -> {slot -> fact}, with the write clock, held in a working graph: every key or value token
/// is an Entity node (exact attribute `token`), and a slot is an edge `slot/<class>` from the key's
/// node to its newest version node ([`versions`]), which holds the value and the clock tick of the write as its
/// revision. A key is in the memory when its node has a slot holding a value. Each slot keeps at most
/// `max_versions` live versions (declared; refused at 0).
///
/// The graph is a [`SharedGraph`]: in a composed session it is the document's working graph
/// ([`SlotMemory::on`]), shared with every other mechanism of the document; on its own
/// ([`SlotMemory::new`]) it is a fresh graph. Cloning copies the graph (the clone is detached).
pub struct SlotMemory {
    g: SharedGraph,
    time: u64,
    max_versions: u32,
    identity: IdentityPolicy,
}

impl Clone for SlotMemory {
    fn clone(&self) -> Self {
        SlotMemory {
            g: std::rc::Rc::new(std::cell::RefCell::new(self.g.borrow().clone())),
            time: self.time,
            max_versions: self.max_versions,
            identity: self.identity,
        }
    }
}

impl std::fmt::Debug for SlotMemory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SlotMemory")
            .field("time", &self.time)
            .field("entries", &self.entries())
            .finish()
    }
}

impl PartialEq for SlotMemory {
    fn eq(&self, o: &Self) -> bool {
        self.time == o.time && self.entries() == o.entries()
    }
}

impl SlotMemory {
    /// An empty memory in a fresh graph that holds at most `budgets.max_nodes` nodes and
    /// `budgets.max_edges` edges per node, keeping at most `max_versions` live versions per slot; a write beyond
    /// them is refused.
    pub fn new(
        budgets: StateBudgets,
        max_versions: u32,
        identity: IdentityPolicy,
        declared: versions::Declared,
    ) -> Self {
        Self::on(shared_graph(budgets), max_versions, identity, declared)
    }
    /// An empty memory in the working graph `g` (its budgets bound the memory's writes), keeping at most
    /// `max_versions` live versions per slot, constructing each key's and value's referent under `identity`, over the
    /// slot relations `declared` (interned here; a write of any other class is refused, [`SlotWriteError::Undeclared`]).
    pub fn on(
        g: SharedGraph,
        max_versions: u32,
        identity: IdentityPolicy,
        declared: versions::Declared,
    ) -> Self {
        slots::declare_relations(&mut g.borrow_mut(), &[declared]);
        SlotMemory {
            g,
            time: 0,
            max_versions,
            identity,
        }
    }
    /// The live versions each slot keeps.
    pub fn max_versions(&self) -> u32 {
        self.max_versions
    }
    /// The working graph holding the memory.
    pub fn graph(&self) -> std::cell::Ref<'_, Graph> {
        self.g.borrow()
    }
    /// Clock ticks so far (one per committed transition).
    pub fn time(&self) -> u64 {
        self.time
    }
    /// See [`SlotView::contains`].
    pub fn contains(&self, key: u32) -> Result<bool, SlotWriteError> {
        SlotView::of(&self.g.borrow()).contains(key)
    }
    /// See [`SlotView::slots`].
    pub fn slots(&self, key: u32) -> Result<Option<BTreeMap<u32, Fact>>, SlotWriteError> {
        SlotView::of(&self.g.borrow()).slots(key)
    }
    /// See [`SlotView::entries`].
    pub fn entries(&self) -> Result<Vec<(u32, BTreeMap<u32, Fact>)>, SlotWriteError> {
        SlotView::of(&self.g.borrow()).entries()
    }

    /// One transition: tick the clock, write every value token of `span` (except the subject;
    /// later tokens of a slot overwrite earlier ones) into the subject's slots, then write the
    /// subject back into each addressable value's slot `slot_of[subject]`. Tokens outside the
    /// configuration are not values.
    ///
    /// The writes are a graph-write list ([`SlotView::transition`]) applied by the shared routine
    /// ([`crate::cycle::apply_writes`]): all or nothing, so a refused transition leaves the graph, the slots,
    /// their times and the clock as they were. A slot write is a new version of the slot; at the version bound the
    /// slot's oldest version is retired (the memory holds no dependencies of its own).
    pub fn commit(
        &mut self,
        subject: u32,
        span: &[u32],
        cfg: &SlotConfig,
    ) -> Result<(), SlotWriteError> {
        let mut g = self.g.borrow_mut();
        let list = SlotView::of(&g).transition(
            subject,
            span,
            cfg,
            self.time + 1,
            (self.max_versions, &self.identity),
        )?;
        apply_writes(&mut g, None, &list)?;
        self.time += 1;
        Ok(())
    }

    /// Read weights of the values addressed by `focus` ([`SlotView::weights`]), under the memory's declared
    /// assignment limit.
    pub fn weights(&self, focus: &[u32], cfg: &SlotConfig, exclude: &[u32]) -> Vec<(u32, f64)> {
        SlotView::of(&self.g.borrow())
            .weights(focus, cfg, exclude, self.identity.max_assignments)
            .expect("unambiguous fixture address")
    }
}
