//! **The slot read as a step of the cycle.** The slot memory's learned read ([`crate::slots::ReadTables`]) under
//! the decision rules ([`SlotRules`]), as the operator of a distribution step. It keeps no state: everything it
//! reads is on the working graph.
//!
//! **What it reads.**
//! - The words: the graph's Token nodes. The current span is the words after the last end word; the context key
//!   is the last `context` words.
//! - The memory: Entity nodes and slot edges ([`SlotView`]).
//! - What was decided when earlier words were accepted, which cannot be recomputed later because the memory has
//!   changed since. Each is an edge written at that word's settlement:
//!   - `slots.read`, Token → Entity: one edge per supporting destination of the observed word,
//!     each carrying its raw address weight before class, beta and gate adjustments. This records support without choosing a referent;
//!   - on an end word's Token: `slots.last` → the Token of the most recent subject (weight: the memory's clock
//!     after this span), `slots.condition` → the Token of the condition the span set;
//!   - `slots.focus`, Token → the end word's Token: the Token's word is in the focus the span carries into the
//!     next one (one such edge per Token: a later span that carries the same Token replaces it).
//!
//! **What it writes** when a word is accepted ([`Operator::settle`]): those edges, and at an end word the
//! memory's transition ([`SlotView::transition`]). All of it is one graph-write list
//! ([`crate::cycle::GraphWrite`]), applied all or nothing by the shared routine. A slot write retains committed versions when max_versions is supplied,
//! bounded per source and class. Each observing Token pins the exact revisions on
//! every supporting path for its lifetime (currently the session). These pins
//! preserve witnesses, not the normalisation or recency clock of a past read.
//! On replacement at capacity, retire the oldest unpinned occurrence and record
//! the budget reason and settling Token on the graph. If every version is
//! required, checked_writes refuses with AllVersionsRequired before mutation.
//! The rules that choose the subject, whether a span writes and its condition are
//! compiled here over supplied token sets ([`SlotRules`]): subject resolution still uses word keys.

use super::config::SlotStageConfig;
use super::rules::SlotRules;
use crate::cycle::selection::Visit;
use crate::cycle::{GraphWrite, Operator, Output, Physical, Place, Settlement};
use crate::slots::{Pins, SlotConfig, SlotView, SlotWriteError};
use crate::state::NodeId;
use crate::state::{Graph, Mode, Provenance};
use qlm_program::capability::Id;
use qlm_program::template::ContentHasher;
use std::sync::Arc;

/// The version of what a slot step's content means. Part of its id. 5: every slot write is a version node
/// (declared version budget, read dependencies on versions, budget retirement); the overwrite is gone.
pub const SLOT_STEP_SEMANTICS: &str = "qlm-block/slot-step/5";

/// The relations of the step's edges (see the module docs).
pub const SLOT_READ: &str = "slots.read";
pub const SLOT_LAST: &str = "slots.last";
/// The memory's clock on the end Token that closed a span: the transitions committed so far, an exact integer
/// attribute (a version's revision is the clock of the transition that wrote it). Not an edge weight.
pub const SLOT_CLOCK: &str = "slots.clock";
pub const SLOT_CONDITION: &str = "slots.condition";
pub const SLOT_FOCUS: &str = "slots.focus";

/// The slot read with its data, and the content id of all of it.
#[derive(Clone, Debug)]
pub struct SlotStep {
    cfg: SlotConfig,
    tables: Arc<crate::slots::ResolvedRead>,
    rules: SlotRules,
    end: u32,
    id: Id,
}

/// What the graph holds for the position after its newest Token.
#[derive(Debug)]
struct Position {
    /// The current span: its Token nodes and their words.
    span_nodes: Vec<NodeId>,
    span: Vec<u32>,
    /// The context key's words (the last `context`), and those one word earlier.
    recent: Vec<u32>,
    before: Vec<u32>,
    /// The span's words that were read from the memory.
    used: Vec<u32>,
    /// Whether the newest word was read from the memory.
    newest_read: bool,
    /// The most recent subject (its Token and word), the memory's clock, the condition and the carried focus.
    last: Option<(NodeId, u32)>,
    time: u64,
    cond: Option<u32>,
    carry: Vec<u32>,
}

fn hash_counts<K: Ord + std::hash::Hash, V>(
    h: &mut ContentHasher,
    m: &std::collections::HashMap<K, V>,
    mut key: impl FnMut(&mut ContentHasher, &K),
    mut value: impl FnMut(&mut ContentHasher, &V),
) {
    let mut keys: Vec<&K> = m.keys().collect();
    keys.sort();
    h.n(keys.len() as u64);
    for k in keys {
        key(h, k);
        value(h, &m[k]);
    }
}

/// The memory's clock on end Token `end` ([`SLOT_CLOCK`]); an end Token with a last subject but no exact clock is
/// refused.
pub(crate) fn clock_at(g: &Graph, end: NodeId) -> Result<u64, String> {
    let malformed = || format!("slot step: end token {end} without its exact clock");
    let t = g.types.get(SLOT_CLOCK).ok_or_else(malformed)?;
    match g.attr(end, t) {
        Some(qlm_alu::Value::Int(v)) => u64::try_from(v).map_err(|_| malformed()),
        _ => Err(malformed()),
    }
}

impl SlotStep {
    /// The step of slot data `slots` under a stage's settings (which replace the data's read parameters, as the
    /// stage always did), with tables already checked.
    pub fn new(
        slots: SlotConfig,
        tables: Arc<crate::slots::ResolvedRead>,
        stage: &SlotStageConfig,
        end: u32,
    ) -> Result<Self, String> {
        let cfg = SlotConfig {
            recency: stage.recency,
            rho: stage.rho,
            carry: stage.carry,
            consume: stage.consume,
            ..slots
        };
        cfg.check()?;
        if end as usize >= cfg.slot_of.len() {
            return Err(format!("end token {end} outside the vocabulary"));
        }
        let mut h = ContentHasher::new(SLOT_STEP_SEMANTICS);
        h.n(u64::from(end));
        h.n(cfg.slot_of.len() as u64);
        cfg.slot_of.iter().for_each(|&c| h.n(u64::from(c)));
        cfg.value.iter().for_each(|&b| h.n(u64::from(b)));
        cfg.addressable.iter().for_each(|&b| h.n(u64::from(b)));
        h.f64(cfg.recency);
        h.f64(cfg.rho);
        h.n(u64::from(cfg.carry));
        h.n(u64::from(cfg.consume));
        let t = &tables.0;
        h.n(t.context as u64);
        h.n(t.n_classes as u64);
        for x in [t.a, t.b, t.post_k, t.beta] {
            h.f64(x);
        }
        let key = |h: &mut ContentHasher, k: &Vec<i64>| k.iter().for_each(|&x| h.n(x as u64));
        let counts = |h: &mut ContentHasher, c: &std::collections::BTreeMap<u32, f64>| {
            h.n(c.len() as u64);
            for (&k, &v) in c {
                h.n(u64::from(k));
                h.f64(v);
            }
        };
        // Preserve the three original ordered hash streams without
        // retaining three independently keyed maps in the model.
        for column in 0..3 {
            let entries = || {
                tables
                    .rows()
                    .filter_map(|(k, w, source)| source.column(column, w).map(|v| (k, v)))
            };
            h.n(entries().count() as u64);
            for (k, v) in entries() {
                for &x in k {
                    h.n(x as u64);
                }
                h.f64(v);
            }
        }
        hash_counts(
            &mut h,
            &t.classes,
            |h, (k, c)| {
                key(h, k);
                h.n(c.map_or(0, |c| u64::from(c) + 1));
            },
            counts,
        );
        hash_counts(&mut h, &t.post, key, counts);
        let r = &stage.rules;
        if r.max_versions == 0 {
            return Err(super::config::NONPOSITIVE_MAX_VERSIONS.into());
        }
        h.n(u64::from(r.max_versions));
        r.identity.check().map_err(|e| e.to_string())?;
        for w in [
            r.identity.lexical,
            r.identity.introduced,
            r.identity.introduced_beside,
        ] {
            h.f64(w);
        }
        h.n(r.identity.max_candidates as u64);
        h.n(r.identity.max_assignments as u64);
        h.n(u64::from(r.topic));
        h.n(r.pronouns.len() as u64);
        r.pronouns.iter().for_each(|&p| h.n(u64::from(p)));
        for o in [r.label, r.question] {
            h.n(o.map_or(0, |x| u64::from(x) + 1));
        }
        Ok(SlotStep {
            id: h.finish(),
            cfg,
            tables,
            rules: SlotRules::new(stage.rules.clone()),
            end,
        })
    }

    /// The live versions each slot keeps (the stage's declared budget).
    pub fn max_versions(&self) -> u32 {
        self.rules.cfg.max_versions
    }

    /// How the stage constructs a mention's referent (its declared policy).
    pub fn identity(&self) -> crate::cycle::construct::IdentityPolicy {
        self.rules.cfg.identity
    }

    /// The slot relations this step declares on its document graph.
    pub fn declared(&self) -> crate::slots::Declared {
        self.cfg.declared()
    }
    pub fn config(&self) -> &SlotConfig {
        &self.cfg
    }

    fn word(g: &Graph, n: NodeId) -> Result<u32, String> {
        (g.token(n).and_then(|t| u32::try_from(t).ok()))
            .ok_or_else(|| "slot step: a Token node without a word".to_string())
    }

    /// The Token an edge of `relation` out of `from` leads to, with its word and the edge's weight.
    fn out(g: &Graph, from: NodeId, relation: &str) -> Result<Option<(NodeId, u32, f64)>, String> {
        let Some(r) = g.types.get(relation) else {
            return Ok(None);
        };
        match g.outgoing(from).as_slice().iter().find(|e| e.rel == r) {
            Some(e) => Ok(Some((e.dst, Self::word(g, e.dst)?, e.weight))),
            None => Ok(None),
        }
    }

    fn position(&self, g: &Graph) -> Result<Position, String> {
        let nodes = g
            .token_sequence()
            .map_err(crate::slots::SlotWriteError::Sequence)?;
        let context = self.tables.0.context;
        let tail = |upto: usize| -> Result<Vec<u32>, String> {
            (nodes[upto.saturating_sub(context)..upto].iter())
                .map(|&n| Self::word(g, n))
                .collect()
        };
        // the span: back from the newest Token to the last end word
        let mut start = nodes.len();
        while start > 0 && Self::word(g, nodes[start - 1])? != self.end {
            start -= 1;
        }
        let span_nodes = nodes[start..].to_vec();
        let span = (span_nodes.iter().map(|&n| Self::word(g, n))).collect::<Result<Vec<_>, _>>()?;
        let read = g.types.get(SLOT_READ);
        let was_read =
            |n: NodeId| read.is_some_and(|r| g.outgoing(n).as_slice().iter().any(|e| e.rel == r));
        let used = (span_nodes.iter().zip(&span))
            .filter(|(&n, _)| was_read(n))
            .map(|(_, &w)| w)
            .collect();
        let (mut last, mut time, mut cond, mut carry) = (None, 0, None, Vec::new());
        if let Some(&end) = start.checked_sub(1).and_then(|i| nodes.get(i)) {
            if let Some((n, w, _)) = Self::out(g, end, SLOT_LAST)? {
                last = Some((n, w));
                time = clock_at(g, end)?;
            }
            cond = Self::out(g, end, SLOT_CONDITION)?.map(|(_, w, _)| w);
            if let Some(r) = g.types.get(SLOT_FOCUS) {
                for n in g.incoming(end, r) {
                    carry.push(Self::word(g, n)?);
                }
            }
        }
        Ok(Position {
            recent: tail(nodes.len())?,
            before: tail(nodes.len().saturating_sub(1))?,
            newest_read: nodes.last().is_some_and(|&n| was_read(n)),
            span_nodes,
            span,
            used,
            last,
            time,
            cond,
            carry,
        })
    }

    /// The current span's focus under the rules, on `g`.
    pub fn focus(&self, g: &Graph) -> Result<Vec<u32>, String> {
        Ok(self.span_focus(&SlotView::of(g), &self.position(g)?))
    }

    /// The span's focus under the rules.
    fn span_focus(&self, view: &SlotView<'_>, at: &Position) -> Vec<u32> {
        let last = at.last.map(|l| l.1);
        (self.rules).focus(&at.span, &self.cfg, |w| view.has_source(w), last)
    }

    /// Address once per phase. Settlement uses the same scope for offers
    /// and their directed dependencies, including carried and consumed words.
    fn read_scope<'a>(
        &self,
        view: &SlotView<'_>,
        at: &'a Position,
    ) -> (std::borrow::Cow<'a, [u32]>, &'a [u32]) {
        let focus = self.span_focus(view, at);
        let focus = if focus.is_empty() {
            std::borrow::Cow::Borrowed(at.carry.as_slice())
        } else {
            std::borrow::Cow::Owned(focus)
        };
        let exclude: &[u32] = if self.cfg.consume { &at.used } else { &[] };
        (focus, exclude)
    }

    /// The read applied to `lp` on `g` (the mixture with the memory's values at the context key and condition,
    /// then the continuation after a value read).
    pub fn read(&self, g: &Graph, lp: &[f64]) -> Result<Vec<f64>, String> {
        self.read_recorded(g, lp, |_, _| {})
    }
    pub(crate) fn read_recorded(
        &self,
        g: &Graph,
        lp: &[f64],
        record: impl FnMut(&str, &crate::cycle::selection::ReadProposal),
    ) -> Result<Vec<f64>, String> {
        self.measured_read(g, lp, &mut |_, _| Ok(()), record)
    }
    fn measured_read(
        &self,
        g: &Graph,
        lp: &[f64],
        charge: &mut Visit<'_>,
        mut record: impl FnMut(&str, &crate::cycle::selection::ReadProposal),
    ) -> Result<Vec<f64>, String> {
        let at = self.position(g)?;
        let view = SlotView::of(g);
        let (focus, exclude) = self.read_scope(&view, &at);
        let wt = crate::slots::project(view.offers(
            &focus,
            &self.cfg,
            exclude,
            self.rules.cfg.identity.max_assignments,
            charge,
        )?);
        let t = &self.tables.0;
        let apply = |lp: &[f64], p: &crate::cycle::selection::ReadProposal| {
            crate::slots::ReadTables::SELECTION
                .apply(lp, Some(p))
                .map_err(|e| e.to_string())
        };
        let mut out = lp.to_vec();
        let key = t.key(&at.recent);
        let weight = self.tables.weight(&key);
        if let Some(p) = t
            .proposal(lp, &wt, &self.cfg.slot_of, &key, at.cond, weight)
            .map_err(|e| e.to_string())?
        {
            record("read", &p);
            out = apply(lp, &p)?;
        }
        if at.newest_read {
            if let Some(p) = t
                .post_proposal(&out, &t.key(&at.before))
                .map_err(|e| e.to_string())?
            {
                record("post", &p);
                out = apply(&out, &p)?;
            }
        }
        Ok(out)
    }

    /// The graph writes of accepting `word` on `g` (see the module docs).
    pub fn writes(&self, g: &Graph, word: u32) -> Result<Vec<GraphWrite>, String> {
        self.checked_writes(g, word).map_err(|e| e.to_string())
    }

    /// Typed settlement planning. The cycle currently renders errors as strings.
    pub fn checked_writes(&self, g: &Graph, word: u32) -> Result<Vec<GraphWrite>, SlotWriteError> {
        self.plan_charged(g, word, &mut |_, _| Ok(()))
    }
    fn plan_charged(
        &self,
        g: &Graph,
        word: u32,
        charge: &mut Visit<'_>,
    ) -> Result<Vec<GraphWrite>, SlotWriteError> {
        if word as usize >= self.cfg.slot_of.len() {
            return Err(format!("token {word} outside the vocabulary").into());
        }
        let view = SlotView::of(g);
        let at = self.position(g)?;
        let edge = |from, relation: &str, to, weight| GraphWrite::Edge {
            from,
            relation: relation.into(),
            to,
            weight,
        };
        let identity = &self.rules.cfg.identity;
        // The read's own list: the Token's identity set, its read edges and their support. Its new nodes (an
        // Entity a mention introduces, support nodes) are scoped to it, the transition's to its own (joined below).
        let mut read = Vec::new();
        if !crate::cycle::construct::labelled(g, word).is_empty() {
            // a mention of a word with Entities gets its identity set when its Token is written (C3, S2b)
            let prov = Provenance {
                mode: Mode::Observed,
                by: None,
                op: crate::slots::TRANSITION.into(),
            };
            crate::slots::referents::Referents::new(g, identity).of(
                &mut read,
                word,
                Some(Place::Token),
                &prov,
            )?;
        }
        let (focus, exclude) = self.read_scope(&view, &at);
        let scope = view.read_scope(&focus, exclude, identity.max_assignments, charge)?;
        let mut pins = Pins::default();
        // Number support nodes after any identities already planned.
        let start = read.len();
        let mut support = Ok(());
        let per = view.assignment_offers(
            &scope,
            &self.cfg,
            Some(word),
            charge,
            |a, offers, mut own| {
                if scope.marginalises() && support.is_ok() {
                    support = offers.iter().filter(|o| o.word == word).try_for_each(|o| {
                        let used = own.take_destination(o.node)?;
                        support_writes(&mut read, word, o.node, o.weight, a, &used);
                        Ok::<_, SlotWriteError>(())
                    });
                }
                pins.0.extend(own.0);
            },
        )?;
        support?;
        let support_len = read.len() - start;
        for offer in crate::slots::marginal(&scope, per)
            .into_iter()
            .filter(|o| o.word == word)
        {
            read.push(edge(
                Place::Token,
                SLOT_READ,
                Place::Node(offer.node),
                offer.weight,
            ));
        }
        if scope.marginalises() {
            // The marginal links contain no new nodes. Keep their
            // original position before the assignment witnesses.
            read[start..].rotate_left(support_len);
        } else {
            read.extend(pins.writes(Place::Token));
        }
        let mut list = Vec::new();
        if word != self.end {
            return Ok(read);
        }
        // the span ends: its transition, then what the next span reads of it
        let last = at.last.map(|l| l.1);
        let write = self.rules.writes(&at.span);
        let subject = match write {
            true => self.rules.subject(&at.span, &self.cfg, last),
            false => None,
        };
        // the Token a decided word stands on: in the span, or the last subject's
        let token_of = |w: u32| -> Result<NodeId, String> {
            (at.span
                .iter()
                .position(|&x| x == w)
                .map(|j| at.span_nodes[j]))
            .or(at.last.filter(|l| l.1 == w).map(|l| l.0))
            .ok_or_else(|| format!("slot step: no Token holds the decided word {w}"))
        };
        let mut time = at.time;
        let mut newest = at.last.map(|l| l.0);
        if let Some(s) = subject {
            time += 1;
            let mentions = crate::slots::Mentions {
                span: &at.span_nodes,
                subject: token_of(s)?,
            };
            list.extend(view.plan_transition(
                s,
                &at.span,
                &self.cfg,
                time,
                (self.rules.cfg.max_versions, &pins, &self.rules.cfg.identity),
                Some((Place::Token, &mentions)),
                charge,
            )?);
            newest = Some(mentions.subject);
        }
        if let Some(n) = newest {
            list.push(edge(Place::Token, SLOT_LAST, Place::Node(n), 1.0));
            list.push(GraphWrite::Attr {
                at: Place::Token,
                name: SLOT_CLOCK.into(),
                value: qlm_alu::Value::int(time),
            });
        }
        if let Some(c) = self.rules.condition(&at.span) {
            list.push(edge(
                Place::Token,
                SLOT_CONDITION,
                Place::Node(token_of(c)?),
                1.0,
            ));
        }
        if self.cfg.carry {
            let mut carried: Vec<u32> = self.span_focus(&view, &at);
            carried.sort_unstable();
            carried.dedup();
            for w in carried {
                // a carried word's focus moves to this span's end: its earlier focus edge is removed first
                let from = Place::Node(token_of(w)?);
                list.push(GraphWrite::RemoveEdges {
                    from: from.clone(),
                    relation: SLOT_FOCUS.into(),
                });
                list.push(edge(from, SLOT_FOCUS, Place::Token, 1.0));
            }
        }
        Ok(crate::cycle::join_scoped([
            read.as_slice(),
            list.as_slice(),
        ])?)
    }
}

/// One support node of a read that marginalises ([`crate::slots::support`]): for value node `value` (word `word`),
/// supported by assignment `a` at its own offer `offer` through the versions `pins`, planned into `list`.
fn support_writes(
    list: &mut Vec<GraphWrite>,
    word: u32,
    value: NodeId,
    offer: f64,
    a: &crate::slots::support::Assignment,
    pins: &Pins,
) {
    use crate::cycle::selection::names::DERIVED_FROM;
    use crate::slots::{SLOT_SUPPORT, SUPPORT_VALUE, SUPPORT_VIA};
    let s = Place::New(crate::slots::versions::nodes_added(list));
    let edge = |from: &Place, relation: &str, to: Place, weight| GraphWrite::Edge {
        from: from.clone(),
        relation: relation.into(),
        to,
        weight,
    };
    list.push(GraphWrite::Node {
        kind: crate::state::NodeKind::Support,
        provenance: Provenance {
            mode: Mode::Statistical,
            by: None,
            op: SLOT_READ.into(),
        },
    });
    list.push(GraphWrite::Attr {
        at: s.clone(),
        name: SLOT_SUPPORT.into(),
        value: qlm_alu::Value::int(word),
    });
    list.push(edge(&s, SUPPORT_VALUE, Place::Node(value), offer));
    // the i-th via edge and the i-th mention dependency name one identity edge (a reader of the support pairs them)
    for &(_, e, share) in &a.via {
        list.push(edge(&s, SUPPORT_VIA, Place::Node(e), share));
    }
    for &(m, _, _) in &a.via {
        list.push(edge(&s, DERIVED_FROM, Place::Node(m), 1.0));
    }
    list.extend(pins.writes(s.clone()));
    list.push(edge(&Place::Token, DERIVED_FROM, s, 1.0));
}

impl Operator for SlotStep {
    fn content(&self) -> Id {
        self.id
    }

    fn apply(
        &self,
        g: &Graph,
        _position: NodeId,
        _newest: NodeId,
        row: &[f64],
    ) -> Result<Output, String> {
        self.apply_metered(g, _position, _newest, row, &mut |_, _| Ok(()))
    }
    fn apply_metered(
        &self,
        g: &Graph,
        _position: NodeId,
        _newest: NodeId,
        row: &[f64],
        charge: &mut Visit<'_>,
    ) -> Result<Output, String> {
        if row.len() != self.cfg.slot_of.len() {
            return Err(format!(
                "slot step: a row of {} for a vocabulary of {}",
                row.len(),
                self.cfg.slot_of.len()
            ));
        }
        let bound = self.physical(g);
        Ok(Output {
            row: self.measured_read(g, row, charge, |_, _| {})?,
            // Base reservation. The visitor debits nested reads before use.
            work: self.work(),
            counted: bound,
        })
    }

    /// Per word of the vocabulary: the mixture, the continuation and their normalisations.
    fn work(&self) -> u64 {
        4 * self.cfg.slot_of.len() as u64
    }

    /// At most every Token node (the span back to the last end word) and every Entity; the weights, the
    /// mixture and the output row held.
    fn physical(&self, g: &Graph) -> Physical {
        let entities = g.entity_count() as u64;
        let width = self.cfg.slot_of.len() as u64;
        Physical {
            nodes_read: g.token_nodes().len() as u64 + entities,
            held: 3 * width,
        }
    }

    fn settle(
        &self,
        g: &Graph,
        _position: NodeId,
        word: u32,
    ) -> Result<Option<Settlement>, String> {
        self.settle_metered(g, _position, word, &mut |_, _| Ok(()))
    }
    fn settle_metered(
        &self,
        g: &Graph,
        _position: NodeId,
        word: u32,
        charge: &mut Visit<'_>,
    ) -> Result<Option<Settlement>, String> {
        let writes = self.plan_charged(g, word, charge)?;
        Ok((!writes.is_empty()).then_some(Settlement {
            rows: Vec::new(),
            writes,
        }))
    }

    /// Up to one full offer row of supporting edges, and on an end word its last-subject and condition edges; a Token carried as focus holds
    /// one focus edge.
    fn token_room(&self) -> (usize, usize) {
        // Each supporting path can pin both the first and second occurrence; the Token's own identity set; a read
        // that marginalises depends on one support node per assignment.
        let factor = 3;
        let identity = &self.rules.cfg.identity;
        let support = match identity.max_assignments {
            1 => 0,
            n => n.saturating_mul(identity.max_candidates),
        };
        (
            0,
            self.cfg
                .slot_of
                .len()
                .saturating_mul(factor)
                .saturating_add(3)
                .saturating_add(identity.max_candidates)
                .saturating_add(support),
        )
    }
}
