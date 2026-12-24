//! **The computation reads above the open vocabulary**: the value read (computed quantities
//! said through the language interface) and the Boolean read (an answer table on a comparison's
//! status): their configuration, data and policy, and the read itself, which runs in a region of the document's
//! working graph and leaves its offer there ([`offer_in_region`]). The step that mixes the reads into the
//! distribution and carries their state on the graph is [`super::NumericStep`].
//!
//! At a word start (configured data throughout):
//! - **Boolean read:** λb = a [`CountedGate`] on the key (last two words, first word of the
//!   latest question); where λb ≥ `min_lam`, the [`Comparison`] status of the latest question's
//!   words against the stack's slot memory selects P(answer | status) from the
//!   [`AnswerTable`].
//! - **Value read:** λ = a [`CountedGate`] on the key (last two words, first two words of the
//!   latest question); where λ ≥ `min_lam`, the current question frame ([`crate::quantity::frame`]) is split
//!   into tokens ([`NumeralTokens`]), read as a [`QuantityState`], its derivations enumerated
//!   and executed by the ALU and scored by a pluggable [`ReadPolicy`], and the said values'
//!   distribution ([`Expression`]) is mixed in.
//! - After a read's answer word, the END mixture μ = (post_n + a) / (post_n + a + b) with the explicit
//!   termination prior, when post_n is positive.
//!
//! Reference: `q-lm-arch/v6/numread.py` (`_NS`, `qtype`, `frame`, `NumReadBackend.lam`,
//! `lam_bool`) and `v6/boolread.py` (`status`, `question_ids`).

use super::question::QuestionSpan;
use super::trace;
use crate::compare::{AnswerTable, Comparison};
use crate::counted_gate::CountedGate;
use crate::cycle::DerivationPolicy;
use crate::quantity::graph::{
    answer_values, derive_on_graph, write_records_bound, QuantityOp, QuantityTypes,
};
use crate::quantity::scorer::TemplateScorer;
use crate::quantity::{DeriveConfig, Expression, NumeralTokens, QuantityLexicon, QuantityState};
use qlm_alu::Alu;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Graph, NodeKind, StateBudgets};
use std::sync::Arc;

/// One score decomposition per item and one vector per source sentence (None for the question).
#[derive(Debug, Default, Clone, PartialEq)]
pub struct ReadTerms {
    pub items: Vec<crate::quantity::scorer::Evidence>,
    pub vectors: std::collections::BTreeMap<Option<usize>, Vec<f64>>,
}

/// A derivation policy as a session holds one (the learned selector; pluggable): it scores derivations
/// ([`DerivationPolicy`], the one driver's after-execution hook), can be restored to its state at construction, and is
/// told each frame's text (its words joined by single spaces) before its derivations are scored.
pub trait ReadPolicy: DerivationPolicy {
    /// The policy in its state at construction, before any read: what a reconstruction (and the roll-back of a
    /// failed request) starts from. Every policy gives it: a session is always reconstructible from its log.
    fn initial(&self) -> Box<dyn ReadPolicy>;
    fn begin(&mut self, text: &str) -> Result<(), String>;
    /// The evidence of every item of a state, as this policy scores them (S2.2e-2, req 40), from the first item;
    /// None: the policy gives no terms (a caller's policy). Called on a fresh policy ([`ReadPolicy::initial`]), never on
    /// the session's own.
    fn evidence(
        &mut self,
        _state: &QuantityState,
        _items: &[crate::quantity::Derivation],
    ) -> Option<Result<ReadTerms, crate::cycle::PolicyError>> {
        None
    }
}

/// The engine's own scorer reads the frame's records, not its text.
impl ReadPolicy for TemplateScorer {
    /// A new scorer on the same data: the state it was constructed in.
    fn initial(&self) -> Box<dyn ReadPolicy> {
        Box::new(TemplateScorer::new(self.data()))
    }
    fn begin(&mut self, _text: &str) -> Result<(), String> {
        Ok(())
    }
    fn evidence(
        &mut self,
        state: &QuantityState,
        items: &[crate::quantity::Derivation],
    ) -> Option<Result<ReadTerms, crate::cycle::PolicyError>> {
        Some(
            TemplateScorer::evidence(self, state, items).map(|items| ReadTerms {
                items,
                vectors: self.take_vectors(),
            }),
        )
    }
}

/// How a gate key is formed: the last two words, then the first `question_words` words of the
/// latest question (no question: that many "no word" components; an empty question type: the
/// same if `empty_as_none`, else nothing, i.e. padding).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuestionKey {
    pub question_words: usize,
    pub empty_as_none: bool,
}

/// The computation reads' settings (no tables: those are [`NumericData`]).
#[derive(Clone, Debug)]
pub struct NumericReadConfig {
    pub derive: DeriveConfig,
    /// ALU limits (bits of a result, of intermediate work).
    pub result_bits: u64,
    pub work_bits: u64,
    /// Which values are said.
    pub expression: Expression,
    /// A read applies where its gate's λ ≥ min_lam.
    pub min_lam: f64,
    /// Answer lines seen ending right after the answer (0: no END mixture).
    pub post_n: f64,
    /// The sign word of a negative value.
    pub sign: String,
    pub tokens: NumeralTokens,
    pub question: QuestionSpan,
    pub value_key: QuestionKey,
    pub bool_key: QuestionKey,
    /// The word the end token stands for in the word stream (it is not part of a frame).
    pub end_word: String,
    /// The most nodes a document may keep for the read's offers (each read's Goal, records and Results). None:
    /// the bound of one read per pushed id over the widest frame. A read past a declared budget is refused by name.
    pub max_offered: Option<usize>,
}

/// The Boolean read's data.
#[derive(Clone, Debug)]
pub struct BooleanData {
    pub gate: Arc<CountedGate>,
    pub comparison: Arc<Comparison>,
    pub table: Arc<AnswerTable>,
}

/// Beta prior for the END observation. Version 1 checkpoint conversion
/// copies the value gate's prior once. Future edits are independent.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EndPrior(f64, f64);

impl EndPrior {
    pub fn new(a: f64, b: f64) -> Result<Self, String> {
        if a >= 0. && b >= 0. && a + b > 0. && (a + b).is_finite() {
            Ok(Self(a, b))
        } else {
            Err("END needs finite nonnegative prior counts with finite positive sum".into())
        }
    }

    /// Check the denominator in the same addition order as select::rate.
    /// The post count and prior can each be valid while their sum overflows.
    pub(crate) fn check_total(self, post_n: f64) -> Result<(), String> {
        let (a, b) = self.counts();
        if post_n < 0. || !(post_n + a + b).is_finite() {
            return Err(
                "numeric_read: END requires nonnegative post_n and a finite post_n + a + b".into(),
            );
        }
        Ok(())
    }

    pub fn counts(self) -> (f64, f64) {
        (self.0, self.1)
    }
}

/// The computation reads' data.
#[derive(Clone, Debug)]
pub struct NumericData {
    pub lexicon: Arc<QuantityLexicon>,
    pub value_gate: Arc<CountedGate>,
    pub end_prior: EndPrior,
    pub boolean: Option<BooleanData>,
    /// The minimal native E3 selection (opt-in model data): the reads' weights keyed by graph features
    /// ([`super::AddressTable`]) in place of the word-keyed gates. None: today's gates.
    pub address: Option<super::AddressTable>,
}

pub(super) fn gate_key<'w>(
    words: &'w [String],
    span: &QuestionSpan,
    k: QuestionKey,
) -> Vec<Option<&'w str>> {
    let n = words.len();
    let mut key = vec![
        (n > 1).then(|| words[n - 2].as_str()),
        words.last().map(|w| w.as_str()),
    ];
    match span.qtype(words, k.question_words) {
        None => key.extend(std::iter::repeat_n(None, k.question_words)),
        Some(q) if q.is_empty() && k.empty_as_none => {
            key.extend(std::iter::repeat_n(None, k.question_words))
        }
        Some(q) => key.extend(q.iter().map(|w| Some(w.as_str()))),
    }
    key
}

/// Dense type of a read's Goal: the nodes the read kept on the document graph (one value).
pub const NUMERIC_KEPT: &str = "numeric.kept";

/// The items of one read over `n` records, at most: the derivation bound of `cfg`.
fn items_bound(n: usize, cfg: &DeriveConfig) -> usize {
    let ops = cfg.ops.len() + cfg.capabilities.len();
    // Level 1: ordered pairs × operations; each later level: beam items × records × operations × 2 orders.
    n.saturating_add(n.saturating_mul(n).saturating_mul(ops))
        .saturating_add(
            (cfg.depth.saturating_sub(1))
                .saturating_mul(cfg.beam)
                .saturating_mul(n)
                .saturating_mul(ops)
                .saturating_mul(2),
        )
}

/// The nodes one read keeps on the document graph, at most, for a frame of at most `records` records: its Goal
/// and every item (the records, and each derived Result: the offer stays on the graph until its expression ends,
/// and an expired Result stays as a node).
pub fn kept_per_read(cfg: &DeriveConfig, records: usize) -> usize {
    items_bound(records, cfg).saturating_add(1)
}

/// The budgets of one read's region: the derivation bound of `cfg` over the read's records (every item a node; the
/// goal links to every item), the records as Quantity nodes, and the Goal node.
fn question_budgets(state: &QuantityState, cfg: &DeriveConfig) -> StateBudgets {
    let items = items_bound(state.records.len(), cfg);
    StateBudgets {
        max_nodes: items.saturating_add(1),
        max_edges: items.saturating_add(2),
        max_dense_values: 1,
    }
}

/// The nodes the document's reads have kept so far (read from their Goals).
pub fn offered_nodes(g: &Graph) -> usize {
    let Some(t) = g.types.get(NUMERIC_KEPT) else {
        return 0;
    };
    (g.dense_nodes(t).iter())
        .filter_map(|&n| g.dense(n, t).and_then(|r| r.first().copied()))
        .map(|x| x as usize)
        .sum()
}

/// Keep the weighted candidates and the identity revisions this offer used
/// together in one region. The offer depends on each mention that selected a
/// Result. A separate use of the same arithmetic has its own dependencies.
/// Refusal or an empty offer discards the whole region.
pub(super) fn offer_in_region(
    g: &mut Graph,
    frame: &super::numeric_step::FrameState,
    policy: &mut dyn ReadPolicy,
    cfg: &NumericReadConfig,
    alu: &Alu,
) -> Result<Option<NodeId>, String> {
    use crate::cycle::{apply_writes, GraphWrite, Place};
    let state = &frame.state;
    let e = |e: qlm_wgraph::StateError| format!("{e:?}");
    let t = QuantityTypes::intern(g);
    let kept = g.declare_dense(NUMERIC_KEPT, 1).map_err(e)?;
    let mut budget = question_budgets(state, &cfg.derive);
    let uses = frame.resolved_uses().count();
    budget.max_edges = budget
        .max_edges
        .saturating_add(uses.saturating_mul(1 + crate::cycle::identity::PINS_PER_DEPENDENCY));
    let region = g.open_region(budget).map_err(e)?;
    let made = (|| {
        let records = write_records_bound(state, g, &t, &frame.nodes).map_err(|x| x.to_string())?;
        let prov = QuantityOp::Question.observed();
        let goal = g.add_node(NodeKind::Goal, prov).map_err(e)?;
        let (d, nodes) = derive_on_graph(
            state,
            policy as &mut dyn DerivationPolicy,
            &cfg.derive,
            alu,
            g,
            &t,
            &records,
            goal,
        )?;
        let dist = cfg.expression.distribution(&answer_values(g, goal, &t));
        // Deferred commitment (Q-systems): the offer commits no Result and asks for none. Every derivation stays
        // a weighted candidate of the Goal; a saying later holds the Results that explain the value it says
        // (`expresses`, see `numeric_step::settle`), and the rest expire with the offer. An offer is made only
        // when the most probable value has a supporting derivation (the first maximum, as before).
        let top = dist.iter().fold(None::<&(String, f64)>, |b, x| match b {
            Some(b) if b.1 >= x.1 => Some(b),
            _ => Some(x),
        });
        if !top.is_some_and(|(said, _)| !trace::support(&d, said, &cfg.expression).is_empty()) {
            return Ok(None);
        }
        let dependencies: Vec<_> = frame
            .resolved_uses()
            .map(|mention| GraphWrite::Edge {
                from: Place::Node(goal),
                relation: crate::cycle::selection::names::DERIVED_FROM.into(),
                to: Place::Node(mention),
                weight: 1.0,
            })
            .collect();
        apply_writes(g, None, &dependencies).map_err(|x| x.to_string())?;
        // every record is an item: the items' nodes and the Goal
        let count = nodes.len() + 1;
        if let Some(max) = cfg.max_offered {
            if offered_nodes(g) + count > max {
                return Err(format!(
                    "numeric read refused: the checkpoint's budget of {max} offered nodes is spent"
                ));
            }
        }
        g.set_dense(goal, kept, &[count as f64]).map_err(e)?;
        Ok(Some(goal))
    })();
    match made {
        Ok(Some(goal)) => match g.commit_region(&region, &[goal]) {
            Ok(m) => Ok(m.get(goal)),
            Err(x) => {
                // a refused commit leaves the region open: release it, then report the refusal
                g.discard_region(&region).map_err(e)?;
                Err(format!("numeric read refused: {x:?}"))
            }
        },
        Ok(None) => g.discard_region(&region).map(|_| None).map_err(e),
        Err(x) => {
            g.discard_region(&region).map_err(e)?;
            Err(x)
        }
    }
}
