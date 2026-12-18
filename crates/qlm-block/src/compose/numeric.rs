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
//! - After a read's answer word, the END mixture μ = (post_n + a) / (post_n + a + b) (the value
//!   gate's a, b).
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

/// The computation reads' data.
#[derive(Clone, Debug)]
pub struct NumericData {
    pub lexicon: Arc<QuantityLexicon>,
    pub value_gate: Arc<CountedGate>,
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

/// One read, in a region of its own on the document graph: the records and the Goal are written, the derivations
/// run on the graph (each operand read from a node, each result written as it is derived), and the Goal is linked
/// to every item by its probability (`candidate`). The selector's choice (the most probable derivation of the most
/// probable said value) is linked `asked` and committed with what it consumed. The region then keeps the Goal and
/// all it reaches: **the offer**. The other Results are candidates (neither committed nor rejected) until the
/// offer expires ([`super::NumericStep`]). Returns the Goal with the choice's writes ([`selection::commit`], one
/// list through [`crate::cycle::apply_writes`], recorded under the ids the region's commit gives), or None when the
/// frame says no value (nothing is kept). A refusal (the region's budget, the document's, or the declared budget
/// `max_offered`) keeps nothing.
///
/// [`selection::commit`]: crate::cycle::selection::commit
pub(super) fn offer_in_region(
    g: &mut Graph,
    state: &QuantityState,
    policy: &mut dyn ReadPolicy,
    cfg: &NumericReadConfig,
    alu: &Alu,
    bound: &[Option<NodeId>],
) -> Result<Option<(NodeId, crate::cycle::AppliedWrites)>, String> {
    let e = |e: qlm_wgraph::StateError| format!("{e:?}");
    let t = QuantityTypes::intern(g);
    let kept = g.declare_dense(NUMERIC_KEPT, 1).map_err(e)?;
    let region = g
        .open_region(question_budgets(state, &cfg.derive))
        .map_err(e)?;
    let made = (|| {
        let records = write_records_bound(state, g, &t, bound).map_err(e)?;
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
        let top = dist
            .iter()
            .fold(None::<&(String, f64)>, |b, x| match b {
                Some(b) if b.1 >= x.1 => Some(b),
                _ => Some(x),
            })
            .and_then(|(said, _)| trace::support(&d, said, &cfg.expression).first().copied());
        let Some(i) = top else {
            return Ok(None);
        };
        // Deferred commitment (Q-systems): the offer commits no Result. Every derivation stays a weighted
        // candidate of the Goal; a saying later holds the Results that explain the value it says
        // (`expresses`), and the rest expire with the offer.
        let _ = nodes[i];
        let chosen = crate::cycle::AppliedWrites::default();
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
        Ok(Some((goal, chosen)))
    })();
    match made {
        Ok(Some((goal, chosen))) => match g.commit_region(&region, &[goal]) {
            Ok(m) => Ok(m
                .get(goal)
                .map(|goal| (goal, chosen.remapped(|n| m.get(n))))),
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
