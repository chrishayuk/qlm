//! Lower checkpoint inputs once per composition. No document state.
use super::*;

use super::key::Query;

#[derive(Debug)]
pub(super) struct BooleanRead {
    pub(super) separate: Option<Query>,
    pub(super) comparison: Arc<crate::compare::Comparison>,
    pub(super) table: Arc<crate::compare::AnswerTable>,
}

#[derive(Debug)]
pub(in crate::compose) struct BoundRead {
    pub(super) vocabulary: Vocabulary,
    pub(super) lexicon: Arc<crate::quantity::QuantityLexicon>,
    pub(super) value: Query,
    pub(super) boolean: Option<BooleanRead>,
    pub(super) post_mu: f64,
    /// Frozen hash order includes historical selection settings even
    /// when the corresponding counts no longer participate in the read.
    pub(super) identity: [f64; 5],
}

impl BoundRead {
    pub(in crate::compose) fn new(
        words: Arc<Vec<String>>,
        ids: Arc<HashMap<String, u32>>,
        cfg: &NumericReadConfig,
        data: NumericData,
    ) -> Self {
        // Legacy checkpoints share the word estimator's prior with END
        // even when a graph address replaces the word counts. Bind END
        // once, before dropping any inactive estimators.
        let g = data.value_gate.params();
        let post_mu = if cfg.post_n > 0.0 {
            crate::select::Observation {
                hits: cfg.post_n,
                total: cfg.post_n,
                fitted: None,
            }
            .weight((g.a, g.b))
        } else {
            0.0
        };
        let value = match data.address {
            Some(a) => Query::declared(a),
            None => Query::lexical(data.value_gate, cfg.value_key),
        };
        let boolean = data.boolean.map(|b| BooleanRead {
            separate: (!value.has_second()).then(|| Query::lexical(b.gate, cfg.bool_key)),
            comparison: b.comparison,
            table: b.table,
        });
        Self {
            vocabulary: Vocabulary::new(words, ids, cfg, &data.lexicon),
            lexicon: data.lexicon,
            value,
            boolean,
            post_mu,
            identity: [g.a, g.b, g.s, g.min_lam, post_mu],
        }
    }
}
