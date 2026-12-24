//! Lower checkpoint inputs once per composition. No document state.
use super::*;

/// One active value estimator. Only the checkpoint retains the inactive
/// counts for an explicit change of address. Replay shares the bound model.
#[derive(Debug)]
pub(super) enum ValueSource {
    Words(Arc<CountedGate>),
    Graph(AddressTable),
}

impl ValueSource {
    pub(super) fn address(&self) -> Option<&AddressTable> {
        match self {
            Self::Words(_) => None,
            Self::Graph(table) => Some(table),
        }
    }
}

#[derive(Debug)]
pub(super) struct BooleanRead {
    pub(super) words: Option<Arc<CountedGate>>,
    pub(super) comparison: Arc<crate::compare::Comparison>,
    pub(super) table: Arc<crate::compare::AnswerTable>,
}

#[derive(Debug)]
pub(in crate::compose) struct BoundRead {
    pub(super) vocabulary: Vocabulary,
    pub(super) lexicon: Arc<crate::quantity::QuantityLexicon>,
    pub(super) value: ValueSource,
    pub(super) boolean: Option<BooleanRead>,
    pub(super) post_mu: f64,
    /// Frozen hash order includes historical selection settings even
    /// when the corresponding counts no longer participate in the read.
    pub(super) identity: [f64; 5],
    pub(super) end: crate::compose::EndPrior,
}

impl BoundRead {
    pub(in crate::compose) fn new(
        words: Arc<Vec<String>>,
        ids: Arc<HashMap<String, u32>>,
        cfg: &NumericReadConfig,
        data: NumericData,
    ) -> Result<Self, String> {
        // Validate in the addition order of select::rate, including when a
        // caller constructs a NumericStep directly without the config loader.
        let (a, b) = data.end_prior.counts();
        if cfg.post_n < 0. || !(cfg.post_n + a + b).is_finite() {
            return Err(
                "numeric_read: END requires nonnegative post_n and a finite post_n + a + b".into(),
            );
        }
        // Keep the historical gate parameters in the fingerprint only.
        let g = data.value_gate.params();
        let post_mu = if cfg.post_n > 0.0 {
            crate::select::Observation {
                hits: cfg.post_n,
                total: cfg.post_n,
                fitted: None,
            }
            .weight(data.end_prior.counts())
        } else {
            0.0
        };
        let value = match data.address {
            Some(a) => ValueSource::Graph(a),
            None => ValueSource::Words(data.value_gate),
        };
        let boolean = data.boolean.map(|b| BooleanRead {
            words: if value.address().is_some_and(|a| a.boolean.is_some()) {
                None
            } else {
                Some(b.gate)
            },
            comparison: b.comparison,
            table: b.table,
        });
        Ok(Self {
            vocabulary: Vocabulary::new(words, ids, cfg, &data.lexicon),
            lexicon: data.lexicon,
            value,
            boolean,
            post_mu,
            end: data.end_prior,
            identity: [g.a, g.b, g.s, g.min_lam, post_mu],
        })
    }
}
