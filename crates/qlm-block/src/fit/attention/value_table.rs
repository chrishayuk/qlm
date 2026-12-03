//! The value table of [`AttnStep`]: values separate from the addressing embedding (see the
//! parent module's "Values separate from keys").

use super::AttnStep;

impl AttnStep {
    /// Sets a value table VAL (rows x dv, row-major, the same token rows as EMB, dv >= 1, every
    /// entry finite): the read becomes Σ α VAL[k] (n x dv) and `grad` takes g as n x dv with
    /// a = g · VAL[k]. Addressing (EQ, the scores) and `states` are unchanged.
    pub fn with_values(mut self, vals: Vec<f64>, dv: usize) -> Result<Self, String> {
        if dv == 0 || vals.len() != self.rows * dv {
            return Err(format!(
                "the value table must be rows x dv with dv >= 1: {} rows (as EMB), got {} entries for dv {dv}",
                self.rows,
                vals.len()
            ));
        }
        if let Some(i) = vals.iter().position(|x| !x.is_finite()) {
            return Err(format!(
                "the value table has a non-finite entry at row {}, column {}",
                i / dv,
                i % dv
            ));
        }
        self.vals_differ = dv != self.d
            || vals
                .iter()
                .zip(&self.emb)
                .any(|(a, b)| a.to_bits() != b.to_bits());
        self.vals = Some(vals);
        self.dv = dv;
        Ok(self)
    }

    /// Width of the read and of `grad`'s g: dv with a value table, else d.
    pub fn dv(&self) -> usize {
        self.dv
    }

    /// Whether a value table is set ([`AttnStep::with_values`]).
    pub fn has_values(&self) -> bool {
        self.vals.is_some()
    }

    /// Whether a value table that differs from EMB is set (then `loss` and `loss_grad` refuse).
    pub fn values_differ(&self) -> bool {
        self.vals_differ
    }

    /// The value table: VAL (rows x dv) when set, else EMB (rows x d).
    pub(super) fn val_table(&self) -> &[f64] {
        self.vals.as_deref().unwrap_or(&self.emb)
    }
}
