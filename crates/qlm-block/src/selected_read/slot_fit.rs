//! The slot fit of an outcome: how well the outcome's own embedding agrees with what the base row expects next. It is a
//! fixed function of frozen model data (the checkpoint's input embedding `ein`) and the incoming row, with nothing
//! fitted in it: `fit(c) = ê_c · Σ_w p(w) ê_w` over the row's outcomes, `ê` the embedding row scaled to unit length
//! (a zero row stays zero). The row is the one the conditions see: after the selected read's redistribution, before its
//! contribution. So the eligible words' shifted mass is inside the expectation, the same in the fit, at inference and in
//! the report (COMPOSE-006 step 1 freezes its threshold on this row). It is a cache of the frozen model, rebuilt at load, never stored in a section.
//!
//! It is a vocabulary-row quantity: equal words share one value whatever their occurrences (the COMPOSE-identity row
//! of the lost-identity register). Its cost is one pass over the row's outcomes and the embedding's width per
//! position, plus the width per candidate.
use qlm_format::Checkpoint;

/// The array the table is built from.
pub const EMBEDDING: &str = "ein";

/// Unit embedding rows for the outcomes of a row of `width`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SlotTable {
    width: usize,
    dim: usize,
    unit: Vec<f64>,
}

/// Why no table could be built.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SlotRefusal {
    /// The checkpoint has no embedding, or one that is not a matrix.
    NoEmbedding,
    /// The embedding has fewer rows than the read has outcomes.
    TooFewRows { rows: usize, width: usize },
    /// The data is not `rows` × `dim` values.
    Shape {
        values: usize,
        rows: usize,
        dim: usize,
    },
    /// A value that is not finite.
    NotFinite,
}

impl std::fmt::Display for SlotRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoEmbedding => write!(f, "the checkpoint has no {EMBEDDING} matrix"),
            Self::TooFewRows { rows, width } => {
                write!(f, "{EMBEDDING} has {rows} rows for {width} outcomes")
            }
            Self::Shape { values, rows, dim } => {
                write!(f, "{EMBEDDING} has {values} values for {rows} × {dim}")
            }
            Self::NotFinite => write!(f, "{EMBEDDING} has a value that is not finite"),
        }
    }
}

impl SlotTable {
    /// The table of a checkpoint's input embedding, for a read of `width` outcomes.
    pub fn of(ck: &Checkpoint, width: usize) -> Result<Self, SlotRefusal> {
        let a = ck.arrays.get(EMBEDDING).ok_or(SlotRefusal::NoEmbedding)?;
        let [rows, dim] = a.shape[..] else {
            return Err(SlotRefusal::NoEmbedding);
        };
        Self::new(&a.data, rows, dim, width)
    }

    /// The table of a row-major `rows` × `dim` embedding.
    pub fn new(data: &[f64], rows: usize, dim: usize, width: usize) -> Result<Self, SlotRefusal> {
        if data.len() != rows * dim {
            return Err(SlotRefusal::Shape {
                values: data.len(),
                rows,
                dim,
            });
        }
        if rows < width {
            return Err(SlotRefusal::TooFewRows { rows, width });
        }
        if data.iter().any(|v| !v.is_finite()) {
            return Err(SlotRefusal::NotFinite);
        }
        let mut unit = Vec::with_capacity(width * dim);
        for r in data.chunks(dim).take(width) {
            let n = r.iter().map(|v| v * v).sum::<f64>().sqrt();
            unit.extend(r.iter().map(|v| if n > 0. { v / n } else { 0. }));
        }
        Ok(Self { width, dim, unit })
    }

    pub fn width(&self) -> usize {
        self.width
    }

    /// What the row expects next, in the embedding: `Σ_w p(w) ê_w`. None for a row of another width.
    pub fn expected(&self, row: &[f64]) -> Option<Vec<f64>> {
        if row.len() != self.width || self.dim == 0 {
            return None;
        }
        let mut e = vec![0.; self.dim];
        for (lp, r) in row.iter().zip(self.unit.chunks(self.dim)) {
            let p = lp.exp();
            if p > 0. {
                e.iter_mut().zip(r).for_each(|(x, y)| *x += p * y);
            }
        }
        Some(e)
    }

    /// The slot fit of outcome `id` against `expected`. None outside the table.
    pub fn fit(&self, expected: &[f64], id: usize) -> Option<f64> {
        let r = self.unit.get(id * self.dim..(id + 1) * self.dim)?;
        (expected.len() == self.dim).then(|| r.iter().zip(expected).map(|(a, b)| a * b).sum())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fit_is_the_cosine_with_the_rows_expectation() {
        // two outcomes on orthogonal axes, one between; the row expects the first
        let data = [2., 0., 0., 3., 1., 1., 9., 9.];
        let t = SlotTable::new(&data, 4, 2, 3).unwrap();
        let row =
            [0f64.ln(), 1f64.ln(), 0f64.ln()]
                .map(|v| if v.is_nan() { f64::NEG_INFINITY } else { v });
        let row = [row[1], row[0], row[2]];
        let e = t.expected(&row).unwrap();
        assert!((t.fit(&e, 0).unwrap() - 1.).abs() < 1e-15);
        assert!(t.fit(&e, 1).unwrap().abs() < 1e-15);
        assert!((t.fit(&e, 2).unwrap() - 0.5f64.sqrt()).abs() < 1e-15);
        assert_eq!(t.fit(&e, 3), None);
        assert_eq!(t.expected(&[0.; 2]), None);
    }

    #[test]
    fn a_short_or_broken_embedding_is_refused() {
        assert_eq!(
            SlotTable::new(&[1.; 4], 2, 2, 3),
            Err(SlotRefusal::TooFewRows { rows: 2, width: 3 })
        );
        assert_eq!(
            SlotTable::new(&[f64::NAN, 1.], 1, 2, 1),
            Err(SlotRefusal::NotFinite)
        );
        assert_eq!(
            SlotTable::new(&[1.; 5], 3, 2, 3),
            Err(SlotRefusal::Shape {
                values: 5,
                rows: 3,
                dim: 2
            })
        );
        // a zero row has no direction and fits nothing
        let t = SlotTable::new(&[0., 0., 1., 0.], 2, 2, 2).unwrap();
        let e = t.expected(&[0., f64::NEG_INFINITY]).unwrap();
        assert_eq!(t.fit(&e, 0), Some(0.));
    }
}
