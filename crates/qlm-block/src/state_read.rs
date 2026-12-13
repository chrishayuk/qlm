//! **A state vector read from a node's dense rows** ([`StateSpec`]): a general element of any step that needs the
//! position's state, driven entirely by model data. The vector is the node's row of type `leading`, then each
//! projected group `(row[columns] - mean) · matrix`, times a scale per projected column.
//!
//! **Precision is an explicit part of the specification.** With [`StateSpec::single`], every value read from a
//! row is first rounded to single precision (a model fitted on single-precision states says so here); the
//! arithmetic after that is double precision. The flag is model data and belongs to the content id of whatever
//! holds the specification ([`StateSpec::content_into`]): it is never a default and never an approximation chosen by the
//! engine.
//!
//! Working state: none. The rows are graph data; the read is handed nothing but the node. Matrix products are
//! plain ordered sums.

use qlm_program::template::ContentHasher;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::Graph;

/// One group of the state: `(v - mean) @ matrix`, where `v` is the node's dense row of type `row` (its `columns`
/// only, when given), of width k; `matrix` is k × k, row-major.
#[derive(Clone, Debug, PartialEq)]
pub struct Projection {
    pub row: String,
    pub columns: Option<Vec<usize>>,
    pub mean: Vec<f64>,
    pub matrix: Vec<f64>,
}

/// How a state vector is read from a node (the module's text).
#[derive(Clone, Debug, PartialEq)]
pub struct StateSpec {
    pub leading: String,
    pub groups: Vec<Projection>,
    /// One per projected column.
    pub scale: Vec<f64>,
    /// Round every value read to single precision first.
    pub single: bool,
}

/// v · M for a row-major matrix of `cols` columns: per output column, the terms added in row order.
pub(crate) fn vec_mat(v: &[f64], m: &[f64], cols: usize) -> Vec<f64> {
    let mut out = vec![0.0; cols];
    for (x, row) in v.iter().zip(m.chunks_exact(cols)) {
        for (o, w) in out.iter_mut().zip(row) {
            *o += x * w;
        }
    }
    out
}

impl StateSpec {
    /// The columns the projected groups give.
    pub fn projected(&self) -> usize {
        self.groups.iter().map(|g| g.mean.len()).sum()
    }

    /// Checks the shapes: each group k means, k × k values and (when given) k columns; one scale per projected
    /// column; every value finite.
    pub fn check(&self) -> Result<(), String> {
        for g in &self.groups {
            let k = g.mean.len();
            if k == 0 || g.matrix.len() != k * k {
                return Err("state read: a projection is not k means and k × k values".into());
            }
            if g.columns.as_ref().is_some_and(|c| c.len() != k) {
                return Err("state read: a projection's columns are k".into());
            }
            if g.mean.iter().chain(&g.matrix).any(|x| !x.is_finite()) {
                return Err("state read: a projection value is not finite".into());
            }
        }
        if self.scale.len() != self.projected() || self.scale.iter().any(|x| !x.is_finite()) {
            return Err(format!(
                "state read: {} projected columns and {} finite scales",
                self.projected(),
                self.scale.len()
            ));
        }
        Ok(())
    }

    /// Everything that changes what [`StateSpec::read`] returns, into `h`.
    pub fn content_into(&self, h: &mut ContentHasher) {
        h.text(&self.leading);
        h.n(u64::from(self.single));
        h.n(self.scale.len() as u64);
        self.scale.iter().for_each(|&x| h.f64(x));
        h.n(self.groups.len() as u64);
        for g in &self.groups {
            h.text(&g.row);
            h.n(g.columns.as_ref().map_or(0, |c| c.len() as u64 + 1));
            (g.columns.iter().flatten()).for_each(|&c| h.n(c as u64));
            g.mean.iter().chain(&g.matrix).for_each(|&x| h.f64(x));
        }
    }

    /// Multiply-adds of one read, at most.
    pub fn work(&self) -> u64 {
        (self.groups.iter())
            .map(|g| (g.mean.len() * g.mean.len()) as u64)
            .sum()
    }

    /// The state vector of `node`, from its dense rows. Refused: a row the node does not carry, a column outside
    /// a row, a row of another width than its projection.
    pub fn read(&self, g: &Graph, node: NodeId) -> Result<Vec<f64>, String> {
        let round = |v: f64| if self.single { v as f32 as f64 } else { v };
        let row = |name: &str| {
            (g.types.get(name))
                .and_then(|t| g.dense(node, t))
                .ok_or_else(|| format!("the node carries no row of type '{name}'"))
        };
        let mut out: Vec<f64> = row(&self.leading)?.iter().map(|&v| round(v)).collect();
        let mut scale = self.scale.iter();
        for group in &self.groups {
            let (k, all) = (group.mean.len(), row(&group.row)?);
            let src: Vec<f64> = match &group.columns {
                None => all.to_vec(),
                Some(cols) => (cols.iter())
                    .map(|&c| all.get(c).copied())
                    .collect::<Option<_>>()
                    .ok_or_else(|| format!("a column of '{}' outside the row", group.row))?,
            };
            if src.len() != k || group.matrix.len() != k * k {
                return Err(format!(
                    "a state projection of width {k} over '{}' of width {}",
                    group.row,
                    src.len()
                ));
            }
            let centred: Vec<f64> = (src.iter().zip(&group.mean))
                .map(|(&v, m)| round(v) - m)
                .collect();
            for z in vec_mat(&centred, &group.matrix, k) {
                out.push(
                    z * scale
                        .next()
                        .ok_or("state read: fewer scales than projected columns")?,
                );
            }
        }
        Ok(out)
    }
}
