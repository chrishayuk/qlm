//! COMPOSE-005 experimental conditions. Fit and inference use the same pre-token state.
use super::{Contribution, Evidence, Graph, ReadError, SelectedRead};

pub const STRENGTHS: [f64; 4] = [0., 0.5, 1., 2.];

impl SelectedRead {
    /// Seven observable predicates. The most probable eligible word breaks ties by lower ID.
    pub fn condition(
        &self,
        g: &Graph,
        base: &[f64],
        found: &[(u32, f64)],
    ) -> Result<usize, ReadError> {
        if base.len() != self.width
            || g.token_nodes().len() > self.max_tokens
            || found
                .iter()
                .any(|&(i, w)| i as usize >= base.len() || !w.is_finite() || w <= 0.)
        {
            return Err("invalid conditional read".into());
        }
        if found.windows(2).any(|v| v[0].0 >= v[1].0) || base.iter().any(|v| v.is_nan()) {
            return Err("invalid conditional candidates".into());
        }
        // Found is ordered by vocabulary ID, preserving the shared lower-index tie rule.
        let scores: Vec<_> = found.iter().map(|e| base[e.0 as usize]).collect();
        let order = crate::address::top_k(&scores, 1, |_, _| true);
        let Some(&index) = order.first() else {
            return Ok(0);
        };
        let (id, w) = found[index];
        let best = base.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mass = found.iter().map(|e| base[e.0 as usize].exp()).sum::<f64>();
        let peak = found.iter().map(|e| e.1).fold(0., f64::max);
        let mut recent = false;
        for &n in g
            .token_sequence()
            .map_err(ReadError::Graph)?
            .iter()
            .rev()
            .take(3)
        {
            recent |= self.word_of(g, n)? == Some(id);
        }
        let flags = [
            mass >= 0.1,
            base[id as usize] >= best - 5f64.ln(),
            w == peak,
            peak > 0.5,
            found.iter().any(|e| e.1 != peak),
            found.len() <= 8,
            recent,
        ];
        Ok(flags
            .iter()
            .enumerate()
            .fold(0, |x, (i, &yes)| x | (usize::from(yes) << i)))
    }
    /// Resolve suppression before the ordinary global reduction. Unconditional policies pass through.
    pub fn resolve(
        &self,
        g: &Graph,
        base: &[f64],
        found: &[(u32, f64)],
        c: &Contribution,
    ) -> Result<Contribution, ReadError> {
        if !c.valid() {
            return Err("invalid contribution".into());
        }
        if let Evidence::Conditional(cells) = &c.evidence {
            let key = self.condition(g, base, found)?;
            Ok(Contribution {
                evidence: Evidence::Additive,
                weight: STRENGTHS[cells[key / 16][key % 16] as usize],
                scale: 1.,
            })
        } else {
            Ok(c.clone())
        }
    }
}
