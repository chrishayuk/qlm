//! Conditional evidence: which cell of a table a position falls in, from predicates of the pre-token state. The
//! predicates, their thresholds and the strengths a cell may name are model data ([`Conditions`], with their origin);
//! this module only evaluates them. Fit and inference use the same state.
//!
//! The kinds of predicate are a closed set in Rust: mechanism, not acquired knowledge. Their thresholds and the
//! strengths are data, but a new observable is an engine change, so these conditions are not a capability acquired
//! without changing Rust (DB-62).
use super::{Contribution, Evidence, Graph, ReadError, SelectedRead};
use crate::clause_read::Origin;
use crate::occurrence::reuse::decimal;
use serde::{Deserialize, Serialize};

/// The most predicates a table may be indexed by: it has one cell for each combination.
pub const MAX_PREDICATES: usize = 16;

/// A real that travels as its shortest exact decimal string.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Real(#[serde(with = "decimal")] pub f64);

/// One observable of the state before a Token is observed. "The strongest" is the eligible word with the highest base
/// score (the lower id on ties); weights are the graph weights of the eligible words.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Predicate {
    /// The eligible words' base probability reaches `at_least`.
    EligibleMass { at_least: Real },
    /// The strongest is within a factor of `factor` of the best word overall.
    NearBest { factor: Real },
    /// The strongest has the peak weight.
    StrongestHasPeakWeight,
    /// The peak weight exceeds `weight`.
    PeakAbove { weight: Real },
    /// Not every eligible word has the peak weight.
    WeightsVary,
    /// At most `count` words are eligible.
    AtMostWords { count: usize },
    /// The strongest is the word of one of the last `tokens` Tokens, in the graph's directed order.
    StrongestRecent { tokens: usize },
    /// The strongest's slot fit ([`super::SlotTable`]) is below `below`: the base row expects another kind of word.
    SlotFit { below: Real },
}

/// The predicates a table is indexed by and the strengths its cells name: supplied model data. The cells are fitted.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Conditions {
    /// Where the predicates, their thresholds and the strengths came from.
    pub origin: Origin,
    /// The strengths a cell's code names, in order. The first is no contribution (zero).
    pub strengths: Vec<Real>,
    /// In bit order: cell `k` is the state in which predicate `i` holds exactly when bit `i` of `k` is set.
    pub predicates: Vec<Predicate>,
}

/// Strengths a code can name: the first is none (zero), each finite and not negative, at most as many as a code holds.
pub fn strengths_valid(strengths: &[Real]) -> bool {
    strengths.first() == Some(&Real(0.))
        && strengths.len() <= usize::from(u8::MAX) + 1
        && strengths.iter().all(|s| s.0.is_finite() && s.0 >= 0.)
}

impl Conditions {
    /// How many cells a table over these predicates has.
    pub fn cells(&self) -> usize {
        1 << self.predicates.len()
    }

    pub fn valid(&self) -> bool {
        strengths_valid(&self.strengths) && predicates_valid(&self.predicates)
    }
}

/// Between one and [`MAX_PREDICATES`] predicates, each with a threshold it can be tested against.
pub fn predicates_valid(predicates: &[Predicate]) -> bool {
    let real = |x: f64| x.is_finite() && x >= 0.;
    (1..=MAX_PREDICATES).contains(&predicates.len())
        && predicates.iter().all(|p| match *p {
            Predicate::EligibleMass { at_least: x } | Predicate::PeakAbove { weight: x } => {
                real(x.0)
            }
            Predicate::NearBest { factor } => factor.0.is_finite() && factor.0 > 0.,
            Predicate::AtMostWords { count } => count > 0,
            Predicate::StrongestRecent { tokens } => tokens > 0,
            Predicate::SlotFit { below } => below.0.is_finite(),
            Predicate::StrongestHasPeakWeight | Predicate::WeightsVary => true,
        })
}

/// The index in `found` of the eligible word with the highest score in `base`. `found` is ordered by vocabulary id,
/// so the shared lower-index tie rule picks the lower id. None for an empty or malformed candidate set.
pub fn strongest(base: &[f64], found: &[(u32, f64)]) -> Option<usize> {
    if found
        .iter()
        .any(|&(id, _)| base.get(id as usize).is_none_or(|x| x.is_nan()))
    {
        return None;
    }
    crate::cycle::Selection::ranked(0..found.len(), 1, |&i| base[found[i].0 as usize]).pop()
}

/// Whether any predicate needs the slot table.
pub fn needs_slots(predicates: &[Predicate]) -> bool {
    predicates
        .iter()
        .any(|p| matches!(p, Predicate::SlotFit { .. }))
}

impl SelectedRead {
    /// The cell of the current state under `predicates`: bit `i` is predicate `i`. No eligible word is cell 0.
    pub fn condition(
        &self,
        predicates: &[Predicate],
        g: &Graph,
        base: &[f64],
        found: &[(u32, f64)],
    ) -> Result<usize, ReadError> {
        if g.token_nodes().len() > self.max_tokens {
            return Err("invalid conditional read".into());
        }
        self.cell(predicates, base, found, |id, tokens| {
            self.recent(g, id, tokens)
        })
    }

    /// [`Self::condition`] where `recent` says whether a word is one of the last so many.
    pub(crate) fn cell(
        &self,
        predicates: &[Predicate],
        base: &[f64],
        found: &[(u32, f64)],
        recent: impl Fn(u32, usize) -> Result<bool, ReadError>,
    ) -> Result<usize, ReadError> {
        if base.len() != self.width
            || found
                .iter()
                .any(|&(i, w)| i as usize >= base.len() || !w.is_finite() || w <= 0.)
        {
            return Err("invalid conditional read".into());
        }
        if found.windows(2).any(|v| v[0].0 >= v[1].0) || base.iter().any(|v| v.is_nan()) {
            return Err("invalid conditional candidates".into());
        }
        let Some(index) = strongest(base, found) else {
            return Ok(0);
        };
        let (id, w) = found[index];
        let best = base.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mass = found.iter().map(|e| base[e.0 as usize].exp()).sum::<f64>();
        let peak = found.iter().map(|e| e.1).fold(0., f64::max);
        let mut expected = None;
        let mut key = 0;
        for (i, p) in predicates.iter().enumerate() {
            let holds = match *p {
                Predicate::EligibleMass { at_least } => mass >= at_least.0,
                Predicate::NearBest { factor } => base[id as usize] >= best - factor.0.ln(),
                Predicate::StrongestHasPeakWeight => w == peak,
                Predicate::PeakAbove { weight } => peak > weight.0,
                Predicate::WeightsVary => found.iter().any(|e| e.1 != peak),
                Predicate::AtMostWords { count } => found.len() <= count,
                Predicate::StrongestRecent { tokens } => recent(id, tokens)?,
                Predicate::SlotFit { below } => self.slot_fit(base, id, &mut expected)? < below.0,
            };
            key |= usize::from(holds) << i;
        }
        Ok(key)
    }

    /// Outcome `id`'s slot fit against `base`, the row's expectation computed once a position (`expected`).
    pub fn slot_fit(
        &self,
        base: &[f64],
        id: u32,
        expected: &mut Option<Vec<f64>>,
    ) -> Result<f64, ReadError> {
        let table =
            (self.slots.as_deref()).ok_or("the selected read has no slot table of its model")?;
        if expected.is_none() {
            *expected = Some(table.expected(base).ok_or("slot table width")?);
        }
        let e = expected.as_deref().unwrap_or_default();
        Ok(table.fit(e, id as usize).ok_or("slot table row")?)
    }

    /// Whether word `id` is the word of one of the last `tokens` Tokens.
    fn recent(&self, g: &Graph, id: u32, tokens: usize) -> Result<bool, ReadError> {
        let mut recent = false;
        for &n in g
            .token_sequence()
            .map_err(ReadError::Graph)?
            .iter()
            .rev()
            .take(tokens)
        {
            recent |= self.word_of(g, n)? == Some(id);
        }
        Ok(recent)
    }

    /// Resolve suppression before the ordinary global reduction. Unconditional policies pass through.
    pub fn resolve(
        &self,
        g: &Graph,
        base: &[f64],
        found: &[(u32, f64)],
        c: &Contribution,
    ) -> Result<Contribution, ReadError> {
        self.resolved(c, |predicates| self.condition(predicates, g, base, found))
    }

    /// [`Self::resolve`] where `cell` gives the cell of the present state.
    pub(crate) fn resolved(
        &self,
        c: &Contribution,
        cell: impl Fn(&[Predicate]) -> Result<usize, ReadError>,
    ) -> Result<Contribution, ReadError> {
        if !c.valid() {
            return Err("invalid contribution".into());
        }
        let additive = |weight| Contribution {
            evidence: Evidence::Additive,
            weight,
            scale: 1.,
        };
        match &c.evidence {
            Evidence::Conditional { conditions, cells } => {
                let key = cell(&conditions.predicates)?;
                Ok(additive(conditions.strengths[usize::from(cells[key])].0))
            }
            Evidence::Fitted(f) => {
                let key = cell(&f.predicates)?;
                Ok(additive(f.strength(key)))
            }
            Evidence::Additive => Ok(c.clone()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::strongest;
    #[test]
    fn unordered_or_missing_candidate_scores_never_select_a_witness() {
        let words = [(0, 1.), (1, 1.), (2, 1.)];
        assert_eq!(strongest(&[1., f64::NAN, 2.], &words), None);
        assert_eq!(strongest(&[1., 2.], &words), None);
        assert_eq!(strongest(&[2., 2., 1.], &words), Some(0));
    }
}
