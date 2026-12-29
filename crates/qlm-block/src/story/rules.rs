//! **Admission**: which candidates a reader may consider, decided from what produced them
//! ([`Mode`]) before anything is scored or normalised.
//!
//! The order of a read is: candidates, then scope and admission, then scores over the eligible
//! ones, then normalisation, then the read. Admission is a policy of the reader, so two readers
//! may admit different candidates from one graph; it changes no node and says nothing about how
//! reliable a candidate is. A mode without a rule is not admitted.

use crate::state::Mode;

/// How many candidates of one mode are admitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Admit {
    All,
    /// The most recent `n` of that mode (0: none).
    Last(usize),
}

/// A reader's admission rules, at most one per mode.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Admission {
    rules: Vec<(Mode, Admit)>,
}

impl Admission {
    /// Refused: two rules for one mode.
    pub fn new(rules: Vec<(Mode, Admit)>) -> Result<Self, String> {
        for (i, (m, _)) in rules.iter().enumerate() {
            if rules[..i].iter().any(|(n, _)| n == m) {
                return Err(format!("two admission rules for {}", m.name()));
            }
        }
        Ok(Admission { rules })
    }

    /// Every candidate, whatever produced it: one rule per mode of [`Mode::ALL`], [`Mode::Intervention`] included (an
    /// edited node is read; nothing an intervention writes is counted as text, which the token-origin refusal ensures).
    pub fn all() -> Self {
        Admission {
            rules: Mode::ALL.map(|m| (m, Admit::All)).to_vec(),
        }
    }

    pub fn rule(&self, mode: Mode) -> Option<Admit> {
        (self.rules.iter().find(|(m, _)| *m == mode)).map(|(_, a)| *a)
    }

    /// The admitted candidates' indices, ascending, for candidates given oldest first.
    pub fn eligible(&self, modes: &[Mode]) -> Vec<usize> {
        let mut left = self.rules.clone();
        let mut out: Vec<usize> = (0..modes.len())
            .rev()
            .filter(|&i| match left.iter_mut().find(|(m, _)| *m == modes[i]) {
                Some((_, Admit::All)) => true,
                Some((_, Admit::Last(n))) if *n > 0 => {
                    *n -= 1;
                    true
                }
                _ => false,
            })
            .collect();
        out.reverse();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Mode::{Acquired, Observed, Statistical};

    #[test]
    fn rules_count_back_from_the_newest_of_each_mode() {
        let m = [Observed, Statistical, Observed, Statistical, Acquired];
        let of = |r: &[(Mode, Admit)]| Admission::new(r.to_vec()).unwrap().eligible(&m);
        assert_eq!(of(&[(Observed, Admit::All)]), vec![0, 2]);
        assert_eq!(
            of(&[(Observed, Admit::All), (Statistical, Admit::Last(1))]),
            vec![0, 2, 3]
        );
        assert_eq!(of(&[(Statistical, Admit::Last(0))]), Vec::<usize>::new());
        assert_eq!(of(&[(Observed, Admit::Last(9))]), vec![0, 2]);
        assert_eq!(of(&[]), Vec::<usize>::new(), "no rule, not admitted");
        assert_eq!(Admission::all().eligible(&m), vec![0, 1, 2, 3, 4]);
        assert_eq!(Admission::all().eligible(&[]), Vec::<usize>::new());
        assert!(Admission::new(vec![(Observed, Admit::All), (Observed, Admit::Last(1))]).is_err());
    }
}
