//! One vocabulary for how a value was obtained, across execution and the working graph.
//!
//! An executed value is labelled by `qlm_program::modes::Mode` (supplied, acquired, verified,
//! unverified-native); a node of the working graph by `crate::state::Mode`, which has the same four
//! labels with the same names and meanings, and two more for values obtained without execution
//! (statistical, observed). [`provenance`] is the one mapping from the first to the second: an
//! executed value written to the graph keeps its label, so a substituted value is never recorded
//! as supplied or acquired.

use crate::state::Mode as Provenance;
use qlm_program::modes::Mode as Execution;

/// The provenance of a node holding a value obtained by `mode`.
pub fn provenance(mode: Execution) -> Provenance {
    match mode {
        Execution::Supplied => Provenance::Supplied,
        Execution::Acquired => Provenance::Acquired,
        Execution::Verified => Provenance::Verified,
        Execution::UnverifiedNative => Provenance::UnverifiedNative,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_execution_label_is_a_provenance_of_the_same_name() {
        for m in Execution::ALL {
            assert_eq!(provenance(m).name(), m.name());
            assert_eq!(Provenance::from_name(m.name()), Some(provenance(m)));
        }
    }

    #[test]
    fn the_mapping_is_injective_and_never_reaches_non_executed_modes() {
        let images: Vec<Provenance> = Execution::ALL.into_iter().map(provenance).collect();
        for (i, a) in images.iter().enumerate() {
            assert!(!images[i + 1..].contains(a));
            assert!(!matches!(a, Provenance::Statistical | Provenance::Observed));
        }
    }

    #[test]
    fn the_names_that_are_not_execution_labels_are_statistical_observed_and_intervention() {
        let extra: Vec<&str> = (Provenance::ALL.into_iter())
            .filter(|p| Execution::from_name(p.name()).is_none())
            .map(Provenance::name)
            .collect();
        assert_eq!(extra, ["statistical", "observed", "intervention"]);
    }
}
