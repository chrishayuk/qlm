//! Controls: the same read, with the shared words' earlier uses counted for other clauses than their own. How often a
//! word occurs, how recent each clause is and which words are members stay as they are, so only the relation between
//! the current sentence and its clause is lost.
use qlm_wgraph::basics::NodeId;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Control {
    /// The read itself.
    None,
    /// Each use counts for some earlier clause, all alike.
    Any { seed: u64 },
    /// Each use counts for some earlier clause that is not its own, all alike.
    Other { seed: u64 },
}

/// SplitMix64: a fixed hash, so that a use keeps its place at every position of a sentence.
fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

impl Control {
    /// The clause that use `token` of clause `own` counts for in `document`, of the `clauses` before the sentence.
    pub(super) fn place(
        self,
        document: usize,
        token: NodeId,
        own: usize,
        clauses: usize,
    ) -> Option<usize> {
        let draw = |seed: u64, of: usize| {
            let parts = [document as u64, token as u64, clauses as u64];
            let h = parts.into_iter().fold(mix(seed), |h, x| mix(h ^ x));
            (h % of as u64) as usize
        };
        match self {
            Control::None => Some(own),
            Control::Any { seed } => Some(draw(seed, clauses)),
            Control::Other { .. } if clauses < 2 => None,
            Control::Other { seed } => {
                let c = draw(seed, clauses - 1);
                Some(c + usize::from(c >= own))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_moved_use_keeps_its_place_and_reaches_every_allowed_clause() {
        let seen = |c: Control| -> std::collections::BTreeSet<usize> {
            (0..200).filter_map(|t| c.place(3, t, 1, 4)).collect()
        };
        assert_eq!(seen(Control::None).len(), 1);
        assert_eq!(seen(Control::Any { seed: 7 }), (0..4).collect());
        assert_eq!(seen(Control::Other { seed: 7 }), [0, 2, 3].into());
        let c = Control::Any { seed: 7 };
        assert_eq!(c.place(3, 9, 1, 4), c.place(3, 9, 1, 4));
        assert_eq!(Control::Other { seed: 7 }.place(0, 0, 0, 1), None);
    }
}
