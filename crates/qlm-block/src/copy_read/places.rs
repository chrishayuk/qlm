//! The places a copy read may copy from, scored against the last Token.

use crate::maths::pairwise_sum;
use crate::state::runs::Path;
use crate::state::{Graph, Mode, StateError};
use crate::state::{NodeId, Token, TypeId};

/// Each place whose follower may be copied, in document order, with minus the squared distance between its row of
/// type `rows` and the last Token's. A place has a Token before it, and its follower comes no later than the last
/// Token, is not the word `except` and has one of the origins `modes`.
pub(super) fn scored_places(
    path: &Path<'_>,
    rows: TypeId,
    except: Token,
    modes: &[Mode],
) -> Result<Vec<(usize, f64)>, StateError> {
    let g = path.graph();
    let order = path.sources();
    let last = (order.last()).ok_or(StateError::Malformed("expected Token query"))?;
    let query = (g.dense(last.token, rows)).ok_or(StateError::Malformed("missing address row"))?;
    let mut places = vec![];
    for place in 1..order.len() - 1 {
        if is_copied(g, order[place + 1].token, except, modes)? {
            places.push(place);
        }
    }
    let mut squares = Vec::with_capacity(query.len());
    (places.into_iter())
        .map(|place| {
            let key = g.dense(order[place].token, rows);
            let key = key.ok_or(StateError::Malformed("missing key"))?;
            squares.clear();
            squares.extend(key.iter().zip(query).map(|(a, b)| (a - b) * (a - b)));
            let score = -pairwise_sum(&squares);
            let finite = score.is_finite().then_some((place, score));
            finite.ok_or(StateError::Weight)
        })
        .collect()
}

fn is_copied(
    g: &Graph,
    follower: NodeId,
    except: Token,
    modes: &[Mode],
) -> Result<bool, StateError> {
    let origin = g.provenance(follower);
    let origin = origin.ok_or(StateError::Malformed("missing successor provenance"))?;
    Ok(g.token(follower) != Some(except) && modes.contains(&origin.mode))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::runs::FORM;
    use crate::state::sequence::PRECEDES;
    use crate::state::{Provenance, StateBudgets};

    const WORDS: [Token; 7] = [1, 2, 0, 2, 0, 1, 2];
    const GENERATED: NodeId = 3;

    /// Seven Tokens in the directed order `order`, each with the row `[row(token), 1]`.
    fn document(order: [NodeId; 7], row: impl Fn(NodeId) -> f64) -> (Graph, TypeId) {
        let mut g = Graph::new();
        g.set_state_budgets(StateBudgets {
            max_nodes: 8,
            max_edges: 8,
            max_dense_values: 48,
        });
        let rows = g.declare_dense("row", 2).unwrap();
        for (n, word) in WORDS.into_iter().enumerate() {
            g.add(word);
            let mode = match n {
                GENERATED => Mode::Statistical,
                _ => Mode::Observed,
            };
            let made = Provenance {
                mode,
                by: None,
                op: String::new(),
            };
            g.set_provenance(n, made).unwrap();
            g.set_dense(n, rows, &[row(n), 1.]).unwrap();
        }
        let rel = g.types.id(PRECEDES);
        for pair in order.windows(2) {
            g.add_edge(pair[0], rel, pair[1], 1.).unwrap();
        }
        (g, rows)
    }

    #[test]
    fn places_follow_the_directed_order_in_every_arrangement_of_seven_tokens() {
        let mut cases = 0;
        for number in 0..5040 {
            let mut code = number;
            let mut order = [0, 1, 2, 3, 4, 5, 6];
            for i in (1..7).rev() {
                order.swap(i, code % (i + 1));
                code /= i + 1;
            }
            for tied in [false, true] {
                let row = |n: NodeId| if tied { 0. } else { n as f64 };
                let (g, rows) = document(order, row);
                let path = g.occurrences(FORM, 3, 7).unwrap();
                for both in [false, true] {
                    let modes: &[Mode] = match both {
                        true => &[Mode::Observed, Mode::Statistical],
                        false => &[Mode::Observed],
                    };
                    let expected: Vec<_> = (1..6)
                        .filter(|&i| {
                            WORDS[order[i + 1]] != 0 && (both || order[i + 1] != GENERATED)
                        })
                        .map(|i| (i, (-(row(order[6]) - row(order[i])).powi(2)).to_bits()))
                        .collect();
                    let actual = scored_places(&path, rows, 0, modes).unwrap();
                    let actual: Vec<_> = actual.iter().map(|&(i, s)| (i, s.to_bits())).collect();
                    assert_eq!(actual, expected);
                    cases += 1;
                }
            }
        }
        assert_eq!(cases, 20160);
    }

    #[test]
    fn a_missing_row_an_overflow_and_an_empty_document_are_refused() {
        let order = [0, 1, 2, 3, 4, 5, 6];
        let modes = [Mode::Observed];
        let (mut g, _) = document(order, |n| n as f64);
        let absent = g.declare_dense("missing", 2).unwrap();
        let refused = |g: &Graph, rows| {
            let path = g.occurrences(FORM, 3, 7).unwrap();
            scored_places(&path, rows, 0, &modes)
        };
        let missing = |what| Err(StateError::Malformed(what));
        assert_eq!(refused(&g, absent), missing("missing address row"));
        g.set_dense(6, absent, &[0., 0.]).unwrap();
        assert_eq!(refused(&g, absent), missing("missing key"));
        let (far, rows) = document(order, |n| if n == 6 { f64::MAX } else { 0. });
        assert_eq!(refused(&far, rows), Err(StateError::Weight));
        assert_eq!(
            refused(&Graph::new(), rows),
            missing("expected Token query")
        );
    }
}
