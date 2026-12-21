//! Word classes from word vectors: k-means over directions, each word counted by the square root of its frequency.
//! It starts from the most frequent words, so it draws nothing at random, and it follows no gradient.
use qlm_wgraph::linalg::Matrix;
use rayon::prelude::*;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// Not between 1 and the number of words, or more than a `u16` names.
    Classes {
        classes: usize,
        words: usize,
    },
    /// No round to run.
    Rounds,
    /// Not one count for each word vector.
    Counts,
    Cancelled,
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Classes { classes, words } => write!(f, "{classes} classes of {words} words"),
            Self::Rounds => write!(f, "no round to run"),
            Self::Counts => write!(f, "not one count for each word vector"),
            Self::Cancelled => write!(f, "cancelled"),
        }
    }
}
impl std::error::Error for Refusal {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Classes {
    pub of: Vec<u16>,
    /// Rounds run, the one that changed nothing included.
    pub rounds: usize,
    /// Whether the last round changed nothing.
    pub settled: bool,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `v` scaled to length 1. A zero vector has no direction and stays zero.
fn direction(v: &[f64]) -> Vec<f64> {
    let n = dot(v, v).sqrt();
    let n = if n > 0.0 { n } else { 1.0 };
    v.iter().map(|x| x / n).collect()
}

/// The first of the nearest centres.
fn nearest(row: &[f64], centres: &[Vec<f64>]) -> u16 {
    let mut best = (f64::NEG_INFINITY, 0);
    for (c, centre) in centres.iter().enumerate() {
        let near = dot(row, centre);
        if near > best.0 {
            best = (near, c as u16);
        }
    }
    best.1
}

/// The rows by descending count, then in order.
pub(super) fn by_count(counts: &[u64]) -> Vec<usize> {
    let mut rows: Vec<usize> = (0..counts.len()).collect();
    rows.sort_by_key(|&r| (std::cmp::Reverse(counts[r]), r));
    rows
}

/// At most `rounds` rounds of k-means over the rows of `vectors`. A class left without a word keeps its centre.
pub fn classes(
    vectors: &Matrix,
    counts: &[u64],
    classes: usize,
    rounds: usize,
    cancel: &dyn Fn() -> bool,
) -> Result<Classes, Refusal> {
    let words = vectors.rows();
    if classes == 0 || classes > words || classes > usize::from(u16::MAX) + 1 {
        return Err(Refusal::Classes { classes, words });
    }
    if rounds == 0 {
        return Err(Refusal::Rounds);
    }
    if counts.len() != words {
        return Err(Refusal::Counts);
    }
    let d = vectors.cols();
    let rows: Vec<Vec<f64>> = vectors.data().chunks(d).map(direction).collect();
    let mut centres: Vec<Vec<f64>> = (by_count(counts)[..classes].iter())
        .map(|&r| rows[r].clone())
        .collect();
    let mut out = Classes {
        of: vec![],
        rounds: 0,
        settled: false,
    };
    while out.rounds < rounds && !out.settled {
        if cancel() {
            return Err(Refusal::Cancelled);
        }
        let of: Vec<u16> = rows.par_iter().map(|r| nearest(r, &centres)).collect();
        out.settled = of == out.of;
        out.of = of;
        out.rounds += 1;
        // summed in word order: the result does not depend on the threads
        let mut sums = vec![vec![0.0; d]; classes];
        for ((row, &c), &n) in rows.iter().zip(&out.of).zip(counts) {
            let weight = (n as f64 + 1.0).sqrt();
            let sum = &mut sums[usize::from(c)];
            sum.iter_mut().zip(row).for_each(|(s, x)| *s += weight * x);
        }
        for (centre, sum) in centres.iter_mut().zip(sums) {
            if sum.iter().any(|&x| x != 0.0) {
                *centre = direction(&sum);
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two bundles of directions, at any length, and a zero vector.
    fn vectors() -> Matrix {
        let rows = [
            [1.0, 0.1],
            [5.0, 0.0],
            [0.1, 2.0],
            [0.0, 0.3],
            [3.0, -0.2],
            [0.0, 0.0],
        ];
        Matrix::new(6, 2, rows.concat()).unwrap()
    }

    #[test]
    fn words_of_one_direction_share_a_class_whatever_their_length() {
        // the two most frequent words are of one bundle: the start must not decide the classes
        let c = classes(&vectors(), &[9, 8, 3, 2, 1, 0], 2, 20, &|| false).unwrap();
        assert!(c.settled && c.rounds < 20);
        assert_eq!(c.of[2], c.of[3]);
        assert_ne!(c.of[1], c.of[2]);
        assert_eq!(c.of[1], c.of[4]);
        let one = classes(&vectors(), &[9, 8, 3, 2, 1, 0], 2, 1, &|| false).unwrap();
        assert!(!one.settled && one.rounds == 1);
    }

    #[test]
    fn a_request_that_cannot_run_is_refused() {
        let run =
            |k, rounds, counts: &[u64], stop| classes(&vectors(), counts, k, rounds, &move || stop);
        let counts = [1; 6];
        for k in [0, 7] {
            let want = Refusal::Classes {
                classes: k,
                words: 6,
            };
            assert_eq!(run(k, 1, &counts, false), Err(want));
        }
        assert_eq!(run(2, 0, &counts, false), Err(Refusal::Rounds));
        assert_eq!(run(2, 1, &counts[1..], false), Err(Refusal::Counts));
        assert_eq!(run(2, 1, &counts, true), Err(Refusal::Cancelled));
    }
}
