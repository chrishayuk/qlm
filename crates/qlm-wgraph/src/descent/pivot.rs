/// Solve A x = b (A J x J, row-major) by Gaussian elimination with partial pivoting.
pub(super) fn solve(a: &[f64], b: &[f64], j: usize) -> Option<Vec<f64>> {
    if !a.iter().chain(b).all(|v| v.is_finite()) {
        return None;
    }
    let mut m = a.to_vec();
    let mut x = b.to_vec();
    for c in 0..j {
        let p = (c..j)
            .max_by(|&r1, &r2| m[r1 * j + c].abs().total_cmp(&m[r2 * j + c].abs()))
            .unwrap();
        if p != c {
            for k in 0..j {
                m.swap(c * j + k, p * j + k);
            }
            x.swap(c, p);
        }
        let d = m[c * j + c];
        if !d.is_finite() || d == 0. {
            return None;
        }
        for r in c + 1..j {
            let f = m[r * j + c] / d;
            if f != 0.0 {
                for k in c..j {
                    m[r * j + k] -= f * m[c * j + k];
                }
                x[r] -= f * x[c];
            }
        }
    }
    for c in (0..j).rev() {
        let mut s = x[c];
        for k in c + 1..j {
            s -= m[c * j + k] * x[k];
        }
        x[c] = s / m[c * j + c];
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

#[test]
fn a_pivot_must_leave_a_finite_solution() {
    assert_eq!(solve(&[0., 2., 1., 1.], &[4., 3.], 2), Some(vec![1., 2.]));
    assert_eq!(solve(&[1., 2., 2., 4.], &[1., 2.], 2), None);
    for bad in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        assert_eq!(solve(&[1., 0., bad, 1.], &[2., 1.], 2), None);
        assert_eq!(solve(&[1.], &[bad], 1), None);
    }
    // All inputs finite, but elimination overflows the second pivot.
    assert_eq!(solve(&[1., f64::MAX, -1., f64::MAX], &[1., 2.], 2), None);
    assert_eq!(solve(&[f64::MIN_POSITIVE], &[f64::MAX], 1), None);
}
