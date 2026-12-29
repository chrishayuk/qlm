use super::*;

const BUDGET: SvdBudget = SvdBudget {
    oversample: 4,
    power_iters: 4,
    seed: 0,
    max_sweeps: 64,
};

/// A dense row-major matrix as CSR (zeros not stored).
fn csr(rows: usize, cols: usize, dense: &[f64]) -> Csr {
    let (mut indptr, mut indices, mut data) = (vec![0], vec![], vec![]);
    for r in 0..rows {
        for c in 0..cols {
            let x = dense[r * cols + c];
            if x != 0.0 {
                indices.push(c);
                data.push(x);
            }
        }
        indptr.push(indices.len());
    }
    Csr::new(rows, cols, indptr, indices, data).unwrap()
}

/// A deterministic rank-`r` matrix `L Rᵀ` with distinct singular values.
fn low_rank(m: usize, n: usize, r: usize) -> Vec<f64> {
    let mut g = Gaussian::new(7);
    let l: Vec<f64> = (0..m * r).map(|_| g.sample()).collect();
    let rt: Vec<f64> = (0..n * r).map(|_| g.sample()).collect();
    let mut out = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            out[i * n + j] = (0..r)
                .map(|k| l[i * r + k] * rt[j * r + k] * (r - k) as f64)
                .sum();
        }
    }
    out
}

#[test]
fn a_csr_refuses_every_malformed_part() {
    let bad = |e| matches!(e, Err(FactoriseError::Malformed(_)));
    assert!(bad(Csr::new(2, 2, vec![0, 1], vec![0], vec![1.0])));
    assert!(bad(Csr::new(1, 2, vec![1, 1], vec![0], vec![1.0])));
    assert!(bad(Csr::new(1, 2, vec![0, 1], vec![0], vec![1.0, 2.0])));
    assert!(bad(Csr::new(1, 2, vec![0, 2], vec![1, 0], vec![1.0, 2.0])));
    assert!(bad(Csr::new(1, 2, vec![0, 1], vec![2], vec![1.0])));
    assert!(bad(Csr::new(1, 2, vec![0, 2], vec![1, 1], vec![1.0, 2.0])));
    assert_eq!(
        Csr::new(1, 2, vec![0, 1], vec![0], vec![f64::NAN]),
        Err(FactoriseError::NotFinite)
    );
    let ok = Csr::new(2, 3, vec![0, 2, 2], vec![0, 2], vec![1.0, 2.0]).unwrap();
    assert_eq!((ok.rows(), ok.cols(), ok.nnz()), (2, 3, 2));
}

/// Guardian, 1ca81c9d: an intermediate offset past the entries was sliced before the order was checked (a panic).
/// Every offset is checked before any is used.
#[test]
fn an_intermediate_offset_out_of_range_is_refused() {
    assert!(matches!(
        Csr::new(2, 1, vec![0, 2, 1], vec![0], vec![1.0]),
        Err(FactoriseError::Malformed(_))
    ));
    assert!(Csr::new(2, 1, vec![0, 1, 1], vec![0], vec![1.0]).is_ok());
}

#[test]
fn sizes_from_the_callers_shape_or_budget_never_overflow() {
    assert_eq!(
        Csr::new(usize::MAX, 1, vec![0], vec![], vec![]),
        Err(FactoriseError::Overflow("rows + 1"))
    );
    let a = csr(2, 2, &[1.0, 0.0, 0.0, 2.0]);
    let huge = SvdBudget {
        oversample: usize::MAX,
        ..BUDGET
    };
    assert_eq!(
        truncated_svd(&a, 1, &huge).unwrap_err(),
        FactoriseError::Overflow("rank + oversample")
    );
    // a valid matrix whose working matrix could not be allocated: refused, not a capacity panic
    let wide = Csr::new(1, usize::MAX, vec![0, 1], vec![0], vec![1.0]).unwrap();
    assert_eq!(
        truncated_svd(&wide, 1, &BUDGET).unwrap_err(),
        FactoriseError::Overflow("cols x (rank + oversample)")
    );
}

#[test]
fn the_generator_is_a_declared_sequence() {
    let (mut a, mut b) = (Gaussian::new(3), Gaussian::new(3));
    let xs: Vec<f64> = (0..1000).map(|_| a.sample()).collect();
    assert!(xs.iter().all(|x| x.is_finite()));
    assert_eq!(xs, (0..1000).map(|_| b.sample()).collect::<Vec<_>>());
    let mean = xs.iter().sum::<f64>() / 1000.0;
    let var = xs.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / 1000.0;
    assert!(mean.abs() < 0.1 && (var - 1.0).abs() < 0.15, "{mean} {var}");
    assert_ne!(Gaussian::new(4).sample(), Gaussian::new(3).sample());
}

#[test]
fn the_eigensolver_decomposes_a_symmetric_matrix() {
    let a = [4.0, 1.0, 2.0, 1.0, 3.0, 0.5, 2.0, 0.5, 1.0];
    let (vals, vecs) = symmetric_eigen(&a, 3, 64).unwrap();
    assert!(vals.windows(2).all(|w| w[0] >= w[1]));
    for c in 0..3 {
        // A v = λ v, and v has unit length
        for r in 0..3 {
            let av: f64 = (0..3).map(|k| a[r * 3 + k] * vecs[k * 3 + c]).sum();
            assert!((av - vals[c] * vecs[r * 3 + c]).abs() < 1e-12);
        }
        let norm: f64 = (0..3).map(|r| vecs[r * 3 + c] * vecs[r * 3 + c]).sum();
        assert!((norm - 1.0).abs() < 1e-12);
    }
    let trace: f64 = vals.iter().sum();
    assert!((trace - 8.0).abs() < 1e-12);
}

#[test]
fn the_eigensolver_refuses_rather_than_answering_partly() {
    let a = [4.0, 1.0, 2.0, 1.0, 3.0, 0.5, 2.0, 0.5, 1.0];
    assert_eq!(
        symmetric_eigen(&a, 3, 0),
        Err(FactoriseError::NotConverged { sweeps: 0 })
    );
    assert!(matches!(
        symmetric_eigen(&a[..8], 3, 64),
        Err(FactoriseError::Malformed(_))
    ));
    assert_eq!(
        symmetric_eigen(&[f64::INFINITY], 1, 64),
        Err(FactoriseError::NotFinite)
    );
    // already diagonal: no sweep needed
    assert_eq!(
        symmetric_eigen(&[2.0, 0.0, 0.0, 5.0], 2, 0).unwrap().0,
        vec![5.0, 2.0]
    );
}

/// Guardian, 2c6314ab: at 1e200 the sums of squares overflowed, `inf > inf` was false, and an unrotated matrix was
/// reported converged. Extreme magnitudes are solved scaled by a power of two.
#[test]
fn extreme_magnitudes_are_solved_not_reported_converged() {
    let (vals, vecs) = symmetric_eigen(&[0.0, 1e200, 1e200, 0.0], 2, 50).unwrap();
    assert_eq!(vals.len(), 2);
    assert!((vals[0] / 1e200 - 1.0).abs() < 1e-15 && (vals[1] / 1e200 + 1.0).abs() < 1e-15);
    let h = std::f64::consts::FRAC_1_SQRT_2;
    assert!(vecs.iter().all(|x| (x.abs() - h).abs() < 1e-15), "{vecs:?}");
    // tiny as well as huge
    let (small, _) = symmetric_eigen(&[0.0, 1e-200, 1e-200, 0.0], 2, 50).unwrap();
    assert!((small[0] / 1e-200 - 1.0).abs() < 1e-15);
}

/// The scaled solve is exact: a matrix times 2^k (beyond the scaling bounds either way) has its eigenvalues times 2^k
/// and the same eigenvectors, bit for bit.
/// Guardian, 9ea2c1c5: every entry finite, the spectrum not. `[[1e308, 1e308], [1e308, 1e308]]` has eigenvalues
/// 2e308 (past f64's range) and 0; scaled back that read Ok([inf, 0]). It is refused, as a non-finite input is, and
/// the largest representable spectrum still solves.
#[test]
fn a_spectrum_past_the_range_is_refused_not_inf() {
    assert_eq!(
        symmetric_eigen(&[1e308; 4], 2, 50),
        Err(FactoriseError::NotFinite)
    );
    let (vals, _) = symmetric_eigen(&[0.5e308; 4], 2, 50).unwrap();
    assert!(vals.iter().all(|x| x.is_finite()));
    assert!(
        (vals[0] / 1e308 - 1.0).abs() < 1e-15 && vals[1].abs() < 1e293,
        "{vals:?}"
    );
}

#[test]
fn scaling_by_a_power_of_two_is_exact() {
    let a = [4.0, 1.0, 2.0, 1.0, 3.0, 0.5, 2.0, 0.5, 1.0];
    let (vals, vecs) = symmetric_eigen(&a, 3, 64).unwrap();
    for k in [-600, 600] {
        let f = 2.0_f64.powi(k);
        let scaled: Vec<f64> = a.iter().map(|x| x * f).collect();
        let (sv, svecs) = symmetric_eigen(&scaled, 3, 64).unwrap();
        let expect: Vec<u64> = vals.iter().map(|x| (x * f).to_bits()).collect();
        assert_eq!(
            sv.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            expect,
            "2^{k}"
        );
        assert_eq!(svecs, vecs, "2^{k}");
    }
}

#[test]
fn an_eigenproblem_whose_size_overflows_is_refused() {
    assert_eq!(
        symmetric_eigen(&[], 1 << 32, 10),
        Err(FactoriseError::Overflow("n x n"))
    );
}

/// The guardian's SVD case: a matrix scaled by 1e100 has the same singular values, scaled.
#[test]
fn the_svd_of_a_scaled_matrix_is_the_scaled_svd() {
    let dense = [
        1.0, 2.0, 0.0, 1.0, 0.0, 3.0, 1.0, 0.0, 2.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 4.0,
    ];
    let at = |f: f64| {
        let d: Vec<f64> = dense.iter().map(|x| x * f).collect();
        truncated_svd(&csr(4, 4, &d), 2, &BUDGET).unwrap().s
    };
    let (one, big) = (at(1.0), at(1e100));
    for (a, b) in one.iter().zip(&big) {
        assert!((b / 1e100 / a - 1.0).abs() < 1e-12, "{one:?} {big:?}");
    }
}

#[test]
fn the_truncated_svd_recovers_an_exact_low_rank_matrix() {
    let (m, n, r) = (30, 20, 3);
    let dense = low_rank(m, n, r);
    let svd = truncated_svd(&csr(m, n, &dense), r, &BUDGET).unwrap();
    assert_eq!((svd.rank, svd.u.len(), svd.s.len()), (r, m * r, r));
    assert!(svd.s.windows(2).all(|w| w[0] > w[1]));
    // U S Vᵀ reproduces A, with V = Aᵀ U S⁻¹; and U's columns are orthonormal
    let a = csr(m, n, &dense);
    let at_u = a.t_mul(&svd.u, r);
    for i in 0..m {
        for j in 0..n {
            let x: f64 = (0..r).map(|k| svd.u[i * r + k] * at_u[j * r + k]).sum();
            assert!((x - dense[i * n + j]).abs() < 1e-9, "{i} {j}");
        }
    }
    for p in 0..r {
        for q in 0..r {
            let d: f64 = (0..m).map(|i| svd.u[i * r + p] * svd.u[i * r + q]).sum();
            assert!((d - if p == q { 1.0 } else { 0.0 }).abs() < 1e-12);
        }
    }
}

#[test]
fn the_truncated_svd_is_deterministic_and_sign_fixed() {
    let dense = low_rank(25, 15, 4);
    let a = csr(25, 15, &dense);
    let one = truncated_svd(&a, 2, &BUDGET).unwrap();
    assert_eq!(one, truncated_svd(&a, 2, &BUDGET).unwrap());
    for c in 0..2 {
        let col: Vec<f64> = (0..25).map(|r| one.u[r * 2 + c]).collect();
        let big = col
            .iter()
            .cloned()
            .fold(0.0f64, |m, x| if x.abs() > m.abs() { x } else { m });
        assert!(big > 0.0);
    }
    // another seed gives the same subspace for an exact low-rank matrix
    let other = truncated_svd(&a, 4, &SvdBudget { seed: 9, ..BUDGET }).unwrap();
    let base = truncated_svd(&a, 4, &BUDGET).unwrap();
    for (x, y) in base.s.iter().zip(&other.s) {
        assert!((x - y).abs() < 1e-9 * x);
    }
}

#[test]
fn the_truncated_svd_refuses_impossible_ranks() {
    let a = csr(3, 2, &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
    assert_eq!(
        truncated_svd(&a, 0, &BUDGET),
        Err(FactoriseError::Rank {
            rank: 0,
            rows: 3,
            cols: 2
        })
    );
    assert!(matches!(
        truncated_svd(&a, 3, &BUDGET),
        Err(FactoriseError::Rank { .. })
    ));
    // a rank-1 matrix asked for rank 2: the basis loses a column
    let one = csr(3, 3, &[1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 3.0, 6.0, 9.0]);
    let budget = SvdBudget {
        oversample: 0,
        ..BUDGET
    };
    assert!(matches!(
        truncated_svd(&one, 2, &budget),
        Err(FactoriseError::RankDeficient { .. })
    ));
}

#[test]
fn cholesky_solves_a_positive_definite_system() {
    // H = A^T A + I for a fixed A: positive definite
    let a = [1.0, 2.0, 0.5, -1.0, 3.0, 1.5, 0.25, 0.0, 2.0];
    let mut h = vec![0.0; 9];
    for i in 0..3 {
        for j in 0..3 {
            h[i * 3 + j] = (0..3).map(|k| a[k * 3 + i] * a[k * 3 + j]).sum::<f64>()
                + if i == j { 1.0 } else { 0.0 };
        }
    }
    let want = [0.5, -2.0, 1.25];
    let g: Vec<f64> = (0..3)
        .map(|i| (0..3).map(|j| h[i * 3 + j] * want[j]).sum())
        .collect();
    let x = Cholesky::factor(&h, 3).unwrap().solve(&g).unwrap();
    for (x, w) in x.iter().zip(want) {
        assert!((x - w).abs() < 1e-12, "{x} vs {w}");
    }
}

#[test]
fn cholesky_refuses_what_is_not_positive_definite() {
    // indefinite: eigenvalues 3 and -1
    let pd = |h: &[f64]| Cholesky::factor(h, 2).map(|_| ());
    assert_eq!(
        pd(&[1.0, 2.0, 2.0, 1.0]),
        Err(FactoriseError::NotPositiveDefinite { row: 1 })
    );
    // singular
    assert_eq!(
        pd(&[1.0, 1.0, 1.0, 1.0]),
        Err(FactoriseError::NotPositiveDefinite { row: 1 })
    );
    assert_eq!(
        pd(&[f64::NAN, 0.0, 0.0, 1.0]),
        Err(FactoriseError::NotPositiveDefinite { row: 0 })
    );
    assert!(matches!(
        Cholesky::factor(&[1.0, 0.0, 0.0], 2),
        Err(FactoriseError::Shape { .. })
    ));
    let c = Cholesky::factor(&[2.0, 0.0, 0.0, 2.0], 2).unwrap();
    assert!(matches!(c.solve(&[1.0]), Err(FactoriseError::Shape { .. })));
    // n x n overflowing is a shape refusal, never a wrapped length
    assert!(matches!(
        Cholesky::factor(&[1.0], usize::MAX),
        Err(FactoriseError::Shape { .. })
    ));
}

/// `fit::values`' former `solve_spd` (deleted with #239), verbatim: the reference for the bitwise control below.
fn solve_spd_reference(h: &[f64], g: &[f64], d: usize) -> Vec<f64> {
    let mut l = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..=i {
            let mut s = h[i * d + j];
            for k in 0..j {
                s -= l[i * d + k] * l[j * d + k];
            }
            if i == j {
                l[i * d + i] = s.max(1e-300).sqrt();
            } else {
                l[i * d + j] = s / l[j * d + j];
            }
        }
    }
    let mut y = vec![0.0; d];
    for i in 0..d {
        let mut s = g[i];
        for k in 0..i {
            s -= l[i * d + k] * y[k];
        }
        y[i] = s / l[i * d + i];
    }
    let mut x = vec![0.0; d];
    for i in (0..d).rev() {
        let mut s = y[i];
        for k in i + 1..d {
            s -= l[k * d + i] * x[k];
        }
        x[i] = s / l[i * d + i];
    }
    x
}

/// Guardian, 931006ea: on a positive-definite system (every pivot above 1e-300), `Cholesky` computes the same
/// operations in the same order as the deleted `solve_spd`, so a Newton fit's steps are bit-identical; only a pivot
/// that is not positive (refused, not clamped) and a non-finite solution (refused) differ. Random SPD systems of
/// several sizes and conditionings.
#[test]
fn cholesky_is_bit_identical_to_the_deleted_solve_on_positive_definite_systems() {
    let mut s = 77u64;
    let mut rand = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    };
    for n in [1, 2, 3, 5, 8, 13] {
        for ridge in [1e-8, 1e-3, 1.0, 1e3] {
            let b: Vec<f64> = (0..n * n).map(|_| rand()).collect();
            let mut h = vec![0.0; n * n];
            for i in 0..n {
                for j in 0..n {
                    h[i * n + j] = (0..n).map(|k| b[i * n + k] * b[j * n + k]).sum::<f64>();
                }
                h[i * n + i] += ridge;
            }
            let g: Vec<f64> = (0..n).map(|_| rand()).collect();
            let x = Cholesky::factor(&h, n).unwrap().solve(&g).unwrap();
            let r = solve_spd_reference(&h, &g, n);
            assert!(
                x.iter().zip(&r).all(|(a, b)| a.to_bits() == b.to_bits()),
                "n {n} ridge {ridge}: {x:?} vs {r:?}"
            );
        }
    }
}
