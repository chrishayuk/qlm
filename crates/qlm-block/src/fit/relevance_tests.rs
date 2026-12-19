use super::*;

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
}

fn embedding(v: usize, d: usize, seed: u64) -> Matrix {
    let mut s = seed;
    Matrix::new(v, d, (0..v * d).map(|_| lcg(&mut s)).collect()).unwrap()
}

fn corpus(v: usize, n: usize, seed: u64) -> Vec<Vec<usize>> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            let l = 1 + ((lcg(&mut s) + 1.0) * 6.0) as usize;
            (0..l)
                .map(|_| (((lcg(&mut s) + 1.0) / 2.0) * v as f64) as usize % v)
                .collect()
        })
        .collect()
}

const SPEC: InputSpec = InputSpec {
    dq: 3,
    norm_floor: 1e-12,
};
const BANDS3: [usize; 3] = [1, 3, 7];
const RIDGE: f64 = 1e-3;

/// The reference's direct form: every pair's feature row, accumulated into XᵀX and Xᵀy.
fn direct(inp: &Inputs, a: &Matrix, sentences: &[Vec<usize>]) -> Relevance {
    let (d, q) = (inp.ein().cols(), inp.eq1().cols());
    let p = q * q + BANDS;
    let (mut xtx, mut xty) = (vec![0.0; p * p], vec![0.0; p]);
    for s in sentences {
        let (seq, cur) = seq_cur(s, inp.end(), inp.start());
        let l = seq.len();
        if l < 3 {
            continue;
        }
        for t in 0..l {
            for j in 0..t.saturating_sub(1) {
                let (ec, ey, ej) = (
                    inp.ein().row(cur[t]),
                    inp.ein().row(seq[t]),
                    inp.ein().row(seq[j]),
                );
                let tgt: f64 = (0..d)
                    .map(|o| {
                        let z = a.row(d)[o] + (0..d).map(|i| ec[i] * a.row(i)[o]).sum::<f64>();
                        (ey[o] - z) * ej[o]
                    })
                    .sum();
                let (qt, kj) = (inp.eq1().row(cur[t]), inp.eq1().row(seq[j]));
                let mut x = vec![0.0; p];
                for a1 in 0..q {
                    for b1 in 0..q {
                        x[a1 * q + b1] = qt[a1] * kj[b1];
                    }
                }
                x[q * q + band(t - 1 - j, &BANDS3)] = 1.0;
                for i in 0..p {
                    xty[i] += x[i] * tgt;
                    for k in 0..p {
                        xtx[i * p + k] += x[i] * x[k];
                    }
                }
            }
        }
    }
    let w = ridge_solve(xtx, p, RIDGE).unwrap().solve(&xty).unwrap();
    Relevance {
        m: Matrix::new(q, q, w[..q * q].to_vec()).unwrap(),
        bb: [w[q * q], w[q * q + 1], w[q * q + 2], w[q * q + 3]],
    }
}

fn close(a: &[f64], b: &[f64], tol: f64) -> f64 {
    let scale = b.iter().fold(0.0f64, |m, x| m.max(x.abs())).max(1.0);
    let err = a
        .iter()
        .zip(b)
        .fold(0.0f64, |m, (x, y)| m.max((x - y).abs()))
        / scale;
    assert!(err < tol, "relative difference {err:e}");
    err
}

#[test]
fn running_sums_form_the_reference_system() {
    // long sentences too, so the band beyond the last threshold is exercised
    let (v, d) = (9, 5);
    let e = embedding(v, d, 1);
    let mut sents = corpus(v, 40, 2);
    sents.push((0..20).map(|i| i % v).collect());
    let inp = inputs(&e, &sents, SPEC).unwrap();
    let a = baseline_map(&inp, &sents, RIDGE).unwrap();
    let got = relevance(&inp, &a, &sents, BANDS3, RIDGE).unwrap();
    let want = direct(&inp, &a, &sents);
    close(got.m.data(), want.m.data(), 1e-9);
    close(&got.bb, &want.bb, 1e-9);
}

#[test]
fn inputs_follow_the_reference_layout() {
    let (v, d) = (4, 3);
    let e = embedding(v, d, 3);
    let sents = vec![vec![1, 2], vec![3], vec![], vec![1]];
    let inp = inputs(
        &e,
        &sents,
        InputSpec {
            dq: 2,
            norm_floor: 1e-12,
        },
    )
    .unwrap();
    assert_eq!((inp.ein().rows(), inp.ein().cols()), (v + 2, d));
    assert_eq!((inp.eq1().rows(), inp.eq1().cols()), (v + 2, 3));
    for w in 0..v {
        let n: f64 = inp.ein().row(w).iter().map(|x| x * x).sum();
        assert!((n - 1.0).abs() < 1e-12, "row {w} normalised");
    }
    assert!(inp.ein().row(v).iter().all(|&x| x == 0.0), "END is zero");
    // START: the normalised mean of the first words 1, 3, 1 (the empty sentence has none)
    let mut st = vec![0.0; d];
    for &w in &[1, 3, 1] {
        for (s, x) in st.iter_mut().zip(inp.ein().row(w)) {
            *s += x / 3.0;
        }
    }
    let n = st.iter().map(|x| x * x).sum::<f64>().sqrt();
    for (x, y) in inp.ein().row(v + 1).iter().zip(&st) {
        assert!((x - y / n).abs() < 1e-15);
    }
    for r in 0..v + 2 {
        assert_eq!(inp.eq1().row(r)[2], 1.0, "the ones column");
    }
    // END's addressing row: zeros under the floor, then 1
    assert_eq!(inp.eq1().row(v), &[0.0, 0.0, 1.0]);
}

#[test]
fn the_baseline_map_solves_its_normal_equations() {
    let (v, d) = (7, 4);
    let e = embedding(v, d, 4);
    let sents = corpus(v, 30, 5);
    let inp = inputs(&e, &sents, SPEC).unwrap();
    let a = baseline_map(&inp, &sents, RIDGE).unwrap();
    assert_eq!((a.rows(), a.cols()), (d + 1, d));
    // the gradient of the ridge objective is zero at A: (X1 + r I) A = XY
    let n = d + 1;
    let (mut x1, mut xy) = (vec![0.0; n * n], vec![0.0; n * d]);
    for s in &sents {
        let (seq, cur) = seq_cur(s, inp.end(), inp.start());
        for (&y, &u) in seq.iter().zip(&cur) {
            let mut c = inp.ein().row(u).to_vec();
            c.push(1.0);
            for i in 0..n {
                for j in 0..n {
                    x1[i * n + j] += c[i] * c[j];
                }
                for j in 0..d {
                    xy[i * d + j] += c[i] * inp.ein().row(y)[j];
                }
            }
        }
    }
    let r = RIDGE * (0..n).map(|i| x1[i * n + i]).sum::<f64>() / n as f64;
    for i in 0..n {
        for j in 0..d {
            let lhs: f64 = (0..n)
                .map(|k| (x1[i * n + k] + if i == k { r } else { 0.0 }) * a.row(k)[j])
                .sum();
            assert!((lhs - xy[i * d + j]).abs() < 1e-9 * xy[i * d + j].abs().max(1.0));
        }
    }
}

#[test]
fn deterministic() {
    let e = embedding(8, 4, 6);
    let sents = corpus(8, 25, 7);
    let run = || {
        let inp = inputs(&e, &sents, SPEC).unwrap();
        let a = baseline_map(&inp, &sents, RIDGE).unwrap();
        relevance(&inp, &a, &sents, BANDS3, RIDGE).unwrap()
    };
    let (x, y) = (run(), run());
    assert_eq!(
        x.m.data().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        y.m.data().iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(x.bb.map(f64::to_bits), y.bb.map(f64::to_bits));
}

/// Guardian, 931006ea: an `ein` of one row underflowed `rows() - 2` in `baseline_map`, and an `eq1` of fewer rows
/// than `ein` read out of range in `relevance`. One check, in [`Inputs::new`], refuses both before any read, with
/// the other shapes; a well-formed pair is the control.
#[test]
fn inputs_are_checked_once_before_any_read() {
    let m = |r: usize, c: usize, x: f64| Matrix::new(r, c, vec![x; r * c]).unwrap();
    let shape = |what, r, c| Err(RelevanceError::Shape(what, r, c));
    assert_eq!(
        Inputs::new(m(1, 3, 0.5), m(1, 3, 0.5)),
        shape(tables::EIN, 1, 3)
    );
    assert_eq!(
        Inputs::new(m(2, 3, 0.5), m(2, 3, 0.5)),
        shape(tables::EIN, 2, 3)
    );
    assert_eq!(
        Inputs::new(m(7, 3, 0.5), m(6, 3, 0.5)),
        shape(tables::EQ1_ROWS, 6, 3)
    );
    assert_eq!(
        Inputs::new(m(7, 3, 0.5), m(7, 1, 0.5)),
        shape(tables::EQ1_COLS, 7, 1)
    );
    assert_eq!(
        Inputs::new(m(7, 3, 0.5), m(7, 5, 0.5)),
        shape(tables::EQ1_COLS, 7, 5)
    );
    // a non-finite table cannot reach the check: a Matrix holds finite values only
    assert!(Matrix::new(1, 2, vec![0.5, f64::NAN]).is_err());
    assert!(Matrix::new(1, 2, vec![f64::INFINITY, 0.5]).is_err());
    // the control: the tables `inputs` builds pass the same check (it builds them through it)
    let e = embedding(5, 3, 8);
    let sents = corpus(5, 10, 9);
    let inp = inputs(&e, &sents, SPEC).unwrap();
    let again = Inputs::new(inp.ein().clone(), inp.eq1().clone()).unwrap();
    assert_eq!(again, inp);
    assert!(baseline_map(&again, &sents, RIDGE).is_ok());
}

/// Guardian, 931006ea (recommended): with bands `[1, 3, 50]` and every sentence shorter than 50, no pair is beyond
/// the last threshold; the beyond band's bias was the solve of rounding (5.69e-15). It is exactly 0, as the
/// reference's all-zero feature column gives; the other bands are unchanged in kind (fitted, not zero).
#[test]
fn an_empty_beyond_band_is_exactly_zero() {
    let e = embedding(5, 3, 8);
    let sents = corpus(5, 10, 9);
    assert!(sents.iter().all(|s| s.len() + 1 < 50));
    let inp = inputs(&e, &sents, SPEC).unwrap();
    let a = baseline_map(&inp, &sents, RIDGE).unwrap();
    let r = relevance(&inp, &a, &sents, [1, 3, 50], RIDGE).unwrap();
    assert_eq!(r.bb[3], 0.0, "{:?}", r.bb);
    assert!(r.bb[..3].iter().all(|&b| b != 0.0), "{:?}", r.bb);
}

#[test]
fn refusals() {
    let e = embedding(5, 3, 8);
    let sents = corpus(5, 10, 9);
    let bad = |s: InputSpec| inputs(&e, &sents, s).unwrap_err();
    assert_eq!(
        bad(InputSpec {
            dq: 0,
            norm_floor: 1e-12
        }),
        RelevanceError::Dq { dq: 0, d: 3 }
    );
    assert_eq!(
        bad(InputSpec {
            dq: 4,
            norm_floor: 1e-12
        }),
        RelevanceError::Dq { dq: 4, d: 3 }
    );
    assert!(matches!(
        bad(InputSpec {
            dq: 2,
            norm_floor: 0.0
        }),
        RelevanceError::Setting(..)
    ));
    assert_eq!(
        inputs(&e, &[vec![1, 5]], SPEC).unwrap_err(),
        RelevanceError::WordOutOfRange { sentence: 0, id: 5 }
    );
    assert_eq!(
        inputs(&e, &[vec![]], SPEC).unwrap_err(),
        RelevanceError::NoFirstWord
    );
    let inp = inputs(&e, &sents, SPEC).unwrap();
    let a = baseline_map(&inp, &sents, RIDGE).unwrap();
    for b in [[0, 3, 7], [3, 3, 7], [1, 7, 3]] {
        assert_eq!(
            relevance(&inp, &a, &sents, b, RIDGE).unwrap_err(),
            RelevanceError::Bands(b)
        );
    }
    assert!(matches!(
        relevance(&inp, &a, &sents, BANDS3, -1.0),
        Err(RelevanceError::Setting(..))
    ));
    assert!(matches!(
        baseline_map(&inp, &sents, f64::NAN),
        Err(RelevanceError::Setting(..))
    ));
    // sentences of one word are 2 tokens with END: no pair
    assert_eq!(
        relevance(&inp, &a, &[vec![1], vec![2]], BANDS3, RIDGE).unwrap_err(),
        RelevanceError::NoPairs
    );
    let wrong = Matrix::new(2, 2, vec![0.0; 4]).unwrap();
    assert!(matches!(
        relevance(&inp, &wrong, &sents, BANDS3, RIDGE),
        Err(RelevanceError::Shape(..))
    ));
}
