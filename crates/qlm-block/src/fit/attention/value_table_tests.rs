//! Tests of the value table ([`AttnStep::with_values`]).

use super::tests::{assert_close, case, lcg, naive_attend, naive_pairs, Case, LENS};
use super::*;

fn bits_eq(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// A case with a random value table of width dv, and a credit g of width dv.
fn with_random_values(c: &Case, dv: usize, seed: u64) -> (AttnStep, Vec<f64>, Vec<f64>) {
    let mut s = seed;
    let rows = c.st.rows;
    let vals: Vec<f64> = (0..rows * dv).map(|_| 3.0 * lcg(&mut s)).collect();
    let g: Vec<f64> = (0..c.st.n() * dv).map(|_| lcg(&mut s)).collect();
    let st = c.st.clone().with_values(vals.clone(), dv).unwrap();
    (st, vals, g)
}

#[test]
fn values_equal_to_emb_are_bit_identical_to_the_default() {
    let c = case(&LENS, vec![1, 3, 7], false, 41);
    let (d, v) = (c.st.d, c.words + 1);
    let st = c.st.clone().with_values(c.st.emb.clone(), d).unwrap();
    assert!(st.has_values() && !c.st.has_values());
    assert_eq!((st.dv(), c.st.dv()), (d, d));
    assert!(bits_eq(&st.read(&c.p), &c.st.read(&c.p)));
    assert!(bits_eq(&st.states(&c.p), &c.st.states(&c.p)));
    assert!(bits_eq(&st.grad(&c.p, &c.g), &c.st.grad(&c.p, &c.g)));
    let mut s = 43u64;
    let w: Vec<f64> = (0..(2 * d + 1) * v).map(|_| lcg(&mut s)).collect();
    assert_eq!(
        st.loss(&c.p, &w, v).to_bits(),
        c.st.loss(&c.p, &w, v).to_bits()
    );
    let ((f1, g1), (f0, g0)) = (st.loss_grad(&c.p, &w, v), c.st.loss_grad(&c.p, &w, v));
    assert_eq!(f1.to_bits(), f0.to_bits());
    assert!(bits_eq(&g1, &g0));
}

#[test]
fn separate_values_read_and_states() {
    let c = case(&LENS, vec![1, 3, 7], false, 47);
    let dv = 5;
    let (st, vals, _) = with_random_values(&c, dv, 53);
    // read = Σ α VAL[k], against the pair-by-pair reference's weights
    let nv = naive_pairs(&c.st);
    let (al, _) = naive_attend(&c.st, &nv, &c.p);
    let mut r = vec![0.0; st.n() * dv];
    for i in 0..al.len() {
        for x in 0..dv {
            r[nv.pos[i] * dv + x] += al[i] * vals[nv.k[i] * dv + x];
        }
    }
    let got = st.read(&c.p);
    assert_eq!(got.len(), st.n() * dv);
    assert_close(&got, &r, 1e-13, "read");
    // states stay [EMB[q]; embedding read]
    assert!(bits_eq(&st.states(&c.p), &c.st.states(&c.p)));
    // an augmented table [EMB; VAL] reads [default read; VAL read], column for column
    let d = c.st.d;
    let aug: Vec<f64> = (0..c.st.rows)
        .flat_map(|k| {
            c.st.embv(k)
                .iter()
                .chain(&vals[k * dv..(k + 1) * dv])
                .copied()
        })
        .collect::<Vec<_>>();
    let sa = c.st.clone().with_values(aug, d + dv).unwrap();
    let ra = sa.read(&c.p);
    let (r0, r1) = (c.st.read(&c.p), got);
    for i in 0..st.n() {
        assert!(bits_eq(
            &ra[i * (d + dv)..i * (d + dv) + d],
            &r0[i * d..(i + 1) * d]
        ));
        assert!(bits_eq(
            &ra[i * (d + dv) + d..(i + 1) * (d + dv)],
            &r1[i * dv..(i + 1) * dv]
        ));
    }
}

/// f(p) = Σ g · read(p) (g n x dv) is linear in the read, so its gradient is grad(p, g).
fn check_values_finite_differences(c: &Case, dv: usize, seed: u64) {
    let (st, _, g) = with_random_values(c, dv, seed);
    let f = |p: &[f64]| dot(&g, &st.read(p));
    let gr = st.grad(&c.p, &g);
    let h = 1e-6;
    for i in 0..st.n_params() {
        let mut pp = c.p.clone();
        pp[i] += h;
        let mut pm = c.p.clone();
        pm[i] -= h;
        let fd = (f(&pp) - f(&pm)) / (2.0 * h);
        assert!(
            (fd - gr[i]).abs() < 1e-7 * (1.0 + gr[i].abs()),
            "dv {dv}, p[{i}]: fd {fd} vs {}",
            gr[i]
        );
    }
}

#[test]
fn separate_values_gradient_matches_finite_differences() {
    let c = case(&LENS, vec![1, 3, 7], false, 59);
    check_values_finite_differences(&c, 5, 61);
    check_values_finite_differences(&c, 1, 67);
    check_values_finite_differences(&c, 12, 71);
    let lens: Vec<usize> = (0..10).map(|i| 4 + (i * 11) % 23).collect();
    let c = case(&lens, vec![1, 3, 7, 15, 31, 63], true, 73);
    check_values_finite_differences(&c, 9, 79);
}

#[test]
fn separate_values_gradient_is_linear_in_the_value_pathways() {
    // grad with VAL = [EMB; X] and g = [g_e; g_x] is grad_EMB(g_e) + grad_X(g_x)
    let c = case(&LENS, vec![1, 3, 7], false, 83);
    let dv = 4;
    let (sx, vals, gx) = with_random_values(&c, dv, 89);
    let d = c.st.d;
    let aug: Vec<f64> = (0..c.st.rows)
        .flat_map(|k| {
            c.st.embv(k)
                .iter()
                .chain(&vals[k * dv..(k + 1) * dv])
                .copied()
        })
        .collect::<Vec<_>>();
    let sa = c.st.clone().with_values(aug, d + dv).unwrap();
    let ga: Vec<f64> = (0..c.st.n())
        .flat_map(|i| {
            c.g[i * d..(i + 1) * d]
                .iter()
                .chain(&gx[i * dv..(i + 1) * dv])
                .copied()
        })
        .collect::<Vec<_>>();
    let sum: Vec<f64> =
        c.st.grad(&c.p, &c.g)
            .iter()
            .zip(sx.grad(&c.p, &gx))
            .map(|(a, b)| a + b)
            .collect();
    assert_close(&sa.grad(&c.p, &ga), &sum, 1e-13, "grad");
}

#[test]
fn rejects_bad_value_tables() {
    let c = case(&[5, 6], vec![1, 3, 7], false, 97);
    let rows = c.st.rows;
    let ok = vec![0.5; rows * 3];
    assert!(c.st.clone().with_values(ok.clone(), 3).is_ok());
    // wrong row count, dv 0, empty, a width that does not divide
    assert!(c
        .st
        .clone()
        .with_values(vec![0.5; (rows - 1) * 3], 3)
        .is_err());
    assert!(c
        .st
        .clone()
        .with_values(vec![0.5; (rows + 1) * 3], 3)
        .is_err());
    assert!(c.st.clone().with_values(vec![], 0).is_err());
    assert!(c.st.clone().with_values(ok.clone(), 0).is_err());
    assert!(c.st.clone().with_values(ok.clone(), 4).is_err());
    // non-finite entries
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut v = ok.clone();
        v[7] = bad;
        let e = c.st.clone().with_values(v, 3).unwrap_err();
        assert!(e.contains("row 2, column 1"), "{e}");
    }
}

#[test]
#[should_panic(expected = "g must be n x dv")]
fn rejects_g_of_the_embedding_width_with_values() {
    let c = case(&[5, 6], vec![1, 3, 7], false, 101);
    let (st, _, _) = with_random_values(&c, 3, 103);
    st.grad(&c.p, &c.g); // c.g is n x d, not n x dv
}

#[test]
#[should_panic(expected = "g must be n x dv")]
fn rejects_g_of_the_value_width_without_values() {
    let c = case(&[5, 6], vec![1, 3, 7], false, 107);
    c.st.grad(&c.p, &vec![0.0; c.st.n() * (c.st.d + 1)]);
}

#[test]
#[should_panic(expected = "refuse a value table")]
fn loss_refuses_differing_values() {
    let c = case(&[5, 6], vec![1, 3, 7], false, 109);
    let (st, _, _) = with_random_values(&c, c.st.d, 113);
    let v = c.words + 1;
    st.loss(&c.p, &vec![0.0; (2 * c.st.d + 1) * v], v);
}

#[test]
#[should_panic(expected = "refuse a value table")]
fn loss_grad_refuses_differing_values() {
    let c = case(&[5, 6], vec![1, 3, 7], false, 127);
    let (st, _, _) = with_random_values(&c, 2, 131);
    let v = c.words + 1;
    st.loss_grad(&c.p, &vec![0.0; (2 * c.st.d + 1) * v], v);
}
