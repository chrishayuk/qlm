//! One row times the readout, as a generation step needs it. The matrix library first copies the
//! whole weight matrix into its packed layout, which pays off over many rows and is most of the
//! cost for one. This walks the weights in place.
//!
//! **The same bits as the library** on aarch64, where its kernel is always the fused one: each
//! output accumulates from zero by fused multiply-adds in row order, over blocks of [`BLOCK`]
//! weight rows, and each block's sum is then added to the output. Elsewhere the library picks its
//! kernel (fused or not) at run time, so the caller uses the library there.
//!
//! This holds for the library as locked and built by default. Its build variables
//! `MATMUL_SGEMM_KC` (the block size it also uses for f64 on aarch64) and `MMTEST_FEATURE` can
//! change its sums; the test below fails in a build where they, or an upgrade, do.

/// The library's inner block (its `KC` for f64).
const BLOCK: usize = 256;

/// out (v) += x (dd) . w (dd x v, row-major).
pub(super) fn add_product(x: &[f64], w: &[f64], out: &mut [f64]) {
    let v = out.len();
    assert_eq!(w.len(), x.len() * v);
    if v == 0 {
        return;
    }
    let mut acc = vec![0.0; v];
    for (x, w) in x.chunks(BLOCK).zip(w.chunks(BLOCK * v)) {
        acc.fill(0.0);
        let ((fours, rest), mut ws) = (x.as_chunks::<4>(), w.chunks_exact(4 * v));
        for (x, w) in fours.iter().zip(&mut ws) {
            let (a, w) = w.split_at(v);
            let (b, w) = w.split_at(v);
            let (c, d) = w.split_at(v);
            for ((((s, a), b), c), d) in acc.iter_mut().zip(a).zip(b).zip(c).zip(d) {
                let t = x[1].mul_add(*b, x[0].mul_add(*a, *s));
                *s = x[3].mul_add(*d, x[2].mul_add(*c, t));
            }
        }
        for (x, w) in rest.iter().zip(ws.remainder().chunks_exact(v)) {
            for (s, w) in acc.iter_mut().zip(w) {
                *s = x.mul_add(*w, *s);
            }
        }
        for (o, s) in out.iter_mut().zip(&acc) {
            *o += s;
        }
    }
}

#[cfg(all(test, target_arch = "aarch64"))]
mod tests {
    use crate::bench_data::lcg;

    /// Every output bit equals the library's, for widths around its block and unroll sizes.
    #[test]
    fn equals_the_matrix_library_bit_for_bit() {
        let mut s = 7;
        for dd in [1, 2, 3, 4, 5, 63, 192, 255, 256, 257, 259, 512, 700] {
            for v in [1, 2, 3, 4, 5, 7, 8, 9, 1023, 1024, 1025, 2051] {
                // magnitudes over many orders, so that the order of summation shows
                let mut r = |n: usize| -> Vec<f64> {
                    (0..n)
                        .map(|_| lcg(&mut s) * 10f64.powi((lcg(&mut s) * 6.0) as i32))
                        .collect()
                };
                let (mut x, w, bias) = (r(dd), r(dd * v), r(v));
                x[dd / 2] = 0.0;
                let (mut a, mut b) = (bias.clone(), bias);
                super::add_product(&x, &w, &mut a);
                super::super::add_product(&x, 1, dd, &w, v, &mut b);
                let bits = |z: &[f64]| z.iter().map(|z| z.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&a), bits(&b), "dd {dd}, v {v}");
            }
        }
    }
}
