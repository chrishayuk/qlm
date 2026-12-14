//! The probability-domain linear mixture (`qlm_block::mix::linear_in_probability`) gives, bit for bit, the
//! hand-written forms it replaced in the slot read, the copy read and the value read, on varied inputs. Each
//! reference below is the expression as it stood before the fold.
use qlm_block::mix::{linear_in_probability, Floor};

/// A deterministic stream in (0, 1).
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
}

fn log_dist(r: &mut Lcg, n: usize) -> Vec<f64> {
    let p: Vec<f64> = (0..n).map(|_| r.next().powi(3)).collect();
    let s: f64 = p.iter().sum();
    p.iter().map(|x| (x / s).ln()).collect()
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn the_slot_reads_form_bit_for_bit() {
    let mut r = Lcg(7);
    for case in 0..200 {
        let n = 3 + case % 40;
        let lp = log_dist(&mut r, n);
        let lam = r.next();
        let ids: Vec<usize> = (0..1 + case % 5)
            .map(|_| (r.next() * n as f64) as usize)
            .collect();
        let ps: Vec<f64> = ids.iter().map(|_| r.next() * 1e-3).collect();
        let s: f64 = ps.iter().sum();
        let mut p: Vec<f64> = lp.iter().map(|&l| (1.0 - lam) * l.exp()).collect();
        for (&i, &q) in ids.iter().zip(&ps) {
            p[i] += lam * (q / s);
        }
        let want: Vec<f64> = p.iter().map(|&x| x.max(1e-300).ln()).collect();
        let got = linear_in_probability(
            &lp,
            lam,
            ids.iter().zip(&ps).map(|(&i, &q)| (i, lam * (q / s))),
            Floor::Max(1e-300),
        );
        assert_eq!(bits(&got), bits(&want), "case {case}");
    }
}

#[test]
fn the_copy_reads_form_bit_for_bit() {
    let mut r = Lcg(11);
    for case in 0..200 {
        let n = 3 + case % 40;
        let row = log_dist(&mut r, n);
        let gate = r.next();
        let tiny = 1e-12;
        let copy: Vec<(u32, f64)> = (0..case % 6)
            .map(|_| ((r.next() * n as f64) as u32, r.next()))
            .collect();
        let mut pr: Vec<f64> = row.iter().map(|l| (1.0 - gate) * l.exp()).collect();
        for &(w, v) in &copy {
            pr[w as usize] += gate * v;
        }
        let want: Vec<f64> = pr.iter().map(|x| (x + tiny).ln()).collect();
        let got = linear_in_probability(
            &row,
            gate,
            copy.iter().map(|&(w, v)| (w as usize, gate * v)),
            Floor::Add(tiny),
        );
        assert_eq!(bits(&got), bits(&want), "case {case}");
    }
}

#[test]
fn the_value_reads_dense_forms_bit_for_bit() {
    let mut r = Lcg(13);
    for case in 0..200 {
        let n = 3 + case % 40;
        let lp = log_dist(&mut r, n);
        // q may be shorter or longer than lp: the old zip kept the outcomes both have
        let m = n + case % 3 - 1;
        let q: Vec<f64> = (0..m).map(|_| r.next()).collect();
        let (w, tot) = (r.next(), 1.0 + r.next() * 9.0);
        let k = n.min(m);
        let want: Vec<f64> = (lp.iter().zip(&q))
            .map(|(&l, &x)| ((1.0 - w) * l.exp() + w * x).ln())
            .collect();
        let got = linear_in_probability(
            &lp[..k],
            w,
            q[..k].iter().enumerate().map(|(i, &x)| (i, w * x)),
            Floor::None,
        );
        assert_eq!(bits(&got), bits(&want), "case {case}");
        let want: Vec<f64> = (lp.iter().zip(&q))
            .map(|(&l, &x)| ((1.0 - w) * l.exp() + w * x / tot).ln())
            .collect();
        let got = linear_in_probability(
            &lp[..k],
            w,
            q[..k].iter().enumerate().map(|(i, &x)| (i, w * x / tot)),
            Floor::None,
        );
        assert_eq!(bits(&got), bits(&want), "case {case}");
    }
}

#[test]
fn an_addition_outside_the_distribution_panics() {
    let r =
        std::panic::catch_unwind(|| linear_in_probability(&[0.0], 0.5, [(1, 0.1)], Floor::None));
    assert!(r.is_err());
}
