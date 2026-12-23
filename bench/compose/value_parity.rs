//! Compare bounded solver trajectories on the existing values.rs fixture.
//! Emit all table bits, work, iteration and evaluation counts and stop reason.
//! Compare with the original driver at 8126ff61 under identical compiler settings.
use qlm_block::*;

fn main() {
    let m = bench_data::model(bench_data::Sizes::SMALL, false, 31);
    let seqs: Vec<_> = (0..25)
        .map(|i| bench_data::sentence(6 + i % 9, m.v, 300 + i as u64))
        .collect();
    let g = ReadGraph::build(&m, &seqs, &Policy::Threshold).unwrap();
    let v0: Vec<_> = (0..m.embed.rows()).flat_map(|k| m.embed.row(k)).collect();
    let j = (0..g.rows).max_by_key(|&j| g.consumers(j).0.len()).unwrap();
    for steps in [0, 1, 2, 3, 7, 16, 40] {
        for method in 0..5 {
            let mut w = Work::default();
            let mut v = v0.clone();
            let cache = if method % 2 == 0 { 0 } else { usize::MAX };
            let r = match method {
                0..=3 => g.row_apply(
                    j,
                    &mut v,
                    &v0,
                    &RowOpts {
                        method: if method < 2 {
                            Method::Newton
                        } else {
                            Method::Lbfgs { memory: 8 }
                        },
                        lambda: 0.05,
                        max_cached: cache,
                        tol: 1e-8,
                        max_steps: steps,
                    },
                    &mut w,
                ),
                _ => g.joint_lbfgs(&mut v, &v0, 0.05, 1e-8, steps, 8, &mut w),
            };
            let bits: Vec<_> = v.into_iter().map(f64::to_bits).collect();
            println!("{method} {steps} {r:?} {w:?} {bits:?}");
        }
    }
}
