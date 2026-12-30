//! Calibration of exact search. All reference code is assessment only.
use crate::{
    fault::{project, scene},
    graph::*,
    join::*,
    Rng,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::time::Instant;
#[derive(Serialize, Deserialize)]
pub struct Spec {
    pub seed: u64,
    pub k: usize,
    pub n: usize,
    pub labels: usize,
    pub tests: usize,
    pub len: usize,
    pub palate: usize,
    pub erase: usize,
    pub aliases: usize,
    pub reference: u64,
    pub budget: Limit,
}
#[derive(Serialize, Deserialize)]
pub struct Model {
    spec: Spec,
    fit: Fit,
}
pub fn alphabet(k: usize) -> Vec<E> {
    (0..k).map(E::At).collect()
}
fn fixture(s: &Spec, test: bool) -> (Vec<Case>, Vec<usize>) {
    let mut r = Rng(s.seed);
    let target = (0..s.len).map(|_| r.pick(s.k)).collect::<Vec<_>>();
    let e = chain(&alphabet(s.k), &target);
    let mut r = Rng(s.seed ^ if test { 986250311 } else { 456497581 });
    let data = (0..if test { s.tests } else { s.labels })
        .map(|i| {
            let mut g = scene(
                &mut r,
                s.k,
                if test { s.n + 17 } else { s.n },
                if test { 0 } else { s.palate },
                s.erase,
            );
            if !test && i < s.aliases {
                for j in 2..s.k {
                    g.arcs[j] = g.arcs[j % 2].clone()
                }
            }
            project(g, &e)
        })
        .collect();
    (data, target)
}
pub fn train(spec: Spec) -> Model {
    let (cases, _) = fixture(&spec, false);
    let b = Batch::new(cases.iter().map(|x| &x.obs));
    let fit = learn(&b, &alphabet(spec.k), spec.budget);
    Model { spec, fit }
}
fn enumerate(b: &Batch, n: usize, limit: u64) -> (bool, usize, u64, u64, u128) {
    let start = Instant::now();
    let mut total = 0;
    for d in 1..=n {
        let mut count = 0;
        let Some(size) = (b.maps.len() as u64).checked_pow(d as u32) else {
            break;
        };
        if size > limit - total {
            break;
        }
        for id in 0..size {
            total += 1;
            if b.q.iter().zip(&b.y).all(|(&x, &y)| {
                let mut key = id;
                let mut addr = x;
                for _ in 0..d {
                    addr = b.maps[key as usize % b.maps.len()][addr] as usize;
                    key /= b.maps.len() as u64
                }
                b.values[addr] == y
            }) {
                count += 1
            }
        }
        if count > 0 || d == n {
            return (true, d, count, total, start.elapsed().as_micros());
        }
    }
    (false, 0, 0, total, start.elapsed().as_micros())
}
pub fn test(m: Model) -> serde_json::Value {
    let s = &m.spec;
    let f = &m.fit;
    let (rows, truth) = fixture(s, false);
    let (test, _) = fixture(s, true);
    let b = Batch::new(rows.iter().map(|x| &x.obs));
    let (complete, d, exact, work, us) = enumerate(&b, s.budget.depth, s.reference);
    if complete {
        let row = f.log.last().unwrap();
        assert_eq!((row.length, row.matches), (d, exact))
    }
    let grades=f.solution.as_ref().map(|e|{
  let a=evaluate(&rows,e);let b=evaluate(&rows,&chain(&alphabet(s.k),&f.last));
  assert_eq!((a.hits,b.hits),(s.labels,s.labels));
  json!({"train":a,"test":evaluate(&test,e),"last":evaluate(&test,&chain(&alphabet(s.k),&f.last))})
 });
    json!({"exact":exact,"work":work,"enum_us":us,"complete":complete,"recovered":truth==f.first,"truth":truth,"scores":grades})
}
