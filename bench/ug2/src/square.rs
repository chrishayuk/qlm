//! Property panel for general graph transition composition, held apart from search.
use crate::{data::*, ports::Tables, program::*};
use serde::Deserialize;
use serde_json::json;
#[derive(Deserialize)]
pub struct Check {
    seed: u64,
    bounds: Vec<usize>,
    n: usize,
    ops: usize,
    max: usize,
}
fn random_tree(r: &mut Rng, level: usize) -> Decision {
    if level == 0 {
        return if r.pick(2) == 0 {
            Decision::Stop
        } else {
            Decision::More
        };
    }
    Decision::If(
        Atom {
            a: r.pick(5) as i8 - 2,
            b: r.pick(5) as i8 - 2,
        },
        Box::new(random_tree(r, level - 1)),
        Box::new(random_tree(r, level - 1)),
    )
}
pub fn test(c: Check) -> serde_json::Value {
    let mut r = Rng(c.seed);
    let words = words(2, "LRPN");
    let samples = (0..c.n)
        .map(|i| {
            let n = if i == 0 { 1 } else { 1 + r.pick(c.max) };
            Trial {
                text: (0..n).map(|_| r.pick(5) as u32 + 1).collect(),
                goal: 0,
                referent: 0,
                other: 0,
                trail: vec![],
                sham: 0,
                revoke: 0,
            }
        })
        .collect::<Vec<_>>();
    let ops = (0..c.ops)
        .map(|i| Code {
            before: words[r.pick(words.len())].clone(),
            jump: words[1 + r.pick(words.len() - 1)].clone(),
            after: words[r.pick(words.len())].clone(),
            guard: random_tree(&mut r, i % 3),
        })
        .collect::<Vec<_>>();
    let mut panels = vec![];
    for h in c.bounds {
        let first = r.pick(2) == 0;
        let build = |fast| Tables::build(&samples, &ops, h, c.n, fast);
        let a = build(first);
        let b = build(!first);
        let (base, fast) = if first { (b, a) } else { (a, b) };
        let checked = base.parity(&fast);
        panels.push(
            json!({"bound":h,"checked":checked,"nodes":base.nodes,"power_nodes":fast.nodes,
            "base_us":base.us,"power_us":fast.us,"first":first}),
        )
    }
    json!({"seed":c.seed,"ops":ops,"panels":panels})
}
