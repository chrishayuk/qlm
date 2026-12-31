use super::{visit, Count, Prepared, Program, Result, Use, Work, OPS};
use serde::{Deserialize, Serialize};
#[derive(Clone, Copy, Serialize, Deserialize, Debug)]
pub(crate) struct Allocation {
    pub bg: f64,
    pub pool: bool,
    pub local: bool,
    pub weight: f64,
}
pub(crate) const RAW: Allocation = Allocation {
    bg: 0.,
    pool: false,
    local: true,
    weight: 0.5,
};
const WEIGHTS: [f64; 9] = [0.0625, 0.25, 0.5, 0.75, 0.9375, -0.25, -0.5, -1., -2.];
pub(super) fn valid_weight(w: f64) -> bool {
    WEIGHTS.contains(&w)
}
fn alpha(n: usize, d: usize, w: f64) -> f64 {
    if n == 0 {
        0.
    } else if w >= 0. {
        w
    } else {
        n as f64 / (n as f64 - w * d as f64)
    }
}
pub(super) fn merged((h, l): &(Count, Count), local: bool) -> Count {
    h.iter()
        .zip(l)
        .map(|(&x, &y)| if local { x + y } else { x })
        .collect()
}
fn stats(c: &Count) -> (usize, usize) {
    (c.iter().sum(), c.iter().filter(|&&x| x > 0).count())
}
pub(super) fn mix(base: &[f64], votes: &Count, w: f64) -> Vec<f64> {
    let (n, d) = stats(votes);
    let a = alpha(n, d, w);
    base.iter()
        .zip(votes)
        .map(|(p, &x)| (1. - a) * p + a * x as f64 / n.max(1) as f64)
        .collect()
}
pub(super) fn row(prior: &[f64], counts: &(Count, Count), a: Allocation) -> Vec<f64> {
    let bg = prior
        .iter()
        .map(|p| a.bg * p + (1. - a.bg) / prior.len() as f64)
        .collect::<Vec<_>>();
    mix(&bg, &merged(counts, a.local), a.weight)
}
#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct Rule {
    pub prog: Program,
    pub weight: f64,
    pub gain: f64,
    pub check: f64,
    // The public receipt records qualification. The resolved graph additionally
    // gates execution on promotion, standing and dependency availability.
    pub active: bool,
    #[serde(skip)]
    pub executable: bool,
    pub candidates: usize,
    pub offers: Vec<(Use, f64, f64)>,
    pub first_gain: f64,
    pub scans: u64,
}
#[derive(Serialize, Deserialize)]
pub(crate) struct Policy {
    pub first: Use,
    pub allocation: Allocation,
    pub proposed: Allocation,
    #[serde(skip)]
    pub accepted: bool,
    pub gain: f64,
    pub check: f64,
    pub rules: Vec<Rule>,

    pub cases: [usize; 2],
}
fn allocate(
    p: &Prepared,
    docs: &[&[u8]],
    first: Use,
    work: &mut Work,
    stop: &dyn Fn() -> bool,
) -> Result<(Allocation, f64, f64, [usize; 2])> {
    let mut grid = vec![];
    for local in [true, false] {
        for pool in [false, true] {
            for bg in [0., 0.5, 1.] {
                for weight in WEIGHTS {
                    grid.push((
                        Allocation {
                            bg,
                            pool,
                            local,
                            weight,
                        },
                        [0.; 2],
                    ))
                }
            }
        }
    }
    let mut cases = [0; 2];
    let split = docs.len() * 3 / 5;
    visit(p, docs, stop, |q, [s, _, _, y]| {
        let k = (s >= split) as usize;
        cases[k] += 1;
        let raw = q.votes(&[first], false, work, false);
        let pooled = if q.p.lex.bucket(*q.prefix.last().unwrap()) == 0 {
            q.votes(&[first], true, work, false)
        } else {
            raw.clone()
        };
        let summary = [&raw, &pooled].map(|v| {
            [false, true].map(|l| {
                let c = merged(v, l);
                let (n, d) = stats(&c);
                (n, d, c[y] as f64 / n.max(1) as f64)
            })
        });
        let unif = 1. / q.p.lex.v as f64;
        let (n, d, r) = summary[0][1];
        let baseline = unif + alpha(n, d, 0.5) * (r - unif);
        for (a, g) in &mut grid {
            let (n, d, r) = summary[a.pool as usize][a.local as usize];
            let bg = unif + a.bg * (q.p.prior[y] - unif);
            let w = alpha(n, d, a.weight);
            g[k] += (((1. - w) * bg + w * r) / baseline).log2();
        }
    })?;
    let (a, g) = grid
        .into_iter()
        .reduce(|x, y| if y.1[0] > x.1[0] { y } else { x })
        .unwrap();
    Ok((a, g[0], g[1], cases))
}
pub(crate) fn extensions(parent: &[Use]) -> impl Iterator<Item = Use> + '_ {
    (1..=3)
        .filter(|lag| !parent.iter().any(|d| d.lag == *lag))
        .flat_map(|lag| OPS.map(|op| Use { lag, op }))
}
fn proposals(parent: &Program) -> Vec<Program> {
    extensions(parent)
        .map(|u| {
            let mut v = parent.clone();
            v.push(u);
            v
        })
        .collect()
}
pub(super) fn search(
    p: &Prepared,
    docs: &[&[u8]],
    policy: &Policy,
    work: &mut Work,
    stop: &dyn Fn() -> bool,
) -> Result<Rule> {
    let first = vec![policy.first];
    let a = policy.allocation;
    let parent = if policy.rules.len() == 1 {
        &policy.rules[0].prog
    } else {
        &first
    };
    let mut options = proposals(parent);
    let mut totals = vec![[[0.; 2]; 9]; options.len()];
    let split = docs.len() * 3 / 5;
    let start = work.inspected;
    visit(p, docs, stop, |q, [story, _, _, y]| {
        let check = (story >= split) as usize;
        let mut base = row(&q.p.prior, &q.votes(&first, a.pool, work, false), a);
        if parent.len() > 1 {
            let rule = &policy.rules[0];
            let v = q.votes(&rule.prog, a.pool, work, false);
            base = mix(&base, &merged(&v, true), rule.weight)
        }
        for (opt, g) in options.iter().zip(&mut totals) {
            let prog = opt;
            let c = merged(&q.votes(prog, a.pool, work, false), true);
            let (n, d) = stats(&c);
            if n == 0 {
                continue;
            }
            for (&w, out) in WEIGHTS.iter().zip(g) {
                let u = alpha(n, d, w);
                let delta = |i: usize| (1. - u + u * c[i] as f64 / n as f64 / base[i]).log2();
                out[check] += delta(y);
            }
        }
    })?;

    let mut best = (0, 0);
    for i in 0..options.len() {
        for j in 0..WEIGHTS.len() {
            if totals[i][j][0] > totals[best.0][best.1][0] {
                best = (i, j)
            }
        }
    }
    let [gain, check] = totals[best.0][best.1];
    let candidates = options.len();
    let offers = options
        .iter()
        .zip(&totals)
        .map(|(v, t)| {
            let [d, c] = *t.iter().max_by(|a, b| a[0].total_cmp(&b[0])).unwrap();
            (*v.last().unwrap(), d, c)
        })
        .collect();
    let prog = options.swap_remove(best.0);
    Ok(Rule {
        prog,
        offers,
        weight: WEIGHTS[best.1],
        gain,
        check,
        active: gain > 12. && check > 0.,
        executable: false,
        candidates,
        first_gain: totals[0]
            .iter()
            .map(|x| x[0])
            .fold(f64::NEG_INFINITY, f64::max),
        scans: work.inspected - start,
    })
}
pub(super) fn learn(
    p: &Prepared,
    docs: &[&[u8]],
    op: u8,
    work: &mut Work,
    stop: &dyn Fn() -> bool,
) -> Result<Policy> {
    let first = Use { lag: 1, op };
    let (proposed, gain, check, cases) = allocate(p, docs, first, work, stop)?;
    let accepted = gain > 12. && check > 0.;
    let allocation = if accepted { proposed } else { RAW };
    let mut policy = Policy {
        first,
        allocation,
        accepted,
        proposed,
        gain,
        check,
        rules: vec![],

        cases,
    };
    let first_rule = search(p, docs, &policy, work, stop)?;
    policy.rules.push(first_rule);
    if policy.rules[0].active {
        let r = search(p, docs, &policy, work, stop)?;
        policy.rules.push(r)
    }
    Ok(policy)
}
