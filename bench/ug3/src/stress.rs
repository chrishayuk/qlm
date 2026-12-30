//! Training support and the boundary intervention, with damaged executable priors.
use crate::{
    cover::Test,
    egraph::{size, Code, Op},
    fuse::{fit, Config, Round},
    graph::*,
    relay::{acquire, assess, target, School},
    Rng,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
#[derive(Serialize, Deserialize)]
struct Entry {
    varied: bool,
    run: Round,
}
#[derive(Serialize, Deserialize)]
pub struct Model {
    cfg: Config,
    school: School,
    damaged: Vec<Code>,
    fits: Vec<Entry>,
}
fn damage(code: &mut Code, r: &mut Rng) {
    fn change(j: &mut usize, r: &mut Rng) {
        *j = (*j + 1 + r.pick(3)) % 4
    }
    fn edit(t: &mut Test, r: &mut Rng) {
        match t {
            Test::Is(p, _) | Test::Present(p) => {
                for j in p {
                    change(j, r)
                }
            }
            Test::Always => (),
        }
    }
    for op in code {
        match op {
            Op::Move(j) => change(j, r),
            Op::Iter(q) => {
                change(&mut q.step, r);
                edit(&mut q.check, r)
            }
            Op::Cond(t, a, b) => {
                edit(t, r);
                damage(a, r);
                damage(b, r)
            }
        }
    }
}
fn extend(c: &mut Case, axes: &[usize], count: usize, marker: bool) {
    let g = &mut c.obs.graph;
    let mut u = g.root;
    if marker {
        g.values[u] = 8001
    }
    for j in 0..count {
        let n = g.values.len();
        assert_eq!(g.arcs[axes[1]][u], 0);
        g.values.push(9001 + j as u32);
        for a in &mut g.arcs {
            a.push(0)
        }
        g.arcs[axes[1]][u] = n as u32 + 1;
        g.arcs[axes[0]][n] = u as u32 + 1;
        u = n;
    }
}
pub fn train(cfg: Config) -> Model {
    let c = &cfg.setup.cfg;
    let school = acquire(c);
    let mut damaged = school.bank.clone();
    let mut rng = Rng(c.course.seed ^ 0x4812ba);
    for (d, s) in damaged.iter_mut().zip(&school.bank) {
        damage(d, &mut rng);
        assert_eq!(size(s), size(d))
    }
    let mut fits = vec![];
    for varied in [false, true] {
        let mut mix = vec![];
        for kind in &cfg.setup.kinds {
            let (mut rows, axes) = target(c, kind, false);
            if varied && kind == "long" {
                let mut counts = (0..rows.len()).map(|i| i % 4).collect::<Vec<_>>();
                Rng(c.course.seed ^ 0x1515).perm(&mut counts);
                for (row, n) in rows.iter_mut().zip(counts) {
                    extend(row, &axes, n, false)
                }
            }
            mix.extend(rows)
        }
        Rng(c.course.seed ^ 0xec23b5).perm(&mut mix);
        for arm in &cfg.arms {
            let bank = if arm == "damaged" {
                &damaged
            } else {
                &school.bank
            };
            fits.push(Entry {
                varied,
                run: fit(&cfg, &mix, bank, arm),
            });
        }
    }
    Model {
        cfg,
        school,
        damaged,
        fits,
    }
}
pub fn test(m: Model) -> serde_json::Value {
    let mut results = vec![];
    for kind in &m.cfg.setup.kinds {
        let (rows, axes) = target(&m.cfg.setup.cfg, kind, true);
        let regimes = if kind == "long" {
            vec![
                ("plain", 0, false),
                ("one", 1, false),
                ("seven", 7, false),
                ("mark", 0, true),
                ("both", 7, true),
            ]
        } else {
            vec![("symbolic", 0, false)]
        };
        for (name, n, marker) in regimes {
            let mut panel = rows.clone();
            for c in &mut panel {
                extend(c, &axes, n, marker)
            }
            let measures = m
                .fits
                .iter()
                .map(|entry| assess(&panel, &entry.run.code, None))
                .collect::<Vec<_>>();
            results.push(json!({"name":name,"scores":measures,"answer":panel.iter().map(|x|x.target).collect::<Map>()}))
        }
    }
    json!(results)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn extension_preserves_root_and_address() {
        let mut row = crate::stream::row(vec![2, 3, 4], 2, 1);
        extend(&mut row, &[0, 1, 2, 3], 7, true);
        let g = &row.obs.graph;
        assert_eq!(g.root, 2);
        assert_eq!(g.values[2], 8001);
        assert_eq!(g.values[0], row.obs.answer);
        assert_eq!(g.arcs[1][9], 0);
        assert_eq!(g.arcs[0][9], 9);
        assert_eq!(g.arcs[1][2], 4);
    }
}
