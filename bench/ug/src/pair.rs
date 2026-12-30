//! Backward search on pairs. Each pair may choose a different suffix.
//! These costs are for proposal ranking only, never for execution.
use crate::{
    graph::*,
    search::{atoms, Fit},
    world::Rng,
};
use std::collections::VecDeque;
pub struct Table {
    a: usize,
    b: usize,
    l: usize,
    r: usize,
    w: usize,
    d: Vec<u16>,
}
impl Table {
    pub fn cost(&self, state: &[usize]) -> i64 {
        let (x, y) = (state[self.a], state[self.b]);
        if x == 0 || y == 0 {
            return 64;
        }
        i64::from(self.d[(x - self.l) * self.w + y - self.r].min(64))
    }
}
pub fn tables(
    inp: &V,
    qa: &[(usize, usize)],
    bound: usize,
    mode: &str,
    seed: u64,
    f: &mut Fit,
) -> Vec<Table> {
    tables_with(
        inp,
        qa,
        bound,
        mode,
        seed,
        f,
        &crate::library::Bank::default(),
    )
}
pub fn tables_with(
    inp: &V,
    qa: &[(usize, usize)],
    bound: usize,
    mode: &str,
    seed: u64,
    f: &mut Fit,
    bank: &crate::library::Bank,
) -> Vec<Table> {
    if !mode.starts_with("pair") {
        return vec![];
    }
    let mut p = Plan::default();
    let mut options = atoms();
    if mode == "pair_maps" {
        if bank.exclusive {
            options.clear()
        }
        options.extend(bank.register(&mut p));
    }
    let dim = options.len();
    let ids: Vec<_> = options.iter().map(|s| p.path(s)).collect();
    let data = inp.data();
    let mut rng = Rng(seed ^ 0x812424);
    let mut inverse = vec![vec![vec![]; ids.len()]; data.len()];
    p.run(inp.clone(), bound, |_, sess| {
        for (j, id) in ids.into_iter().enumerate() {
            for (i, &x) in sess.value(0, id).unwrap().map().iter().enumerate().skip(1) {
                if x > 0 {
                    inverse[x as usize][j].push(i)
                }
                f.prep += 1;
            }
        }
    });
    f.nodes += p.n;
    f.edges += p.edges;
    let mut out = vec![];
    let n = qa.len();
    assert!(n >= 2);
    let mut order = (0..n).collect::<Vec<_>>();
    if mode == "pair_shuffle" {
        rng.shuffle(&mut order)
    }
    for i in 0..n {
        if mode != "pair_ring" && i % 2 == 1 {
            continue;
        }
        let (a, b) = (order[i], order[(i + 1) % n]);
        let (l, r) = (qa[a].0, qa[b].0);
        let end = |i: usize| qa.get(i + 1).map_or(data.len(), |p| p.0);
        let (h, w) = (end(a) - l, end(b) - r);
        assert!(h * w < 4_000_000);
        let mut d = vec![u16::MAX; h * w];
        let index = |x: usize, y: usize| (x - l) * w + y - r;
        let mut q = VecDeque::new();
        for x in l..l + h {
            if data[x][2] == data[qa[a].1][2] {
                for y in r..r + w {
                    if data[y][2] == data[qa[b].1][2] {
                        d[index(x, y)] = 0;
                        q.push_back((x, y));
                    }
                }
            }
        }
        let mut perm = (0..dim).collect::<Vec<_>>();
        if mode == "pair_wrong" || mode == "pair_bad" {
            rng.shuffle(&mut perm)
        }
        while let Some((x, y)) = q.pop_front() {
            let m = d[index(x, y)] + 1;
            for (j, &k) in perm.iter().enumerate() {
                for &u in &inverse[x][j] {
                    for &v in &inverse[y][k] {
                        f.prep += 1;
                        let slot = &mut d[index(u, v)];
                        if *slot > m {
                            *slot = m;
                            q.push_back((u, v))
                        }
                    }
                }
            }
        }
        f.cells += h * w;
        out.push(Table { a, b, l, r, w, d });
    }
    out
}
