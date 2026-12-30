//! Discrete induction of guarded reads. Gains are computed by exact
//! intersections of training-response masks and observed applicability.
use crate::{graph::*, revise::effects};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, HashMap},
    time::Instant,
};
pub type Path = Vec<usize>;
type Bits = Vec<u64>;
#[derive(Serialize, Deserialize, Clone, Copy)]
pub struct Limits {
    pub lexical: bool,
    pub depth: usize,
    pub reach: usize,
    pub guards: usize,
    pub clauses: usize,
    pub support: usize,
    pub gain: usize,
    pub literals: usize,
    pub checks: usize,
}
#[derive(Serialize, Deserialize, Clone, PartialEq, Eq, Debug)]
pub enum Test {
    Always,
    Present(Path),
    Is(Path, u32),
}
#[derive(Serialize, Deserialize, Clone, PartialEq, Eq, Debug)]
pub enum Emit {
    Read(Path),
    Word(u32),
}
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Rule {
    pub guard: Test,
    pub action: Emit,
    pub gain: usize,
    pub support: usize,
    pub changes: usize,
}
#[derive(Default, Serialize, Deserialize)]
pub struct List {
    pub rules: Vec<Rule>,
    pub n: usize,
    pub hits: usize,
    pub valid: usize,
    pub plans: usize,
    pub lanes: usize,
    pub proposals: usize,
    pub choices: usize,
    pub tests: usize,
    pub checks: usize,
    pub clipped: bool,
    pub assemble_us: u128,
    pub fit_us: u128,
}
struct Pattern {
    cond: Test,
    mask: Bits,
    size: usize,
    cost: usize,
}
struct Reply {
    out: Emit,
    hit: Bits,
    defined: Bits,
    cost: usize,
}
fn set(m: &mut [u64], i: usize) {
    m[i / 64] |= 1 << (i % 64)
}
fn count(m: &[u64]) -> usize {
    m.iter().map(|u| u.count_ones() as usize).sum()
}
fn universe(n: usize) -> Bits {
    let mut v = vec![!0; n.div_ceil(64)];
    if !n.is_multiple_of(64) {
        *v.last_mut().unwrap() = (1 << (n % 64)) - 1
    }
    v
}
struct Invent {
    patterns: Vec<Pattern>,
    answers: Vec<Reply>,
    seen: HashMap<Bits, usize>,
    used: HashMap<(Bits, Bits), usize>,
    lim: Limits,
}
impl Invent {
    fn add_guard(&mut self, cond: Test, mask: Bits, cost: usize, z: &mut List) {
        let size = count(&mask);
        if size < self.lim.support && !matches!(cond, Test::Always) {
            return;
        }
        if let Some(&j) = self.seen.get(&mask) {
            if self.patterns[j].cost > cost {
                self.patterns[j] = Pattern {
                    cond,
                    mask,
                    size,
                    cost,
                }
            }
            return;
        }
        if self.patterns.len() >= self.lim.guards {
            z.clipped = true;
            return;
        }
        self.seen.insert(mask.clone(), self.patterns.len());
        self.patterns.push(Pattern {
            cond,
            mask,
            size,
            cost,
        })
    }
    fn add_output(&mut self, out: Emit, hit: Bits, defined: Bits, cost: usize) {
        if count(&hit) == 0 {
            return;
        }
        let sig = (hit.clone(), defined.clone());
        if let Some(&i) = self.used.get(&sig) {
            if self.answers[i].cost > cost {
                self.answers[i] = Reply {
                    out,
                    hit,
                    defined,
                    cost,
                }
            }
        } else {
            self.used.insert(sig, self.answers.len());
            self.answers.push(Reply {
                out,
                hit,
                defined,
                cost,
            })
        }
    }
    fn observe(&mut self, b: &Batch, path: &Path, ids: &Map, z: &mut List) {
        let n = b.y.len().div_ceil(64);
        let mut hit = vec![0; n];
        let mut defined = hit.clone();
        let mut buckets = BTreeMap::<u32, Vec<usize>>::new();
        for (i, &a) in ids.iter().enumerate() {
            if a == 0 {
                continue;
            }
            let w = b.values[a as usize];
            set(&mut defined, i);
            if w == b.y[i] {
                set(&mut hit, i)
            }
            buckets.entry(w).or_default().push(i)
        }
        self.add_output(Emit::Read(path.clone()), hit, defined.clone(), path.len());
        self.add_guard(Test::Present(path.clone()), defined, path.len() + 1, z);
        if !self.lim.lexical {
            return;
        }
        for (v, pos) in buckets {
            if pos.len() < self.lim.support {
                continue;
            }
            let mut mask = vec![0; n];
            for i in pos {
                set(&mut mask, i)
            }
            self.add_guard(Test::Is(path.clone(), v), mask, path.len() + 2, z)
        }
    }
    fn catalogue(&mut self, b: &Batch, axes: &[usize], z: &mut List) {
        let lim = self.lim;
        let n = b.y.len();
        assert!(lim.reach > 0 && lim.guards > 0 && lim.clauses > 0);
        let ops = axes.iter().copied().map(E::At).collect::<Vec<_>>();
        let (maps, nodes, _) = effects(b, &ops);
        z.plans = nodes as usize;
        self.add_guard(Test::Always, universe(n), 0, z);
        let root: Map = b.q.iter().map(|&x| x as u32).collect();
        let mut seen = HashMap::new();
        seen.insert(root.clone(), 0);
        let mut queue = vec![(vec![], root)];
        for i in 0..lim.reach {
            if i == queue.len() {
                break;
            }
            let (path, ids) = &queue[i];
            self.observe(b, path, ids, z);
            if queue[i].0.len() >= lim.depth {
                continue;
            }
            for (j, map) in maps.iter().enumerate() {
                z.proposals += 1;
                let next = queue[i].1.iter().map(|&u| map[u as usize]).collect::<Map>();
                if next.iter().all(|&x| x == 0) || seen.contains_key(&next) {
                    continue;
                }
                if queue.len() == lim.reach {
                    z.clipped = true;
                    break;
                }
                let mut p = queue[i].0.clone();
                p.push(axes[j]);
                seen.insert(next.clone(), queue.len());
                queue.push((p, next))
            }
        }
        z.lanes = queue.len();
        let mut freq = BTreeMap::new();
        for &t in &b.y {
            assert!(t > 0);
            *freq.entry(t).or_insert(0usize) += 1
        }
        let mut lits = freq.into_iter().collect::<Vec<_>>();
        lits.sort_by_key(|x| std::cmp::Reverse(x.1));
        for (word, _) in lits.into_iter().take(lim.literals) {
            let mut hit = vec![0; n.div_ceil(64)];
            for (i, &v) in b.y.iter().enumerate() {
                if word == v {
                    set(&mut hit, i)
                }
            }
            self.add_output(Emit::Word(word), hit, universe(n), 2)
        }
        z.choices = self.answers.len();
        z.tests = self.patterns.len()
    }
    fn select(&self, z: &mut List) {
        let lim = self.lim;
        let mut ok = vec![0u64; z.n.div_ceil(64)];
        let mut valid = ok.clone();
        for t in 0..lim.clauses {
            let mut winner = None;
            for (i, g) in self.patterns.iter().enumerate() {
                if t == 0 && i > 0 {
                    break;
                }
                for (j, o) in self.answers.iter().enumerate() {
                    if z.checks == lim.checks {
                        z.clipped = true;
                        break;
                    }
                    z.checks += 1;
                    let mut gain = 0i64;
                    for (h, &m) in g.mask.iter().enumerate() {
                        gain += (m & o.hit[h]).count_ones() as i64
                            - (m & ok[h] & o.defined[h]).count_ones() as i64
                    }
                    if gain < if t == 0 { 1 } else { lim.gain as i64 } {
                        continue;
                    }
                    let rank = (-gain, g.cost + o.cost, i, j);
                    if winner.is_none_or(|v| rank < v) {
                        winner = Some(rank)
                    }
                }
                if z.checks == lim.checks {
                    break;
                }
            }
            let Some((loss, _, i, j)) = winner else { break };
            let g = &self.patterns[i];
            let o = &self.answers[j];
            let mut changes = 0;
            for (h, &m) in g.mask.iter().enumerate() {
                let live = m & o.defined[h];
                changes += live.count_ones() as usize;
                ok[h] = (ok[h] & !live) | (m & o.hit[h]);
                valid[h] |= live
            }
            z.rules.push(Rule {
                guard: g.cond.clone(),
                action: o.out.clone(),
                gain: (-loss) as usize,
                support: g.size,
                changes,
            });
            z.hits += (-loss) as usize;
            if z.hits == z.n || z.checks == lim.checks {
                break;
            }
        }
        z.valid = count(&valid);
        assert_eq!(z.hits, count(&ok))
    }
}
pub fn induce(b: &Batch, axes: &[usize], lim: Limits) -> List {
    let t = Instant::now();
    let mut z = List {
        n: b.y.len(),
        ..List::default()
    };
    let mut inv = Invent {
        patterns: vec![],
        answers: vec![],
        seen: HashMap::new(),
        used: HashMap::new(),
        lim,
    };
    inv.catalogue(b, axes, &mut z);
    z.assemble_us = t.elapsed().as_micros();
    inv.select(&mut z);
    z.fit_us = t.elapsed().as_micros();
    z
}
