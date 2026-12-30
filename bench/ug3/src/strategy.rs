//! Derive typed, relative substitutions from successful expression revisions.
//! Statistics order proposed edits. They cannot supply a predicted reference.
use crate::{graph::*, revise::*, Rng};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    time::Instant,
};
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Patch {
    Arg(usize),
    Atom(usize),
    Pair(bool, Box<Patch>, Box<Patch>),
}
impl Patch {
    fn infer(old: &E, rhs: &E) -> Self {
        let mut vars = BTreeMap::new();
        old.walk(1, &mut vars);
        if let Some((&i, _)) = vars.iter().find(|(_, v)| ***v == *rhs) {
            return Self::Arg(i);
        }
        match rhs {
            E::At(k) => Self::Atom(*k),
            E::Or(a, b) | E::Then(a, b) => Self::Pair(
                matches!(rhs, E::Or(..)),
                Box::new(Self::infer(old, a)),
                Box::new(Self::infer(old, b)),
            ),
        }
    }
    fn apply(&self, vars: &BTreeMap<usize, &E>) -> Option<E> {
        match self {
            Self::Arg(i) => Some((*vars.get(i)?).clone()),
            Self::Atom(i) => Some(E::At(*i)),
            Self::Pair(or, a, b) => Some(a.apply(vars)?.link(&b.apply(vars)?, *or)),
        }
    }
}
pub fn context(x: &E, i: usize) -> (usize, usize) {
    let code = match x {
        E::At(_) => 0,
        E::Then(..) => 1,
        E::Or(..) => 2,
    };
    (code, if i == 1 { 2 } else { i % 2 })
}
#[derive(Serialize, Deserialize, Clone)]
pub struct Entry {
    pub key: (usize, usize),
    pub action: Patch,
    pub before: E,
    pub after: E,
}
pub fn extract(tree: &E, z: &Stats) -> Option<Entry> {
    let mut sites = BTreeMap::new();
    tree.walk(1, &mut sites);
    if z.initial == 0 || z.left > 0 {
        return None;
    }
    let i = z.best_site?;
    let before = sites[&i].clone();
    let after = z.replacement.clone()?;
    let action = Patch::infer(&before, &after);
    let mut vars = BTreeMap::new();
    before.walk(1, &mut vars);
    assert_eq!(action.apply(&vars), Some(after.clone()));
    Some(Entry {
        key: context(&before, i),
        action,
        before,
        after,
    })
}
pub struct Memory {
    by_key: BTreeMap<(usize, usize), BTreeMap<Patch, usize>>,
    marginal: BTreeMap<Patch, usize>,
    exact: BTreeMap<(E, E), usize>,
}
impl Memory {
    pub fn learn(hist: &[Entry], shuffle: Option<u64>) -> Self {
        let mut out = Self {
            by_key: BTreeMap::new(),
            marginal: BTreeMap::new(),
            exact: BTreeMap::new(),
        };
        let mut keys = hist.iter().map(|x| x.key).collect::<Vec<_>>();
        if let Some(seed) = shuffle {
            Rng(seed).perm(&mut keys)
        }
        for (x, k) in hist.iter().zip(keys) {
            *out.by_key
                .entry(k)
                .or_default()
                .entry(x.action.clone())
                .or_default() += 1;
            *out.marginal.entry(x.action.clone()).or_default() += 1;
            *out.exact
                .entry((x.before.clone(), x.after.clone()))
                .or_default() += 1;
        }
        out
    }
    fn candidates(&self, i: usize, old: &E) -> BTreeMap<E, (usize, usize)> {
        let mut known = BTreeMap::new();
        old.walk(1, &mut known);
        let mut rows = BTreeMap::new();
        let c = self.by_key.get(&context(old, i));
        for (p, &count) in &self.marginal {
            if let Some(v) = p.apply(&known) {
                let entry = rows.entry(v).or_insert((0, 0));
                entry.0 += c.and_then(|hist| hist.get(p)).copied().unwrap_or(0);
                entry.1 += count;
            }
        }
        rows
    }
}
#[derive(Serialize, Deserialize, Clone)]
pub struct Selection {
    pub count: usize,
    pub initial: usize,
    pub left: usize,
    pub site: Option<usize>,
    pub tree: E,
    pub first: Option<usize>,
    pub tested: usize,
}
#[derive(Serialize, Deserialize)]
pub struct Strategies {
    pub direct_us: u128,
    pub direct_nodes: u64,
    pub direct_count: usize,
    pub fits: BTreeMap<String, Vec<Selection>>,
    pub initial: usize,
    pub eligible: usize,
    pub all: usize,
    pub choices: usize,
    pub macros: usize,
    pub hits: usize,
    pub rank_us: u128,
    pub preparation_us: u128,
    pub audit_us: u128,
    pub nodes: u64,
}
struct Candidate {
    site: usize,
    j: usize,
    d: usize,
    size: usize,
    feasible: bool,
    cnt: usize,
    pop: usize,
    perm: usize,
    literal: usize,
}
pub fn rank(
    b: &Batch,
    e: &E,
    history: &[Entry],
    caps: &[usize],
    seed: u64,
    max: usize,
) -> Strategies {
    use std::cmp::Reverse;
    let t = Instant::now();
    let (lazy, direct_nodes, direct_count) = direct(b, e, history, caps);
    let direct_us = t.elapsed().as_micros();
    let t = Instant::now();
    let terms = proposals(e, b.maps.len(), true);
    let (maps, n, _) = effects(b, &terms);
    let mut sites = BTreeMap::new();
    e.walk(1, &mut sites);
    let idx = terms
        .iter()
        .enumerate()
        .map(|(i, t)| (t, i))
        .collect::<BTreeMap<_, _>>();
    let trace = sites
        .iter()
        .map(|(&i, x)| (i, maps[idx[x]].clone()))
        .collect::<Nodes>();
    let z = b.loss(&trace[&1]);
    let support = obligations(b, e, &trace);
    let preparation_us = t.elapsed().as_micros();
    let t = Instant::now();
    let prior = Memory::learn(history, None);
    let fake = Memory::learn(history, Some(seed ^ (407 << 40)));
    let mut cand = vec![];
    for (&i, &old) in &sites {
        let eligible = floor(&support[&i]) == 0;
        let rows = prior.candidates(i, old);
        let shuffled = fake.candidates(i, old);
        for (j, v) in terms.iter().enumerate() {
            if v == old {
                continue;
            }
            let (cnt, pop) = rows.get(v).copied().unwrap_or_default();
            let perm = shuffled.get(v).map_or(0, |x| x.0);
            let literal = prior
                .exact
                .get(&(old.clone(), v.clone()))
                .copied()
                .unwrap_or(0);
            cand.push(Candidate {
                site: i,
                j,
                d: distance(old, v),
                size: old.cost(),
                feasible: eligible,
                cnt,
                pop,
                perm,
                literal,
            })
        }
    }
    assert!(cand.len() <= max);
    let mut ranks = BTreeMap::new();
    for method in [
        "learned",
        "frequency",
        "shuffled",
        "literal",
        "random",
        "structure",
        "ungated",
        "naive",
        "patterns",
    ] {
        let mut order = (0..cand.len()).collect::<Vec<_>>();
        if method == "random" {
            Rng(seed ^ (409 << 40)).perm(&mut order)
        } else {
            order.sort_unstable_by_key(|&v| {
                let a = &cand[v];
                let votes = match method {
                    "learned" | "ungated" => a.cnt,
                    "frequency" => a.pop,
                    "shuffled" => a.perm,
                    "literal" => a.literal,
                    "patterns" => usize::from(a.pop > 0),
                    _ => 0,
                };
                let relax = if matches!(method, "ungated" | "naive") {
                    false
                } else {
                    !a.feasible
                };
                let back = if matches!(method, "learned" | "shuffled" | "ungated") {
                    a.pop
                } else {
                    0
                };
                (
                    relax,
                    Reverse(votes),
                    Reverse(back),
                    a.d,
                    a.size,
                    a.site,
                    a.j,
                )
            });
            if method == "structure" {
                order.sort_by_key(|&v| {
                    (
                        !cand[v].feasible,
                        cand[v].d,
                        cand[v].size,
                        cand[v].site,
                        cand[v].j,
                    )
                })
            }
        }
        ranks.insert(method, order);
    }
    let rank_us = t.elapsed().as_micros();
    let t = Instant::now();
    let losses = cand
        .iter()
        .map(|c| loss(b, &support[&c.site], &maps[c.j]))
        .collect::<Vec<_>>();
    let mut fits = BTreeMap::new();
    for (method, order) in ranks {
        let mut rows = vec![];
        for cap in caps {
            let mut s = Selection {
                count: *cap,
                initial: z,
                left: z,
                site: None,
                tree: e.clone(),
                first: None,
                tested: 0,
            };
            for &j in order.iter().take(*cap) {
                if s.left == 0 {
                    break;
                }
                s.tested += 1;
                if losses[j] < s.left {
                    s.site = Some(cand[j].site);
                    s.left = losses[j];
                    s.tree = e.replace(cand[j].site, &terms[cand[j].j]);
                    if s.left == 0 {
                        s.first = Some(s.tested)
                    }
                }
            }
            rows.push(s)
        }
        fits.insert(method.to_string(), rows);
    }
    fits.insert("direct".into(), lazy);
    let unique = fits
        .values()
        .flatten()
        .map(|x| &x.tree)
        .collect::<BTreeSet<_>>();
    let terms = unique.iter().map(|e| (*e).clone()).collect::<Vec<_>>();
    let (exec, _, _) = effects(b, &terms);
    let verify = terms.into_iter().zip(exec).collect::<BTreeMap<_, _>>();
    for f in fits.values().flatten() {
        assert_eq!(f.left, b.loss(&verify[&f.tree]))
    }
    Strategies {
        direct_us,
        direct_nodes,
        direct_count,
        fits,
        initial: z,
        all: cand.len(),
        eligible: cand.iter().filter(|a| a.feasible).count(),
        choices: prior.marginal.len(),
        macros: cand.iter().filter(|x| x.pop > 0).count(),
        hits: losses.iter().filter(|&&v| v == 0).count(),
        preparation_us,
        rank_us,
        audit_us: t.elapsed().as_micros(),
        nodes: n,
    }
}

fn direct(b: &Batch, e: &E, history: &[Entry], caps: &[usize]) -> (Vec<Selection>, u64, usize) {
    use std::cmp::Reverse;
    let mem = Memory::learn(history, None);
    let mut sites = BTreeMap::new();
    e.walk(1, &mut sites);
    let parts = sites.values().map(|x| (**x).clone()).collect::<Vec<_>>();
    let (vals, n, _) = effects(b, &parts);
    let now = sites.keys().copied().zip(vals).collect::<Nodes>();
    let initial = b.loss(&now[&1]);
    let need = obligations(b, e, &now);
    let mut list = vec![];
    for (&i, &old) in &sites {
        if floor(&need[&i]) != 0 {
            continue;
        }
        for (term, (context, total)) in mem.candidates(i, old) {
            if term != *old {
                list.push((
                    Reverse(context),
                    Reverse(total),
                    distance(old, &term),
                    old.cost(),
                    i,
                    term,
                ))
            }
        }
    }
    let generated = list.len();
    list.sort_unstable();
    list.truncate(*caps.iter().max().unwrap());
    let actions = list.iter().map(|x| x.5.clone()).collect::<Vec<_>>();
    let (maps, k, _) = effects(b, &actions);
    let mut found = vec![];
    for &count in caps {
        let mut s = Selection {
            initial,
            left: initial,
            site: None,
            tree: e.clone(),
            first: None,
            tested: 0,
            count,
        };
        for (row, m) in list.iter().zip(&maps).take(count) {
            if s.left == 0 {
                break;
            }
            s.tested += 1;
            let i = row.4;
            let err = loss(b, &need[&i], m);
            if err < s.left {
                s.left = err;
                s.site = Some(i);
                s.tree = e.replace(i, &row.5);
                if err == 0 {
                    s.first = Some(s.tested)
                }
            }
        }
        found.push(s)
    }
    (found, n + k, generated)
}
