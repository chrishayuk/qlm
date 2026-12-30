//! Finite-domain elimination of unsupported action proposals. Search summaries
//! borrow the actual training graph's partial maps. No action table is exported.
use super::*;
#[derive(Serialize, Default)]
struct Work {
    searches: usize,
    edge_tests: u64,
    passes: usize,
    pruned: usize,
    failed: usize,
    cut: bool,
    first_support: Vec<usize>,
    solutions: usize,
    checks: usize,
    us: u128,
}
struct Constraint {
    seq: Vec<usize>,
    q: usize,
    hi: usize,
    goals: Vec<usize>,
}
struct Problem<'a> {
    stride: usize,
    maps: Vec<&'a [u32]>,
    eqs: Vec<Constraint>,
    policy: &'a str,
    limit: usize,
    iterations: usize,
    costs: &'a [u32],
}
type Domain = Vec<Vec<usize>>;
impl Problem<'_> {
    fn support(&self, row: &Constraint, sets: &mut Domain, w: &mut Work) -> bool {
        let mut reachable = vec![vec![row.q]];
        let n = row.hi - row.q;
        let mut ok = vec![false; n];
        for (i, &slot) in row.seq.iter().enumerate() {
            let mut hit = vec![];
            ok.fill(false);
            for &op in &sets[slot] {
                let f = self.maps[i * self.stride + op];
                for &from in reachable.last().unwrap() {
                    w.edge_tests += 1;
                    let to = f[from] as usize;
                    if to != 0 && !ok[to - row.q] {
                        ok[to - row.q] = true;
                        hit.push(to);
                    }
                }
            }
            if hit.is_empty() {
                return false;
            }
            reachable.push(hit);
        }
        if !row.goals.iter().any(|&x| ok[x - row.q]) {
            return false;
        }
        if self.policy == "infer_forward" {
            return true;
        }
        ok.fill(false);
        for &x in &row.goals {
            ok[x - row.q] = true;
        }
        for (i, &slot) in row.seq.iter().enumerate().rev() {
            let old = sets[slot].len();
            let mut prefix = vec![false; n];
            sets[slot].retain(|&op| {
                let f = self.maps[i * self.stride + op];
                let mut needed = false;
                for &from in &reachable[i] {
                    w.edge_tests += 1;
                    let to = f[from] as usize;
                    if to != 0 && ok[to - row.q] {
                        needed = true;
                        prefix[from - row.q] = true;
                    }
                }
                needed
            });
            w.pruned += old - sets[slot].len();
            if sets[slot].is_empty() {
                return false;
            }
            ok = prefix;
        }
        true
    }
    fn solve(&self, mut dom: Domain, w: &mut Work, solutions: &mut Vec<Vec<usize>>) {
        let lb = |d: &Domain| {
            d.iter()
                .map(|v| v.iter().map(|&i| self.costs[i]).min().unwrap())
                .sum::<u32>()
        };
        let best = if self.costs.is_empty() {
            None
        } else {
            solutions
                .first()
                .map(|v| v.iter().map(|&i| self.costs[i]).sum::<u32>())
        };
        if best.is_some_and(|b| lb(&dom) > b) {
            return;
        }
        if w.searches >= self.limit || solutions.len() >= self.limit {
            w.cut = true;
            return;
        }
        w.searches += 1;
        for _ in 0..self.iterations {
            w.passes += 1;
            let old = dom.iter().map(Vec::len).sum::<usize>();
            for row in &self.eqs {
                if !self.support(row, &mut dom, w) {
                    w.failed += 1;
                    return;
                }
            }
            if dom.iter().map(Vec::len).sum::<usize>() == old {
                break;
            }
        }
        if w.searches == 1 {
            w.first_support = dom.iter().map(Vec::len).collect();
        }
        if best.is_some_and(|b| lb(&dom) > b) {
            return;
        }
        let branch = dom
            .iter()
            .enumerate()
            .filter(|(_, v)| v.len() > 1)
            .min_by_key(|(_, v)| v.len());
        if let Some((k, items)) = branch {
            for &a in items {
                let mut child = dom.clone();
                child[k] = vec![a];
                self.solve(child, w, solutions);
                if w.cut {
                    break;
                }
            }
        } else {
            // At a pass bound, recheck with all assignments fixed.
            if self.eqs.iter().all(|row| self.support(row, &mut dom, w)) {
                if best.is_some_and(|b| lb(&dom) < b) {
                    solutions.clear()
                }
                solutions.push(dom.into_iter().map(|x| x[0]).collect());
                w.solutions += 1;
            }
        }
    }
}
fn checkpoint(cfg: &Config, train: &[Prompt], mode: &str) -> (Checkpoint, serde_json::Value) {
    let started = Instant::now();
    let depth = match mode {
        "infer_short" => 2,
        "infer_long" => 4,
        _ => 3,
    };
    let mut vocab = vec![];
    for x in train {
        for c in &x.cues {
            if !vocab.contains(c) {
                vocab.push(*c)
            }
        }
    }
    let alphabet = if mode == "infer_noeq" {
        b"LRFTUD".as_slice()
    } else {
        ALPHA
    };
    let mut names = vec!["I".to_string()];
    let mut last = vec![String::new()];
    for _ in 0..depth {
        let next = last
            .iter()
            .flat_map(|s| alphabet.iter().map(move |&c| format!("{s}{}", c as char)))
            .collect::<Vec<_>>();
        names.extend(next.iter().cloned());
        last = next;
    }
    if mode == "infer_reverse" {
        names[1..].reverse()
    }
    let mut p = Plan::default();
    let ids = names.iter().map(|w| p.path(w)).collect::<Vec<_>>();
    let cases = train.iter().map(|x| x.obs.clone()).collect::<Vec<_>>();
    let (obs, mut qa) = pack(&cases);
    if mode == "infer_corrupt" {
        // Rotate response positions within each example, preserving its vocabulary.
        for i in 0..qa.len() {
            let end = qa.get(i + 1).map_or(obs.data().len(), |x| x.0);
            let (q, y) = qa[i];
            qa[i].1 = if y + 1 == end { q } else { y + 1 };
        }
    }
    let mut found = vec![];
    let mut stats = vec![];
    p.run(obs, cfg.repeat, |_, sess| {
        let data = sess.value(0, INPUT).unwrap().data();
        for back in [false, true] {
            let mut eqs = vec![];
            for (i, (&(q, y), x)) in qa.iter().zip(train).enumerate() {
                let hi = qa.get(i + 1).map_or(data.len(), |p| p.0);
                let goals = (q..hi).filter(|&k| data[k][2] == data[y][2]).collect();
                let mut seq = x
                    .cues
                    .iter()
                    .map(|v| vocab.iter().position(|n| n == v).unwrap())
                    .collect::<Vec<_>>();
                if back {
                    seq.reverse()
                }
                eqs.push(Constraint { seq, q, hi, goals });
            }
            eqs.sort_by_key(|e| e.seq.len());
            let pb = Problem {
                costs: &[],
                stride: 0,
                maps: ids
                    .iter()
                    .map(|&id| sess.value(0, id).unwrap().map())
                    .collect(),
                eqs,
                policy: mode,
                limit: cfg.batch,
                iterations: cfg.depth,
            };
            let mut w = Work::default();
            let now = Instant::now();
            let mut solutions = vec![];
            pb.solve(
                vec![(0..names.len()).collect(); vocab.len()],
                &mut w,
                &mut solutions,
            );
            for assignment in solutions {
                found.push((
                    assignment
                        .iter()
                        .map(|&x| if x == 0 { 0 } else { names[x].len() })
                        .sum::<usize>(),
                    back,
                    assignment,
                ));
            }
            w.us = now.elapsed().as_micros();
            stats.push(w)
        }
    });
    found.sort();
    let mut lib = Bank {
        pieces: vec![],
        exclusive: true,
    };
    let model = found.first().map(|(_, back, assignment)| {
        let choices = assignment
            .iter()
            .map(|&x| {
                if x == 0 {
                    return 1;
                }
                if !lib.pieces.contains(&names[x]) {
                    lib.pieces.push(names[x].clone());
                }
                2 + lib.pieces.iter().position(|v| v == &names[x]).unwrap()
            })
            .collect();
        Hyp {
            back: *back,
            choices,
        }
    });
    if let Some(h) = &model {
        for x in train {
            let a = graph(x, &vocab, &lib, std::slice::from_ref(h));
            a.p.run(a.obs, cfg.repeat, |_, sess| {
                let target = if mode == "infer_corrupt" {
                    (x.obs.gold + 1) % x.obs.rows.iter().map(Vec::len).sum::<usize>() + 1
                } else {
                    x.obs.gold + 1
                };
                let data = sess.value(0, INPUT).unwrap().data();
                let k = sess.value(0, a.outputs[0]).unwrap().map()[1] as usize;
                assert_ne!(k, 0);
                assert_eq!(data[k][2], data[target][2]);
            });
            stats[usize::from(h.back)].checks += 1;
        }
    }
    let work = json!({"us":started.elapsed().as_micros(),"nodes":p.n,"edges":p.edges,"passes":stats,"count":train.len(),"candidates":names.len()});
    (
        Checkpoint {
            model,
            vocab,
            library: lib,
            mode: mode.into(),
            count: train.len(),
            left: found.len(),
        },
        work,
    )
}
pub(super) fn run(cfg: &Config, train: &[Prompt], mode: &str) -> serde_json::Value {
    let mut models = vec![];
    let mut stats = vec![];
    for k in [4, 8, 12, 16, 24, 32] {
        if k > cfg.n || k != cfg.n && mode != "infer" {
            continue;
        }
        let (m, s) = checkpoint(cfg, &train[..k], mode);
        models.push(m);
        stats.push(s)
    }
    json!({"models":models,"stats":stats})
}

pub(crate) fn time_varying(
    maps: Vec<&[u32]>,
    data: &[[u32; 3]],
    qa: &[(usize, usize)],
    symbols: &[Vec<usize>],
    k: usize,
    lim: usize,
) -> (Vec<Vec<usize>>, bool, serde_json::Value) {
    let stride = maps.len() / symbols[0].len();
    domains(
        maps,
        data,
        qa,
        symbols,
        vec![(0..stride).collect(); k],
        lim,
        &[],
    )
}
pub(crate) fn domains(
    maps: Vec<&[u32]>,
    data: &[[u32; 3]],
    qa: &[(usize, usize)],
    symbols: &[Vec<usize>],
    initial: Domain,
    lim: usize,
    costs: &[u32],
) -> (Vec<Vec<usize>>, bool, serde_json::Value) {
    let stride = maps.len() / symbols[0].len();
    let mut eqs = vec![];
    for (i, &(q, y)) in qa.iter().enumerate() {
        let hi = qa.get(i + 1).map_or(data.len(), |p| p.0);
        let goals = (q..hi).filter(|&j| data[j][2] == data[y][2]).collect();
        eqs.push(Constraint {
            seq: symbols[i].clone(),
            q,
            hi,
            goals,
        });
    }
    let pb = Problem {
        costs,
        maps,
        eqs,
        stride,
        policy: "infer",
        limit: lim,
        iterations: 12,
    };
    let mut w = Work::default();
    let mut sol = vec![];
    let now = Instant::now();
    pb.solve(initial, &mut w, &mut sol);
    w.us = now.elapsed().as_micros();
    (sol, w.cut, json!(w))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn repeated_variable_complete() {
        let mut rng = Rng(15);
        let names = ["I", "E", "L", "R", "EL", "ER", "ERR", "ELL"];
        for w in [[0, 1, 0], [1, 2, 1], [3, 2, 3]] {
            let cases = (0..3)
                .map(|_| Machine::new(&mut rng, 3, 3).present(&w))
                .collect::<Vec<_>>();
            let (inp, qa) = pack(&cases);
            let mut plan = Plan::default();
            let mut all = vec![];
            for x in names {
                for y in names {
                    all.push(plan.path(&format!("{x}{y}{x}")))
                }
            }
            let ids = names.map(|a| plan.path(a));
            plan.run(inp, 12, |_, sess| {
                let mut oracle = BTreeSet::new();
                for (i, j) in all.into_iter().enumerate() {
                    if qa
                        .iter()
                        .all(|&(q, y)| sess.value(0, j).unwrap().map()[q] as usize == y)
                    {
                        oracle.insert(vec![i / 8, i % 8]);
                    }
                }
                let pb = Problem {
                    costs: &[],
                    stride: 0,
                    maps: ids
                        .iter()
                        .map(|&j| sess.value(0, j).unwrap().map())
                        .collect(),
                    eqs: qa
                        .iter()
                        .enumerate()
                        .map(|(k, &(q, y))| Constraint {
                            seq: vec![0, 1, 0],
                            q,
                            goals: vec![y],
                            hi: qa
                                .get(k + 1)
                                .map_or(sess.value(0, INPUT).unwrap().data().len(), |v| v.0),
                        })
                        .collect(),
                    policy: "infer",
                    limit: 256,
                    iterations: 12,
                };
                let mut proposals = vec![];
                let mut work = Work::default();
                pb.solve(vec![(0..8).collect(); 2], &mut work, &mut proposals);
                assert!(!work.cut);
                assert!(!oracle.is_empty());
                assert_eq!(proposals.into_iter().collect::<BTreeSet<_>>(), oracle);
                let costs = [0, 3, 1, 2, 2, 1, 3, 0];
                let sum = |v: &Vec<usize>| v.iter().map(|&i| costs[i]).sum::<u32>();
                let best = oracle.iter().map(sum).min().unwrap();
                oracle.retain(|v| sum(v) == best);
                let short = Problem {
                    costs: &costs,
                    ..pb
                };
                let mut proposals = vec![];
                let mut work = Work::default();
                short.solve(vec![(0..8).collect(); 2], &mut work, &mut proposals);
                assert!(!work.cut);
                assert_eq!(proposals.into_iter().collect::<BTreeSet<_>>(), oracle);
            });
        }
    }
}
