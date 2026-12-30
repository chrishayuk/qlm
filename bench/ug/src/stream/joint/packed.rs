//! Exact disjoint products of syntactic witnesses. Nothing about the current
//! execution is used to equate witnesses permanently.
use super::*;
fn size(p: &Product) -> usize {
    p.iter()
        .try_fold(1usize, |n, row| n.checked_mul(row.len()))
        .expect("cardinality")
}
pub(super) fn cardinality(items: &[Product]) -> usize {
    items
        .iter()
        .try_fold(0usize, |n, p| n.checked_add(size(p)))
        .expect("union")
}
pub(super) fn expand(items: &[Product], cap: usize) -> Vec<Candidate> {
    let mut out = vec![];
    for (group, p) in items.iter().enumerate() {
        for i in 0..size(p).min(cap - out.len()) {
            let mut k = i;
            let mut rules = vec![0; p.len()];
            for (j, f) in p.iter().enumerate().rev() {
                rules[j] = f[k % f.len()];
                k /= f.len();
            }
            out.push(Candidate { rules, group })
        }
    }
    out
}
fn merge(mut v: Vec<Product>) -> Vec<Product> {
    // Two disjoint rectangles differing on only one axis can be added exactly.
    if v.len() < 2 {
        return v;
    }
    loop {
        let old = v.len();
        for k in 0..v[0].len() {
            let mut groups = BTreeMap::<Product, Vec<usize>>::new();
            for mut p in v {
                let row = std::mem::take(&mut p[k]);
                groups.entry(p).or_default().extend(row);
            }
            v = groups
                .into_iter()
                .map(|(mut p, mut r)| {
                    r.sort_unstable();
                    assert!(r.windows(2).all(|p| p[0] != p[1]));
                    p[k] = r;
                    p
                })
                .collect()
        }
        if v.len() == old {
            break;
        }
    }
    v
}
#[derive(Default, Serialize, Deserialize)]
struct Meter {
    physical: Cost,
    partition_nodes: u64,
    logical: usize,
    cells: usize,
    panels: usize,
    ns: u128,
    reference: Cost,
    checked: usize,
    protected: usize,
}
type Histogram = BTreeMap<u32, usize>;
struct Split {
    hist: Histogram,
    cells: Vec<(Product, Witness)>,
}
impl Split {
    fn accept(self, label: u32) -> Vec<Product> {
        let expected = *self.hist.get(&label).unwrap_or(&0);
        let out = merge(
            self.cells
                .into_iter()
                .filter_map(|(p, w)| (w.value == label).then_some(p))
                .collect(),
        );
        assert_eq!(cardinality(&out), expected);
        out
    }
    fn impurity(&self) -> u128 {
        self.hist.values().map(|&n| (n as u128).pow(2)).sum()
    }
}
fn classes(
    c: &Spec,
    row: &Scene,
    rules: &[Rule],
    products: &[Product],
    meter: &mut Meter,
    names_only: bool,
) -> Vec<BTreeMap<usize, usize>> {
    let used = products
        .iter()
        .flatten()
        .flatten()
        .copied()
        .collect::<BTreeSet<_>>();
    let a = declare(std::slice::from_ref(row), rules, &used);
    meter.partition_nodes += a.p.n;
    a.p.run(a.obs, c.bound, |_, sess| {
        let read = |id| sess.value(0, id).unwrap().map();
        (1..=c.k)
            .map(|x| {
                let uses = a
                    .cues
                    .iter()
                    .enumerate()
                    .filter_map(|(t, &id)| (read(id)[1] as usize == x).then_some(t))
                    .collect::<Vec<_>>();
                let mut table = BTreeMap::new();
                used.iter()
                    .map(|&j| {
                        let key = uses.iter().map(|&t| read(a.ops[t][j])).collect::<Vec<_>>();
                        let ix = table.len();
                        let identity = if names_only && !uses.is_empty() {
                            j
                        } else {
                            *table.entry(key).or_insert(ix)
                        };
                        (j, identity)
                    })
                    .collect()
            })
            .collect()
    })
}
fn divide(
    products: &[Product],
    class: &[BTreeMap<usize, usize>],
    cap: usize,
) -> Option<Vec<Product>> {
    let mut cells = vec![];
    for p in products {
        let mut layer = vec![vec![]];
        for (k, axis) in p.iter().enumerate() {
            let mut subsets = BTreeMap::<usize, Vec<usize>>::new();
            for &i in axis {
                subsets.entry(class[k][&i]).or_default().push(i)
            }
            if layer.len() * subsets.len() + cells.len() > cap {
                return None;
            }
            let mut next = vec![];
            for pref in layer {
                for v in subsets.values() {
                    let mut t = pref.clone();
                    t.push(v.clone());
                    next.push(t)
                }
            }
            layer = next;
        }
        cells.extend(layer)
    }
    assert_eq!(cardinality(products), cardinality(&cells));
    Some(cells)
}
fn partition(
    c: &Spec,
    row: &Scene,
    rules: &[Rule],
    products: &[Product],
    meter: &mut Meter,
    names: bool,
) -> Option<Split> {
    let now = Instant::now();
    let class = classes(c, row, rules, products, meter, names);
    let cells = divide(products, &class, c.max_models)?;
    let representatives = cells
        .iter()
        .enumerate()
        .map(|(group, p)| Candidate {
            rules: p.iter().map(|axis| axis[0]).collect(),
            group,
        })
        .collect::<Vec<_>>();
    let predictions = predict(
        c,
        std::slice::from_ref(row),
        rules,
        &representatives,
        &(0..representatives.len()).collect::<Vec<_>>(),
        true,
        &mut meter.physical,
    );
    let mut hist = Histogram::new();
    meter.panels += 1;
    meter.logical += cardinality(products);
    meter.cells += cells.len();
    let cells = cells
        .into_iter()
        .zip(predictions)
        .map(|(p, mut w)| {
            let z = w.pop().unwrap();
            *hist.entry(z.value).or_default() += size(&p);
            (p, z)
        })
        .collect();
    meter.ns += now.elapsed().as_nanos();
    Some(Split { hist, cells })
}
fn ids(products: &[Product], cap: usize) -> BTreeSet<Dictionary> {
    let words = expand(products, cap)
        .into_iter()
        .map(|m| m.rules)
        .collect::<BTreeSet<_>>();
    assert_eq!(words.len(), cardinality(products));
    words
}
#[derive(Serialize, Deserialize)]
struct Record {
    chosen: usize,
    label: u32,
    hist: Histogram,
    survivors: Vec<Product>,
}
#[derive(Serialize, Deserialize)]
struct Branch {
    active: bool,
    initial: Vec<Product>,
    events: Vec<Record>,
    work: Meter,
    refused: bool,
}
fn refine(c: &Spec, rules: &[Rule], initial: Vec<Product>, active: bool) -> Branch {
    let mut live = initial.clone();
    let mut events = vec![];
    let mut meter = Meter::default();
    let mut refused = false;
    for round in 0..c.labels {
        if cardinality(&live) <= 1 {
            break;
        }
        let xs = generate(
            c,
            if active { c.menu } else { 1 },
            c.h,
            "menu",
            0x9133a + round as u64,
        );
        let Some(mut parts) = xs
            .iter()
            .map(|x| partition(c, x, rules, &live, &mut meter, false))
            .collect::<Option<Vec<_>>>()
        else {
            refused = true;
            break;
        };
        let chosen = (0..parts.len())
            .min_by_key(|&i| parts[i].impurity())
            .unwrap();
        let part = parts.swap_remove(chosen);
        let hist = part.hist.clone();
        let label = val(&xs[chosen], xs[chosen].obs.gold);
        let before = live.clone();
        live = part.accept(label);
        // Check every menu option, gain and retained identity when explicit
        // enumeration fits the audit budget. Never substitute its answer.
        if cardinality(&before) <= c.max_models.min(128) {
            let all = expand(&before, c.max_models);
            let pred = predict(
                c,
                &xs,
                rules,
                &all,
                &(0..all.len()).collect::<Vec<_>>(),
                true,
                &mut meter.reference,
            );
            let mut retained = BTreeSet::new();
            for (m, x) in all.iter().zip(&pred) {
                if x[chosen].value == label {
                    retained.insert(m.rules.clone());
                }
            }
            assert_eq!(retained, ids(&live, c.max_models));
            let mut check = vec![];
            for j in 0..xs.len() {
                let mut buckets = Histogram::new();
                for v in &pred {
                    *buckets.entry(v[j].value).or_default() += 1
                }
                let expected = if j == chosen {
                    &hist
                } else if j == xs.len() - 1 {
                    &parts[chosen].hist
                } else {
                    &parts[j].hist
                };
                assert_eq!(&buckets, expected);
                check.push(buckets.values().map(|&n| (n as u128).pow(2)).sum::<u128>())
            }
            assert_eq!(chosen, (0..check.len()).min_by_key(|&j| check[j]).unwrap());
            meter.checked += 1;
            meter.protected += retained.len();
        }
        events.push(Record {
            chosen,
            label,
            hist,
            survivors: live.clone(),
        })
    }
    Branch {
        active,
        initial,
        events,
        work: meter,
        refused,
    }
}
#[derive(Serialize, Deserialize)]
struct Archive {
    spec: Spec,
    rules: Vec<Rule>,
    summary: serde_json::Value,
    branches: Vec<Branch>,
    train_verified: usize,
}
fn learn(c: Spec) {
    let rules = grammar(c.depth);
    let train = generate(&c, c.n, c.h, "train", 0x714289);
    let (products, summary) = resolve(&c, &train, &rules);
    let repr = products
        .iter()
        .enumerate()
        .map(|(group, p)| Candidate {
            rules: p.iter().map(|f| f[0]).collect(),
            group,
        })
        .collect::<Vec<_>>();
    let mut work = Cost::default();
    for v in predict(
        &c,
        &train,
        &rules,
        &repr,
        &(0..repr.len()).collect::<Vec<_>>(),
        false,
        &mut work,
    ) {
        for (x, w) in train.iter().zip(v) {
            assert_eq!(val(x, x.obs.gold), w.value)
        }
    }
    let branches = [true, false]
        .map(|a| refine(&c, &rules, products.clone(), a))
        .into();
    let result = Archive {
        spec: c,
        rules,
        summary,
        branches,
        train_verified: repr.len(),
    };
    println!("{}", serde_json::to_string(&result).unwrap())
}
#[derive(Default, Serialize)]
struct Outcome {
    n: usize,
    consensus: usize,
    certified: usize,
    correct: usize,
    history: usize,
    truth: usize,
    refused: usize,
    unseen: usize,
    parity: usize,
    batch_parity: usize,
}
fn score(a: Archive) {
    let c = &a.spec;
    for (kind, h, salt) in [
        ("novel", c.length, 0x14819),
        ("cross", c.length, 0x859317),
        ("contrast", c.h, 0x832119),
    ] {
        let xs = generate(c, c.test, h, kind, salt);
        for b in &a.branches {
            for budget in BTreeSet::from([0, c.k, c.labels]) {
                let used = budget.min(b.events.len());
                let live = if used == 0 {
                    &b.initial
                } else {
                    &b.events[used - 1].survivors
                };
                let mut work = Meter::default();
                let mut naive = Meter::default();
                let mut z = Outcome {
                    n: xs.len(),
                    ..Default::default()
                };
                let complete = a.summary["search_cut"] == false && !b.refused;
                let mut batched = Cost::default();
                let all = if budget == 0 && b.active && cardinality(live) <= c.audit_cap {
                    let candidates = expand(live, c.audit_cap);
                    Some(predict(
                        c,
                        &xs,
                        &a.rules,
                        &candidates,
                        &(0..candidates.len()).collect::<Vec<_>>(),
                        true,
                        &mut batched,
                    ))
                } else {
                    None
                };
                for (j, x) in xs.iter().enumerate() {
                    if live.is_empty() {
                        z.unseen += 1;
                        continue;
                    }
                    let Some(part) = partition(c, x, &a.rules, live, &mut work, false) else {
                        z.refused += 1;
                        continue;
                    };
                    if let Some(flat) = &all {
                        let mut exact = BTreeMap::new();
                        for prediction in flat {
                            let w = &prediction[j];
                            *exact.entry((w.value, w.at, w.history)).or_insert(0usize) += 1
                        }
                        let mut packed = BTreeMap::new();
                        for (axis, w) in &part.cells {
                            *packed.entry((w.value, w.at, w.history)).or_insert(0usize) +=
                                size(axis)
                        }
                        assert_eq!(exact, packed);
                        z.batch_parity += 1;
                    }
                    let target = val(x, x.obs.gold);
                    let chosen = part.cells.iter().min_by_key(|(p, _)| p).unwrap();
                    z.correct += usize::from(chosen.1.value == target);
                    z.history += usize::from(chosen.1.history);
                    z.truth += usize::from(part.hist.contains_key(&target));
                    z.consensus += usize::from(part.hist.len() == 1);
                    z.certified +=
                        usize::from(complete && part.hist.len() == 1 && chosen.1.value == target);
                    // A second grouping based only on whether a glyph occurred.
                    if budget == 0 && b.active {
                        if let Some(n) = partition(c, x, &a.rules, live, &mut naive, true) {
                            assert_eq!(part.hist, n.hist);
                            let signature = |s: &Split| {
                                let mut h = BTreeMap::new();
                                for (p, w) in &s.cells {
                                    *h.entry((w.value, w.at, w.history)).or_insert(0usize) +=
                                        size(p)
                                }
                                h
                            };
                            assert_eq!(signature(&part), signature(&n));
                            z.parity += 1;
                        }
                    }
                }
                println!(
                    "{}",
                    json!({"seed":c.seed,"part":kind,"active":b.active,"budget":budget,"used":used,"groups":live.len(),"members":cardinality(live),"complete":complete,"score":z,"meter":work,"naive":naive,"batch":batched})
                );
            }
        }
    }
}
pub(super) fn run(train: bool) {
    for row in io::stdin().lock().lines() {
        let line = row.unwrap();
        if train {
            learn(serde_json::from_str(&line).unwrap())
        } else {
            score(serde_json::from_str(&line).unwrap())
        }
    }
}

#[cfg(test)]
mod tests;
