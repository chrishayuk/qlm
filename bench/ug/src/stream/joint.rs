use super::*;
mod packed;
mod worlds;
use crate::command::infer::time_varying;
use worlds::*;
#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct Spec {
    seed: u64,
    #[serde(default)]
    audit_cap: usize,
    k: usize,
    n: usize,
    h: usize,
    depth: usize,
    limit: usize,
    max_models: usize,
    block: usize,
    menu: usize,
    labels: usize,
    test: usize,
    length: usize,
    bound: usize,
}
type Dictionary = Vec<usize>;
type Product = Vec<Vec<usize>>;
fn grammar(depth: usize) -> Vec<Rule> {
    let mut layer = (0..4)
        .map(|otherwise| Rule {
            back: false,
            otherwise,
            arms: vec![],
        })
        .collect::<Vec<_>>();
    let mut all = layer.clone();
    for _ in 0..depth {
        let mut next = vec![];
        for r in &layer {
            for i in 0..4 {
                for j in i + 1..4 {
                    for z in 0..4 {
                        let mut v = r.clone();
                        v.arms.push([i, j, z]);
                        next.push(v)
                    }
                }
            }
        }
        all.extend(next.iter().cloned());
        layer = next;
    }
    all
}
struct Context {
    p: Plan,
    obs: V,
    qa: Vec<(usize, usize)>,
    ops: Vec<Vec<u64>>,
    cues: Vec<u64>,
}
fn declare(rows: &[Scene], rules: &[Rule], used: &BTreeSet<usize>) -> Context {
    let cases = rows.iter().map(|x| x.obs.clone()).collect::<Vec<_>>();
    let h = cases[0].rows.len() - 1;
    assert!((1..=50).contains(&h));
    let (obs, qa) = pack(&cases);
    let mut p = Plan::default();
    let i = p.path("I");
    let mut shared = BTreeMap::new();
    let mut ops = vec![];
    let mut cues = vec![];
    for t in 0..h {
        let args = std::array::from_fn(|k| {
            if k == 0 {
                i
            } else {
                p.add("field", (t * 5 + k) as u8, &[INPUT])
            }
        });
        cues.push(p.add("payload", 0, &[INPUT, args[4]]));
        let mut layer = vec![0; rules.len()];
        for &id in used {
            layer[id] = lower(&mut p, &mut shared, &rules[id], args)
        }
        ops.push(layer);
    }
    Context {
        p,
        obs,
        qa,
        ops,
        cues,
    }
}
#[derive(Serialize, Deserialize)]
struct Candidate {
    rules: Dictionary,
    group: usize,
}
fn resolve(c: &Spec, rows: &[Scene], rules: &[Rule]) -> (Vec<Product>, serde_json::Value) {
    let now = Instant::now();
    let arena = declare(rows, rules, &(0..rules.len()).collect());
    let mut models = vec![];

    let mut report = serde_json::Value::Null;
    arena.p.run(arena.obs,c.bound,|_,sess|{
    let data=sess.value(0,INPUT).unwrap().data();
    let read=|id|sess.value(0,id).unwrap().map();
    let mut seen=BTreeMap::new();let mut cells:Vec<Vec<usize>>=vec![];
    for k in 0..rules.len(){
       let signature=arena.ops.iter().map(|a|read(a[k])).collect::<Vec<_>>();
       let j=*seen.entry(signature).or_insert_with(||{cells.push(vec![]);cells.len()-1});
       cells[j].push(k);
    }
    let mut maps=vec![];
    for a in &arena.ops{for cell in &cells{maps.push(read(a[cell[0]]));}}
    let seq=arena.qa.iter().map(|&(i,_)|arena.cues.iter().map(|&id|read(id)[i] as usize-1).collect::<Vec<_>>()).collect::<Vec<_>>();
    let (sol,exhausted,work)=time_varying(maps,data,&arena.qa,&seq,c.k,c.limit);
    models=sol.iter().map(|s|s.iter().map(|&k|cells[k].clone()).collect::<Product>()).collect();
    let count=packed::cardinality(&models);
    let cut=count>c.max_models;
    report=json!({"groups":cells.len(),"raw":rules.len(),"assignments":count,"search_cut":exhausted,"expansion_cut":cut,"work":work,"nodes":arena.p.n,"edges":arena.p.edges,"group_ids":sol,"members":cells});
 });
    report["us"] = json!(now.elapsed().as_micros());
    (models, report)
}
#[derive(Default, Serialize, Deserialize)]
struct Cost {
    nodes: u64,
    edges: u64,
    us: u128,
    tests: usize,
}
#[derive(Clone)]
struct Witness {
    value: u32,
    at: usize,
    history: bool,
}
fn predict(
    c: &Spec,
    rows: &[Scene],
    rules: &[Rule],
    models: &[Candidate],
    ids: &[usize],
    history: bool,
    cost: &mut Cost,
) -> Vec<Vec<Witness>> {
    let now = Instant::now();
    let mut out = vec![];
    for chunk in ids.chunks(c.block) {
        let used = chunk
            .iter()
            .flat_map(|&k| models[k].rules.iter().copied())
            .collect();
        let mut a = declare(rows, rules, &used);
        let empty = a.p.add("none", 0, &[INPUT]);
        let mut paths = vec![];
        let mut shared = BTreeMap::new();
        for &id in chunk {
            let mut timeline = vec![];
            for (t, layer) in a.ops.iter().enumerate() {
                let mut inputs = vec![a.cues[t], empty];
                inputs.extend(models[id].rules.iter().map(|&i| layer[i]));
                let action = *shared
                    .entry(inputs.clone())
                    .or_insert_with(|| a.p.add("choose", 0, &inputs));
                timeline.push(action);
            }
            let mut path = vec![];
            if history {
                let mut state = a.p.path("I");
                for &m in &timeline {
                    state = a.p.add("compose", 0, &[state, m]);
                    path.push(state)
                }
            }
            path.push(compose(&mut a.p, &timeline, true));
            paths.push(path)
        }
        cost.nodes += a.p.n;
        cost.edges += a.p.edges;
        a.p.run(a.obs, c.bound, |_, sess| {
            let data = sess.value(0, INPUT).unwrap().data();
            for p in paths {
                let last = sess.value(0, *p.last().unwrap()).unwrap();
                if history {
                    assert_eq!(last, sess.value(0, p[p.len() - 2]).unwrap())
                }
                let predictions =
                    a.qa.iter()
                        .zip(rows)
                        .map(|(&(q, _), x)| {
                            let j = last.map()[q] as usize;
                            let hist = history
                                && x.obs.via.iter().zip(&p).all(|(&v, &id)| {
                                    sess.value(0, id).unwrap().map()[q] as usize == q + v
                                });
                            Witness {
                                value: data[j][2],
                                at: j - q,
                                history: hist,
                            }
                        })
                        .collect::<Vec<_>>();
                out.push(predictions)
            }
        });
    }
    cost.tests += rows.len() * ids.len();
    cost.us += now.elapsed().as_micros();
    out
}
fn val(x: &Scene, j: usize) -> u32 {
    *x.obs.rows.iter().flatten().nth(j).unwrap()
}
#[derive(Serialize, Deserialize)]
struct Query {
    chosen: usize,
    distinct: usize,
    label: u32,
    remain: Vec<usize>,
}
#[derive(Serialize, Deserialize)]
struct Branch {
    name: String,
    initial: Vec<usize>,
    events: Vec<Query>,
    cost: Cost,
}
fn refine(
    c: &Spec,
    rules: &[Rule],
    models: &[Candidate],
    name: &str,
    guide: Option<&Branch>,
) -> Branch {
    let mut cost = Cost::default();
    let mut groups = BTreeSet::new();
    let initial = (0..models.len())
        .filter(|&i| !name.starts_with("collapse") || groups.insert(models[i].group))
        .collect::<Vec<_>>();
    let mut live = initial.clone();
    let mut events = vec![];
    for i in 0..c.labels {
        if live.is_empty() {
            break;
        }
        let panel = generate(
            c,
            c.menu,
            c.h,
            if name == "sham" { "control" } else { "menu" },
            0x9133a + i as u64,
        );
        let read = if name == "random" {
            &panel[..1]
        } else {
            &panel
        };
        let pred = predict(c, read, rules, models, &live, false, &mut cost);
        let (_, mut chosen, mut distinct) = (0..read.len())
            .map(|j| {
                let mut buckets = BTreeMap::new();
                for r in &pred {
                    *buckets.entry(r[j].value).or_insert(0usize) += 1
                }
                (
                    buckets.values().map(|v| v * v).sum::<usize>(),
                    j,
                    buckets.len(),
                )
            })
            .min()
            .unwrap();
        if name == "aliases" {
            chosen = (0..panel.len())
                .max_by_key(|&k| {
                    panel[k]
                        .obs
                        .rows
                        .iter()
                        .skip(1)
                        .filter(|r| r[0] == r[1] || r[1] == r[2] || r[0] == r[2])
                        .count()
                })
                .unwrap();
        }
        if let Some(b) = guide {
            chosen = b.events[i].chosen
        }
        if name == "aliases" || guide.is_some() {
            distinct = pred
                .iter()
                .map(|v| v[chosen].value)
                .collect::<BTreeSet<_>>()
                .len()
        }
        let label = val(&panel[chosen], panel[chosen].obs.gold);
        live = live
            .into_iter()
            .zip(pred)
            .filter_map(|(k, p)| (p[chosen].value == label).then_some(k))
            .collect();
        events.push(Query {
            chosen,
            distinct,
            label,
            remain: live.clone(),
        });
    }
    Branch {
        name: name.to_string(),
        initial,
        events,
        cost,
    }
}
#[derive(Serialize, Deserialize)]
struct Archive {
    spec: Spec,
    rules: Vec<Rule>,
    models: Vec<Candidate>,
    summary: serde_json::Value,
    checks: Cost,
    branches: Vec<Branch>,
}
fn acquire(c: Spec) {
    let xs = generate(&c, c.n, c.h, "train", 0x714289);
    let rules = grammar(c.depth);
    let (products, summary) = resolve(&c, &xs, &rules);
    let models = packed::expand(&products, c.max_models);
    let mut checks = Cost::default();
    for pred in predict(
        &c,
        &xs,
        &rules,
        &models,
        &(0..models.len()).collect::<Vec<_>>(),
        false,
        &mut checks,
    ) {
        for (z, x) in pred.iter().zip(&xs) {
            assert_eq!(z.value, val(x, x.obs.gold))
        }
    }
    let mut branches: Vec<_> = ["active", "random", "sham", "collapse", "aliases"]
        .iter()
        .map(|name| refine(&c, &rules, &models, name, None))
        .collect();
    branches.push(refine(
        &c,
        &rules,
        &models,
        "collapse_same",
        Some(&branches[0]),
    ));
    let a = Archive {
        spec: c,
        rules,
        models,
        summary,
        checks,
        branches,
    };
    println!("{}", serde_json::to_string(&a).unwrap())
}
#[derive(Default, Serialize)]
struct Grade {
    n: usize,
    right: usize,
    refs: usize,
    history: usize,
    agreed: usize,
    agreed_right: usize,
    any: usize,
    twin: usize,
    split: usize,
    plurality: usize,
}
fn evaluate(a: Archive) {
    let c = &a.spec;
    for (part, h, salt) in [
        ("novel", c.length, 0x14819),
        ("alias", c.h, 0x51798),
        ("cross", c.length, 0x859317),
        ("contrast", c.h, 0x832119),
    ] {
        let rows = generate(c, c.test, h, part, salt);
        let mut cost = Cost::default();
        let preds = predict(
            c,
            &rows,
            &a.rules,
            &a.models,
            &(0..a.models.len()).collect::<Vec<_>>(),
            true,
            &mut cost,
        );
        for b in &a.branches {
            for k in [0, 1, 2, 3, 4, 8, 12]
                .into_iter()
                .filter(|&k| k <= c.labels)
            {
                let ids = if k == 0 {
                    &b.initial[..]
                } else {
                    b.events.get(k - 1).map_or(&[][..], |e| &e.remain)
                };
                let mut z = Grade {
                    n: rows.len(),
                    ..Default::default()
                };
                for (j, x) in rows.iter().enumerate() {
                    let target = val(x, x.obs.gold);
                    let twin = val(x, x.twin);
                    if ids.is_empty() {
                        continue;
                    }
                    let p = &preds[ids[0]][j];
                    z.right += usize::from(p.value == target);
                    z.refs += usize::from(p.at == x.obs.gold);
                    z.history += usize::from(p.history);
                    z.twin += usize::from(p.value == twin);
                    let mut hist = BTreeMap::new();
                    for &i in ids {
                        *hist.entry(preds[i][j].value).or_insert(0usize) += 1
                    }
                    let most = *hist.values().max().unwrap();
                    z.plurality += usize::from(
                        preds[*ids
                            .iter()
                            .find(|&&i| hist[&preds[i][j].value] == most)
                            .unwrap()][j]
                            .value
                            == target,
                    );
                    z.agreed += usize::from(hist.len() == 1);
                    z.agreed_right += usize::from(hist.len() == 1 && p.value == target);
                    z.any += usize::from(hist.contains_key(&target));
                    z.split += usize::from(
                        hist.contains_key(&target) && hist.contains_key(&twin) && target != twin,
                    );
                }
                println!(
                    "{}",
                    json!({"seed":c.seed,"part":part,"mode":b.name,"budget":k,"alive":ids.len(),"grade":z,"cost":cost})
                );
            }
        }
    }
}
pub(crate) fn compact(train: bool) {
    packed::run(train)
}
pub(crate) fn run(train: bool) {
    for l in io::stdin().lock().lines() {
        let s = l.unwrap();
        if train {
            acquire(serde_json::from_str(&s).unwrap())
        } else {
            evaluate(serde_json::from_str(&s).unwrap())
        }
    }
}
