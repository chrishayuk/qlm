use crate::{books::*, data::Rng, graph::*, invent, program::*, word_fit::*};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::BTreeMap;
use std::time::Instant;

#[derive(Serialize, Deserialize, Clone)]
pub struct Spec {
    pub learn: Slice,
    pub tests: Vec<Slice>,
    pub width: usize,
    pub batch: usize,
    pub block: usize,
    pub limits: Limits,
    pub permutations: Vec<u64>,
    pub substitutions: String,
}
#[derive(Serialize, Deserialize)]
pub struct Learned {
    pub spec: Spec,
    pub vocab: Vocab,
    pub controls: Controls,
    pub rules: BTreeMap<String, (Tree, Stats)>,
    pub basis_us: u128,
    pub scores: serde_json::Value,
    pub prior: String,
}
fn windows(b: &Book, start: usize, n: usize, prior: u32) -> (V, Vec<usize>) {
    let mut rows = vec![[0; 3], [1, 1, prior]];
    let mut ends = vec![];
    for i in 0..n {
        let row = i as u32 + 2;
        rows.extend(b.x(i + start).iter().map(|&v| [row, row, v]));
        ends.push(rows.len() - 1)
    }
    (V::Data(rows), ends)
}
fn plan() -> Plan {
    let mut p = Plan::default();
    p.add("observations", 0, &[]);
    let prior = p.add("prior", 0, &[INPUT]);
    p.names.insert("#".into(), prior);
    p
}
fn columns(data: &Book, s: &Spec, prior: u32) -> Columns {
    let now = Instant::now();
    let paths = Columns::paths(s.limits.path);
    let mut p = plan();
    let ids = paths.iter().map(|w| p.path(w)).collect::<Vec<_>>();
    let mut values = vec![Vec::with_capacity(data.n()); paths.len()];
    for start in (0..data.n()).step_by(s.batch) {
        let (x, q) = windows(data, start, s.batch.min(data.n() - start), prior);
        p.run(x, s.width, |_, k| {
            let raw = k.value(0, INPUT).unwrap().data();
            for (&id, col) in ids.iter().zip(&mut values) {
                let map = k.value(0, id).unwrap().map();
                col.extend(q.iter().map(|&i| raw[map[i] as usize][2]))
            }
        })
    }
    Columns {
        paths,
        values,
        prior,
        us: now.elapsed().as_micros(),
    }
}
pub fn train(spec: Spec) -> Learned {
    let mut vocab = Vocab::new();
    let data = Book::read(&spec.learn, spec.width, &mut vocab);
    let controls = Controls::fit(&data);
    let prior = vocab
        .iter()
        .find(|(_, v)| **v == controls.prior)
        .unwrap()
        .0
        .clone();
    let mut rules = BTreeMap::new();
    let b = columns(&data, &spec, controls.prior);
    let mut one = spec.limits.clone();
    one.depth = 0;
    rules.insert("tree".into(), fit(&b, data.labels(), &spec.limits, false));
    rules.insert("path".into(), fit(&b, data.labels(), &one, false));
    rules.insert("order".into(), fit(&b, data.labels(), &spec.limits, true));
    for &seed in &spec.permutations {
        let mut shuffled = data.labels().to_vec();
        Rng(seed).perm(&mut shuffled);
        rules.insert(
            format!("shuffled{seed}"),
            fit(&b, &shuffled, &spec.limits, false),
        );
    }
    let mut model = Learned {
        spec,
        vocab,
        controls,
        rules,
        basis_us: b.us,
        scores: json!(null),
        prior,
    };
    let train = score(&data, &model, None, false);
    for (name, (_, stats)) in &model.rules {
        if !name.starts_with("shuffled") {
            assert_eq!(train["scores"][name]["hits"], stats.hits)
        }
    }
    model.scores = train;
    model
}
#[derive(Serialize, Default)]
struct Totals {
    n: usize,
    hits: usize,
    changed: usize,
    won: usize,
    lost: usize,
    from_prior: usize,
    from_window: usize,
    window_hits: usize,
    unseen: usize,
    oov_hits: usize,
    answerable: usize,
    available: usize,
    blocks: Vec<usize>,
}
impl Totals {
    fn add(&mut self, case: &Case, out: u32, local: bool, block: usize) {
        if self.n.is_multiple_of(block) {
            self.blocks.push(0)
        }
        let yes = out == case.y;
        self.n += 1;
        self.hits += usize::from(yes);
        *self.blocks.last_mut().unwrap() += usize::from(yes);
        self.changed += usize::from(out != case.prior);
        self.won += usize::from(yes && case.prior != case.y);
        self.lost += usize::from(!yes && case.prior == case.y);
        self.from_prior += usize::from(!local);
        self.from_window += usize::from(local);
        self.window_hits += usize::from(local && yes);
        self.unseen += usize::from(case.oov);
        self.oov_hits += usize::from(case.oov && yes);
        self.answerable += usize::from(case.present || case.y == case.prior);
        self.available += usize::from(case.present)
    }
}
struct Case {
    y: u32,
    prior: u32,
    oov: bool,
    present: bool,
}
fn score(b: &Book, m: &Learned, sub: Option<&[Code; 2]>, controls: bool) -> serde_json::Value {
    let t = Instant::now();
    let s = &m.spec;
    let prior = m.controls.prior;
    let mut p = plan();
    let prev = p.path("P");
    let forward = p.path("N");
    let outputs = m
        .rules
        .iter()
        .map(|(k, (tree, _))| (k.clone(), tree.lower(&mut p)))
        .collect::<Vec<_>>();
    let root = outputs.iter().find(|(k, _)| k == "tree").unwrap().1;
    let swapped = sub.map(|codes| {
        let prev = lower(&mut p, &codes[0], s.width).output;
        let forward = lower(&mut p, &codes[1], s.width).output;
        p.names.retain(|k, _| !k.contains(['P', 'N']));
        p.names.insert("P".into(), prev);
        p.names.insert("N".into(), forward);
        let out = m.rules["tree"].0.lower(&mut p);
        (prev, forward, out)
    });
    let mut scores = BTreeMap::<String, Totals>::new();
    let mut reference_equivalence = 0;
    let mut changed = 0;
    let mut stable = 0;
    let mut ran = 0;
    let mut probes = 0;
    let mut p_hits = 0;
    for start in (0..b.n()).step_by(s.batch) {
        let (v, q) = windows(b, start, s.batch.min(b.n() - start), prior);
        p.run(v, s.width, |g, session| {
            let read = |i| session.value(0, i).unwrap().map();
            let raw = session.value(0, INPUT).unwrap().data();
            if let Some((a, d, other)) = swapped {
                assert_eq!(read(prev), read(a));
                assert_eq!(read(forward), read(d));
                assert_eq!(read(root), read(other));
                reference_equivalence += q.len()
            }
            for (j, &anchor) in q.iter().enumerate() {
                let i = j + start;
                let x = b.x(i);
                let y = b.labels()[i];
                let case = Case {
                    y,
                    prior,
                    oov: y as usize > m.vocab.len(),
                    present: x.contains(&y),
                };
                for (name, id) in &outputs {
                    let k = read(*id)[anchor] as usize;
                    assert!(k == 1 || (k <= anchor && k + s.width > anchor));
                    scores
                        .entry(name.clone())
                        .or_default()
                        .add(&case, raw[k][2], k != 1, s.block)
                }
                if controls {
                    let tags = [
                        "frequency",
                        "recency",
                        "window_mode",
                        "bigram",
                        "trigram",
                        "memo",
                        "echo",
                        "suffix",
                    ];
                    for (key, value) in tags.iter().zip(m.controls.controls(x)) {
                        scores.entry(key.to_string()).or_default().add(
                            &case,
                            value,
                            value != prior,
                            s.block,
                        )
                    }
                }
            }
            if !controls {
                return;
            }
            let orig = read(root).to_vec();
            let zero = vec![0; orig.len()];
            let rev = read(forward).to_vec();
            let proof = session.provenance(0, root);
            for (name, change) in [("remove_prev", zero), ("wrong_prev", rev)] {
                session.probe(|pr| {
                    let delta = pr.intervene(g, 0, prev, Some(V::Map(change))).unwrap();
                    probes += 1;
                    ran += delta.ran();
                    let raw = pr.value(0, INPUT).unwrap().data();
                    let result = pr.value(0, root).unwrap().map();
                    for (j, &a) in q.iter().enumerate() {
                        let i = start + j;
                        let x = b.x(i);
                        let y = b.labels()[i];
                        let case = Case {
                            y,
                            prior,
                            oov: y as usize > m.vocab.len(),
                            present: x.contains(&y),
                        };
                        scores.entry(name.into()).or_default().add(
                            &case,
                            raw[result[a] as usize][2],
                            result[a] != 1,
                            s.block,
                        );
                        if name == "remove_prev" {
                            changed += usize::from(result[a] != orig[a]);
                            stable += usize::from(result[a] == orig[a]);
                            p_hits +=
                                usize::from(result[a] != orig[a] && raw[orig[a] as usize][2] == y)
                        }
                    }
                });
                assert_eq!(session.provenance(0, root), proof);
                assert_eq!(session.value(0, root).unwrap().map(), orig)
            }
        })
    }
    json!({"scores":scores,"swapped":reference_equivalence,"drop_changed":changed,"drop_stable":stable,
        "drop_previous_hits":p_hits,"probes":probes,"ran":ran,"nodes":p.n,"edges":p.edges,"us":t.elapsed().as_micros()})
}
pub fn test(m: Learned) -> serde_json::Value {
    let source = std::fs::read_to_string(&m.spec.substitutions).unwrap();
    let model: invent::ResultSet = serde_json::from_str(source.lines().next().unwrap()).unwrap();
    let mut codes = [None, None];
    for &i in &model.library["library"] {
        let c = &model.ops[i];
        if c.jump.is_empty() {
            continue;
        }
        let [_, n, l, r] = invent::audit(c, 7, m.spec.width);
        if l == n {
            codes[0] = Some(c.clone())
        }
        if r == n {
            codes[1] = Some(c.clone())
        }
    }
    let subs = codes.map(Option::unwrap);
    let mut panels = vec![];
    for spec in &m.spec.tests {
        let mut vocab = m.vocab.clone();
        let data = Book::read(spec, m.spec.width, &mut vocab);
        panels.push(score(&data, &m, Some(&subs), true));
    }
    json!({"spec":m.spec,"substituted":subs,"panels":panels})
}
