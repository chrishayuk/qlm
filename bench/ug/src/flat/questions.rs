//! Counterfactual questions. The chooser receives only graph predictions,
//! original endpoint payloads and a transcript of observed responses.
use super::*;
#[derive(Serialize, Deserialize)]
struct Request {
    spec: Spec,
    labels: usize,
    cap: usize,
}
#[derive(Serialize, Deserialize, Clone)]
struct Choice {
    index: usize,
    position: usize,
}
fn edits(xs: &[Example], vocab: &[u32], seed: u64) -> Vec<Choice> {
    let mut edits = vec![];
    for (index, x) in xs.iter().enumerate() {
        for (position, tok) in x.obs.rows[0].iter().enumerate() {
            if vocab.contains(tok) {
                edits.push(Choice { index, position })
            }
        }
    }
    Rng(seed).shuffle(&mut edits);
    edits
}
fn masked(xs: &[Example], query: &Choice) -> Example {
    let mut x = xs[query.index].clone();
    x.obs.rows[0][query.position] = 1_000_000_001;
    x
}
fn payload(x: &Example) -> u32 {
    x.obs.rows[0][x.obs.gold]
}
struct Matrix {
    tokens: Vec<u32>,
    prior: Vec<u32>,
    pred: Vec<Vec<u32>>,
}
#[derive(Serialize, Deserialize)]
struct Step {
    which: usize,
    label: u32,
    live: Vec<usize>,
}
#[derive(Serialize, Deserialize)]
struct Branch {
    method: String,
    oracle: String,
    events: Vec<Step>,
    us: u128,
}
impl Matrix {
    fn next(&self, method: &str, live: &[usize], events: &[Step]) -> Option<usize> {
        let remaining = (0..self.prior.len()).filter(|&j| !events.iter().any(|t| t.which == j));
        remaining.min_by_key(|&j| {
            match method {
                "random" => return (0, 0),
                "rotate" => {
                    return (
                        events
                            .iter()
                            .filter(|e| self.tokens[e.which] == self.tokens[j])
                            .count(),
                        0,
                    )
                }
                "sensitive" => return (usize::from(self.pred[live[0]][j] == self.prior[j]), 0),
                _ => {}
            }
            let mut answers = BTreeMap::new();
            for &i in live {
                *answers.entry(self.pred[i][j]).or_insert(0usize) += 1
            }
            let loss = answers.values().map(|n| n * n).sum::<usize>();
            let near = if matches!(method, "diverse" | "opposite" | "novel") {
                let distances = events.iter().map(|it| {
                    let k = it.which;
                    self.pred
                        .iter()
                        .filter(|v| (v[k] != self.prior[k]) != (v[j] != self.prior[j]))
                        .count()
                });
                match method {
                    "opposite" => distances.max().unwrap_or(0),
                    "novel" => usize::from(
                        self.pred.iter().any(|v| v[j] != self.prior[j])
                            && distances.clone().all(|x| x > 0),
                    ),
                    _ => distances.min().unwrap_or(0),
                }
            } else {
                0
            };
            match method {
                "active" | "diverse" | "opposite" | "novel" => (loss, self.pred.len() - near),
                _ => panic!(),
            }
        })
    }
    fn teach(
        &self,
        method: &str,
        oracle: &str,
        labels: usize,
        respond: impl Fn(usize) -> u32,
    ) -> Branch {
        let now = Instant::now();
        let mut events = vec![];
        let mut live = (0..self.pred.len()).collect::<Vec<_>>();
        for _ in 0..labels {
            if live.is_empty() {
                break;
            }
            let Some(which) = self.next(method, &live, &events) else {
                break;
            };
            let label = respond(which);
            live.retain(|&i| self.pred[i][which] == label);
            events.push(Step {
                which,
                label,
                live: live.clone(),
            })
        }
        Branch {
            method: method.into(),
            oracle: oracle.into(),
            events,
            us: now.elapsed().as_micros(),
        }
    }
}
#[derive(Serialize, Deserialize)]
struct Ledger {
    request: Request,
    fit: Fit,
    selected: usize,
    choices: Vec<Choice>,
    branches: Vec<Branch>,
    work: serde_json::Value,
}
fn learn(r: Request) {
    let c = &r.spec;
    assert_eq!(c.breaks, 0);
    let xs = Law::new(c).generate(c, c.n, c.h, "train", 0x98aca2);
    let fit = acquire(c, &xs, "plain");
    let now = Instant::now();
    let selected = fit.stats["ties"].as_u64().unwrap() as usize;
    let choices = edits(
        &xs,
        fit.models.first().map_or(&[], |m| &m.vocab),
        c.seed ^ 0x512ef3,
    );
    let batch = choices.iter().map(|j| masked(&xs, j)).collect::<Vec<_>>();
    let prior = choices
        .iter()
        .map(|j| payload(&xs[j.index]))
        .collect::<Vec<_>>();
    let mut pred = vec![];
    let mut nodes = 0;
    let mut checks = 0;
    for m in fit.models.iter().take(selected.min(r.cap)) {
        let (g, _) = interpret(c, &xs, Some(m), None);
        assert_eq!(g.hit, c.n);
        checks += g.hit;
        let mut row = vec![];
        let (z, _) = inspect(c, &batch, Some(m), None, &mut row);
        nodes += z.nodes;
        pred.push(row)
    }
    let work = json!({"nodes":nodes,"checks":checks,"evaluations":choices.len()*pred.len(),"us":now.elapsed().as_micros()});
    let tokens = choices
        .iter()
        .map(|q| xs[q.index].obs.rows[0][q.position])
        .collect();
    let mat = Matrix {
        prior,
        pred,
        tokens,
    };
    let mut branches = vec![];
    for oracle in ["ordinary", "both", "either", "local"] {
        for method in [
            "random",
            "sensitive",
            "active",
            "diverse",
            "opposite",
            "novel",
            "rotate",
        ] {
            let b = mat.teach(method, oracle, r.labels, |which| {
                let j = &choices[which];
                let x = &xs[j.index];
                x.obs.rows[0][x.answer(j.position, oracle)]
            });
            branches.push(b);
        }
    }
    println!(
        "{}",
        serde_json::to_string(&Ledger {
            request: r,
            fit,
            selected,
            choices,
            branches,
            work
        })
        .unwrap()
    )
}
fn evaluate(a: Ledger) {
    let c = &a.request.spec;
    let law = Law::new(c);
    let selected = a.selected.min(a.request.cap);
    let init = (0..selected).collect::<Vec<_>>();
    let old = law.generate(c, c.n, c.h, "train", 0x98aca2);
    let xs = law.generate(c, c.test, c.h, "paired", 0x99160);
    let queries = edits(
        &xs,
        a.fit.models.first().map_or(&[], |m| &m.vocab),
        c.seed ^ 0x99161,
    );
    let tests = queries
        .iter()
        .take(c.test)
        .map(|j| masked(&xs, j))
        .collect::<Vec<_>>();
    let unseen = law.generate(c, c.test, c.length, "long", 0x99026);
    let mut saved = BTreeMap::new();
    for b in &a.branches {
        let mut gold = tests.clone();
        for (x, j) in gold.iter_mut().zip(&queries) {
            x.obs.gold = xs[j.index].answer(j.position, &b.oracle);
            // History in these masked cases is intentionally not scored.
        }
        for budget in [0, 1, 2, 3, 4, 6, 8, 12]
            .into_iter()
            .filter(|&j| j <= a.request.labels)
        {
            let used = budget.min(b.events.len());
            let live = if used == 0 {
                &init
            } else {
                &b.events[used - 1].live
            };
            let id = live.first().copied();
            let m = id.map(|i| &a.fit.models[i]);
            let identity = m.is_some_and(|m| law.marks(m).3);
            let valid = live.iter().any(|&i| law.marks(&a.fit.models[i]).3);
            let outcome = saved.entry((b.oracle.clone(), id)).or_insert_with(|| {
                let new_mask = if m.is_some() {
                    let (g, _) = interpret(c, &gold, m, None);
                    g.hit
                } else {
                    0
                };
                let old_hit = interpret(c, &old, m, None).0.hit;
                let new = if b.oracle == "ordinary" {
                    Some(interpret(c, &unseen, m, None).0)
                } else {
                    None
                };
                json!({"old":old_hit,"mask":new_mask,"n":c.test,"held":new})
            });
            println!(
                "{}",
                json!({"seed":c.seed,"mode":b.method,"part":b.oracle,"budget":budget,"used":used,"alive":live.len(),"score":outcome,"identity":identity,"available":valid,"complete":a.fit.stats["cut"]==false&&selected==a.selected})
            );
        }
    }
}
pub(crate) fn run(fit: bool) {
    for row in io::stdin().lock().lines() {
        let l = row.unwrap();
        if fit {
            learn(serde_json::from_str(&l).unwrap())
        } else {
            evaluate(serde_json::from_str(&l).unwrap())
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_singleton_can_still_be_wrong() {
        let world = Matrix {
            tokens: vec![6, 6, 7],
            prior: vec![0, 0, 0],
            pred: vec![vec![1, 1, 0], vec![0, 0, 1]],
        };
        let b = world.teach("active", "either", 2, |_| 0);
        assert_eq!(b.events[1].live, vec![1]);
        let b = world.teach("diverse", "either", 2, |_| 0);
        assert!(b.events[1].live.is_empty());
        assert_eq!(b.events[1].which, 2);
        let b = world.teach("diverse", "ordinary", 5, |i| world.pred[0][i]);
        assert_eq!(b.events.len(), 3);
        assert_eq!(b.events.last().unwrap().live, vec![0])
    }
}
