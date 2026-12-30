//! Incomplete executable memories as starting points for unguided graph revision.
use crate::{
    egraph::{size, Code},
    frontier::{revise, Log},
    graph::*,
    relay::{acquire, assess, target, Config, School},
    remap::{permutations, scalar, solve, Binding, Fit},
    Rng,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{cmp::Reverse, collections::BTreeSet, time::Instant};
#[derive(Serialize, Deserialize)]
pub struct Plan {
    pub cfg: Config,
    pub width: usize,
    pub rounds: usize,
    pub kinds: Vec<String>,
}
#[derive(Serialize, Deserialize)]
pub struct Guess {
    pub chosen: Binding,
    pub hits: usize,
    calls: usize,
    traversals: usize,
    pruned: usize,
    us: u128,
}
pub fn align(b: &Batch, bank: &[Code], plan: &Plan, seed: u64, blind: bool) -> Guess {
    let t = Instant::now();
    let mut perms = vec![];
    permutations(&mut (0..b.maps.len()).collect::<Vec<_>>(), 0, &mut perms);
    let mut choices = BTreeSet::new();
    for source in 0..bank.len() {
        for axes in &perms {
            choices.insert(Binding {
                source,
                axes: axes.clone(),
                words: Default::default(),
            });
        }
    }
    let mut rng = Rng(seed);
    let mut noise = Rng(seed ^ 0x32a450);
    let alphabet = b.values[1..]
        .iter()
        .copied()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect::<Vec<_>>();
    let mut best = None;
    let (mut calls, mut traversals, mut pruned) = (0, 0, 0);
    while !choices.is_empty() && calls < plan.cfg.cap {
        let mut queue = choices.into_iter().collect::<Vec<_>>();
        rng.perm(&mut queue);
        let mut partial = vec![];
        for v in queue.into_iter().take(plan.cfg.cap - calls) {
            let code = &bank[v.source];
            calls += 1;
            let mut proposals = BTreeSet::new();
            let mut hits = 0;
            for k in 0..b.q.len() {
                let (id, log, n) = scalar(b, k, &v, code);
                traversals += n;
                if b.values[id as usize] == b.y[k] {
                    hits += 1;
                } else {
                    proposals.extend(log)
                }
            }
            let key = (Reverse(hits), size(code), v.words.len());
            if best.as_ref().is_none_or(|(rank, _)| key < *rank) {
                best = Some((key, v.clone()))
            }
            if !proposals.is_empty() {
                partial.push((key, v, proposals))
            }
        }
        partial.sort_by_key(|x| x.0);
        pruned += partial.len().saturating_sub(plan.width);
        choices = BTreeSet::new();
        let ((Reverse(hits), _, _), _) = best.as_ref().unwrap();
        if *hits == b.q.len() {
            break;
        }
        for (_, v, changes) in partial.into_iter().take(plan.width) {
            let mut replacements = alphabet
                .iter()
                .filter(|x| !v.words.values().any(|w| w == *x))
                .copied()
                .collect::<Vec<_>>();
            let original = replacements.clone();
            if blind {
                noise.perm(&mut replacements)
            }
            for (old, new) in changes {
                let mut next = v.clone();
                let new = if blind {
                    replacements[original.binary_search(&new).unwrap()]
                } else {
                    new
                };
                next.words.insert(old, new);
                choices.insert(next);
            }
        }
    }
    let ((Reverse(hits), _, _), chosen) = best.unwrap();
    Guess {
        chosen,
        hits,
        calls,
        traversals,
        pruned,
        us: t.elapsed().as_micros(),
    }
}
#[derive(Serialize, Deserialize)]
struct Attempt {
    start: Code,
    end: Code,
    log: Vec<Log>,
}
#[derive(Serialize, Deserialize)]
struct Job {
    kind: String,
    exact: Fit,
    guess: Guess,
    blind: Guess,
    history: Attempt,
    cold: Attempt,
    choose_history: bool,
}
#[derive(Serialize, Deserialize)]
pub struct Model {
    plan: Plan,
    school: School,
    jobs: Vec<Job>,
    us: u128,
}
fn learn(plan: &Plan, rows: &[Case], start: Code, rounds: usize) -> Attempt {
    let mut log = vec![];
    let mut end = start.clone();
    for _ in 0..rounds {
        let edit = revise(rows, &mut end, &plan.cfg.limits, true);
        let done = edit.after == rows.len() || edit.proposed.is_none();
        log.push(edit);
        if done {
            break;
        }
    }
    Attempt { start, end, log }
}
pub fn train(plan: Plan) -> Model {
    let t = Instant::now();
    let cfg = &plan.cfg;
    assert!(plan.width > 0 && plan.rounds > 0 && cfg.cap > 0);
    let school = acquire(cfg);
    let mut jobs = vec![];
    for kind in &plan.kinds {
        let (rows, _) = target(cfg, kind, false);
        let b = Batch::new(rows.iter().map(|c| &c.obs));
        let seed = cfg.course.seed ^ 0x345a1;
        let exact = solve(&b, &school.bank, "blind", seed, cfg.cap);
        let guess = align(&b, &school.bank, &plan, seed, false);
        let blind = align(&b, &school.bank, &plan, seed, true);
        let v = &guess.chosen;
        let history = learn(&plan, &rows, v.apply(&school.bank[v.source]), plan.rounds);
        assert_eq!(history.log[0].before, guess.hits);
        let cold = learn(&plan, &rows, vec![], plan.rounds);
        let score = |a: &Attempt| (Reverse(a.log.last().unwrap().after), size(&a.end));
        let choose_history = score(&history) <= score(&cold);
        jobs.push(Job {
            kind: kind.clone(),
            exact,
            guess,
            blind,
            history,
            cold,
            choose_history,
        });
    }
    Model {
        plan,
        school,
        jobs,
        us: t.elapsed().as_micros(),
    }
}
pub fn test(m: Model) -> serde_json::Value {
    let mut results = vec![];
    for j in &m.jobs {
        let (rows, axes) = target(&m.plan.cfg, &j.kind, true);
        let train = target(&m.plan.cfg, &j.kind, false).0;
        let run = |v: &Binding, hits: usize| {
            let c = &m.school.bank[v.source];
            let p = v.apply(c);
            assert_eq!(assess(&train, &p, Some((v, c)))["hits"], hits);
            assess(&rows, &p, Some((v, c)))
        };
        let start = run(&j.guess.chosen, j.guess.hits);
        let blind = run(&j.blind.chosen, j.blind.hits);
        let exact = j.exact.winner.as_ref().map(|v| run(v, train.len()));
        let replay = |a: &Attempt| {
            assert_eq!(
                assess(&train, &a.end, None)["hits"],
                a.log.last().unwrap().after
            );
            assess(&rows, &a.end, None)
        };
        let history = replay(&j.history);
        let cold = replay(&j.cold);
        let old=match j.kind.as_str(){
         "cross"|"noise"=>Some(crate::relay::original(&m.plan.cfg,&j.kind)),
         "drift"=>Some(target(&m.plan.cfg,"symbolic",true).0),
         _=>None
        }.map(|earlier|{
            let read=|c:&Code| assess(&earlier,c,None);
            json!({"start":read(&j.history.start),"history":read(&j.history.end),"cold":read(&j.cold.end)})
        });
        results.push(json!({"old":old,"axes":axes,"exact":exact,"start":start,"blind":blind,"history":history,"cold":cold}))
    }
    json!(results)
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{cover::Test, egraph::Op};
    #[test]
    fn align_checks_budget_and_uses_traces() {
        let scene = Scene {
            values: vec![11, 12, 13],
            arcs: vec![vec![2, 1, 0], vec![3, 2, 1]],
            root: 0,
        };
        let ex = Observation {
            graph: scene,
            answer: 12,
        };
        let b = Batch::new([&ex]);
        let mut p:Plan=serde_json::from_str(r#"{"cfg":{"course":{"seed":1,"style":"synthetic","labels":10,"tests":2,"cap":{"lexical":true,"depth":1,"reach":10,"guards":10,"clauses":4,"support":2,"gain":1,"literals":4,"checks":200}},"epochs":[5,10],"prefix":[1],"cap":1,"limits":{"depth":2,"probes":1,"width":8,"checks":60,"conditions":8,"words":2,"min":1}},"width":8,"rounds":2,"kinds":[]}"#).unwrap();
        let bank = [vec![Op::Cond(
            Test::Is(vec![], 81),
            vec![Op::Move(1)],
            vec![],
        )]];
        let z = align(&b, &bank, &p, 452, false);
        assert_eq!((z.hits, z.calls), (0, 1));
        p.cfg.cap = 8;
        let z = align(&b, &bank, &p, 452, false);
        assert_eq!((z.hits, z.calls), (1, 4));
        assert_eq!(z.chosen.words[&81], 11);
        assert_eq!(z.chosen.axes, [1, 0]);
    }
}
