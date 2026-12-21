//! What the clause read does on pairs of passages and on ordinary stories, beside its controls. Evidence only: it writes
//! no checkpoint.
//! clause_report REQUEST slice N               the first N documents of each text: every position's evidence, as JSON lines
//! clause_report REQUEST pairs TEXT KEY SKIP TAKE   pairs both right, and the cost on TAKE stories of the last text after SKIP
//!
//! TEXT holds {"id", "text"} and KEY {"id", "pair", "kind", "asked", "at", "answer", "rivals"} a line: `at` is the place of
//! the decided word among the passage's words. It is right when the read gives it more than the other rival.
use qlm_block::clause_read::ClauseRead;
use qlm_block::fit::clauses::{estimate, Control, Parent, Request, Text};
use serde_json::{json, Value};
use std::collections::BTreeMap;

const SEED: u64 = 7;
const LN2: f64 = std::f64::consts::LN_2;
const Z95: f64 = 1.96;

fn rows(path: &str) -> Vec<Value> {
    let text = std::fs::read_to_string(path).unwrap();
    text.lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

struct Question {
    kind: String,
    pair: String,
    /// The passage up to the decided word, sentence ends included.
    before: Vec<u32>,
    answer: u32,
    other: u32,
}

/// The passages' ids by the checkpoint's own text policy.
fn questions(text: &str, key: &str, vocab: &[String]) -> Vec<Question> {
    let layer = qlm_block::TextLayer::closed(vocab.to_vec()).unwrap();
    let keys: BTreeMap<String, Value> = (rows(key).into_iter())
        .map(|k| (k["id"].as_str().unwrap().to_string(), k))
        .collect();
    let id = |w: &Value| layer.id(w.as_str().unwrap()).expect("a word of the model");
    (rows(text).iter())
        .map(|t| (t, &keys[t["id"].as_str().unwrap()]))
        .filter(|(_, k)| k["kind"] != "none")
        .map(|(t, k)| {
            let ids = layer.encode_document(t["text"].as_str().unwrap()).unwrap();
            let words = (ids.iter().enumerate()).filter(|(_, &x)| x != layer.end());
            let at = words.map(|w| w.0).nth(k["at"].as_u64().unwrap() as usize);
            let at = at.unwrap();
            let answer = id(&k["answer"]);
            assert_eq!(ids[at], answer);
            let rivals = k["rivals"].as_array().unwrap();
            let other = rivals.iter().find(|r| **r != k["answer"]).unwrap();
            let changed = k["kind"] == "change" && k["asked"] == 0;
            let kind = k["kind"].as_str().unwrap();
            Question {
                kind: if changed {
                    "change: the changed one".into()
                } else {
                    kind.into()
                },
                pair: k["pair"].as_str().unwrap().into(),
                before: ids[..at].to_vec(),
                answer,
                other: id(other),
            }
        })
        .collect()
}

fn pairs(parent: &Parent, qs: &[Question], arms: &[(&str, Option<&ClauseRead>, Control)]) {
    let mut one: BTreeMap<(usize, &str), Vec<bool>> = BTreeMap::new();
    let mut both: BTreeMap<(usize, &str, &str), Vec<bool>> = BTreeMap::new();
    let mut first: BTreeMap<(usize, &str), Vec<bool>> = BTreeMap::new();
    let mut step: BTreeMap<(usize, &str), Vec<bool>> = BTreeMap::new();
    for (n, q) in qs.iter().enumerate() {
        for (a, (_, read, control)) in arms.iter().enumerate() {
            let (native, found) = parent.after(&q.before, n, *control).unwrap();
            let row = match read {
                Some(r) => r.combine(&native, &found).unwrap(),
                None => native,
            };
            let right = row[q.answer as usize] > row[q.other as usize];
            let top = row.iter().all(|x| *x <= row[q.answer as usize]);
            let source = found.members.iter().find(|m| m.word == q.answer);
            let p = |w: u32| row[w as usize].exp();
            let used: f64 = found.members.iter().map(|m| p(m.word)).sum();
            let above = row.iter().filter(|x| **x > row[q.answer as usize]).count();
            println!(
                "{}",
                json!({"question": n, "pair": q.pair, "kind": q.kind, "arm": arms[a].0, "answer": p(q.answer),
                    "other": p(q.other), "members": used, "rank": above + 1, "member": source.is_some()})
            );
            for kind in [q.kind.as_str(), "all"] {
                one.entry((a, kind)).or_default().push(right);
                first.entry((a, kind)).or_default().push(top);
                both.entry((a, kind, &q.pair)).or_default().push(right);
                if let (Some(r), Some(m)) = (read, source) {
                    let p = r.choose(&found).unwrap();
                    let best = p.iter().all(|x| *x <= p[m.clause]);
                    step.entry((a, kind)).or_default().push(best);
                }
            }
        }
    }
    let share = |v: &[bool]| v.iter().filter(|x| **x).count() as f64 / v.len().max(1) as f64;
    for (&(a, kind), right) in &one {
        let of = |(k, _): &(&(usize, &str, &str), &Vec<bool>)| k.0 == a && k.1 == kind;
        let v: Vec<bool> = (both.iter().filter(of))
            .filter(|(_, v)| v.len() == 2)
            .map(|(_, v)| v.iter().all(|x| *x))
            .collect();
        let clause = step.get(&(a, kind)).map(|s| json!([share(s), s.len()]));
        println!(
            "{}",
            json!({"arm": arms[a].0, "kind": kind, "right": share(right), "first_word": share(&first[&(a, kind)]), "passages": right.len(),
                "both_right": share(&v), "pairs": v.len(), "clause_right": clause})
        );
    }
}

/// Bits a position worse than the row below the read, with an interval over stories.
fn cost(
    parent: &Parent,
    request: &Request,
    text: &Text,
    skip: usize,
    take: usize,
    read: &ClauseRead,
    control: Control,
) -> Value {
    let docs = parent
        .documents(&text.split, skip, take, &|| false)
        .unwrap();
    let positions: Vec<usize> = (docs.iter())
        .map(|d| d.iter().map(|s| s.len() + 1).sum())
        .collect();
    let mut worse = vec![0.0; docs.len()];
    let weights: Vec<f64> = read.clause.iter().map(|w| w.weight).collect();
    let found = parent
        .observe(&docs, control, request.limits.values)
        .unwrap();
    for p in &found {
        let logp = p.clauses(&weights);
        let score = read.word.weight / read.word.scale;
        worse[p.document] += (p.log_share(&logp, 0.0) - p.log_share(&logp, score)) / LN2;
    }
    let (n, m) = (positions.iter().sum::<usize>() as f64, docs.len() as f64);
    let mean = worse.iter().sum::<f64>() / n;
    let off = |(w, &p): (&f64, &usize)| (w - mean * p as f64).powi(2);
    let var = worse.iter().zip(&positions).map(off).sum::<f64>() / (m - 1.0);
    let half = Z95 * (var * m).sqrt() / n;
    json!({"bits_worse": mean, "ci95": [mean - half, mean + half], "positions": n, "shared_out": found.len(), "stories": m})
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let request: Request = serde_json::from_slice(&std::fs::read(&a[0]).unwrap()).unwrap();
    let never = || false;
    let parent = Parent::open(&request, &never).unwrap();
    let number = |i: usize| a[i].parse::<usize>().unwrap();
    if a[1] == "slice" {
        for t in &request.texts {
            let docs = parent.documents(&t.split, 0, number(2), &never).unwrap();
            for p in parent
                .observe(&docs, Control::None, request.limits.values)
                .unwrap()
            {
                println!(
                    "{}",
                    json!({"role": t.split.role, "document": p.document, "clause": p.clause,
                    "values": p.values, "members": p.members, "hit": p.hit})
                );
            }
        }
        return;
    }
    let fit = |control| {
        let e = estimate(&parent, &request, control, &never, &|_, _| ()).unwrap();
        let read = e.read(&parent.read);
        let weights: Vec<f64> = read.clause.iter().map(|w| w.weight).collect();
        println!(
            "{}",
            json!({"fit": format!("{control:?}"), "clause": weights, "word": read.word.weight, "outcomes": e.outcomes()})
        );
        read
    };
    let (any, other) = (Control::Any { seed: SEED }, Control::Other { seed: SEED });
    let (read, refitted) = (fit(Control::None), fit(any));
    let arms = [
        ("the row below", None, Control::None),
        ("clause read", Some(&read), Control::None),
        ("control: any clause, refitted", Some(&refitted), any),
        ("control: another clause, same weights", Some(&read), other),
    ];
    let text = request.texts.last().unwrap();
    for (name, read, control) in &arms {
        if let Some(r) = read {
            let c = cost(&parent, &request, text, number(4), number(5), r, *control);
            println!("{}", json!({"arm": name, "stories": c}));
        }
    }
    pairs(&parent, &questions(&a[2], &a[3], parent.vocab()), &arms);
}
