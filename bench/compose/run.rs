//! Evaluation only. No fitting, model changes, or answer injection into ordinary predictions.
//! Invoke with a bounded population. The key identifies the observed scoring position.
//! The support file is used only for the subsequent controlled graph edits.
use qlm_block::clause_read::{MEMBER, SELECTS};
use qlm_block::compose::{ComposedSession, Composition};
use qlm_block::sections::CompositionStage;
use qlm_block::state::{Mode, NodeKind};
use qlm_block::{Model, Policy, Sections};
use qlm_format::Checkpoint;
use serde_json::json;

struct Arm {
    model: Model,
    composition: Composition,
}

impl Arm {
    fn new(ck: &Checkpoint, sections: Sections) -> Arm {
        Arm {
            model: Model::from_checkpoint_base_only(ck).unwrap(),
            composition: Composition::from_sections(sections, &ck.vocab).unwrap(),
        }
    }
    fn session(&self, tokens: usize) -> ComposedSession<&Model> {
        // room for the exact memory's prefix as well
        self.composition
            .session(&self.model, Policy::Threshold, tokens + 1)
            .unwrap()
    }
}

/// The sections without the clause read.
fn without_clauses(s: &Sections) -> Sections {
    let mut p = s.clone();
    p.clauses = None;
    p.selected = None;
    p.composition
        .retain(|c| !matches!(c, CompositionStage::Clauses | CompositionStage::Selected));
    p
}

fn documents(ck: &Checkpoint, text: &str, lines: usize, docs: usize) -> Vec<Vec<u32>> {
    let layer = qlm_block::TextLayer::closed(ck.vocab.clone()).unwrap();
    let input = std::fs::read_to_string(text).unwrap();
    let all: Vec<_> = input.lines().collect();
    (all.chunks(lines).take(docs))
        .map(|c| layer.encode_document(&c.join(" ")).unwrap())
        .collect()
}

fn parity(ck: &Checkpoint, text: &str, lines: usize, docs: usize) {
    let sections = Sections::from_checkpoint(ck).unwrap();
    assert!(
        sections.clauses.is_some(),
        "a checkpoint with the clause read"
    );
    let (with, parent) = (
        Arm::new(ck, sections.clone()),
        Arm::new(ck, without_clauses(&sections)),
    );
    let (mut positions, mut differ, mut clauses, mut edges, mut replays) = (0, 0, 0, 0, 0);
    for ids in documents(ck, text, lines, docs) {
        let (mut a, mut b) = (with.session(ids.len() + 1), parent.session(ids.len() + 1));
        for &t in &ids {
            // A refused write fails the read. Never count that position as a successful comparison.
            let (x, y) = (
                a.next_log_probs().expect("composed parity read"),
                b.next_log_probs().expect("parent parity read"),
            );
            assert_eq!(x.len(), y.len());
            positions += 1;
            differ += usize::from(x.iter().zip(&y).any(|(p, q)| p.to_bits() != q.to_bits()));
            a.push_unscored_from(t, Mode::Observed).unwrap();
            b.push_unscored_from(t, Mode::Observed).unwrap();
        }
        let g = a.document().graph();
        let count = g.nodes_of(NodeKind::Clause).len();
        clauses += count;
        let sel = g.types.get(SELECTS);
        for &n in g.token_nodes() {
            edges += sel.map_or(0, |r| g.edges(n, r).len());
        }
        assert!(g.types.get(MEMBER).is_some() || count == 0);
        drop(g);
        replays += usize::from(a.replay_difference().unwrap().is_none());
    }
    println!(
        "{}",
        json!({"arm": 3, "documents": docs, "positions": positions, "differing_positions": differ,
        "clause_nodes": clauses, "selects_edges": edges, "replays_equal": replays})
    );
    assert_eq!(differ, 0);
    assert_eq!(replays, docs);
}

struct Question {
    id: String,
    kind: String,
    before: Vec<u32>,
    answer: u32,
    other: u32,
}

fn rows(path: &str) -> Vec<serde_json::Value> {
    (std::fs::read_to_string(path).unwrap().lines())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

/// The passages' questions by the checkpoint's own text policy (as clause_report reads them).
fn questions(ck: &Checkpoint, text: &str, key: &str) -> Vec<Question> {
    let layer = qlm_block::TextLayer::closed(ck.vocab.clone()).unwrap();
    let keys: std::collections::BTreeMap<String, serde_json::Value> = (rows(key).into_iter())
        .map(|k| (k["id"].as_str().unwrap().to_string(), k))
        .collect();
    let id = |w: &serde_json::Value| layer.id(w.as_str().unwrap()).expect("a word of the model");
    let mut out = vec![];
    for t in rows(text) {
        let k = &keys[t["id"].as_str().unwrap()];
        if k["kind"] == "none" {
            continue;
        }
        let ids = layer.encode_document(t["text"].as_str().unwrap()).unwrap();
        let words = (ids.iter().enumerate()).filter(|(_, &x)| x != layer.end());
        let at = words
            .map(|w| w.0)
            .nth(k["at"].as_u64().unwrap() as usize)
            .unwrap();
        let answer = id(&k["answer"]);
        assert_eq!(ids[at], answer);
        let other = (k["rivals"].as_array().unwrap().iter())
            .find(|r| **r != k["answer"])
            .unwrap();
        out.push(Question {
            id: t["id"].as_str().unwrap().into(),
            kind: k["kind"].as_str().unwrap().into(),
            before: ids[..at].to_vec(),
            answer,
            other: id(other),
        });
    }
    out
}

fn without_selected(s: &Sections) -> Sections {
    let mut p = s.clone();
    p.selected = None;
    p.composition
        .retain(|c| !matches!(c, CompositionStage::Selected));
    p
}

fn arms(ck: &Checkpoint, text: &str, key: &str, labels: &str, verify: bool) {
    let mut directional = [0usize; 3];
    use qlm_block::compose::edit_request::GraphEditRequest;
    let sections = Sections::from_checkpoint(ck).unwrap();
    let parent = Arm::new(ck, without_clauses(&sections));
    let writing = Arm::new(ck, without_selected(&sections));
    let beta = sections.selected.as_ref().unwrap().word.weight;
    let composed = Arm::new(ck, sections.clone());
    let labels: std::collections::BTreeMap<String, usize> = rows(labels)
        .into_iter()
        .map(|k| {
            (
                k["id"].as_str().unwrap().to_owned(),
                k["clause"].as_u64().unwrap() as usize,
            )
        })
        .collect();
    let mut count: std::collections::BTreeMap<(String, String), [usize; 3]> = Default::default();
    let (mut replays, mut asked, mut refused) = (0, 0, 0);
    let mut selection_bits = 0.;
    let mut changed = 0;
    let exact = |a: &[f64], b: &[f64]| {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
    };
    for q in &questions(ck, text, key) {
        let Some(&stating) = labels.get(&q.id) else {
            continue;
        };
        let mut w = writing.session(q.before.len() + 1);
        let mut b = parent.session(q.before.len() + 1);
        let mut c = composed.session(q.before.len() + 1);
        for &t in &q.before {
            w.push_unscored_from(t, Mode::Observed).unwrap();
            b.push_unscored_from(t, Mode::Observed).unwrap();
            c.push_unscored_from(t, Mode::Observed).unwrap();
        }
        let three = b.next_log_probs().unwrap();
        assert!(w
            .next_log_probs()
            .unwrap()
            .iter()
            .zip(&three)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        let one = c.next_log_probs().unwrap();
        let a = q.answer as usize;
        let top = qlm_block::address::top_k(&one, 1, |i, _| i != a)[0];
        println!(
            "{}",
            json!({"id":q.id,"rank":1+one.iter().filter(|&&v|v>one[a]).count(),"p":one[a].exp(),"max":one[top].exp(),"rival":one[q.other as usize].exp()})
        );
        let (last, written, clauses) = {
            let g = c.document().graph();
            let last = *g.token_sequence().unwrap().last().unwrap();
            let sel = g.types.get(SELECTS).unwrap();
            let written: Vec<(qlm_block::state::NodeId, f64)> = g
                .edges(last, sel)
                .iter()
                .map(|e| (e.dst, e.weight))
                .collect();
            let member = g.types.get(MEMBER).unwrap();
            let clauses: Vec<(qlm_block::state::NodeId, Vec<u32>)> =
                (g.nodes_of(NodeKind::Clause).iter())
                    .map(|&n| {
                        (
                            n,
                            g.edges(n, member)
                                .iter()
                                .map(|e| g.token(e.dst).unwrap() as u32)
                                .collect(),
                        )
                    })
                    .collect();
            (last, written, clauses)
        };
        let holds = |c: &Vec<u32>, w: u32| c.contains(&w);
        let pick =
            |f: &dyn Fn(&Vec<u32>) -> bool| clauses.iter().rev().find(|c| f(&c.1)).map(|c| c.0);
        let fact = Some(written[stating].0);
        let rival = pick(&|c| holds(c, q.other) && !holds(c, q.answer));
        let neither = pick(&|c| !holds(c, q.other) && !holds(c, q.answer));
        let latest = clauses.last().map(|c| c.0);
        let equal = written
            .iter()
            .map(|w| (w.0, 1.0 / written.len() as f64))
            .collect::<Vec<_>>();
        let one_of = |n: Option<qlm_block::state::NodeId>| {
            n.map(|n| {
                assert!(written.iter().any(|e| e.0 == n));
                let eps = 1e-12;
                written
                    .iter()
                    .map(|&(id, _)| {
                        (
                            id,
                            if id == n {
                                1. - eps
                            } else {
                                eps / (written.len() - 1) as f64
                            },
                        )
                    })
                    .collect()
            })
        };
        // An unused directed edge must leave every outcome unchanged, even under global normalization.
        let first = c.document().graph().token_sequence().unwrap()[0];
        c.apply_graph_edit(
            GraphEditRequest::ControlEdge {
                from: first,
                to: last,
            }
            .at(c.epoch()),
        )
        .unwrap();
        assert!(exact(&one, &c.next_log_probs().unwrap()));
        let edits: [(&str, Option<Vec<_>>); 6] = [
            ("2_equal", Some(equal)),
            ("4_fact_clause", one_of(fact)),
            ("5_last_clause", one_of(latest)),
            ("6_removed", Some(vec![])),
            ("7_other_clause", one_of(rival)),
            ("8_neither_clause", one_of(neither)),
        ];
        let mut rows: Vec<(String, Vec<f64>)> =
            vec![("1_full".into(), one.clone()), ("3_parent".into(), three)];
        for (arm, to) in edits {
            let Some(to) = to else {
                *count
                    .entry((q.kind.clone(), format!("{arm}_no_clause")))
                    .or_default() = {
                    let e = count
                        .get(&(q.kind.clone(), format!("{arm}_no_clause")))
                        .copied()
                        .unwrap_or_default();
                    [e[0] + 1, 0, 0]
                };
                continue;
            };
            let epoch = c.epoch();
            match c.apply_graph_edit(GraphEditRequest::Selects { token: last, to }.at(epoch)) {
                Ok(()) => rows.push((arm.into(), c.next_log_probs().unwrap())),
                Err(e) => {
                    refused += 1;
                    eprintln!("{arm}: {e}");
                }
            }
        }
        let removed = &rows.iter().find(|r| r.0 == "6_removed").unwrap().1;
        assert!(removed
            .iter()
            .zip(&rows[1].1)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        let other = q.other as usize;
        let gain = one[a] - removed[a];
        directional[0] += usize::from(gain > 0.);
        directional[1] += usize::from(gain > one[other] - removed[other]);
        directional[2] += usize::from(
            rows.iter()
                .any(|(arm, row)| arm == "7_other_clause" && row[other] > one[other]),
        );
        changed += usize::from(!exact(removed, &one));
        selection_bits += (one[a] - removed[a]) / std::f64::consts::LN_2;
        c.apply_graph_edit(
            GraphEditRequest::Selects {
                token: last,
                to: written,
            }
            .at(c.epoch()),
        )
        .unwrap();
        assert!(exact(&one, &c.next_log_probs().unwrap()));
        asked += 1;
        replays += usize::from(c.replay_difference().unwrap().is_none());
        for (arm, row) in &rows {
            let a = row[q.answer as usize];
            let (right, first) = (a > row[q.other as usize], row.iter().all(|x| *x <= a));
            // arms 7 and 8 are read against arm 1: the other clause's word rises; neither word rises
            let rises = match arm.as_str() {
                "7_other_clause" => row[q.other as usize] > one[q.other as usize],
                "8_neither_clause" => {
                    row[q.other as usize] <= one[q.other as usize] && a <= one[q.answer as usize]
                }
                _ => false,
            };
            let e = count.entry((q.kind.clone(), arm.clone())).or_default();
            *e = [
                e[0] + 1,
                e[1] + usize::from(first),
                e[2] + usize::from(if arm.starts_with('7') || arm.starts_with('8') {
                    rises
                } else {
                    right
                }),
            ];
        }
    }
    assert_eq!(asked, labels.len());
    // The frozen panel has a known direction. Keep exploratory reports
    // and their archived byte streams independent of this acceptance gate.
    if verify {
        assert!(asked > 0);
        assert_eq!(refused, 0);
        assert_eq!(replays, asked);
        assert_eq!(
            directional, [asked; 3],
            "answer gain, gain over rival, rival gain on redirect"
        );
    }
    eprintln!(
        "{}",
        json!({"irrelevant_exact":asked,"restored_exact":asked,"changed_on_removal":changed,"bits_lost_on_removal":selection_bits})
    );
    for ((kind, arm), [n, first, third]) in count {
        let name = if arm.starts_with('7') || arm.starts_with('8') {
            "as_marked"
        } else {
            "right_of_two"
        };
        println!(
            "{}",
            json!({"beta": beta, "kind": kind, "arm": arm, "n": n, "first": first, name: third})
        );
    }
    println!(
        "{}",
        json!({"questions": asked, "replays_equal": replays, "edits_refused": refused})
    );
}

/// Compare two real sessions, not a projection of saved scores.
/// Report-only: each story document's observed bits under the whole checkpoint, whatever its reads, so checkpoints
/// with different sections (the language base, the reuse parent, a composed read) are compared on the same documents.
fn bits(ck: &Checkpoint, args: &[String]) {
    use rayon::prelude::*;
    let [manifest, hash, role, skip, take, longest, threads] = args else {
        panic!("bits CK MANIFEST HASH ROLE SKIP TAKE LONGEST THREADS")
    };
    let size = |x: &str| x.parse::<usize>().unwrap();
    let (skip, take) = (size(skip), size(take));
    assert!(take > 0 && size(threads) > 0);
    let sections = Sections::from_checkpoint(ck).unwrap();
    let whole = Arm::new(ck, sections.clone());
    let source = (manifest.into(), hash.clone(), role.clone());
    let all = qlm_block::fit::corpus::documents(&source, &ck.vocab, &|| false).unwrap();
    let end = ck.vocab.len() as u32;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(size(threads))
        .build()
        .unwrap();
    let measured: Vec<_> = pool.install(|| {
        all[skip..skip + take]
            .par_iter()
            .map(|doc| {
                let n = doc.iter().map(|s| s.len() + 1).sum::<usize>();
                assert!(n <= size(longest));
                let mut c = whole.session(n + 1);
                let mut bits = 0.;
                for t in doc.iter().flat_map(|s| s.iter().copied().chain([end])) {
                    bits -= c.next_log_probs().unwrap()[t as usize] / std::f64::consts::LN_2;
                    c.push_unscored_from(t, Mode::Observed).unwrap();
                }
                json!({"n": n, "bits": bits})
            })
            .collect()
    });
    println!("{}", json!(measured));
}

fn stories(ck: &Checkpoint, args: &[String]) {
    use rayon::prelude::*;
    let [manifest, hash, role, skip, take, longest, threads] = args else {
        panic!("stories CK MANIFEST HASH ROLE SKIP TAKE LONGEST THREADS")
    };
    let size = |x: &str| x.parse::<usize>().unwrap();
    let (skip, take) = (size(skip), size(take));
    assert!(take > 0 && size(threads) > 0);
    let sections = Sections::from_checkpoint(ck).unwrap();
    let parent = Arm::new(ck, without_clauses(&sections));
    let composed = Arm::new(ck, sections.clone());
    let source = (manifest.into(), hash.clone(), role.clone());
    let all = qlm_block::fit::corpus::documents(&source, &ck.vocab, &|| false).unwrap();
    let end = ck.vocab.len() as u32;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(size(threads))
        .build()
        .unwrap();
    let measured: Vec<_> = pool.install(|| {
        all[skip..skip + take]
            .par_iter()
            .map(|doc| {
                let n = doc.iter().map(|s| s.len() + 1).sum::<usize>();
                assert!(n <= size(longest));
                let mut b = parent.session(n + 1);
                let mut c = composed.session(n + 1);
                let mut bits = 0.;
                for t in doc.iter().flat_map(|s| s.iter().copied().chain([end])) {
                    let base = b.next_log_probs().unwrap();
                    let row = c.next_log_probs().unwrap();
                    bits += (base[t as usize] - row[t as usize]) / std::f64::consts::LN_2;
                    b.push_unscored_from(t, Mode::Observed).unwrap();
                    c.push_unscored_from(t, Mode::Observed).unwrap();
                }
                json!({"n":n,"vs_reuse":bits})
            })
            .collect()
    });
    println!("{}", json!(measured));
}

/// Report-only, per question: rank, probabilities, the first choice and the top competitor's ids (and whether the first
/// choice is an eligible word), and the slot fit (from the model's own
/// embedding) of the answer and of the strongest eligible word, on the row the selected read's conditions see. With
/// the read's own predicates, the cell and its strength. Nothing here feeds a fit or a prediction.
fn report(ck: &Checkpoint, text: &str, key: &str) {
    use qlm_block::selected_read::SlotTable;
    let sections = Sections::from_checkpoint(ck).unwrap();
    let mut read = sections.selected.clone().unwrap();
    let embed = Model::from_checkpoint_base_only(ck).unwrap().embed;
    read.slots = Some(std::sync::Arc::new(
        SlotTable::of(&embed, read.width).unwrap(),
    ));
    let writing = Arm::new(ck, without_selected(&sections));
    let composed = Arm::new(ck, sections.clone());
    for q in &questions(ck, text, key) {
        let mut w = writing.session(q.before.len() + 1);
        let mut c = composed.session(q.before.len() + 1);
        for &t in &q.before {
            w.push_unscored_from(t, Mode::Observed).unwrap();
            c.push_unscored_from(t, Mode::Observed).unwrap();
        }
        let input = w.next_log_probs().unwrap();
        let g = w.document().graph();
        let (mixed, found) = read.observe(&g, &input).unwrap();
        let one = c.next_log_probs().unwrap();
        let a = q.answer as usize;
        let top = qlm_block::address::top_k(&one, 1, |i, _| i != a)[0];
        // the composed row's first choice, whatever the answer
        let first = qlm_block::address::top_k(&one, 1, |_, _| true)[0];
        let mut expected = None;
        let fit = |id: u32, e: &mut Option<Vec<f64>>| read.slot_fit(&mixed, id, e).unwrap();
        let strongest = qlm_block::selected_read::strongest(&mixed, &found).map(|i| found[i].0);
        let mut row = json!({"id": q.id, "kind": q.kind, "rank": 1 + one.iter().filter(|&&v| v > one[a]).count(),
            "p": one[a].exp(), "rival": one[q.other as usize].exp(), "top": top, "top_p": one[top].exp(),
            "eligible": found.len(), "answer_eligible": found.iter().any(|f| f.0 == q.answer),
            "first": first, "first_eligible": found.iter().any(|f| f.0 as usize == first),
            "answer_slot_fit": fit(q.answer, &mut expected)});
        if let Some(s) = strongest {
            row["strongest"] = json!(s);
            row["strongest_slot_fit"] = json!(fit(s, &mut expected));
        }
        if let Some(contribution) = &read.contribution {
            let resolved = read.resolve(&g, &mixed, &found, contribution).unwrap();
            row["strength"] = json!(resolved.weight);
        }
        println!("{row}");
    }
}

/// Report-only, over story documents: at every position where the read's resolved strength exceeds `above`, the
/// probability left on words that are not eligible and on END, before and after the contribution, and whether the
/// observed word was eligible. Summaries only.
fn force(ck: &Checkpoint, args: &[String]) {
    let [manifest, hash, role, skip, take, above] = args else {
        panic!("force CK MANIFEST HASH ROLE SKIP TAKE ABOVE")
    };
    let size = |x: &str| x.parse::<usize>().unwrap();
    let above: f64 = above.parse().unwrap();
    let sections = Sections::from_checkpoint(ck).unwrap();
    let read = sections.selected.clone().unwrap();
    let contribution = read
        .contribution
        .clone()
        .expect("a read with a contribution");
    let writing = Arm::new(ck, without_selected(&sections));
    let source = (manifest.into(), hash.clone(), role.clone());
    let all = qlm_block::fit::corpus::documents(&source, &ck.vocab, &|| false).unwrap();
    let end = ck.vocab.len();
    let (mut n, mut positions, mut not_eligible) = (0usize, 0usize, 0usize);
    let (mut rest_before, mut rest_after, mut end_before, mut end_after) = (0., 0., 0., 0.);
    for doc in &all[size(skip)..size(skip) + size(take)] {
        let len = doc.iter().map(|s| s.len() + 1).sum::<usize>();
        let mut w = writing.session(len + 1);
        for t in doc
            .iter()
            .flat_map(|s| s.iter().copied().chain([end as u32]))
        {
            let input = w.next_log_probs().unwrap();
            positions += 1;
            let g = w.document().graph();
            let (mixed, found) = read.observe(&g, &input).unwrap();
            if !found.is_empty() {
                let resolved = read.resolve(&g, &mixed, &found, &contribution).unwrap();
                if resolved.weight > above {
                    let after = resolved.settle(&mixed, &found).unwrap();
                    let outside = |row: &[f64]| {
                        1. - found.iter().map(|f| row[f.0 as usize].exp()).sum::<f64>()
                    };
                    n += 1;
                    rest_before += outside(&mixed);
                    rest_after += outside(&after);
                    end_before += mixed[end].exp();
                    end_after += after[end].exp();
                    not_eligible += usize::from(!found.iter().any(|f| f.0 == t));
                }
            }
            drop(g);
            w.push_unscored_from(t, Mode::Observed).unwrap();
        }
    }
    let mean = |x: f64| if n > 0 { x / n as f64 } else { 0. };
    println!(
        "{}",
        json!({"above": above, "positions": positions, "forced": n, "observed_not_eligible": not_eligible,
            "outside_before": mean(rest_before), "outside_after": mean(rest_after),
            "end_before": mean(end_before), "end_after": mean(end_after)})
    );
}

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [cmd, path, rest @ ..] = args.as_slice() else {
        panic!("expected command and checkpoint")
    };
    let ck = Checkpoint::open(path).unwrap();
    match (cmd.as_str(),rest){
        ("parity",[text,lines,docs])=>parity(&ck,text,lines.parse().unwrap(),docs.parse().unwrap()),
        ("arms"|"verify-arms",[text,key,labels])=>arms(&ck,text,key,labels,cmd=="verify-arms"),
        ("stories",_)=>stories(&ck,rest),
        ("report",[text,key])=>report(&ck,text,key),
        ("force",_)=>force(&ck,rest),
        ("bits",_)=>bits(&ck,rest),
        _=>panic!("arms|verify-arms CK TEXT KEY LABELS | parity WRITER TEXT LINES DOCS | stories CK MANIFEST HASH ROLE SKIP TAKE LONGEST THREADS | report CK TEXT KEY | force CK MANIFEST HASH ROLE SKIP TAKE ABOVE | bits CK MANIFEST HASH ROLE SKIP TAKE LONGEST THREADS")
    }
}
