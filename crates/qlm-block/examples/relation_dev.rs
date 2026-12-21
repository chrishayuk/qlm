//! Fits the relation read on texts and answers and writes its reading of other texts, one JSON object a line.
//!
//! `relation_dev FIT.jsonl TEXTS.jsonl LINKING STEPS ORIGIN SMOOTHING OUT.jsonl [SIMILAR.json STRENGTH..]`: rows have `id`, `text` and `answer` (empty: no
//! number). An answer that is not a numeral is read as "no number": this read says numbers only. The answers of
//! TEXTS are never read.

use qlm_alu::{Alu, Limits, Value};
use qlm_block::invoke::Invocable;
use qlm_block::quantity::Domain;
use qlm_block::relation::{
    answers, fit_relations, links_of, numeral, readings, Anchor, Choice, Example, FitBounds,
    GoalOrigin, LinkConfig, Linking, Quantity, RelationTable,
};
use serde_json::{json, Value as Json};
use std::fmt::Write;

const PROGRAMS: [&str; 8] = [
    "arithmetic.successor",
    "arithmetic.predecessor",
    "arithmetic.add",
    "arithmetic.subtract",
    "arithmetic.abs_diff",
    "arithmetic.double",
    "arithmetic.max2",
    "arithmetic.min2",
];

fn example(text: &str, answer: Option<Value>) -> Example {
    let mut sentences: Vec<Vec<String>> = vec![vec![]];
    let words: Vec<&str> = text.split_whitespace().collect();
    for (i, w) in words.iter().enumerate() {
        sentences.last_mut().expect("one").push(w.to_string());
        if [".", "?", "!"].contains(w) && i + 1 < words.len() {
            sentences.push(vec![]);
        }
    }
    let quantities = (sentences.iter().enumerate())
        .flat_map(|(sentence, s)| {
            s.iter().enumerate().filter_map(move |(position, w)| {
                Some(Quantity {
                    sentence,
                    position,
                    value: numeral(w)?,
                })
            })
        })
        .collect();
    Example {
        goal: sentences.len() - 1,
        sentences,
        quantities,
        answer,
    }
}

fn rows(path: &str) -> Vec<Json> {
    std::fs::read_to_string(path)
        .expect(path)
        .lines()
        .map(|l| serde_json::from_str(l).expect("a JSON row"))
        .collect()
}

fn name_of(caps: &[Invocable], c: Choice) -> String {
    match c {
        Choice::Nothing => "nothing".to_string(),
        Choice::Stated => "stated".to_string(),
        Choice::Program(id) => (caps.iter().find(|c| c.id == id).expect("offered").name).clone(),
    }
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let ([fit, texts, linking, steps, origin, smoothing, out], borrow) = a.split_at(a.len().min(7))
    else {
        panic!(
            "usage: relation_dev FIT TEXTS LINKING STEPS ORIGIN SMOOTHING OUT [SIMILAR STRENGTH..]"
        )
    };
    let export: Json = serde_json::from_str(include_str!(
        "../../qlm-synth/tests/fixtures/curriculum001-library.json"
    ))
    .expect("the library");
    let (library, named, _) = qlm_synth::import::library_from_export(&export).expect("the library");
    let caps: Vec<Invocable> = PROGRAMS
        .iter()
        .map(|p| {
            let id = named.iter().find(|c| c.name == *p).expect(p).id;
            Invocable {
                id,
                name: p.to_string(),
                op: library.get(id).expect("in the library"),
                domain: Domain::Any,
                work: 100_000,
                store_bits: 1 << 16,
                contract: None,
            }
        })
        .collect();
    let name = |c: Choice| name_of(&caps, c);
    let alu = Alu::new(Limits::bounded(256, 1024));
    let config = LinkConfig {
        steps: steps.parse().expect("STEPS"),
        goal_origin: GoalOrigin::from_name(origin).expect("ORIGIN"),
        linking: Linking::from_name(linking).expect("LINKING"),
    };
    let bounds = FitBounds {
        iterations: 30,
        smoothing: smoothing.parse().expect("SMOOTHING"),
        ridge: 1.0,
        max_quantities: 6,
    };
    let examples: Vec<Example> = rows(fit)
        .iter()
        .map(|r| {
            let text = r["text"].as_str().expect("text");
            example(text, numeral(r["answer"].as_str().expect("answer")))
        })
        .collect();
    let (t, report) = fit_relations(&examples, &caps, &alu, config, bounds).expect("the fit");
    println!(
        "{}",
        json!({"rows": examples.len(), "unexplained": report.unexplained, "explanations": report.explanations,
            "log_likelihood": report.log_likelihood, "weights": t.weights.report(&config),
            "prior": t.prior.iter().map(|(c, n)| (name(*c), json!(n))).collect::<serde_json::Map<_, _>>()})
    );
    write_readings(&t, &caps, &alu, texts, out);
    let Some((similar, strengths)) = borrow.split_first() else {
        return;
    };
    let similar = serde_json::from_str(&std::fs::read_to_string(similar).expect(similar))
        .expect("word: [[word, similarity], ..]");
    for b in strengths {
        let t = (t.clone()).with_borrowing(b.parse().expect("STRENGTH"), &similar);
        write_readings(
            &t.expect("a table"),
            &caps,
            &alu,
            texts,
            &format!("{out}.{b}"),
        );
    }
}

/// Writes the reading of each of `texts` to `out`.
fn write_readings(t: &RelationTable, caps: &[Invocable], alu: &Alu, texts: &str, out: &str) {
    let name = |c: Choice| name_of(caps, c);
    let mut lines = String::new();
    for r in rows(texts) {
        let e = example(r["text"].as_str().expect("text"), None);
        let q: Vec<_> = (e.quantities.iter())
            .map(|q| links_of(t, &e, q.sentence, Anchor::Quantity(q.position)))
            .collect();
        let values: Vec<Value> = e.quantities.iter().map(|q| q.value.clone()).collect();
        let goal = links_of(t, &e, e.goal, Anchor::Goal);
        let read = readings(t, &goal, &q, &values, caps, alu);
        let top = &read[0];
        let said: Vec<Json> = (answers(&read).iter().take(3))
            .map(|(v, p)| json!([v.as_ref().map(|v| v.to_string()), p]))
            .collect();
        let line = json!({"id": r["id"], "answers": said, "choice": name(top.choice), "prob": top.prob,
            "operands": top.binding.iter().map(|&i| values[i].to_string()).collect::<Vec<_>>()});
        writeln!(lines, "{line}").expect("a string");
    }
    std::fs::write(out, lines).expect(out);
}
