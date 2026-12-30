use crate::{
    cover::*,
    graph::*,
    join::{learn, Fit, Limit},
    readout::*,
    scale::alphabet,
    stories::*,
    stream::*,
    Rng,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
#[derive(Serialize, Deserialize)]
pub struct Model {
    s: Spec,
    lex: Lex,
    fits: Vec<(String, List)>,
    joint: Fit,
}
pub fn train(s: Spec) -> Model {
    let mut lex = Lex::default();
    let rows = data(&s, &mut lex, "train");
    let mut fits = vec![];
    let b = Batch::new(rows.iter().map(|c| &c.obs));
    let joint = learn(
        &b,
        &alphabet(4),
        Limit {
            depth: s.cap.depth,
            fast: true,
            states: s.cap.reach * 2,
            links: s.cap.reach * 8,
            pages: 2000000,
            checks: s.cap.checks,
        },
    );
    for arm in ["full", "order", "presence", "shuffled"] {
        let mut work = rows.clone();
        if arm == "shuffled" {
            let mut y = b.y.clone();
            Rng(s.seed ^ 0x895765).perm(&mut y);
            for (c, a) in work.iter_mut().zip(y) {
                c.obs.answer = a
            }
        }
        let obs = Batch::new(work.iter().map(|c| &c.obs));
        let axes = if arm == "order" {
            vec![0, 1]
        } else {
            vec![0, 1, 2, 3]
        };
        let mut lim = s.cap;
        if arm == "presence" {
            lim.lexical = false
        }
        let z = induce(&obs, &axes, lim);
        verify(&work, &z);
        fits.push((arm.into(), z))
    }
    Model {
        s,
        lex,
        fits,
        joint,
    }
}
pub fn test(m: Model) -> serde_json::Value {
    let s = &m.s;
    let mut lex = Lex::default();
    let train = data(s, &mut lex, "train");
    assert_eq!(lex.words, m.lex.words);
    let base = Base::fit(&train, 6, true);
    let mut regimes = vec![];
    let mut examples = vec![];
    for name in [
        "iid",
        "fresh",
        "wide",
        "active",
        "passive",
        "verb",
        "adverb",
        "third",
        "negative",
        "switch",
        "payload",
        "sham",
        "collision",
        "separator",
        "cipher",
        "unlink",
        "reverse",
    ] {
        let mut rows = data(s, &mut lex, name);
        if name == "unlink" {
            for c in &mut rows {
                c.obs.graph.arcs[2].fill(0)
            }
        }
        if name == "reverse" {
            for c in &mut rows {
                c.obs.graph.arcs.swap(2, 3)
            }
        }
        let scores = m
            .fits
            .iter()
            .map(|(_, z)| apply(&rows, &z.rules))
            .collect::<Vec<_>>();
        let single = apply(&rows, &m.fits[0].1.rules[..1.min(m.fits[0].1.rules.len())]);
        let joint = m.joint.solution.as_ref().map(|e| evaluate(&rows, e));
        let random = rows
            .iter()
            .map(|c| &c.obs.graph.values)
            .zip(&rows)
            .map(|(v, c)| v.iter().filter(|&&t| t == c.obs.answer).count() as f64 / v.len() as f64)
            .sum::<f64>();
        let indices = rows.iter().map(|c| c.target).collect::<Vec<_>>();
        let expected = rows.iter().map(|c| c.obs.answer).collect::<Vec<_>>();
        if matches!(name, "fresh" | "negative" | "third" | "switch" | "adverb") {
            examples.push(json!({"name":name,"text":lex.render(&rows[0].obs.graph.values),"gold":lex.name(expected[0]),"actual":lex.name(scores[0].words[0]),"position":indices[0],"got":scores[0].picks[0]}))
        }
        regimes.push(json!({"name":name,"scores":scores,"expected":expected,"indices":indices,"single":single,"joint":joint,"base":base.scores(&rows),"random":random}))
    }
    let mut prefixes = vec![];
    for n in 1..=m.fits[0].1.rules.len() {
        prefixes.push(apply(&train, &m.fits[0].1.rules[..n]).exact)
    }
    let mut gain = 0;
    for (i, r) in m.fits[0].1.rules.iter().enumerate() {
        gain += r.gain;
        assert_eq!(prefixes[i], gain)
    }
    json!({"regimes":regimes,"examples":examples,"prefix":prefixes})
}
