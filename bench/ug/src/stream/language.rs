//! Separate fixture. Neither names, words, nor actor slots enter the search.
use super::*;
const NAMES: &[&str] = &[
    "Asha", "Ben", "Cam", "Dara", "Emi", "Fred", "Gina", "Hugo", "Ivy", "Joel", "Kai", "Liam",
    "Mei", "Nina", "Ori", "Priya", "Quin", "Rae", "Sam", "Tom", "Una", "Vince", "Wes", "Xia",
    "Yara", "Zoe",
];
fn examples(c: &Config, part: &str) -> (Vec<Trial>, String) {
    let held = part != "train";
    let h = if held { c.length } else { c.events };
    let w = if held { c.positions + 3 } else { c.positions };
    let mut rng = Rng(c.seed ^ if held { 0xa73d1 } else { 0x9898a });
    let mut log = String::new();
    let mut out = vec![];
    for k in 0..if held { c.test } else { c.n } {
        let mut names = if held {
            NAMES[12..].to_vec()
        } else {
            NAMES[..12].to_vec()
        };
        rng.shuffle(&mut names);
        names.truncate(w);
        let q = names[rng.pick(w)];
        let mut tokens = BTreeMap::new();
        let mut rows = vec![vec![1]];
        tokens.insert(q.to_owned(), 1);
        let mut current = q;
        let mut prev = 0;
        let mut states = vec![prev];
        if k == 0 {
            log.push_str(&format!("Query {q}\n"))
        }
        for i in 0..h {
            rng.shuffle(&mut names);
            let mut a = names[0];
            let mut b = names[1];
            if part == "inverted" {
                std::mem::swap(&mut a, &mut b)
            }
            let j = rng.pick(3);
            let (words, l, r) = match part {
                "paraphrase" => (
                    [
                        ["Afterward", "Earlier", "Next"][j],
                        a,
                        "switched",
                        "with",
                        b,
                    ],
                    1,
                    4,
                ),
                "shift" => ([a, "exchanged", "places", "with", b], 0, 4),
                "both" => ([a, "and", b, "swapped", "seats"], 0, 2),
                _ => (
                    [["First", "Then", "Later"][j], a, "swapped", "with", b],
                    1,
                    4,
                ),
            };
            if k == 0 {
                log.push_str(&format!("{}\n", words.join(" ")))
            }
            if current == a {
                current = b;
                prev = i * 5 + 1 + r
            } else if current == b {
                current = a;
                prev = i * 5 + 1 + l
            }
            states.push(prev);
            let mut row = vec![];
            for v in words.join(" ").split_whitespace() {
                let next = tokens.len() as u32 + 1;
                row.push(*tokens.entry(v.to_owned()).or_insert(next))
            }
            rows.push(row)
        }
        if k == 0 {
            log.push_str(&format!("Target {current}\n"))
        }
        assert_eq!(rows.iter().flatten().nth(prev), tokens.get(current));
        out.push(Trial {
            input: Case {
                rows,
                gold: prev,
                via: vec![],
            },
            states,
            slots: (0..h).collect(),
            order: vec![],
        })
    }
    (out, log)
}
pub(super) fn run(train: bool) {
    for line in io::stdin().lock().lines() {
        let l = line.unwrap();
        if train {
            let cfg: Config = serde_json::from_str(&l).unwrap();
            let (xs, example) = examples(&cfg, "train");
            let f = fit(&cfg, &xs, "beam", None);
            println!("{}", json!({"cfg":cfg,"fit":f,"example":example}))
        } else {
            let a: serde_json::Value = serde_json::from_str(&l).unwrap();
            let cfg: Config = serde_json::from_value(a["cfg"].clone()).unwrap();
            let f: Fit = serde_json::from_value(a["fit"].clone()).unwrap();
            let r = f.best.unwrap();
            for part in ["same", "paraphrase", "inverted", "shift", "both"] {
                let (xs, example) = examples(&cfg, part);
                let score = assess(&xs, &r, cfg.bound);
                println!(
                    "{}",
                    json!({"seed":cfg.seed,"part":part,"score":score,"example":example})
                )
            }
        }
    }
}
