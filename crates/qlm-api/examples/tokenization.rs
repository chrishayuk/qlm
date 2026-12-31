//! Generate recorded synthetic training snapshots, or test a new spelling.
use qlm_api::foundation2::Model;
use serde_json::{json, Value};
use std::path::Path;

fn snapshots(path: &Path) -> Result<Value, String> {
    // Nested prefixes of a small, deliberately repetitive teaching fixture.
    let lines = include_str!("../../../examples/data/vocabulary.txt")
        .lines()
        .collect::<Vec<_>>();
    let keys = [
        "happy",
        "un",
        "ly",
        "the little",
        "the little girl",
        "unhappiness",
        "happi",
        "ness",
        "girl",
        "little",
        "the",
        "unhappy",
        "a ",
        "the ",
    ];
    let mut rows = vec![];
    let mut prev = 0;
    let mut pin = String::new();
    for stories in [1, 10, 100, 1000, 10000, 100000] {
        let extra = (prev..stories)
            .map(|i| lines[i % lines.len()].to_string())
            .collect::<Vec<_>>();
        pin = if prev == 0 {
            Model::fit(path, &extra, &|| false)?
        } else {
            Model::append(path, &pin, &extra, &|| false)?
        };
        let m = Model::open(path, &pin, &|| false)?;
        let candidates=keys.iter().map(|&span|{
            let count=m.stories().iter().map(|s|s.matches(span).count()).sum::<usize>();
            let ev=m.evidence(span.as_bytes());
            let mut item=json!({"span":span,"occurrences":count,"decision":"absent","train":null,"checks":null,"gain":null,"passes_screen":false,"contributes":false});
            if let Some(e)=ev{
                item=json!({"span":span,"occurrences":count,"decision":if e.passes_screen {"contributing"}else{"recorded"},
                    "train":e.train,"checks":e.checks,"gain":e.gain,"passes_screen":e.passes_screen,"contributes":e.contributes});
            }
            item
        }).collect::<Vec<_>>();
        rows.push(json!({"stories":stories,"pin":pin,"candidates":candidates}));
        prev = stories;
    }
    Ok(
        json!({"source":"Synthetic, repeated lines from examples/data/vocabulary.txt. Nested prefixes, refitted on append. Counts are byte matches. Gain is total check bits over shorter suffixes.","keys":keys,"snapshots":rows}),
    )
}
fn main() -> Result<(), String> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let report = match args.as_slice() {
        [op, path] if op == "snapshots" => snapshots(Path::new(path))?,
        [op, path, pin, word] if op == "invent" => {
            let m = Model::open(Path::new(path), pin, &|| false)?;
            qlm_api::tokenization::invent(&m, word, &|| false)?
        }
        _ => return Err("use snapshots NEW_DB or invent DB PIN WORD".into()),
    };
    println!("{report}");
    Ok(())
}
