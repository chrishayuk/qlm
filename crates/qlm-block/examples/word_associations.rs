//! The word associations of a prepared text over a given vocabulary and given classes, for comparison with a count made
//! outside the engine. It writes no checkpoint, so a file of classes cannot reach a model through it: `qlm fit` counts
//! the table of a model, and takes its classes from `fit/word_classes.rs` alone.
//!
//! ```text
//! word_associations VOCAB CLASSES.txt REQUEST.json OUT_PREFIX
//! ```
//! It writes the raw count of every pair (`<u4`, evidence words x vocabulary) and the table.
use qlm_block::fit::base::Split;
use qlm_block::fit::corpus::{encoded, Source};
use qlm_block::fit::word_associations::{evidence, occurrences, table, Counted, Settings};
use qlm_block::{spell::TextLayer, WordAssociations};
use serde::Deserialize;
use std::collections::HashSet;
use std::io::Write;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    text: Split,
    settings: Settings,
}

fn source(text: &Split) -> Source {
    (
        text.manifest.clone(),
        text.sha256.clone(),
        text.role.clone(),
    )
}

fn dump(t: &WordAssociations, prefix: &str) {
    let mut out =
        std::io::BufWriter::new(std::fs::File::create(format!("{prefix}.entries")).unwrap());
    for row in 0..t.parts().class.len() as u32 {
        for e in t.related(row) {
            for n in [row, e.row, e.stories] {
                out.write_all(&n.to_le_bytes()).unwrap();
            }
            out.write_all(&e.lift.to_le_bytes()).unwrap();
        }
    }
    let lifts: Vec<u8> = (t.parts().class_lift.iter())
        .flat_map(|x| x.to_le_bytes())
        .collect();
    std::fs::write(format!("{prefix}.class_lift"), lifts).unwrap();
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let request = |path: &str| -> Request {
        serde_json::from_str(&std::fs::read_to_string(path).expect(path)).expect("a request")
    };
    let never = || false;
    match args.as_slice() {
        [vocab, classes, asked, prefix] => {
            let r = request(asked);
            let lines = |p: &str| -> Vec<String> {
                std::fs::read_to_string(p)
                    .expect(p)
                    .lines()
                    .map(String::from)
                    .collect()
            };
            let vocab = lines(vocab);
            let class = (lines(classes).iter())
                .map(|c| c.parse().expect("a class"))
                .collect();
            let layer = TextLayer::closed(vocab.clone()).expect("a vocabulary");
            let text = encoded::read(&[source(&r.text)], &layer, &mut HashSet::new(), &never)
                .expect("the text");
            let docs: Vec<&[u32]> = text.documents.iter().collect();
            let counts = occurrences(&docs, vocab.len()).expect("the vocabulary's words");
            let gives = evidence(&vocab, &counts, r.settings.forms, r.settings.common);
            let counted = Counted::new(&docs, &gives, r.settings.limits, &never).unwrap();
            let mut raw =
                std::io::BufWriter::new(std::fs::File::create(format!("{prefix}.counts")).unwrap());
            for row in (0..vocab.len()).filter(|&a| gives[a]) {
                for n in counted.row(row) {
                    raw.write_all(&n.to_le_bytes()).unwrap();
                }
            }
            let mask: Vec<u8> = gives.iter().map(|&g| g.into()).collect();
            std::fs::write(format!("{prefix}.evidence"), mask).unwrap();
            let unknown = (vocab.iter().position(|w| w == "<unk>")).map(|row| row as u32);
            let (t, m) = table(&counted, gives, unknown, class, &r.settings, &never).unwrap();
            dump(&t, prefix);
            println!("{}", serde_json::json!(m));
        }
        _ => panic!("VOCAB CLASSES.txt REQUEST.json OUT_PREFIX"),
    }
}
