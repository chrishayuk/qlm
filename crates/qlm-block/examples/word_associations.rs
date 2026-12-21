//! The word associations of a prepared text, for comparison and for research. The command that saves a delivered
//! checkpoint is `qlm fit`, which this does not replace.
//!
//! ```text
//! word_associations fit PARENT REQUEST.json OUT CREATED ENGINE_SHA256
//! word_associations compare VOCAB CLASSES.txt REQUEST.json OUT_PREFIX
//! ```
//! `compare` takes the vocabulary and each word's class from files, writes the raw count of every pair
//! (`<u4`, evidence words x vocabulary) and the table, and no checkpoint.
use qlm_block::fit::base::Split;
use qlm_block::fit::corpus::{documents, Source};
use qlm_block::fit::word_associations::{
    evidence, fit, occurrences, save, table, Counted, Settings,
};
use qlm_block::{Composition, Sections, WordAssociations};
use qlm_format::Checkpoint;
use serde::Deserialize;
use std::io::Write;
use std::path::Path;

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

fn text_sha256(text: &Split) -> String {
    let manifest = std::fs::read_to_string(&text.manifest).expect("the manifest");
    let manifest: serde_json::Value = serde_json::from_str(&manifest).expect("json");
    (manifest[&text.role]["text_sha256"]
        .as_str()
        .expect("a digest"))
    .to_owned()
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
        ["fit", parent, asked, out, created, engine] => {
            let r = request(asked);
            let parent = Checkpoint::open(parent).expect("the parent");
            let docs = documents(&source(&r.text), &parent.vocab, &never).expect("the text");
            let fitted = fit(&parent, &docs, &r.settings, &never).unwrap_or_else(|e| panic!("{e}"));
            let (sha, out) = (text_sha256(&r.text), Path::new(out));
            let id = save(
                &parent,
                &fitted,
                &r.settings,
                &r.text,
                &sha,
                engine.to_string(),
                out,
                created,
            )
            .expect("saved");
            // as a later process reads it
            let back = Checkpoint::open(out).expect("the new checkpoint");
            let sections = Sections::from_checkpoint(&back).expect("its sections");
            assert_eq!(sections.word_associations.as_deref(), Some(&fitted.table));
            Composition::from_sections(sections, &back.vocab).expect("a composition");
            println!(
                "{}",
                serde_json::json!({"checkpoint_id": id, "measured": fitted.measured,
                "class_rounds": fitted.rounds, "classes_settled": fitted.settled})
            );
        }
        ["compare", vocab, classes, asked, prefix] => {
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
            let docs = documents(&source(&r.text), &vocab, &never).expect("the text");
            let counts = occurrences(&docs, vocab.len()).expect("the vocabulary's words");
            let gives = evidence(&vocab, &counts, r.settings.common);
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
        _ => panic!("word_associations fit|compare ... (see the file's first lines)"),
    }
}
