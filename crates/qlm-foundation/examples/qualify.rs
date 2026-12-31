//! Offline qualification. Supply a NUL-separated UTF-8 corpus and an unused output path.
use qlm_foundation::{Limits, Model, Request};
use std::{fs, path::Path};
fn main() -> Result<(), String> {
    let args = std::env::args().collect::<Vec<_>>();
    let root = Path::new(&args[1]);
    let db = Path::new(&args[2]);
    let limits = Limits {
        max_stories: 10000,
        max_tokens: 3_000_000,
        max_steps: 32,
        max_evidence: 100,
    };
    let docs = |file: &str| -> Vec<String> {
        fs::read_to_string(root.join(file))
            .unwrap()
            .split('\0')
            .map(String::from)
            .collect()
    };
    let stop = || false;
    let emit = |e| eprintln!("{e}");
    let receipt = |mut report: qlm_foundation::Report| {
        report["training"] = qlm_foundation::training_provenance();
        println!("{report}");
    };
    match args[3].as_str() {
        "train" => {
            let m = Model::train(db, &docs("train10000")[..100], &limits, &stop, &emit)?;
            receipt(m.info())
        }
        "continue" => {
            let mut m = Model::open(db, None, &limits)?;
            let d = docs("train10000");
            for rest in [&d[100..1000], &d[1000..]] {
                receipt(m.append(rest, &limits, &stop, &emit)?)
            }
        }
        "check" => {
            let mut m = Model::open(db, None, &limits)?;
            for (file, expected) in [("held", 13.26_f64), ("confirm", 12.82)] {
                let mut r = m.evaluate(&docs(file), &limits, &stop, &|_| {})?;
                r.as_object_mut().unwrap().remove("positions");
                println!("{r}");
                assert_eq!(
                    (r["perplexity"].as_f64().unwrap() * 100.).round(),
                    (expected * 100.).round()
                );
            }
            let req = Request {
                prompt: "the little".into(),
                steps: 5,
                seed: Some(42),
                evidence_offset: 0,
                evidence_limit: 30,
            };
            let on = m.predict(&req, &limits, &stop)?;
            m.set_authority(false, &limits, &stop)?;
            let off = m.predict(&req, &limits, &stop)?;
            assert_ne!(on.mass, off.mass);
            m.set_authority(true, &limits, &stop)?;
            let restored = m.predict(&req, &limits, &stop)?;
            assert_eq!(on.mass, restored.mass);
            assert_eq!(on.evidence, restored.evidence);
            assert_eq!(on.steps, restored.steps);
            println!("{} {} {}", on.pin, off.pin, restored.pin);
        }
        _ => return Err("use train, continue or check".into()),
    }
    Ok(())
}
