//! Same public driver linked against each revision. No predictions computed here.
use qlm_api::{foundation2::Model, sha256};
use std::{
    env,
    path::Path,
    time::{Duration, Instant},
};
const LESSON: &str = include_str!("../../../examples/data/vocabulary.txt");
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args().collect();
    let (op, db, n) = (&args[1], Path::new(&args[2]), args[3].parse::<usize>()?);
    assert!([100, 1000, 10000, 100000].contains(&n));
    let t = Instant::now();
    let cancel = || t.elapsed() > Duration::from_secs(180);
    let panel = env::var_os("LEXICAL_PANEL");
    let read = |dir: &std::ffi::OsStr, file: &str| -> std::io::Result<Vec<String>> {
        Ok(std::fs::read_to_string(Path::new(dir).join(file))?
            .split('\0')
            .map(str::to_owned)
            .collect())
    };
    if op == "fit" {
        let docs: Vec<_> = if let Some(dir) = &panel {
            read(dir, "train")?
        } else {
            LESSON
                .lines()
                .cycle()
                .take(n)
                .enumerate()
                .map(|(i, line)| format!("{line} {} 🦊", i % 113))
                .collect()
        };
        assert_eq!(docs.len(), n);
        let start = Instant::now();
        let pin = Model::fit(db, &docs, &cancel)?;
        println!("{} {pin}", start.elapsed().as_nanos());
        return Ok(());
    }
    let start = Instant::now();
    let model = Model::open(db, &args[4], &cancel)?;
    let ns = start.elapsed().as_nanos();
    if op == "open" {
        println!("{ns} {}", model.stories().len());
        return Ok(());
    }
    let mut all: Vec<_> = LESSON.lines().map(String::from).collect();
    all.extend([
        "".to_string(),
        "\0\r\n猫 🙂\t 🦊".into(),
        "A new flibberwock".into(),
    ]);
    if let Some(dir) = &panel {
        all = read(dir, "held")?;
    }
    let prefixes: Vec<_> = all
        .iter()
        .flat_map(|s| (0..=s.len()).map(move |i| &s.as_bytes()[..i]))
        .collect();
    let mut digest = Vec::new();
    let start = Instant::now();
    for _ in 0..if panel.is_some() { 1 } else { 32 } {
        for p in &prefixes {
            std::hint::black_box(model.predict(p)?);
        }
    }
    let ns = start.elapsed().as_nanos();
    for p in &prefixes {
        for v in model.predict(p)? {
            digest.extend(v.to_le_bytes());
        }
    }
    let rows = sha256(&digest);
    digest.clear();
    let mut bits = 0.;
    for s in &all {
        let score = model.score(s, &cancel)?;
        bits += score.bits;
        digest.extend(score.bits.to_le_bytes());
        digest.extend(score.stop_bits.to_le_bytes());
        for mut offer in model.proposals(s, &cancel)? {
            assert_eq!(offer.pin, model.pin());
            offer.pin.clear();
            digest.extend(format!("{offer:?}").as_bytes());
        }
        for seed in [None, Some(93)] {
            digest.extend(format!("{:?}", model.generate(s, 32, seed, &cancel)?).as_bytes());
        }
    }
    let behavior = sha256(&digest);
    digest.clear();
    let mut keys = std::collections::BTreeMap::new();
    for (i, doc) in model.stories().iter().enumerate().take(1130) {
        for j in 1..=doc.len() {
            for e in model.spans_at(i, j)? {
                keys.entry(e.key.clone()).or_insert(e);
            }
        }
    }
    for e in keys.values() {
        digest.extend(format!("{e:?}").as_bytes());
    }
    println!(
        "{ns} {} {} {} {rows} {behavior} {} {bits}",
        prefixes.len(),
        keys.len(),
        keys.values().filter(|e| e.contributes).count(),
        sha256(&digest)
    );
    Ok(())
}
