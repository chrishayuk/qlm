//! Bounded diagnostics through the public API. No selection on the probe population.
use qlm_api::{
    foundation2::{Model, Result},
    sha256,
};
use serde_json::json;
use std::{collections::BTreeSet, io::Read, path::Path};

fn fixture(kind: &str, seed: u64) -> Vec<String> {
    // SplitMix64. Select a byte independently for the nulls; for the positive
    // control a random initial state determines an eight-symbol cycle.
    let mut state = seed;
    let mut draw = || {
        state = state.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = state;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        x ^ (x >> 31)
    };
    (0..100)
        .map(|_| {
            let start = draw() % 8;
            (0..128)
                .map(|i| {
                    let symbol = match kind {
                        "cycle" => (start + i) % 8,
                        "uniform" => draw() % 8,
                        // Exact integer weights 840 / rank. The total is 2283.
                        "zipf" => {
                            let index = draw() % 2283;
                            [840, 1260, 1540, 1750, 1918, 2058, 2178, 2283]
                                .partition_point(|&v| v <= index) as u64
                        }
                        _ => unreachable!(),
                    };
                    char::from(b'a' + symbol as u8)
                })
                .collect()
        })
        .collect()
}

fn controls(root: &Path, seeds: u64) -> Result<()> {
    if !(1..=64).contains(&seeds) {
        return Err("use 1..64 seeds".into());
    }
    std::fs::create_dir(root).map_err(|e| e.to_string())?;
    for seed in 1..=seeds {
        for kind in ["uniform", "zipf", "cycle"] {
            let docs = fixture(kind, seed);
            let path = root.join(format!("{kind}-{seed}.db"));
            let pin = Model::fit(&path, &docs, &|| false)?;
            let m = Model::open(&path, &pin, &|| false)?;
            let mut seen = BTreeSet::new();
            let mut recorded = [0usize; 16];
            let mut qualified = [0usize; 16];
            for (story, text) in m.stories().iter().take(80).enumerate() {
                for end in 1..=text.len() {
                    for e in m.spans_at(story, end)? {
                        let i = e.key.len() - 1;
                        if seen.insert(e.key) {
                            recorded[i] += 1;
                            qualified[i] += usize::from(e.passes_screen);
                        }
                    }
                }
            }
            // Follow-up on a fixed key, without using the new outcomes for selection.
            let admitted = m.evidence(b"a").is_some_and(|e| e.passes_screen);
            let test = if admitted {
                let off = Model::set_span(&path, &pin, b"a", false, &|| false)?;
                let disabled = Model::open(&path, &off, &|| false)?;
                let probe = fixture(kind, seed + 10000);
                let comparison = disabled.compare(&m, &probe[..20], &|| false)?;
                let restored = Model::set_span(&path, &off, b"a", true, &|| false)?;
                assert_eq!(
                    Model::open(&path, &restored, &|| false)?.predict(b"a")?,
                    m.predict(b"a")?
                );
                Some(comparison)
            } else {
                None
            };
            println!(
                "{}",
                json!({"kind":kind,"seed":seed,"pin":pin,"recorded":recorded,
                "qualified":qualified,"a":admitted,"enabled_vs_withdrawn":test})
            );
        }
    }
    Ok(())
}

fn read(path: &str, budget: u64) -> Result<Vec<u8>> {
    let mut data = vec![];
    std::fs::File::open(path)
        .and_then(|f| f.take(budget + 1).read_to_end(&mut data))
        .map_err(|e| e.to_string())?;
    if data.len() as u64 > budget {
        return Err("input size".into());
    }
    Ok(data)
}

// Preserve every whitespace run and each story's spelling histogram.
// Do not pool the training, checking or held-out origins.
fn permute_words(stories: &mut [String], mut state: u64) {
    for text in stories {
        let mut words = text.split_ascii_whitespace().collect::<Vec<_>>();
        for i in (1..words.len()).rev() {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            words.swap(i, ((state as u128 * (i + 1) as u128) >> 64) as usize);
        }
        let mut out = String::with_capacity(text.len());
        let mut inside = false;
        for c in text.chars() {
            if c.is_ascii_whitespace() {
                out.push(c);
                inside = false;
            } else if !inside {
                out.push_str(words.pop().unwrap());
                inside = true;
            }
        }
        assert!(words.is_empty());
        assert_eq!(text.len(), out.len());
        *text = out;
    }
}

fn natural(db: &Path, train: &str, held: &str, mode: &str) -> Result<()> {
    let raw = read(train, 160_000_000)?;
    let data = read(held, 2_000_000)?;
    let mut stories = std::str::from_utf8(&raw)
        .map_err(|e| e.to_string())?
        .split('\0')
        .take(1000)
        .map(String::from)
        .collect::<Vec<_>>();
    let mut panel: Vec<String> = serde_json::from_slice(&data).map_err(|e| e.to_string())?;
    let norm = |s: &String| {
        s.split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .to_lowercase()
    };
    let origins: BTreeSet<_> = stories.iter().map(norm).collect();
    let targets: BTreeSet<_> = panel.iter().map(norm).collect();
    if stories.len() != 1000
        || panel.len() != 100
        || targets.len() != panel.len()
        || !origins.is_disjoint(&targets)
    {
        return Err("need 1,000 training and 100 distinct disjoint probe stories".into());
    }
    if mode == "permuted" {
        permute_words(&mut stories, 101);
        permute_words(&mut panel, 202);
        let roots: BTreeSet<_> = stories.iter().map(norm).collect();
        let checks: BTreeSet<_> = panel.iter().map(norm).collect();
        if checks.len() != panel.len() || !roots.is_disjoint(&checks) {
            return Err("overlap after permutation".into());
        }
    }
    let pin = Model::fit(db, &stories, &|| false)?;
    let m = Model::open(db, &pin, &|| false)?;
    if mode != "natural" {
        let mut report = m.score_ladder(&panel, 17, &|| false)?;
        report["mode"] = json!(mode);
        report["training_stream"] = json!(sha256(&raw));
        report["panel"] = json!(sha256(&data));
        println!("{report}");
        return Ok(());
    }
    let mut bits = 0.;
    let mut stops = 0.;
    let mut bytes = 0;
    for story in &panel {
        let s = m.score(story, &|| false)?;
        bytes += s.bytes;
        bits += s.bits;
        stops += s.stop_bits;
    }
    println!(
        "{}",
        json!({"training_stream":sha256(&raw),"fit":stories.len(),"pin":pin,
        "panel":sha256(&data),"stories":panel.len(),"bytes":bytes,"bits":bits,"stop_bits":stops,"bits_per_byte":bits/bytes as f64})
    );
    Ok(())
}
fn scale(db: &Path, stream: &str) -> Result<()> {
    let raw = read(stream, 160_000_000)?;
    let docs = std::str::from_utf8(&raw)
        .map_err(|e| e.to_string())?
        .split('\0')
        .map(String::from)
        .collect::<Vec<_>>();
    if docs.len() != 100000 {
        return Err("expected 100000 stories".into());
    }
    println!("{}", Model::fit(db, &docs, &|| false)?);
    Ok(())
}
fn replay(db: &Path, pin: &str, prompts: &str) -> Result<()> {
    let data = read(prompts, 4_000_000)?;
    let queries: Vec<String> = serde_json::from_slice(&data).map_err(|e| e.to_string())?;
    if queries.len() != 1044 {
        return Err("expected 1044 exposed prompts".into());
    }
    let m = Model::open(db, pin, &|| false)?;
    for p in queries {
        let proposals = m.proposals(&p, &|| false)?;
        let row = m.predict(p.as_bytes())?;
        assert!((row.iter().sum::<f64>() - 1.).abs() < 1e-12);
        println!("{}", json!([proposals, row.as_slice()]));
    }
    Ok(())
}

// A small public end-to-end fixture. Hold out every eleventh combination.
fn public_ladder(db: &Path) -> Result<()> {
    let mut fit = Vec::new();
    let mut panel = Vec::new();
    for name in [
        "Kit", "Ada", "Rae", "Léo", "Mia", "Nia", "Tia", "Sam", "Uma", "Kai",
    ] {
        for verb in ["found", "lost", "hid", "kept", "saw"] {
            for item in [
                "a ball",
                "the blue bag",
                "a bird",
                "one toy",
                "two boxes",
                "a bell",
                "the key",
                "a book",
                "some tea",
                "a cake",
            ] {
                let example = format!("{name} {verb} {item}.\n{name} went home.");
                if (fit.len() + panel.len()).is_multiple_of(11) {
                    panel.push(example)
                } else {
                    fit.push(example)
                }
            }
        }
    }
    let pin = Model::fit(db, &fit, &|| false)?;
    let m = Model::open(db, &pin, &|| false)?;
    println!("{}", m.score_ladder(&panel, 17, &|| false)?);
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [mode, db, stream] if mode == "scale" => scale(Path::new(db), stream),
        [mode, db, pin, prompts] if mode == "replay" => replay(Path::new(db), pin, prompts),
        [mode, root, n] if mode == "controls" => {
            controls(Path::new(root), n.parse().map_err(|_| "seed count")?)
        }
        [mode, db, train, held] if matches!(mode.as_str(), "natural" | "ladder" | "permuted") => {
            natural(Path::new(db), train, held, mode)
        }
        [mode, db] if mode == "public" => public_ladder(Path::new(db)),
        _ => Err(concat!(
            "public NEW_DB | controls NEW_DIR SEEDS | ",
            "natural/ladder/permuted NEW_DB NUL_STREAM JSON_STORIES | ",
            "scale NEW_DB NUL_STREAM | replay DB PIN JSON_PROMPTS"
        )
        .into()),
    }
}
