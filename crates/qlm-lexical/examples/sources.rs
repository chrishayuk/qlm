//! What each word source is worth. Four independent 1,000-story fits, each
//! scored on its next 100 distinct stories, as in
//! scripts/qualify/lexical/replication.md. For every source: its stated
//! evidence in the word estimate alone, then the held-out cost of the joint
//! prediction with that one source withdrawn.
use qlm_lexical::Model;
use serde_json::json;
use std::{collections::BTreeSet, path::Path};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [stream, out] = args.as_slice() else {
        return Err("NUL_STREAM NEW_DIRECTORY".into());
    };
    let raw = std::fs::read(stream)?;
    let all: Vec<&str> = std::str::from_utf8(&raw)?.split('\0').collect();
    std::fs::create_dir(out)?;
    let fold = |s: &str| {
        s.split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .to_lowercase()
    };
    let mut seen: BTreeSet<String> = all.iter().take(1000).map(|s| fold(s)).collect();
    for offset in [20_000usize, 40_000, 60_000, 80_000] {
        let mut group = vec![];
        for s in &all[offset..] {
            if group.len() == 1100 {
                break;
            }
            if !s.trim().is_empty() && seen.insert(fold(s)) {
                group.push(s.to_string());
            }
        }
        if group.len() != 1100 {
            return Err("too few distinct stories".into());
        }
        let (train, held) = group.split_at(1000);
        let path = Path::new(out).join(format!("{offset}.db"));
        let pin = Model::build(&path, train)?;
        let score = |m: &Model| -> Result<Vec<f64>, Box<dyn std::error::Error>> {
            held.iter().map(|s| Ok(m.score(s)?.bits)).collect()
        };
        let m = Model::open(&path, &pin)?;
        let bytes: usize = held.iter().map(|s| s.len()).sum();
        let full = score(&m)?;
        let mut rows = vec![];
        let mut head = pin.clone();
        for s in m.sources() {
            let off = Model::set_sources_with(&path, &head, &[(&s.name, false)], &|| false)?;
            let without = score(&Model::open(&path, &off)?)?;
            head = Model::set_sources_with(&path, &off, &[(&s.name, true)], &|| false)?;
            if score(&Model::open(&path, &head)?)? != full {
                return Err("restoration changed the score".into());
            }
            rows.push(json!({"name":s.name,"word_chain":{"stories":s.stories,"checks":s.checks,"gain_bits":s.gain},
                "withdrawn":{"bits_per_byte":without.iter().sum::<f64>()/bytes as f64,
                "stories_worse":without.iter().zip(&full).filter(|(a,b)|a>b).count(),
                "stories_better":without.iter().zip(&full).filter(|(a,b)|a<b).count(),
                "bits_lost":without.iter().sum::<f64>()-full.iter().sum::<f64>()}}));
        }
        println!(
            "{}",
            json!({"offset":offset,"pin":pin,"stories":held.len(),"bytes":bytes,
            "bits_per_byte":full.iter().sum::<f64>()/bytes as f64,"sources":rows})
        );
    }
    Ok(())
}
