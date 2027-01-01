//! Held-out cost of charging the screen for the number of keys tried, and the
//! one-bit screen against every recorded key. Four independent 1,000-story fits,
//! each scored on its next 100 distinct stories, as in
//! scripts/qualify/lexical/replication.md.
//!
//! The charged rule is fitted, not applied afterwards: its threshold is one bit
//! plus log2 of the recorded keys, and each key is compared with the shorter
//! suffixes that passed that threshold.
use qlm_lexical::{ControlScores, Model, Rule};
use serde_json::json;
use std::{collections::BTreeSet, path::Path};

fn contrast(a: &[f64], b: &[f64]) -> serde_json::Value {
    let wins = a.iter().zip(b).filter(|(x, y)| x < y).count();
    let losses = a.iter().zip(b).filter(|(x, y)| x > y).count();
    json!({"wins":wins,"losses":losses,"net_bits_saved":b.iter().sum::<f64>()-a.iter().sum::<f64>()})
}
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
        let fit = |name: &str, rule: &Rule| -> Result<_, Box<dyn std::error::Error>> {
            let path = Path::new(out).join(format!("{offset}-{name}.db"));
            let pin = Model::build_ruled(&path, train, rule, &|| false)?;
            let m = Model::open(&path, &pin)?;
            let scores = m.score_controls(held, 17, &|| false)?;
            Ok((pin, m.inventory(), scores))
        };
        let standard = Rule::standard(train.len());
        let (pin, (recorded, passing), one) = fit("one-bit", &standard)?;
        let mut rule = standard;
        rule.gain_above_bits += (recorded as f64).log2();
        let (charged_pin, (_, charged_passing), charged) = fit("charged", &rule)?;
        let bytes: usize = one.iter().map(|r| r.full.bytes).sum();
        let bits = |rows: &[ControlScores], f: &dyn Fn(&ControlScores) -> f64| {
            rows.iter().map(f).collect::<Vec<_>>()
        };
        let per_byte = |v: &[f64]| v.iter().sum::<f64>() / bytes as f64;
        let full = bits(&one, &|r| r.full.bits);
        let every = bits(&one, &|r| r.all.bits);
        let words = bits(&one, &|r| r.prompt.bits);
        let after = bits(&one, &|r| r.charged.bits);
        let fitted = bits(&charged, &|r| r.full.bits);
        println!(
            "{}",
            json!({"offset":offset,"stories":held.len(),"bytes":bytes,"recorded":recorded,
            "one_bit":{"pin":pin,"passing":passing,"bits_per_byte":per_byte(&full)},
            "every_recorded":{"bits_per_byte":per_byte(&every)},
            "words_and_prompt":{"bits_per_byte":per_byte(&words)},
            "charge_applied_afterwards":{"passing":one[0].charged_keys,"bits_per_byte":per_byte(&after)},
            "charge_fitted":{"pin":charged_pin,"threshold_bits":rule.gain_above_bits,"passing":charged_passing,"bits_per_byte":per_byte(&fitted)},
            "one_bit_vs_every_recorded":contrast(&full,&every),
            "charge_fitted_vs_one_bit":contrast(&fitted,&full),
            "charge_fitted_vs_words_and_prompt":contrast(&fitted,&words)})
        );
    }
    Ok(())
}
