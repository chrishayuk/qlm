//! Reads whole distributions with their evidence: over each prompt, then over the likeliest tokens after it.
use crate::Outcome;
use qlm_block::{
    sections::CompositionStage, spell::TextLayer, Composition, Model, Policy, Sections,
};
use qlm_format::sha256_hex;
use serde_json::{json, Value};
use std::{
    io::{self, BufRead, Write},
    sync::Arc,
};

const MAX_TOKENS: usize = 4096;

/// One line for each request: at each position the digest of the distribution's bits and the evidence for it.
pub fn all(model: Model, sections: Sections, words: &[String]) -> Outcome<()> {
    let text = TextLayer::for_sections(words.to_vec(), &sections)?;
    let composition = Composition::from_sections(sections, words)?;
    let model = Arc::new(model);
    let mut out = io::stdout().lock();
    for line in io::stdin().lock().lines() {
        let request: Value = serde_json::from_str(&line?)?;
        let prompt = request["prompt"].as_str().ok_or("no prompt")?;
        let more = request["max_tokens"].as_u64().ok_or("no max_tokens")? as usize;
        let mut s = composition.session(model.clone(), Policy::Threshold, MAX_TOKENS)?;
        let ids = text.encode(prompt)?;
        let mut positions = Vec::new();
        for i in 0..ids.len() + more {
            let (p, evidence) = s.next_with_evidence().map_err(|e| format!("{e:?}"))?;
            let bits: Vec<u8> = p.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect();
            let best = (0..p.len())
                .max_by(|&a, &b| p[a].total_cmp(&p[b]))
                .ok_or("no words")?;
            let token = ids.get(i).copied().unwrap_or(best as u32);
            positions.push(json!({"bits": sha256_hex(&bits), "n": p.len(), "token": token, "evidence": evidence.to_json()}));
            s.push(token)?;
        }
        writeln!(out, "{}", json!({"prompt": prompt, "positions": positions}))?;
    }
    Ok(())
}

/// The model without one of its parts, and without the stage that runs it.
fn removed(mut s: Sections, part: &str) -> Outcome<Sections> {
    let stage = match part {
        "slots" => {
            (s.slots, s.slot_rules) = (None, None);
            CompositionStage::Slots
        }
        "numeric" => {
            (s.numeric, s.read_policy, s.read_templates) = (None, None, None);
            CompositionStage::NumericRead
        }
        "spelling" => {
            s.spell = None;
            CompositionStage::Spell
        }
        _ => return Err(format!("{part} is no part to remove").into()),
    };
    s.composition.retain(|c| *c != stage);
    s.check()?;
    Ok(s)
}

/// One line for each request: its positions, and those where the distribution is another without `part`. Both sessions
/// are given the same tokens: the prompt, then what the whole model finds likeliest.
pub fn without(model: Model, sections: &Sections, words: &[String], part: &str) -> Outcome<()> {
    let text = TextLayer::for_sections(words.to_vec(), sections)?;
    // the numeric read stands on the other two, so what they do is measured in the model that has no numeric read
    let from = match part {
        "numeric" => sections.clone(),
        _ => removed(sections.clone(), "numeric")?,
    };
    let less = Composition::from_sections(removed(from.clone(), part)?, words)?;
    let whole = Composition::from_sections(from, words)?;
    let model = Arc::new(model);
    let mut out = io::stdout().lock();
    for line in io::stdin().lock().lines() {
        let request: Value = serde_json::from_str(&line?)?;
        let prompt = request["prompt"].as_str().ok_or("no prompt")?;
        let more = request["max_tokens"].as_u64().ok_or("no max_tokens")? as usize;
        let mut a = whole.session(model.clone(), Policy::Threshold, MAX_TOKENS)?;
        let mut b = less.session(model.clone(), Policy::Threshold, MAX_TOKENS)?;
        let ids = text.encode(prompt)?;
        let (mut changed, mut largest, mut inside) = (0, 0f64, 0);
        for i in 0..ids.len() + more {
            let (p, q) = (a.next_log_probs()?, b.next_log_probs()?);
            let far = p
                .iter()
                .zip(&q)
                .map(|(x, y)| (x.exp() - y.exp()).abs())
                .fold(0., f64::max);
            let same =
                p.len() == q.len() && p.iter().zip(&q).all(|(x, y)| x.to_bits() == y.to_bits());
            changed += usize::from(!same);
            inside += usize::from(a.spelling());
            largest = largest.max(far);
            let best = (0..p.len())
                .max_by(|&a, &b| p[a].total_cmp(&p[b]))
                .ok_or("no words")?;
            let token = ids.get(i).copied().unwrap_or(best as u32);
            a.push(token)?;
            if let Err(why) = b.push(token) {
                writeln!(
                    io::stderr(),
                    "after {i} tokens the smaller model cannot go on: {why}"
                )?;
                break;
            }
        }
        writeln!(
            out,
            "{}",
            json!({"prompt": prompt, "positions": ids.len() + more, "changed": changed, "largest": largest, "inside_a_spelled_word": inside})
        )?;
    }
    Ok(())
}
