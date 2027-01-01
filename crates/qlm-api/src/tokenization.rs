//! Bounded, public inspection reports for the opt-in qlm-lexical candidate.
use crate::lexical::{Cancel, Model, Result};
use serde_json::{json, Value};

pub fn invent(m: &Model, word: &str, cancel: Cancel) -> Result<Value> {
    if word.is_empty()
        || word.len() > 96
        || word.chars().any(|c| c.is_whitespace() || c.is_control())
    {
        return Err("supply one visible form of 1–96 UTF-8 bytes".into());
    }
    let prompt = include_str!("../../../examples/data/invent.txt")
        .trim_end()
        .replace("{word}", word);
    let proposals = m.proposals(&prompt, cancel)?;
    let generation = m.generate(&format!("{prompt} "), 128, None, cancel)?;
    let proposed = proposals.iter().any(|p| p.form == word);
    let generated = generation.text.split_ascii_whitespace().next() == Some(word);
    Ok(
        json!({"pin":m.pin(),"word":word,"prompt":prompt,"generation_prefix":format!("{prompt} "),"proposals":proposals,"proposed":proposed,
        "generation":generation,"generated":generated,"spelling":m.score(word,cancel)?}),
    )
}

/// Resolve every recorded, printable substring at UTF-8 boundaries for display.
/// Partial scalar keys are still available through the raw lexical API.
pub fn inspect(m: &Model, text: &str, cancel: Cancel) -> Result<Value> {
    if text.len() > 512 {
        return Err("inspect at most 512 UTF-8 bytes".into());
    }
    let mut spans = Vec::new();
    for (start, _) in text.char_indices() {
        if cancel() {
            return Err("cancelled".into());
        }
        for end in start + 1..=text.len().min(start + 16) {
            if let Some(s) = text.get(start..end) {
                if let Some(e) = m.evidence(s.as_bytes()) {
                    spans.push(json!({"start":start,"end":end,"form":s,"evidence":e}));
                }
            }
        }
    }
    Ok(
        json!({"pin":m.pin(),"stories":m.stories().len(),"text":text,"bytes":text.as_bytes(),"words":m.prompt_words(text)?,"proposals":m.proposals(text,cancel)?,
        "score":m.score(text,cancel)?,"spans":spans,"sources":m.sources(),"evidence":"stated"}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    #[test]
    fn interrupted_interventions_are_recoverable() -> Result<()> {
        use std::cell::Cell;
        let dir = std::env::temp_dir().join(format!("qlm-recovery-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let docs = include_str!("../../../examples/data/vocabulary.txt")
            .lines()
            .cycle()
            .take(100)
            .map(String::from)
            .collect::<Vec<_>>();
        let path = dir.join("polls.db");
        let run = &|| false;
        assert!(Model::open_head(&path, run).is_err());
        let pin = Model::fit(&path, &docs, run)?;
        let calls = Cell::new(0);
        let count = &|| {
            calls.set(calls.get() + 1);
            false
        };
        let off = Model::set_span(&path, &pin, b"un", false, count)?;
        let after_off = calls.get();
        Model::open(&path, &off, count)?;
        let on = Model::set_span(&path, &off, b"un", true, count)?;
        // The probe polls once before writing. Stop at the first poll after each publication.
        for (n, expected, withdrawn) in [(after_off, off, true), (calls.get(), on, false)] {
            let db = dir.join(format!("{n}.db"));
            let parent = Model::fit(&db, &docs, run)?;
            let m = Model::open(&db, &parent, run)?;
            let polls = Cell::new(0);
            let reason = m
                .probe_span(&db, "un", &|| {
                    polls.set(polls.get() + 1);
                    polls.get() > n + 1
                })
                .unwrap_err();
            assert!(
                reason.to_string().contains("cancelled") && reason.to_string().contains(&expected),
                "{reason}"
            );
            assert!(Model::open_head(&db, &|| true).is_err());
            let tip = Model::open_head(&db, run)?;
            assert_eq!(tip.pin(), expected);
            assert_eq!(!tip.withdrawals().is_empty(), withdrawn);
            assert!(Model::append(&db, &parent, &docs[..1], run).is_err());
            let restored = if withdrawn {
                Model::set_span(&db, tip.pin(), b"un", true, run)?
            } else {
                expected
            };
            assert_eq!(
                Model::open_head(&db, run)?.predict(b"un")?,
                m.predict(b"un")?
            );
            let next = Model::append(&db, &restored, &docs[..1], run)?;
            assert_eq!(Model::open_head(&db, run)?.pin(), next);
        }
        fs::remove_dir_all(dir).unwrap();
        Ok(())
    }
    #[test]
    fn controlled_lifecycle() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("qlm-lexical-api-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let path = &dir.join("lesson.db");
        let stop = &|| false;
        let docs = include_str!("../../../examples/data/vocabulary.txt")
            .lines()
            .cycle()
            .take(100)
            .map(String::from)
            .collect::<Vec<_>>();
        let pin = Model::fit(path, &docs, stop)?;
        let m = Model::open(path, &pin, stop)?;
        let span_report = inspect(&m, "un", stop)?;
        let e = &span_report["spans"]
            .as_array()
            .unwrap()
            .iter()
            .find(|s| s["form"] == "un")
            .unwrap()["evidence"];
        assert_eq!(e["contributes"], true);
        assert_eq!(e["passes_screen"], true);
        assert!(e.get("qualified").is_none());
        let text = "Café\tCafé\n茶 🐦";
        let view = inspect(&m, text, stop)?;
        assert_eq!(view["bytes"], json!(text.as_bytes()));
        assert_eq!(view["words"][0]["identity"], view["words"][1]["identity"]);
        assert_eq!(view["words"][1]["start"], 6);
        assert_eq!(view["words"][3]["end"], 20);
        assert!(inspect(&m, &"a".repeat(513), stop).is_err());
        assert!(inspect(&m, text, &|| true).is_err());
        assert!(invent(&m, "two words", stop).is_err());
        let invention = invent(&m, "flibberwock", stop)?;
        assert_eq!(invention["generated"], false);
        assert_eq!(invention["generation"]["text"], "happy bird.");
        let held = vec![text.into(), "unhappy".into(), String::new()];
        let ladder = m.score_ladder(&held, 17, stop)?;
        assert_eq!(ladder["arms"]["full"]["full_vs_arm"]["equal"], 3);
        assert!(m.score_ladder(&[], 17, stop).is_err());
        assert!(m.score_ladder(&held, 17, &|| true).is_err());
        let audit = m.audit(b"un", 10, stop)?;
        assert_eq!(audit.witnesses.len(), 10);
        assert!(m.audit(b"un", 9, stop).is_err());
        assert!(m.probe_span(path, "un", &|| true).is_err());
        assert!(m.probe_span(path, "", stop).is_err());
        assert_eq!(
            m.probe_span(path, "unhappiness", stop)?["status"],
            "unavailable"
        );
        let off = Model::set_span(path, &pin, b"un", false, stop)?;
        let mid = Model::open(path, &off, stop)?;
        assert_eq!(mid.withdrawals(), [b"un".to_vec()]);
        assert_ne!(mid.predict(b"un")?, m.predict(b"un")?);
        assert!(Model::append(path, &pin, &held, stop).is_err());
        let change = m.compare(&mid, &held, stop)?;
        assert_eq!(change.improved + change.degraded + change.equal, 3);
        assert!(
            (change.before_bits - change.after_bits - change.gain_bits + change.loss_bits).abs()
                < 1e-11
        );
        let pin2 = Model::set_span(path, &off, b"un", true, stop)?;
        let restored = Model::open(path, &pin2, stop)?;
        assert_eq!(m.compare(&restored, &held, stop)?.equal, 3);
        assert_eq!(restored.predict(b"un")?, m.predict(b"un")?);
        assert!(m.compare(&mid, &[], stop).is_err());
        assert!(m.compare(&mid, &held, &|| true).is_err());
        let mut affected = 0;
        for story in docs[..10].iter().chain(&held) {
            for end in 0..=story.len() {
                let prefix = &story.as_bytes()[..end];
                let row = m.predict(prefix)?.map(f64::to_bits);
                assert_eq!(row, restored.predict(prefix)?.map(f64::to_bits));
                if row != mid.predict(prefix)?.map(f64::to_bits) {
                    affected += 1;
                    assert!(prefix.ends_with(b"un"));
                }
            }
        }
        assert!(affected > 0);
        let report = restored.probe_span(path, "un", stop)?;
        assert_eq!(report["status"], "restored");
        assert_eq!(report["before"], report["restored"]);
        let pin3 = Model::append(path, report["restored_pin"].as_str().unwrap(), &held, stop)?;
        let after = Model::open(path, &pin3, stop)?;
        assert_eq!(after.stories()[100], text);
        assert_eq!(after.words(100)?[0].identity, view["words"][0]["identity"]);
        assert_eq!(Model::open(path, &pin, stop)?.stories(), docs);
        let both = Model::set_spans(path, &pin3, &[(b"n", false), (b"un", false)], stop)?;
        let extended = Model::append(path, &both, &held, stop)?;
        let latest = Model::open(path, &extended, stop)?;
        assert_eq!(latest.withdrawals(), &[b"n".to_vec(), b"un".to_vec()]);
        let partial = Model::set_span(path, &extended, b"un", true, stop)?;
        assert_eq!(
            Model::open(path, &partial, stop)?.withdrawals(),
            &[b"n".to_vec()]
        );
        assert!(after.withdrawals().is_empty());
        drop((m, mid, after, restored, latest));
        fs::remove_dir_all(dir).unwrap();
        Ok(())
    }
}
