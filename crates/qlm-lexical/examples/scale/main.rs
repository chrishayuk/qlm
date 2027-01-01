//! Separate process per phase. No evaluation forms enter fitting or proposal generation.
mod panel;
use panel::{hash, load};
use qlm_lexical::Model;
use serde_json::{json, Value};
use std::{
    collections::HashSet,
    fs,
    path::Path,
    time::{Duration, Instant},
};
type Fallible<T> = Result<T, Box<dyn std::error::Error>>;
fn quantile(ns: &[u128], q: usize) -> u128 {
    ns[(q * ns.len()).div_ceil(100) - 1]
}
fn measure(m: &Model, held: &[String], cancel: &dyn Fn() -> bool) -> Fallible<Value> {
    let mut latency = vec![];
    let mut forms = vec![];
    let mut correct = 0;
    let mut covered = 0;
    let mut offered = 0;
    let mut bytes = 0;
    let mut totals = [0.; 9];
    let mut charged_keys = None;
    let mut novel = 0;
    let mut novel_covered = 0;
    let mut novel_correct = 0;
    let mut proposals = vec![];
    let lexicon = m
        .stories()
        .iter()
        .flat_map(|s| s.split_ascii_whitespace())
        .collect::<HashSet<_>>();
    // Measure one first call separately from the per-prompt warm series.
    let first = held[0].rsplit_once(' ').unwrap().0;
    let t = Instant::now();
    let first_offers = m.proposals_with(first, cancel)?;
    let first_ns = t.elapsed().as_nanos();
    for text in held {
        let (prompt, answer) = text.rsplit_once(' ').unwrap();
        let t = Instant::now();
        let options = m.proposals_with(prompt, cancel)?;
        latency.push(t.elapsed().as_nanos());
        if proposals.is_empty() {
            assert_eq!(first_offers, options);
        }
        let contains = options.iter().any(|p| p.form == answer);
        // Diagnose the ordering induced by the original lexical mass. No trained ranker.
        let choice = options.iter().min_by(|a, b| {
            b.probability
                .total_cmp(&a.probability)
                .then_with(|| a.form.cmp(&b.form))
        });
        let hit = choice.is_some_and(|p| p.form == answer);
        if !lexicon.contains(answer) {
            novel += 1;
            novel_covered += usize::from(contains);
            novel_correct += usize::from(hit);
        }
        covered += usize::from(contains);
        correct += usize::from(hit);
        offered += options.len();
        proposals.push((contains, hit));
    }
    latency.sort_unstable();
    let t = Instant::now();
    for text in held {
        bytes += text.len();
        forms.push(m.score_with(text, cancel)?.bits);
    }
    let score_ns = t.elapsed().as_nanos();
    let mut gains = 0.;
    let mut losses = 0.;
    for (row, exact) in m
        .score_controls(held, 1987, cancel)?
        .into_iter()
        .zip(&forms)
    {
        assert_eq!(row.full.bits, *exact);
        if let Some(old) = charged_keys {
            assert_eq!(row.charged_keys, old);
        } else {
            charged_keys = Some(row.charged_keys);
        }
        let gain = row.disabled.bits - row.full.bits;
        gains += gain.max(0.);
        losses += (-gain).max(0.);
        for (target, score) in totals.iter_mut().zip([
            row.uniform,
            row.marginal,
            row.fourgram,
            row.disabled,
            row.prompt,
            row.all,
            row.shuffled,
            row.charged,
            row.full,
        ]) {
            *target += score.bits;
        }
    }
    let [uniform, marginal, fourgram, disabled, prompt, all, shuffled, charged, full] =
        totals.map(|x| x / bytes as f64);
    Ok(
        json!({"stories":held.len(),"bytes":bytes,"bpb":{"uniform":uniform,"marginal":marginal,"fourgram":fourgram,"disabled":disabled,"prompt":prompt,"all":all,"shuffled":shuffled,"charged":charged,"full":full},"charged_keys":charged_keys,
        "full_vs_disabled":{"gross_gain_bits":gains,"gross_loss_bits":losses},
        "proposals":{"first_ns":first_ns,"p50_ns":quantile(&latency,50),"p95_ns":quantile(&latency,95),"offered":offered,"covered":covered,"mass_top1":correct,"novel":novel,"novel_covered":novel_covered,"novel_top1":novel_correct},
        "scored_events_s":(bytes+held.len()) as f64*1e9/score_ns as f64,
        "story_bits":forms,"coverage_and_hit":proposals}),
    )
}
fn storage(dir: &Path) -> Fallible<u64> {
    let mut bytes = 0;
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        if entry.file_type()?.is_dir() {
            bytes += storage(&entry.path())?;
        } else if entry.file_type()?.is_file() {
            bytes += entry.metadata()?.len();
        } else {
            return Err("unexpected repository entry".into());
        }
    }
    Ok(bytes)
}
fn phase(op: &str, dir: &Path, n: usize, external: &[String]) -> Fallible<Value> {
    let repo = dir.join("repository");
    let db = repo.join("graph.db");
    let start = Instant::now();
    let cancel = || start.elapsed() > Duration::from_secs(600);
    if ![100, 1000, 10000, 100000].contains(&n) {
        return Err("unsupported scale".into());
    }
    if op == "fit" {
        let (panel, sha) = load(n, external)?;
        fs::create_dir(&repo)?;
        let bytes: usize = panel.train.iter().map(String::len).sum();
        let t = Instant::now();
        let pin = Model::build_with(&db, &panel.train, &cancel)?;
        let ns = t.elapsed().as_nanos();
        fs::write(dir.join("pin"), &pin)?;
        let persisted = storage(&repo)?;
        Ok(
            json!({"pin":pin,"n":n,"bytes":bytes,"sha256":sha,"panel":if external.is_empty(){"synthetic-v1"}else{"external"},"fit_ns":ns,"bytes_s":bytes as f64*1e9/ns as f64,"persisted_bytes":persisted,"bytes_per_story":persisted as f64/n as f64}),
        )
    } else {
        let pin = fs::read_to_string(dir.join("pin"))?;
        let t = Instant::now();
        let m = Model::open_with(&db, &pin, &cancel)?;
        let ns = t.elapsed().as_nanos();
        let (candidates, qualified) = m.inventory();
        if m.stories().len() != n {
            return Err("unexpected population".into());
        }
        match op {
            "open" => {
                Ok(json!({"pin":pin,"reopen_ns":ns,"candidates":candidates,"qualified":qualified}))
            }
            "evaluate" => {
                let (panel, sha) = load(n, external)?;
                let fit: Value = serde_json::from_slice(&fs::read(dir.join("fit.json"))?)?;
                if m.stories() != panel.train || fit["sha256"] != sha || fit["pin"] != pin {
                    return Err("replay mismatch".into());
                }
                let unique = panel
                    .train
                    .iter()
                    .flat_map(|s| s.split_ascii_whitespace())
                    .collect::<HashSet<_>>()
                    .len();
                let persisted = fit["persisted_bytes"]
                    .as_u64()
                    .ok_or("storage measurement")?;
                let quality = measure(&m, &panel.held, &cancel)?;
                Ok(
                    json!({"pin":pin,"held_sha256":hash(&serde_json::to_vec(&panel.held)?),"identities":unique,
                "bytes_per_observed_word_identity":if unique == 0 { None } else { Some(persisted as f64/unique as f64) },
                "bytes_per_qualified_key":if qualified == 0 { None } else { Some(persisted as f64/qualified as f64) },
                "discover_and_publish_candidates_s":(candidates as f64)*1e9/fit["fit_ns"].as_f64().ok_or("fit duration")?,"quality":quality}),
                )
            }
            _ => Err("unknown measurement".into()),
        }
    }
}
fn check_reference(row: &Value) -> Fallible<()> {
    if row["fit"]["panel"] != "synthetic-v1" {
        return Ok(());
    }
    let reference: Value = serde_json::from_str(include_str!("../../evidence/v4/ladder.json"))?;
    let expected = reference["profiles"]
        .as_array()
        .unwrap()
        .iter()
        .find(|x| x["fit"]["n"] == row["fit"]["n"])
        .ok_or("profile missing")?;
    // v5 changed how the graph states each span and kept every prediction and count.
    // Its pins are checked against its own record once that exists.
    for field in [
        "/fit/sha256",
        "/open/candidates",
        "/open/qualified",
        "/evaluate/held_sha256",
        "/evaluate/identities",
        "/evaluate/quality/story_bits",
        "/evaluate/quality/bpb",
        "/evaluate/quality/coverage_and_hit",
        "/evaluate/quality/charged_keys",
        "/evaluate/quality/proposals/offered",
    ] {
        if row.pointer(field).is_none() || row.pointer(field) != expected.pointer(field) {
            return Err(format!("synthetic profile regression at {field}").into());
        }
    }
    let current: Value = serde_json::from_str(include_str!("../../evidence/v5/ladder.json"))?;
    let pinned = current["profiles"]
        .as_array()
        .ok_or("v5 profiles")?
        .iter()
        .find(|x| x["fit"]["n"] == row["fit"]["n"])
        .ok_or("profile missing")?;
    if row.pointer("/fit/pin").is_none() || row.pointer("/fit/pin") != pinned.pointer("/fit/pin") {
        return Err("synthetic profile regression at /fit/pin".into());
    }
    Ok(())
}
fn report(root: &Path, profiles: &[String]) -> Fallible<Value> {
    let mut rows = Vec::new();
    let mut previous: Option<Value> = None;
    for n in profiles {
        let dir = root.join(n);
        let mut row = json!({});
        for key in ["fit", "open", "evaluate"] {
            let mut v: Value = serde_json::from_slice(&fs::read(dir.join(format!("{key}.json")))?)?;
            let rss = fs::read_to_string(dir.join(format!("{key}.rss")))?;
            v["peak_bytes"] = json!(rss.trim().parse::<u64>()?);
            if key != "fit" && v["pin"] != row["fit"]["pin"] {
                return Err("different phase pins".into());
            }
            row[key] = v;
        }
        if let Some(prior) = previous
            .as_ref()
            .filter(|p| p["held_sha256"] == row["evaluate"]["held_sha256"])
        {
            let old = &prior["quality"]["coverage_and_hit"];
            let cur = &row["evaluate"]["quality"]["coverage_and_hit"];
            let (mut repairs, mut damage) = (0, 0);
            for (a, b) in old.as_array().unwrap().iter().zip(cur.as_array().unwrap()) {
                repairs += usize::from(a[1] == false && b[1] == true);
                damage += usize::from(a[1] == true && b[1] == false);
            }
            row["vs_previous_profile"] = json!({"repairs":repairs,"losses":damage});
        }
        previous = Some(row["evaluate"].clone());
        check_reference(&row)?;
        rows.push(row);
    }
    Ok(json!({"machine":fs::read_to_string(root.join("machine.txt"))?,"profiles":rows}))
}
fn main() -> Fallible<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let [op, root, rest @ ..] = args.as_slice() else {
        return Err("use scripts/scale.sh".into());
    };
    let root = Path::new(root);
    let value = if op == "report" {
        report(root, rest)?
    } else {
        let [n, external @ ..] = rest else {
            return Err("missing population".into());
        };
        phase(op, root, n.parse()?, external)?
    };
    println!("{}", serde_json::to_string_pretty(&value)?);
    Ok(())
}
