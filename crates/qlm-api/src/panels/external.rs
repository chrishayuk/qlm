//! Public prompt-only diagnostics. Data supplied by the caller, identified by raw file SHA.
//! Answer keys and choices never become model input.
use super::*;

pub(crate) fn entries() -> Result<Vec<Value>> {
    let mut v: Vec<Value> =
        serde_json::from_str(include_str!("../../../../benchmarks/wave2/prefix.json"))
            .map_err(|e| e.to_string())?;
    for item in &mut v {
        item["executable"] = json!(true);
    }
    Ok(v)
}
fn text(v: &Value) -> Result<String> {
    match v {
        Value::String(s) => Ok(s.clone()),
        Value::Number(n) => Ok(n.to_string()),
        _ => Err("invalid external case field".into()),
    }
}
fn case(row: Value) -> Result<Case> {
    let answer = match row["kind"].as_str() {
        Some("gen") => text(&row["gold"])?,
        Some("ll") => text(&row["cont"])?,
        Some("mc") => {
            let index: usize = parse(row["gold"].clone())?;
            text(&row["conts"][index])?
        }
        _ => return Err("unsupported fixture schema".into()),
    };
    let expected = answer.strip_prefix(' ').unwrap_or(&answer).to_owned();
    if expected.is_empty() {
        return Err("empty reference answer".into());
    }
    Ok(Case {
        id: text(&row["id"])?,
        prompt: text(&row["ctx"])?,
        expected,
        group: row.get("sub").map(text).transpose()?,
        key: None,
        phrases: vec![],
    })
}

pub(super) fn load(protocol: &Value, input: &Value) -> Result<(Panel, String)> {
    let spec = entries()?
        .into_iter()
        .find(|e| e["id"] == *protocol)
        .ok_or("use a pinned_jsonl catalogue protocol with this fixture")?;
    let raw = input
        .as_str()
        .ok_or("provide the original pinned UTF-8 JSONL as fixture")?;
    if raw.len() > 1024 * 1024 || sha256(raw.as_bytes()) != spec["fixture_sha256"] {
        return Err(format!(
            "fixture mismatch, supply unmodified {} with SHA-256 {}",
            spec["file"], spec["fixture_sha256"]
        ));
    }
    let cases = raw
        .lines()
        .map(|line| case(serde_json::from_str(line).map_err(|e| e.to_string())?))
        .collect::<Result<Vec<_>>>()?;
    let ids = cases
        .iter()
        .map(|r| r.id.as_str())
        .collect::<std::collections::BTreeSet<_>>();
    if spec["count"] != cases.len() || ids.len() != cases.len() {
        return Err("unexpected fixture coverage".into());
    }
    Ok((
        Panel {
            id: text(protocol)?,
            rule: Rule::Prefix,
            steps: parse(spec["steps"].clone())?,
            stop: vec![],
            numbers: vec![],
            cases,
        },
        text(&spec["fixture_sha256"])?,
    ))
}

pub(super) fn verdict(row: &mut Value, expected: &str, pred: &Prediction, steps: usize) {
    let parts = expected.split(' ').collect::<Vec<_>>();
    let known = parts
        .iter()
        .all(|s| pred.forms.iter().skip(1).any(|w| w == s));
    let reachable = known && parts.len() <= steps;
    let hit = pred
        .continuation
        .strip_prefix(expected)
        .is_some_and(|tail| tail.is_empty() || tail.starts_with(' '));
    row["known"] = json!(known);
    row["within_budget"] = json!(reachable);
    row["hit"] = json!(hit);
    row["reason"] = json!(if hit {
        "hit"
    } else if !known {
        "unrepresentable"
    } else if !reachable {
        "budget"
    } else if pred.stop == "unknown"
        && (pred.continuation.is_empty()
            || expected
                .strip_prefix(&pred.continuation)
                .is_some_and(|s| s.starts_with(' ')))
    {
        "unknown_stop"
    } else {
        "different_output"
    });
}

// Full reports carry all of the ordered prompts. Verify them against a
// separate canonical digest so an offline comparison needs no file path.
pub(super) fn recorded(report: &Value) -> Result<Option<(Panel, String)>> {
    let Some(spec) = entries()?
        .into_iter()
        .find(|e| e["id"] == report["protocol"])
    else {
        return Ok(None);
    };
    if !report["case_id"].is_null() {
        return Err("single-case comparison requires the original fixture".into());
    }
    let rows = report["cases"].as_array().ok_or("missing external cases")?;
    let identity = rows
        .iter()
        .map(|r| json!([r["id"], r["prompt"], r["expected"]]))
        .collect::<Vec<_>>();
    if spec["count"] != rows.len()
        || spec["ordered_cases_sha256"] != digest(&Value::Array(identity))
    {
        return Err("ordered external cases differ from the pinned population".into());
    }
    let cases = rows
        .iter()
        .map(|r| {
            Ok(Case {
                id: text(&r["id"])?,
                prompt: text(&r["prompt"])?,
                expected: text(&r["expected"])?,
                group: None,
                key: None,
                phrases: vec![],
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Some((
        Panel {
            id: text(&spec["id"])?,
            rule: Rule::Prefix,
            steps: parse(spec["steps"].clone())?,
            stop: vec![],
            numbers: vec![],
            cases,
        },
        text(&spec["fixture_sha256"])?,
    )))
}
