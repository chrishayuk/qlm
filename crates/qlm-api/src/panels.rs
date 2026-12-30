//! Frozen response panels. Only Foundation chooses outputs. Scorers inspect the
//! public response after the draw, with no access to the model or training data.
use super::*;
pub(crate) mod external;
use serde::Deserialize;
const FILES: [&str; 3] = [
    include_str!("../../../benchmarks/wave1/lt.json"),
    include_str!("../../../benchmarks/wave1/cap.json"),
    include_str!("../../../benchmarks/wave1/arithmetic.json"),
];

#[derive(Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
enum Rule {
    Known,
    Exact,
    Content,
    Prefix,
}

#[derive(Deserialize)]
struct Case {
    id: String,
    prompt: String,
    expected: String,
    group: Option<String>,
    key: Option<String>,
    #[serde(default)]
    phrases: Vec<Vec<String>>,
}
#[derive(Deserialize)]
struct Panel {
    id: String,
    rule: Rule,
    steps: usize,
    #[serde(default)]
    stop: Vec<String>,
    #[serde(default)]
    numbers: Vec<String>,
    cases: Vec<Case>,
}

pub(super) fn entries() -> Result<Vec<Value>> {
    FILES.iter().map(|raw| entry(raw)).collect()
}

fn entry(raw: &str) -> Result<Value> {
    let mut v: Value = serde_json::from_str(raw).map_err(|e| e.to_string())?;
    let count = v["cases"].as_array().ok_or("invalid panel")?.len();
    let m = v.as_object_mut().ok_or("invalid fixture")?;
    for key in ["cases", "numbers", "stop"] {
        m.remove(key);
    }
    v["count"] = json!(count);
    v["fixture_sha256"] = json!(sha256(raw.as_bytes()));
    v["executable"] = json!(true);
    v["input"] = json!("embedded");
    let warning =
        "Foundation exact prompts and vocabulary. Historical engine scores are incompatible.";
    v["compatibility"] = json!(warning);
    Ok(v)
}

fn load(protocol: &Value) -> Result<(Panel, String)> {
    for raw in FILES {
        let p: Panel = serde_json::from_str(raw).map_err(|e| e.to_string())?;
        if protocol == &p.id {
            return Ok((p, sha256(raw.as_bytes())));
        }
    }
    if external::entries()?.iter().any(|e| e["id"] == *protocol) {
        return Err("this diagnostic requires the pinned JSONL fixture".into());
    }
    Err(format!(
        "incompatible scorer, use {SUITE} or an executable catalogue entry"
    ))
}

fn words(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let lower = text.to_lowercase();
    let mut rest = lower.as_str();
    while let Some(&b) = rest.as_bytes().first() {
        if !b.is_ascii_alphanumeric() {
            rest = &rest[rest.chars().next().unwrap().len_utf8()..];
            continue;
        }
        let n = rest
            .bytes()
            .take_while(|c| {
                if b.is_ascii_digit() {
                    c.is_ascii_digit()
                } else {
                    c.is_ascii_alphabetic()
                }
            })
            .count();
        out.push(rest[..n].to_owned());
        rest = &rest[n..];
    }
    out
}

impl Panel {
    fn score(&self, item: &Case, pred: &Prediction) -> Result<Value> {
        let mut row = json!({"id":item.id,"group":item.group,"prompt":item.prompt,"expected":item.expected,
           "actual":pred.continuation,"row_pin":pred.row_pin,"stop":pred.stop,"draws":pred.steps.len(),
           "outcome":pred.steps[0]["outcome"],"rank":null,"gold_id":null,"gold_mass":null});
        if self.rule == Rule::Prefix {
            external::verdict(&mut row, &item.expected, pred, self.steps);
        } else if self.rule == Rule::Content {
            let key = item.key.as_ref().ok_or("missing content key")?;
            let known = pred
                .forms
                .iter()
                .skip(1)
                .any(|form| words(form).contains(key));
            let mut generated = words(&pred.continuation);
            generated.truncate(8);
            let first = generated.iter().find(|w| !self.stop.contains(w));
            row["key"] = json!(key);
            row["first_content"] = json!(first);
            row["known"] = json!(known);
            row["hit"] = json!(known && first == Some(key));
            let norm = |w: &String| {
                self.numbers
                    .iter()
                    .position(|n| n == w)
                    .map_or_else(|| w.clone(), |i| i.to_string())
            };
            let actual = generated.iter().map(norm).collect::<Vec<_>>();
            row["phrase_hit"] = json!(item
                .phrases
                .iter()
                .any(|phrase| actual.starts_with(&phrase.iter().map(norm).collect::<Vec<_>>())));
        } else {
            let id = pred
                .forms
                .iter()
                .position(|s| s == &item.expected)
                .filter(|&i| i != 0);
            row["known"] = json!(id.is_some());
            if let Some(i) = id {
                let mass = pred.mass[i];
                row["rank"] = json!(1 + pred.mass.iter().filter(|&&v| v > mass).count());
                row["gold_id"] = json!(i);
                row["gold_mass"] = json!(mass);
                row["hit"] = json!(pred.steps[0]["outcome"] == i);
            } else {
                row["hit"] = if self.rule == Rule::Known {
                    Value::Null
                } else {
                    json!(false)
                };
            }
        }
        Ok(row)
    }
}

fn summary(rows: &[Value]) -> Value {
    let count = |k: &str| rows.iter().filter(|r| r[k] == true).count();
    let hits = count("hit");
    let scored = rows.iter().filter(|r| r["hit"].is_boolean()).count();
    let accuracy = if scored == 0 {
        None
    } else {
        Some(hits as f64 / scored as f64)
    };
    let mut v = json!({"total":rows.len(),"known":count("known"),"hits":hits,"scored":scored,
        "accuracy":accuracy});
    if rows[0]["within_budget"].is_boolean() {
        v["within_budget"] = json!(count("within_budget"));
    }
    if rows[0]["phrase_hit"].is_boolean() {
        v["phrase_hits"] = json!(count("phrase_hit"));
        v["phrase_accuracy"] = json!(count("phrase_hit") as f64 / rows.len() as f64);
    }
    v
}

impl Runner {
    pub(super) fn panel(
        &mut self,
        p: &Value,
        o: &Observer,
        stop: &dyn Fn() -> bool,
    ) -> Result<Value> {
        only(p, &["suite", "case_id", "fixture"])?;
        let selected = p
            .get("case_id")
            .map(|v| v.as_str().ok_or("invalid case_id"))
            .transpose()?;
        let (panel, fixture) = if let Some(f) = p.get("fixture") {
            external::load(&p["suite"], f)?
        } else {
            load(&p["suite"])?
        };
        let cases = panel
            .cases
            .iter()
            .filter(|c| selected.is_none_or(|id| id == c.id))
            .collect::<Vec<_>>();
        if cases.is_empty() {
            return Err("unknown case_id for this suite".into());
        }
        if panel.steps > self.l.max_steps || cases.len() > self.l.max_stories {
            return Err("panel exceeds max_steps or max_stories".into());
        }
        let mut rows = Vec::with_capacity(cases.len());
        for case in &cases {
            let prediction = self.predict(
                &Request {
                    prompt: case.prompt.clone(),
                    seed: None,
                    steps: panel.steps,
                    evidence_offset: 0,
                    evidence_limit: 0,
                },
                stop,
            )?;
            rows.push(panel.score(case, &prediction)?);
            o.progress(json!({"case_id":case.id,"completed":rows.len(),"total":cases.len()}));
        }

        let mut v = json!({"schema":"qlm.panel.v1","protocol":panel.id,"engine":ENGINE,"version":VERSION,
            "pin":self.pin(),"vocabulary_pin":self.model.info()["vocabulary_pin"],
            "fixture_sha256":fixture,"population_sha256":digest(&json!([fixture,selected])),
            "case_id":selected,"steps":panel.steps,"summary":summary(&rows),"cases":rows});
        v["report_sha256"] = json!(digest(&v));
        Ok(v)
    }
}

// Fingerprints detect edits in saved reports. Also validate identity and coverage
// against the embedded fixture before pairing by stable ID.
fn checked_rows<'a>(report: &'a Value, panel: &Panel, fixture: &str) -> Result<&'a [Value]> {
    let rows = report["cases"].as_array().ok_or("missing cases")?;
    let selected = &report["case_id"];
    let expected = panel
        .cases
        .iter()
        .filter(|c| selected.is_null() || selected == &c.id);
    if report["schema"] != "qlm.panel.v1"
        || report["fixture_sha256"] != fixture
        || report["steps"] != panel.steps
        || report["population_sha256"] != digest(&json!([fixture, selected]))
        || rows.is_empty()
        || expected.clone().count() != rows.len()
        || report["summary"] != summary(rows)
    {
        return Err("incompatible fixture, selection or summary".into());
    }
    for (r, c) in rows.iter().zip(expected) {
        let known = r["known"].as_bool().ok_or("missing coverage")?;
        if r["id"] != c.id
            || r["prompt"] != c.prompt
            || r["expected"] != c.expected
            || r["row_pin"].as_str().is_none_or(|s| s.len() != 64)
            || (if panel.rule == Rule::Known && !known {
                !r["hit"].is_null()
            } else {
                !r["hit"].is_boolean() || (!known && r["hit"] == true)
            })
            || (panel.rule == Rule::Content && !r["phrase_hit"].is_boolean())
        {
            return Err("invalid case identity or coverage".into());
        }
    }
    Ok(rows)
}

pub(super) fn compare(a: &Value, b: &Value, raw: Option<&Value>) -> Result<Value> {
    for k in ["protocol", "vocabulary_pin", "population_sha256"] {
        if !a[k].is_string() || a[k] != b[k] {
            return Err(format!(
                "{k} mismatch, use the same panel, selection and vocabulary"
            ));
        }
    }
    let (panel, fixture) = if let Some(f) = raw {
        external::load(&a["protocol"], f)?
    } else {
        if let Some(pair) = external::recorded(a)? {
            pair
        } else {
            load(&a["protocol"])?
        }
    };
    let x = checked_rows(a, &panel, &fixture)?;
    let y = checked_rows(b, &panel, &fixture)?;
    let (mut improved, mut degraded, mut unscored) = (0, 0, 0);
    let mut cases = Vec::new();
    for (l, r) in x.iter().zip(y) {
        if l["known"] != r["known"] {
            return Err("gold coverage mismatch".into());
        }
        let change = match (l["hit"].as_bool(), r["hit"].as_bool()) {
            (None, None) => {
                unscored += 1;
                "unscored"
            }
            (Some(true), Some(false)) => {
                degraded += 1;
                "degraded"
            }
            (Some(false), Some(true)) => {
                improved += 1;
                "improved"
            }
            (Some(_), Some(_)) => "unchanged",
            _ => return Err("inconsistent verdict coverage".into()),
        };
        cases.push(json!({"id":l["id"],"change":change,"same_row":l["row_pin"]==r["row_pin"],
           "left":l["hit"],"right":r["hit"],"left_phrase":l["phrase_hit"],"right_phrase":r["phrase_hit"]}));
    }
    Ok(json!({"protocol":panel.id,"left":a["pin"],"right":b["pin"],
        "left_report":a["report_sha256"],"right_report":b["report_sha256"],
        "improved":improved,"degraded":degraded,"unscored":unscored,
        "unchanged":x.len()-improved-degraded-unscored,"cases":cases}))
}
