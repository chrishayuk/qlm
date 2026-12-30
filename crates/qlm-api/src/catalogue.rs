//! Discovery describes eligibility only. Historical engines stay outside the worker.
type Refusal = String;
use serde_json::{json, Value};

fn read(text: &str) -> Result<Value, Refusal> {
    serde_json::from_str(text).map_err(|e| e.to_string())
}
/// Expose archived definitions separately from executable Foundation operations.
pub fn catalogue() -> Result<Value, Refusal> {
    let history = read(include_str!("history.json"))?;
    let mut entries = history["entries"]
        .as_array()
        .ok_or("invalid registry")?
        .clone();
    let mut manifests = json!({});
    for (key, raw) in [
        ("v0.1", include_str!("v0.1.json")),
        ("v0.1-smoke-r1", include_str!("v0.1-smoke-r1.json")),
        ("babi25", include_str!("babi25.json")),
    ] {
        let manifest = read(raw)?;
        for section in ["tasks", "second_external", "diagnostics"] {
            for t in manifest[section].as_array().into_iter().flatten() {
                let name = t["task"].as_str().ok_or("missing benchmark key")?;
                let reason=match name{
                    "mbpp"=>"Registered only. No isolated execution.",
                    "qlm_tinystories"=>"Original rolling likelihood and OOV policy required. TS-001 bucketed loss has different units.",
                    _=>"Requires original pinned harness, task data, model operations and scorer. Unsupported by this study."
                };
                entries.push(
                    json!({"id":format!("{key}.{name}"),"title":t["benchmark"],"metric":t["metric"],
                    "suite":key,"section":section,"definition":t,"reason":reason}),
                );
            }
        }
        manifests[key] = json!({"definition":manifest,
            "sha256":crate::sha256(raw.as_bytes())});
    }
    for item in &mut entries {
        item["executable"] = json!(false);
    }
    for id in ["ts001.stories", "ts001.positions", "ts001"] {
        entries.push(json!({"id":id,"title":id,"executable":false,"reason":"Frozen TS-001 requires the research worker at f776fe74. Use foundation.next.v1 for current scoring."}));
    }
    entries.push(json!({"id":crate::SUITE,"title":"Next word by target and story","executable":true,"metric":"bucketed bits, perplexity and fractional top1/5/10","input":"ordered stories"}));
    entries.extend(crate::panels::entries()?);
    entries.extend(crate::panels::external::entries()?);
    Ok(
        json!({"schema":"qlm.catalogue.v1","entries":entries,"manifests":manifests,
        "inspection":crate::investigation::capabilities(),
        "sources":history["sources"],"targets_only":read(include_str!("targets.json"))?}),
    )
}
#[test]
fn frozen_suite_variants_are_distinct_and_only_available_operations_can_run() {
    let v = catalogue().unwrap();
    let items = v["entries"].as_array().unwrap();
    let ids: std::collections::BTreeSet<_> =
        items.iter().map(|i| i["id"].as_str().unwrap()).collect();
    assert_eq!(ids.len(), items.len());
    assert_eq!(items.iter().filter(|i| i["executable"] == true).count(), 9);
    assert_eq!(items.len(), 131);
    for item in items.iter().filter(|i| i["executable"] == false) {
        assert!(item["reason"].is_string());
    }
}
