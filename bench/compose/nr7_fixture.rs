//! Re-declare only the frozen nr7-em parity fixture. No model fitting.
//! The historical source lacks the slot limits and identity contract.
//! The policy-only and native pair differ only in the template declaration.
//! A separate archival reference supplies the comparison stages. Its base
//! differs in six arrays and must never be substituted for the frozen base.
use qlm_block::{compose::Composition, sections::ReadTemplates, Sections};
use qlm_format::{write_typed, Checkpoint};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::path::Path;

const SOURCE: &str = "040e2a43cfde3570676ed93d3113b9ce6ff57ae458a9d0c826d4848522dbc16b";
const TEMPLATE: &str = "95ef9fda7efb08d07fc0f2c9a39c63a62bf0faf753337db8d5b282248de4d846";

const REFERENCE: &str = "5e91558844a85f9ae63b15b51301a4faeccb12a86a1f41add2bf44f7ede7fc03";

fn main() {
    let [input, templates, reference, output]: [String; 4] = std::env::args()
        .skip(1)
        .collect::<Vec<_>>()
        .try_into()
        .expect("nr7_fixture FROZEN_NR7 R17_TEMPLATES ARCHIVED_REFERENCE NEW_DIRECTORY");
    let source = Checkpoint::open(input).unwrap();
    assert_eq!(source.id, SOURCE);
    let m = &source.manifest;
    let bytes = std::fs::read(templates).unwrap();
    assert_eq!(format!("{:x}", Sha256::digest(&bytes)), TEMPLATE);
    let data: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    let declaration=ReadTemplates::from_json(&json!({
        "params":{"dense":"w","theta":"theta","word_classes":"word_classes","word_vectors":"word_embedding"},
        "templates":data
    })).unwrap();
    let independent = Checkpoint::open(reference).unwrap();
    assert_eq!(independent.id, REFERENCE);
    assert_eq!(m["vocab"], independent.manifest["vocab"]);
    // The four arrays define the entire read_policy, independently of the
    // reference's story matrices. No reference model weights are copied.
    assert_eq!(
        m["config"]["read_policy"],
        independent.manifest["config"]["read_policy"]
    );
    for (key, array) in m["arrays"].as_object().unwrap() {
        if key.starts_with("read_policy_") {
            assert_eq!(array, &independent.manifest["arrays"][key]);
        }
    }
    std::fs::create_dir(&output).unwrap();
    for (parent, name) in [
        (&source, "policy-only"),
        (&source, "native"),
        (&independent, "reference"),
    ] {
        let m = &parent.manifest;
        let mut cfg = m["config"].clone();
        let rules = &mut cfg["composition"]["slot_rules"];
        assert!(
            rules.is_object()
                && rules.get("max_versions").is_none()
                && rules.get("identity").is_none()
        );
        // Explicit test contract for the research reference's one Entity per
        // word. The test must refuse on exhaustion, never widen on retry.
        rules["max_versions"] = json!(64);
        rules["identity"] = json!({"lexical":"1.0","introduced":"1.0","introduced_beside":"0.0",
        "max_candidates":1,"max_assignments":1});
        let mut provenance = m["provenance"].clone();
        provenance["parity_only"] = json!({"parent":parent.id,"writer":"bench/compose/nr7_fixture.rs",
        "slot_contract":rules.clone()});
        assert_eq!(cfg.get("read_templates").is_some(), name == "reference");
        if name == "native" {
            cfg["read_templates"] = declaration.to_json().unwrap();
            cfg["requires"]
                .as_array_mut()
                .unwrap()
                .push(json!("read-templates/1"));
            provenance["sections"]["read_templates"] = json!({
                "writer":"bench/compose/nr7_fixture.rs","source":"engine-readiness-2026-12-12/r17/templates.json",
                "sha256":TEMPLATE,"purpose":"historical parity only"
            });
        }
        let path = Path::new(&output).join(name);
        let id = write_typed(
            &path,
            &parent.arrays,
            &parent.ints,
            &parent.vocab,
            cfg.clone(),
            m["data"].clone(),
            provenance.clone(),
            m["created"].as_str().unwrap(),
        )
        .unwrap();
        let checked = Checkpoint::open(path).unwrap();
        for field in ["arrays", "vocab", "data"] {
            assert_eq!(m[field], checked.manifest[field], "{field}");
        }
        let sections = Sections::from_checkpoint(&checked).unwrap();
        assert_eq!(sections.read_templates.is_some(), name != "policy-only");
        let c = Composition::from_sections(sections, &checked.vocab).unwrap();
        assert_eq!(c.data().scorer.is_some(), name != "policy-only");
        println!("{name} {id}");
    }
}
