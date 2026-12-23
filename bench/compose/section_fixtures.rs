//! Historical parity only. Project the frozen Rust-verified nr7 native
//! fixture onto earlier stage lists. No Python parameters or fitting.
use qlm_block::{compose::Composition, Sections};
use qlm_format::{write_typed, Array, Checkpoint, IntArray, IntData};
use serde_json::json;
use std::path::Path;

const NATIVE: &str = "d6a69d3d9467c992fb83962a77631a0d11ec16382ee350483e1370964455cd47";

fn main() {
    let mut args = std::env::args_os().skip(1);
    let native = args.next().expect("verified native checkpoint");
    let output = args.next().expect("fresh fixture directory");
    let composed = args
        .next()
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| Path::new(&output).join("ov-st-mix4em"));
    assert!(
        args.next().is_none(),
        "unexpected section_fixtures argument"
    );
    assert!(!composed.exists(), "composed output must be fresh");
    std::fs::create_dir(&output).unwrap();
    for (name, stages) in [
        ("ov-engine", &["spell"][..]),
        ("learned_em", &["slots"]),
        ("learned_consume", &["slots"]),
        (
            "ov-st-mix4em",
            &["exact_memory", "mask_terms", "slots", "spell"],
        ),
    ] {
        let mut ck = Checkpoint::open(&native).unwrap();
        assert_eq!(ck.id, NATIVE);
        let m = &ck.manifest;
        let mut config = m["config"].clone();
        let mut provenance = m["provenance"].clone();
        let order = &mut config["composition"];
        order["stages"] = json!(stages);
        if !stages.contains(&"slots") {
            order.as_object_mut().unwrap().remove("slot_rules");
        }
        if !stages.contains(&"exact_memory") {
            order.as_object_mut().unwrap().remove("exact_prefix");
        }
        for section in [
            "numeric_read",
            "read_policy",
            "read_templates",
            "exact_memory",
            "mixture",
            "slots",
            "spell",
        ] {
            if stages.contains(&section) || (section == "mixture" && stages.contains(&"mask_terms"))
            {
                continue;
            }
            config.as_object_mut().unwrap().remove(section).unwrap();
            provenance["sections"]
                .as_object_mut()
                .unwrap()
                .remove(section)
                .unwrap();
            let required = format!("{}/1", section.replace('_', "-"));
            config["requires"]
                .as_array_mut()
                .unwrap()
                .retain(|r| *r != required);
            let prefix = format!("{section}_");
            ck.arrays.retain(|k, _| !k.starts_with(&prefix));
            ck.ints.retain(|k, _| !k.starts_with(&prefix));
        }
        // arch035 and arch038 have identical n, hit, cls and post. Only
        // arch038 adds EM overrides. The old consume test uses arch035.
        if name == "learned_consume" {
            config["slots"]["consume"] = json!(true);
            let keys = ck.ints.get_mut("slots_lam_keys").unwrap();
            assert_eq!(keys.shape, [42949, 2]);
            *keys = IntArray::new(vec![0, 2], IntData::I8(vec![]));
            *ck.arrays.get_mut("slots_lam").unwrap() = Array::new(vec![0], vec![]);
        }
        provenance["parity_only"] = json!({"parent":ck.id,"writer":"bench/compose/section_fixtures.rs",
            "fixture":name,"stages":stages,"remove_em_overrides":name=="learned_consume"});
        let path = if name == "ov-st-mix4em" {
            composed.clone()
        } else {
            Path::new(&output).join(name)
        };
        let id = write_typed(
            &path,
            &ck.arrays,
            &ck.ints,
            &ck.vocab,
            config,
            m["data"].clone(),
            provenance,
            m["created"].as_str().unwrap(),
        )
        .unwrap();
        let checked = Checkpoint::open(path).unwrap();
        assert_eq!(checked.id, id);
        assert_eq!(m["vocab"], checked.manifest["vocab"]);
        for (key, value) in checked.manifest["arrays"].as_object().unwrap() {
            if name != "learned_consume" || !key.starts_with("slots_lam") {
                assert_eq!(value, &m["arrays"][key], "{key}");
            }
        }
        let sections = Sections::from_checkpoint(&checked).unwrap();
        Composition::from_sections(sections, &checked.vocab).unwrap();
        println!("{name} {id}");
    }
}
