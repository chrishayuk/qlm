//! Negative Python boundary fixture. Write to a new scratch directory.
//! Only the scorer template declaration and corresponding metadata go away.
//! Do not accept a native format parent or change any array.
use qlm_format::{write_typed, Checkpoint};

fn main() {
    let [input, output]: [String; 2] = std::env::args()
        .skip(1)
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    assert!(!std::path::Path::new(&output).exists());
    let source = Checkpoint::open(input).unwrap();
    let m = source.manifest;
    assert!(matches!(m["format_version"].as_u64(), Some(1 | 2)));
    let mut cfg = m["config"].clone();
    let mut provenance = m["provenance"].clone();
    assert!(cfg["read_policy"].is_object());
    cfg.as_object_mut()
        .unwrap()
        .remove("read_templates")
        .unwrap();
    cfg["requires"]
        .as_array_mut()
        .unwrap()
        .retain(|v| v != "read-templates/1");
    provenance["sections"]
        .as_object_mut()
        .unwrap()
        .remove("read_templates")
        .unwrap();
    provenance["test_only_without_templates"] = source.id.into();
    let id = write_typed(
        &output,
        &source.arrays,
        &source.ints,
        &source.vocab,
        cfg,
        m["data"].clone(),
        provenance,
        m["created"].as_str().unwrap(),
    )
    .unwrap();
    let negative = Checkpoint::open(output).unwrap();
    assert_eq!(negative.manifest["arrays"], m["arrays"]);
    assert_eq!(negative.manifest["vocab"], m["vocab"]);
    println!("{id}");
}
