//! No read addresses the control edit's relation: its name, and the constant that holds it, appear in the engine's
//! source only where the control edit is defined and routed. A read that looked the relation up would make the
//! control arm of a graph-dependence comparison test the wrong thing.
use qlm_block::compose::control_edit::CONTROL_RELATION;
use std::path::{Path, PathBuf};

/// The engine source files allowed to name the relation: its definition, the edit plumbing that routes the request,
/// and the authority table that marks it authoritative for reconstruction.
const ALLOWED: [&str; 2] = [
    "compose/control_edit.rs",
    "compose/reconstruct/authority.rs",
];
/// The constant's name.
const CONSTANT: &str = "CONTROL_RELATION";

fn sources(dir: &Path, out: &mut Vec<PathBuf>) {
    for e in std::fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        if p.is_dir() {
            sources(&p, out);
        } else if p.extension().is_some_and(|x| x == "rs") {
            out.push(p);
        }
    }
}

#[test]
fn only_the_control_edit_names_its_relation() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    sources(&root, &mut files);
    assert!(files.len() > 50, "the source tree was found");
    let literal = format!("\"{CONTROL_RELATION}\"");
    let mut found = Vec::new();
    for f in &files {
        let text = std::fs::read_to_string(f).unwrap();
        let rel = f
            .strip_prefix(&root)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        if (text.contains(&literal) || text.contains(CONSTANT)) && !ALLOWED.contains(&rel.as_str())
        {
            found.push(rel);
        }
    }
    assert!(
        found.is_empty(),
        "the control relation is named in {found:?}"
    );
}
