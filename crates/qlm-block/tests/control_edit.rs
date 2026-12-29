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
/// The engine source files that read edges without naming a relation (`Graph::outgoing`, not narrowed at once), each reviewed (#241,
/// guardian): every one filters by relation except the out-degree counts in `numeric_step/offer.rs` (offer room) and
/// `cycle/writes.rs` (budgets), which a control edge does change. The
/// forward oracle in `cycle/writes/acyclic.rs` is test-only and explicitly
/// filters by DEPENDENCY. A control comparison holds only while no budget
/// binds. The readers in `state/`, `reads/`, `identity/revisions.rs` and
/// `eligibility/verified.rs` (reviewed 29 December 2026) filter by relation, or
/// use the length of a row for a bound, a charge or a short cut whose miss
/// takes the complete check. The graph comparison reads every edge on purpose.
/// A new caller fails here until it is reviewed and added.
const UNTYPED_EDGE_READERS: [&str; 18] = [
    "compose/edit_request.rs",
    "compose/graph_edit.rs",
    "compose/numeric_step/offer.rs",
    "compose/reconstruct/replay.rs",
    "compose/slot_step.rs",
    "cycle/identity/revisions.rs",
    "cycle/selection/eligibility/verified.rs",
    "cycle/writes.rs",
    "cycle/writes/acyclic.rs",
    "reads/walk.rs",
    "reads/walk/numbered.rs",
    "slots/versions.rs",
    "state/difference.rs",
    "state/edges.rs",
    "state/mod.rs",
    "state/region.rs",
    "state/runs/relation.rs",
    "state/validation.rs",
];
/// The call that reads every relation of a node, and the calls on it that narrow the read to named relations.
const EDGE_READ: &str = ".outgoing(";
const NARROWED: [&str; 2] = [".of(", ".visits("];

/// Whether any edge read in `text` is not narrowed at once: it takes the whole row, or keeps it for later.
fn reads_untyped(text: &str) -> bool {
    text.match_indices(EDGE_READ).any(|(at, call)| {
        let mut open = 1;
        let rest = &text[at + call.len()..];
        let end = rest.find(|c| {
            open += i32::from(c == '(') - i32::from(c == ')');
            open == 0
        });
        let after = end.map_or("", |e| rest[e + 1..].trim_start());
        !NARROWED.iter().any(|call| after.starts_with(call))
    })
}

#[test]
fn an_edge_read_is_untyped_unless_it_is_narrowed_at_once() {
    assert!(!reads_untyped("g.outgoing(n).of(rel)"));
    assert!(!reads_untyped(
        "g\n  .outgoing(f(n))\n  .visits([Some(rel)], 0)"
    ));
    assert!(reads_untyped("g.outgoing(n).as_slice()"));
    assert!(reads_untyped("let row = g.outgoing(n);\nrow.of(rel)"));
    assert!(reads_untyped(
        "g.outgoing(n).of(rel); g.outgoing(f(n)).as_slice()"
    ));
}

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

#[test]
fn every_untyped_edge_reader_is_reviewed() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    sources(&root, &mut files);
    let mut readers: Vec<String> = (files.iter())
        .filter(|f| !(f.components()).any(|c| c.as_os_str().to_string_lossy().starts_with("tests")))
        .filter(|f| reads_untyped(&std::fs::read_to_string(f).unwrap()))
        .map(|f| (f.strip_prefix(&root).unwrap().to_string_lossy()).replace('\\', "/"))
        .collect();
    readers.sort();
    let mut reviewed: Vec<String> = UNTYPED_EDGE_READERS.iter().map(|s| s.to_string()).collect();
    reviewed.sort();
    assert_eq!(
        readers, reviewed,
        "an untyped edge reader was added or removed: review it against the control edit"
    );
}
