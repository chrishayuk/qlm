//! The revision a build records is a clean commit only when the commit holds everything Cargo compiles.
#[path = "../build/revision.rs"]
mod revision;

use revision::{git, revision};
use std::path::{Path, PathBuf};

struct Checkout(PathBuf);
impl Drop for Checkout {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).ok();
    }
}

fn run(root: &Path, args: &[&str]) -> String {
    git(root, args).unwrap_or_else(|| panic!("git {args:?}"))
}

fn write(root: &Path, file: &str, text: &str) {
    let path = root.join(file);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, text).unwrap();
}

/// One commit holding a source file, a note and an ignore rule.
fn checkout() -> (Checkout, String) {
    let root = std::env::temp_dir().join(format!("qlm-revision-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    run(&root, &["init", "-q"]);
    write(&root, "crates/a/src/lib.rs", "");
    write(&root, "notes.txt", "");
    write(&root, ".gitignore", "*.so\n");
    run(&root, &["add", "."]);
    run(
        &root,
        &[
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@invalid",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-qm",
            "one",
        ],
    );
    let head = run(&root, &["rev-parse", "HEAD"]);
    (Checkout(root), head)
}

#[test]
fn an_untracked_source_or_a_tracked_edit_marks_the_revision_dirty() {
    let (dir, head) = checkout();
    let root = &dir.0;
    let dirty = format!("{head}-dirty");
    assert_eq!(revision(root), head);

    // Cargo would compile this file, and no commit holds it
    write(root, "crates/a/src/extra.rs", "");
    assert_eq!(revision(root), dirty);
    std::fs::remove_file(root.join("crates/a/src/extra.rs")).unwrap();
    assert_eq!(revision(root), head);
    write(root, "crates/new/src/lib.rs", "");
    assert_eq!(revision(root), dirty);
    std::fs::remove_dir_all(root.join("crates/new")).unwrap();

    // nothing here reaches a build
    write(root, "results.txt", "");
    write(root, "crates/a/built.so", "");
    assert_eq!(revision(root), head);

    write(root, "notes.txt", "edited");
    assert_eq!(revision(root), dirty);
    run(root, &["checkout", "-q", "notes.txt"]);
    write(root, "crates/a/src/lib.rs", "// edited");
    assert_eq!(revision(root), dirty);
}

#[test]
fn a_folder_that_is_no_checkout_has_no_revision() {
    let missing = std::env::temp_dir().join("qlm-no-such-checkout");
    assert_eq!(revision(&missing), "unknown");
}
