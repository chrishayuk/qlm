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
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let root = std::env::temp_dir().join(format!("qlm-revision-{}-{id}", std::process::id()));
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

/// Compile the real build script with a dependency-free binary. Both checkouts
/// and all their source files predate the first build. Even the invoking
/// directory stays fixed, as with cargo --manifest-path from a runner.
#[test]
fn shared_target_reports_the_active_checkout_in_both_directions() {
    let (dir, _) = checkout();
    let root = &dir.0;
    write(
        root,
        "crates/a/Cargo.toml",
        "[package]\nname='probe'\nversion='0.0.1'\nedition='2021'\n",
    );
    write(
        root,
        "crates/a/src/main.rs",
        r#"fn main() {println!("{}",env!("QLM_ENGINE_REVISION"));}"#,
    );
    write(root, "crates/a/build.rs", include_str!("../build.rs"));
    write(
        root,
        "crates/a/build/revision.rs",
        include_str!("../build/revision.rs"),
    );
    write(root, ".gitignore", "Cargo.lock\n");
    run(root, &["add", "."]);
    let commit = |dir: &Path| {
        run(
            dir,
            &[
                "-c",
                "user.name=test",
                "-c",
                "user.email=test@invalid",
                "-c",
                "commit.gpgsign=false",
                "commit",
                "--allow-empty",
                "-qm",
                "probe",
            ],
        );
        run(dir, &["rev-parse", "HEAD"])
    };
    let a = commit(root);
    run(root, &["worktree", "add", "-q", "--detach", "other"]);
    let other = root.join("other");
    let b = commit(&other);
    assert_ne!(a, b);
    let build = |dir: &Path| {
        let out = std::process::Command::new(env!("CARGO"))
            .current_dir(root)
            .args([
                "run",
                "--offline",
                "--quiet",
                "--target-dir",
                "output",
                "--manifest-path",
            ])
            .arg(dir.join("crates/a/Cargo.toml"))
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout).unwrap().trim().to_owned()
    };
    assert_eq!(build(root), a);
    // The first switch may still rebuild because of timestamp changes.
    // Alternate again after both worktrees have been compiled.
    for _ in 0..3 {
        assert_eq!(build(&other), b);
        assert_eq!(build(root), a);
    }
    write(&other, "crates/a/src/lib.rs", "// local");
    assert_eq!(build(&other), format!("{b}-dirty"));
}

#[test]
fn an_export_under_another_checkout_cannot_claim_its_revision() {
    let (dir, head) = checkout();
    // Only the nested sources change. The enclosing checkout stays clean.
    let export = dir.0.join("qualify").join("trial");
    let source = "crates/a/src/lib.rs";
    write(&export, source, "// exported");
    assert_eq!(revision(&dir.0), head);
    assert_eq!(revision(&export), "unknown");
    // Ignoring the export can make the incorrect parent revision look clean.
    write(&dir.0, ".git/info/exclude", "/qualify/\n");
    assert_eq!(revision(&export), "unknown");
    write(&export, source, "// modified after export");
    assert_eq!(revision(&export), "unknown");
    assert_eq!(revision(&dir.0), head);
}
