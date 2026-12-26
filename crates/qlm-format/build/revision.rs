//! The source revision of a checkout. The build script records it, and tests/revision.rs tests it.
use std::path::Path;
use std::process::Command;

/// Cargo compiles whatever is under here, committed or not.
const SOURCES: &str = "crates";

/// What `git ARGS` prints in `root`, or None when it fails.
pub fn git(root: &Path, args: &[&str]) -> Option<String> {
    let out = Command::new("git")
        .current_dir(root)
        .args(args)
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// `<commit>`, with `-dirty` when a tracked file differs from it or an untracked file that is not ignored lies under
/// `crates/`, or `unknown` unless the workspace is a checkout root.
pub fn revision(root: &Path) -> String {
    // Git searches parent directories. An exported workspace under another
    // checkout has no revision of its own, even if the parent ignores it.
    if git(root, &["rev-parse", "--show-prefix"]).as_deref() != Some("") {
        return "unknown".into();
    }
    let Some(head) = git(root, &["rev-parse", "HEAD"]) else {
        return "unknown".into();
    };
    let tracked = ["status", "--porcelain", "--untracked-files=no"];
    let untracked = ["ls-files", "--others", "--exclude-standard", "--", SOURCES];
    // a status that cannot be read is not evidence of a clean tree
    let clean = |args: &[&str]| git(root, args).is_some_and(|s| s.is_empty());
    if clean(&tracked) && clean(&untracked) {
        head
    } else {
        format!("{head}-dirty")
    }
}
