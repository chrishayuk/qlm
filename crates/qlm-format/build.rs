//! Records the engine's source revision (`QLM_ENGINE_REVISION`) for checkpoint provenance.

use std::path::Path;
use std::process::Command;

fn git(args: &[&str]) -> Option<String> {
    let out = Command::new("git").args(args).output().ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn main() {
    let rev = match git(&["rev-parse", "HEAD"]) {
        Some(head) => {
            let dirty = git(&["status", "--porcelain", "--untracked-files=no"])
                .is_some_and(|s| !s.is_empty());
            if dirty {
                format!("{head}-dirty")
            } else {
                head
            }
        }
        None => "unknown".to_string(),
    };
    println!("cargo:rustc-env=QLM_ENGINE_REVISION={rev}");
    // Rerun when the revision or the dirty state can change: HEAD, the ref it points to (a commit moves the ref,
    // not HEAD), packed refs, the index, and the engine's Rust sources (an edit makes the tree dirty without
    // touching git's files). Cargo compares mtimes under a watched directory; nothing is hashed. Only `src` and the
    // manifests are watched, not crates/ whole: Python's __pycache__ under crates/qlm-python would rerun it.
    let mut watch: Vec<String> = ["HEAD", "index", "packed-refs"]
        .iter()
        .filter_map(|p| git(&["rev-parse", "--git-path", p]))
        .collect();
    if let Some(r) = git(&["symbolic-ref", "-q", "HEAD"]) {
        watch.extend(git(&["rev-parse", "--git-path", &r]));
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    watch.extend(["Cargo.toml", "Cargo.lock"].map(|p| root.join(p).display().to_string()));
    if let Ok(crates) = std::fs::read_dir(root.join("crates")) {
        for c in crates.flatten() {
            for p in ["src", "Cargo.toml", "build.rs"] {
                watch.push(c.path().join(p).display().to_string());
            }
        }
    }
    // a path that does not exist would rerun the script on every build
    for f in watch.into_iter().filter(|f| Path::new(f).exists()) {
        println!("cargo:rerun-if-changed={f}");
    }
}
