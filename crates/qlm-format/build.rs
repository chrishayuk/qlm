//! Records the engine's source revision (`QLM_ENGINE_REVISION`) for checkpoint provenance.

#[path = "build/revision.rs"]
mod revision;

use revision::{git, revision};
use std::path::Path;

fn main() {
    // Cargo can reuse the compiled build script across worktrees sharing a
    // target directory. Resolve the active manifest each time the script runs.
    // A shared target can have newer timestamps than either checkout.
    // Also invalidate the cached output when the invoking shell changes directory.
    println!("cargo:rerun-if-env-changed=PWD");
    let manifest =
        std::env::var_os("CARGO_MANIFEST_DIR").expect("Cargo supplies the manifest directory");
    watch_checkout(Path::new(&manifest));
    let root = Path::new(&manifest).join("../..");
    let git = |args: &[&str]| git(&root, args);
    println!("cargo:rustc-env=QLM_ENGINE_REVISION={}", revision(&root));
    // Rerun when the revision or the dirty state can change: HEAD, the ref it points to (a commit moves the ref,
    // not HEAD), packed refs, the index, and the engine's Rust sources (an edit or a new file makes the tree dirty
    // without touching git's files). Cargo compares mtimes under a watched directory; nothing is hashed. Only the
    // sources and manifests are watched, not crates/ whole: Python's __pycache__ under crates/qlm-python would rerun
    // it. A new test file is therefore seen at the next run, not at once; it is in no engine binary.
    // git answers relative to the root it ran in, and this script runs in its crate
    let absolute = |p: String| root.join(p).display().to_string();
    let mut watch: Vec<String> = ["HEAD", "index", "packed-refs"]
        .iter()
        .filter_map(|p| git(&["rev-parse", "--git-path", p]).map(absolute))
        .collect();
    if let Some(r) = git(&["symbolic-ref", "-q", "HEAD"]) {
        watch.extend(git(&["rev-parse", "--git-path", &r]).map(absolute));
    }
    // Resolve source watches relative to the active package. Git metadata
    // above may be outside this checkout, so its paths stay absolute.
    let local = Path::new("../..");
    watch.extend(["Cargo.toml", "Cargo.lock"].map(|p| local.join(p).display().to_string()));
    if let Ok(crates) = std::fs::read_dir(local.join("crates")) {
        for c in crates.flatten() {
            for p in ["src", "Cargo.toml", "build.rs", "build"] {
                watch.push(c.path().join(p).display().to_string());
            }
        }
    }
    // a path that does not exist would rerun the script on every build
    for f in watch.into_iter().filter(|f| Path::new(f).exists()) {
        println!("cargo:rerun-if-changed={f}");
    }
}
/// Cargo can reuse an external target across checkouts even when all
/// watched mtimes and the invoking PWD are unchanged. Watch a target-local
/// marker relative to the active package. A different checkout cannot
/// supply that marker, even with an identically named local target.
/// Outside the checkout there is no such relative path. Ask Cargo to
/// refresh the revision on each invocation in that case.
fn watch_checkout(manifest: &Path) {
    use std::hash::{DefaultHasher, Hash, Hasher};
    let out = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    let root = manifest.ancestors().nth(2).expect("crates/qlm-format");
    if let Ok(local) = out.strip_prefix(root) {
        let mut id = DefaultHasher::new();
        out.hash(&mut id);
        let name = format!("target-{:016x}", id.finish());
        let marker = out.join(&name);
        if !marker.exists() {
            std::fs::write(marker, []).expect("record target in OUT_DIR");
        }
        let watch = Path::new("../..").join(local).join(name);
        println!("cargo:rerun-if-changed={}", watch.display());
    } else {
        // This file is deliberately absent.
        println!("cargo:rerun-if-changed={}/refresh-revision", out.display());
    }
}
