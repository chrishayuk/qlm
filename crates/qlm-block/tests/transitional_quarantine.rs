//! The test-only constructor of a quantity state (qlm_block::transitional, T1.2c-b) is quarantined: no non-test code
//! in qlm-block calls it. Test code is a file named `tests.rs` or `*_tests.rs` (each declared under #[cfg(test)], as
//! `mod name;` or through `#[path = "name.rs"]`; checked below), or what follows a `#[cfg(test)]` line in a file.

use std::path::{Path, PathBuf};

/// What a call to the test-only constructor looks like in source.
const NEEDLE: &str = "quantity_state(";
/// The module that defines it.
const HOME: &str = "transitional.rs";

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

fn is_test_file(p: &Path) -> bool {
    let n = p.file_name().unwrap().to_string_lossy();
    n == "tests.rs" || n.ends_with("_tests.rs")
}

/// The part of a file before its first `#[cfg(test)]` line.
fn non_test(text: &str) -> &str {
    text.find("#[cfg(test)]").map_or(text, |i| &text[..i])
}

#[test]
fn no_production_code_calls_the_test_only_quantity_state() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    sources(&src, &mut files);
    assert!(
        files.len() > 50,
        "the scan sees the crate ({} files)",
        files.len()
    );
    let all: String = files
        .iter()
        .map(|p| std::fs::read_to_string(p).unwrap())
        .collect();
    let mut found = Vec::new();
    for p in &files {
        let name = p.file_name().unwrap().to_string_lossy();
        if name == HOME {
            continue;
        }
        if is_test_file(p) {
            // a test file is skipped only if it is declared under #[cfg(test)]
            let stem = name.trim_end_matches(".rs");
            let declared = [
                format!("#[cfg(test)]\nmod {stem};"),
                format!("#[cfg(test)]\n    mod {stem};"),
                format!("#[cfg(test)]\n#[path = \"{name}\"]\nmod "),
            ];
            assert!(
                declared.iter().any(|d| all.contains(d.as_str())),
                "{name} is skipped as test code but is not declared under #[cfg(test)]"
            );
            continue;
        }
        let text = std::fs::read_to_string(p).unwrap();
        if non_test(&text).contains(NEEDLE) {
            found.push(p.strip_prefix(&src).unwrap().display().to_string());
        }
    }
    assert!(
        found.is_empty(),
        "production code calls the test-only constructor: {found:?}"
    );
}

#[test]
fn the_scan_finds_a_call_where_there_is_one() {
    assert!(non_test("fn f() { quantity_state(&t, &l, &a) }").contains(NEEDLE));
    assert!(!non_test(
        "fn f() {}\n#[cfg(test)]\nmod tests { fn g() { quantity_state(&t, &l, &a); } }"
    )
    .contains(NEEDLE));
}
