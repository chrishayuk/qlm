//! The test-only constructor of a quantity state (qlm_block::transitional, T1.2c-b) is quarantined: no production code
//! in qlm-block or qlm-cli names it. Test code is either a file named `tests.rs` or `*_tests.rs` (each declared under
//! #[cfg(test)], as `mod name;` or through `#[path = "name.rs"]`; checked below), or the ONE item that follows a
//! `#[cfg(test)]` attribute (its module block, by brace matching): code after that item is production code again.
//!
//! A mention is the bare name, so a call, a turbofish, an alias (`use … as x`) and a function pointer are all found,
//! or the module path. Comments and string and char literals are not code and are blanked before the scan.

use std::path::{Path, PathBuf};

/// The test-only constructor's name.
const NAME: &str = "quantity_state";
/// The module that holds it, as a path.
const MODULE_PATH: &str = "transitional::";
/// The file that defines it.
const HOME: &str = "transitional.rs";
/// The attribute whose item is test code.
const TEST_ATTR: &str = "#[cfg(test)]";
/// The crates scanned, relative to this crate's manifest directory.
const CRATES: [&str; 2] = ["src", "../qlm-cli/src"];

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

fn is_ident(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// The source with comments, string literals and char literals replaced by spaces (newlines kept), so a name or a
/// brace inside one is not code. Lifetimes (`'a`) are code.
fn code_only(src: &str) -> String {
    let s: Vec<char> = src.chars().collect();
    let mut out = s.clone();
    let blank = |out: &mut Vec<char>, from: usize, to: usize| {
        for c in &mut out[from..to.min(s.len())] {
            if *c != '\n' {
                *c = ' ';
            }
        }
    };
    let mut i = 0;
    while i < s.len() {
        let next = s.get(i + 1).copied();
        if s[i] == '/' && next == Some('/') {
            let end = (i..s.len()).find(|&j| s[j] == '\n').unwrap_or(s.len());
            blank(&mut out, i, end);
            i = end;
        } else if s[i] == '/' && next == Some('*') {
            let (mut depth, mut j) = (0usize, i);
            while j < s.len() {
                if s[j] == '/' && s.get(j + 1) == Some(&'*') {
                    depth += 1;
                    j += 2;
                } else if s[j] == '*' && s.get(j + 1) == Some(&'/') {
                    depth -= 1;
                    j += 2;
                    if depth == 0 {
                        break;
                    }
                } else {
                    j += 1;
                }
            }
            blank(&mut out, i, j);
            i = j;
        } else if s[i] == 'r'
            && (i == 0 || !is_ident(s[i - 1]))
            && matches!(next, Some('#') | Some('"'))
        {
            let hashes = s[i + 1..].iter().take_while(|&&c| c == '#').count();
            if s.get(i + 1 + hashes) != Some(&'"') {
                i += 1;
                continue;
            }
            let close: String = std::iter::once('"')
                .chain(std::iter::repeat_n('#', hashes))
                .collect();
            let close: Vec<char> = close.chars().collect();
            let start = i + 2 + hashes;
            let end = (start..s.len())
                .find(|&j| s[j..].starts_with(&close))
                .map_or(s.len(), |j| j + close.len());
            blank(&mut out, i, end);
            i = end;
        } else if s[i] == '"' {
            let mut j = i + 1;
            while j < s.len() && s[j] != '"' {
                j += if s[j] == '\\' { 2 } else { 1 };
            }
            blank(&mut out, i, j + 1);
            i = j + 1;
        } else if s[i] == '\'' {
            // a char literal: '\…' or 'x'; anything else is a lifetime
            let end = if next == Some('\\') {
                (i + 3..s.len()).find(|&j| s[j] == '\'').map(|j| j + 1)
            } else if s.get(i + 2) == Some(&'\'') {
                Some(i + 3)
            } else {
                None
            };
            match end {
                Some(e) => {
                    blank(&mut out, i, e);
                    i = e;
                }
                None => i += 1,
            }
        } else {
            i += 1;
        }
    }
    out.into_iter().collect()
}

/// The end of the bracketed group opening at `at` (`open` there), past its matching close.
fn close_of(s: &[char], at: usize, open: char, close: char) -> usize {
    let mut depth = 0usize;
    for (j, &c) in s.iter().enumerate().skip(at) {
        if c == open {
            depth += 1;
        } else if c == close {
            depth -= 1;
            if depth == 0 {
                return j + 1;
            }
        }
    }
    s.len()
}

/// Code (already `code_only`) with each `#[cfg(test)]` item removed: the attribute, any further attributes, and the
/// item, which ends at its first `;` outside braces or at the brace closing its first `{`.
fn production(code: &str) -> String {
    let s: Vec<char> = code.chars().collect();
    let attr: Vec<char> = TEST_ATTR.chars().collect();
    let mut out = String::new();
    let mut i = 0;
    while i < s.len() {
        if !s[i..].starts_with(&attr) {
            out.push(s[i]);
            i += 1;
            continue;
        }
        let mut j = i + attr.len();
        loop {
            while j < s.len() && s[j].is_whitespace() {
                j += 1;
            }
            if s.get(j) == Some(&'#') && s.get(j + 1) == Some(&'[') {
                j = close_of(&s, j + 1, '[', ']');
            } else {
                break;
            }
        }
        let mut depth = 0usize;
        while j < s.len() {
            match s[j] {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        j += 1;
                        break;
                    }
                }
                ';' if depth == 0 => {
                    j += 1;
                    break;
                }
                _ => {}
            }
            j += 1;
        }
        i = j;
    }
    out
}

/// Whether `code` mentions `word` as a whole identifier (or, for a path, starting at an identifier boundary).
fn mentions(code: &str, word: &str) -> bool {
    let ends_ident = word.ends_with(is_ident);
    code.match_indices(word).any(|(at, _)| {
        let before = code[..at].chars().next_back().is_none_or(|c| !is_ident(c));
        let after = !ends_ident
            || code[at + word.len()..]
                .chars()
                .next()
                .is_none_or(|c| !is_ident(c));
        before && after
    })
}

/// Whether production code in `src` names the test-only constructor.
fn names_it(src: &str) -> bool {
    let p = production(&code_only(src));
    mentions(&p, NAME) || mentions(&p, MODULE_PATH)
}

#[test]
fn no_production_code_names_the_test_only_quantity_state() {
    let here = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut found = Vec::new();
    for dir in CRATES {
        let root = here.join(dir);
        let mut files = Vec::new();
        sources(&root, &mut files);
        assert!(!files.is_empty(), "the scan sees {dir}");
        let all: String = files
            .iter()
            .map(|p| std::fs::read_to_string(p).unwrap())
            .collect();
        for p in &files {
            let name = p.file_name().unwrap().to_string_lossy();
            if name == HOME && dir == CRATES[0] {
                continue;
            }
            if is_test_file(p) {
                // a test file is skipped only if it is declared under #[cfg(test)]
                let stem = name.trim_end_matches(".rs");
                let declared = [
                    format!("{TEST_ATTR}\nmod {stem};"),
                    format!("{TEST_ATTR}\n    mod {stem};"),
                    format!("{TEST_ATTR}\n#[path = \"{name}\"]\nmod "),
                ];
                assert!(
                    declared.iter().any(|d| all.contains(d.as_str())),
                    "{name} is skipped as test code but is not declared under {TEST_ATTR}"
                );
                continue;
            }
            if names_it(&std::fs::read_to_string(p).unwrap()) {
                found.push(p.strip_prefix(here).unwrap().display().to_string());
            }
        }
    }
    assert!(
        found.is_empty(),
        "production code names the test-only constructor: {found:?}"
    );
}

#[test]
fn the_scan_finds_every_form_of_a_mention() {
    let found = [
        ("a call", "fn f() { quantity_state(&t, &l, &a) }"),
        ("a turbofish", "fn f() { quantity_state::<u8>(&t) }"),
        (
            "an alias",
            "use crate::transitional::quantity_state as qs;\nfn f() { qs(&t) }",
        ),
        (
            "a fn pointer",
            "fn f() { let make = quantity_state; make(&t) }",
        ),
        (
            "the module path",
            "fn f() { crate::transitional::other(&t) }",
        ),
        (
            "production code after a mid-file test module",
            "#[cfg(test)]\nmod tests { fn g() { let s = \"}\"; } }\nfn f() { quantity_state(&t) }",
        ),
        (
            "production code after a test-only use",
            "#[cfg(test)]\nuse std::fmt;\nfn f() { quantity_state(&t) }",
        ),
        (
            "production code after a test fn with further attributes",
            "#[cfg(test)]\n#[allow(unused)]\nfn g() { '{'; }\nfn f() { quantity_state(&t) }",
        ),
    ];
    for (what, src) in found {
        assert!(names_it(src), "missed {what}: {src}");
    }
}

#[test]
fn the_scan_ignores_test_items_comments_strings_and_longer_names() {
    let clean = [
        (
            "a test module",
            "fn f() {}\n#[cfg(test)]\nmod tests { fn g() { quantity_state(&t); } }",
        ),
        (
            "a test fn",
            "#[cfg(test)]\nfn g() { crate::transitional::quantity_state(&t); }\nfn f() {}",
        ),
        ("a line comment", "// quantity_state(&t)\nfn f() {}"),
        (
            "a doc comment",
            "/// see transitional::quantity_state\nfn f() {}",
        ),
        (
            "a block comment",
            "/* quantity_state /* nested */ */ fn f() {}",
        ),
        ("a string", "fn f() { let s = \"quantity_state(\"; }"),
        ("a raw string", "fn f() { let s = r#\"quantity_state\"#; }"),
        (
            "a longer name",
            "fn f() { write_quantity_state(); quantity_states(); }",
        ),
        ("a lifetime", "fn f<'a>(x: &'a u8) {}"),
    ];
    for (what, src) in clean {
        assert!(!names_it(src), "false mention in {what}: {src}");
    }
}
