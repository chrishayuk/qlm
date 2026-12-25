//! The test-only constructor of a quantity state (qlm_block::transitional, T1.2c-b) is quarantined: no production code
//! in qlm-block or qlm-cli names it. Test code is either a file named `tests.rs` or `*_tests.rs` (each declared under
//! #[cfg(test)], as `mod name;` or through `#[path = "name.rs"]`; checked below), or the ONE item that follows a
//! `#[cfg(test)]` attribute (its parsed syntax range): code after that item is production code again.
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
const CRATES: [&str; 3] = ["src", "../qlm-cli/src", "../qlm-python/src"];
/// The one production use allowed, and why: the Python binding of the test-only constructor, served only through
/// qlm.transitional.TEST_ONLY (python/tests/test_transitional_quarantine.py quarantines its Python users).
const ALLOWED: [(&str, usize, &str); 1] = [(
    "../qlm-python/src/quantity.rs",
    1, // its one use: PyQuantityState's constructor
    "the Python QuantityState, test-only (qlm.transitional.TEST_ONLY)",
)];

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

/// Whether the `r` at `i` starts a raw string literal: alone (`r"…"`), or after a byte or C prefix (`br"…"`,
/// `cr"…"`), not inside an identifier.
fn raw_start(s: &[char], i: usize) -> bool {
    let free = |j: usize| j == 0 || !is_ident(s[j - 1]);
    free(i) || (matches!(s[i - 1], 'b' | 'c') && free(i - 1))
}

/// The source with comments, string literals and char literals replaced by spaces (newlines kept), so a name or a
/// brace inside one is not code. Lifetimes (`'a`) are code.
fn code_only(src: &str) -> String {
    blanked(src, true)
}

/// The source with comments blanked, and string and char literals too unless `keep_strings`.
fn blanked(src: &str, blank_strings: bool) -> String {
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
        } else if s[i] == 'r' && raw_start(&s, i) && matches!(next, Some('#') | Some('"')) {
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
            if blank_strings {
                blank(&mut out, i, end);
            }
            i = end;
        } else if s[i] == '"' {
            let mut j = i + 1;
            while j < s.len() && s[j] != '"' {
                j += if s[j] == '\\' { 2 } else { 1 };
            }
            if blank_strings {
                blank(&mut out, i, j + 1);
            }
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
                    if blank_strings {
                        blank(&mut out, i, e);
                    }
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

/// A test-only field or parameter can end before a production sibling.
/// Mask just the parsed node, leaving the byte offsets of other tokens intact.
fn production(src: &str) -> String {
    use proc_macro2::{Delimiter, TokenTree};
    use quote::ToTokens;
    use syn::{parse::Parser, visit::Visit};

    if !src.contains("cfg") || !src.contains("test") {
        return src.to_owned();
    }
    struct Mask(Vec<u8>);
    impl Mask {
        fn skip(&mut self, node: &impl ToTokens) -> bool {
            let mut tokens = node.to_token_stream().into_iter();
            let Some(first) = tokens.next() else {
                return false;
            };
            let mut token = first.clone();
            while matches!(&token, TokenTree::Punct(p) if p.as_char() == '#') {
                let Some(TokenTree::Group(attr)) = tokens.next() else {
                    break;
                };
                if attr.delimiter() != Delimiter::Bracket {
                    break;
                }
                if attr.stream().to_string() == "cfg (test)" {
                    let last = tokens.last().expect("attributed Rust node");
                    let range = first.span().byte_range().start..last.span().byte_range().end;
                    assert!(!range.is_empty());
                    self.0[range].fill(b' ');
                    return true;
                }
                let Some(next) = tokens.next() else {
                    break;
                };
                token = next;
            }
            false
        }
    }
    macro_rules! inspect {
        ($($visit:ident: $kind:ident),+ $(,)?) => {
            $(fn $visit(&mut self, node: &'ast syn::$kind) {
                if !self.skip(node) {
                    syn::visit::$visit(self, node);
                }
            })+
        };
    }
    impl<'ast> Visit<'ast> for Mask {
        inspect!(
            visit_item: Item, visit_impl_item: ImplItem, visit_trait_item: TraitItem,
            visit_foreign_item: ForeignItem, visit_field: Field, visit_variant: Variant,
            visit_generic_param: GenericParam, visit_fn_arg: FnArg, visit_bare_fn_arg: BareFnArg,
            visit_stmt: Stmt, visit_field_value: FieldValue, visit_arm: Arm,
            visit_expr: Expr, visit_pat: Pat, visit_field_pat: FieldPat,
            visit_variadic: Variadic, visit_bare_variadic: BareVariadic,
        );
    }
    let mut mask = Mask(src.as_bytes().to_vec());
    if let Ok(file) = syn::parse_str::<syn::File>(src) {
        mask.visit_file(&file);
    } else if let Ok(stmts) = syn::Block::parse_within.parse_str(src) {
        for stmt in &stmts {
            mask.visit_stmt(stmt);
        }
    }
    // Unknown syntax, including unparsed macro input, stays in the scan.
    String::from_utf8(mask.0).expect("Rust token boundaries")
}
#[derive(Debug, PartialEq)]
struct TestDecl {
    path: Option<String>,
    name: String,
}

/// The `#[cfg(test)] [#[path = "…"]] mod name;` declarations in `src` (comments ignored).
fn test_decls(src: &str) -> Vec<TestDecl> {
    let s: Vec<char> = blanked(src, false).chars().collect();
    let attr: Vec<char> = TEST_ATTR.chars().collect();
    let skip_ws = |mut j: usize| {
        while j < s.len() && s[j].is_whitespace() {
            j += 1;
        }
        j
    };
    let word = |j: usize| -> (String, usize) {
        let w: String = s[j..].iter().take_while(|&&c| is_ident(c)).collect();
        let n = w.chars().count();
        (w, j + n)
    };
    let mut out = Vec::new();
    for i in 0..s.len() {
        if !s[i..].starts_with(&attr) {
            continue;
        }
        let mut j = skip_ws(i + attr.len());
        let mut path = None;
        let head: Vec<char> = "#[path".chars().collect();
        if s[j..].starts_with(&head) {
            let (Some(q0), end) = (
                (j..s.len()).find(|&k| s[k] == '"'),
                close_of(&s, j + 1, '[', ']'),
            ) else {
                continue;
            };
            let Some(q1) = (q0 + 1..end).find(|&k| s[k] == '"') else {
                continue;
            };
            path = Some(s[q0 + 1..q1].iter().collect());
            j = skip_ws(end);
        }
        let (kw, k) = word(j);
        if kw != "mod" {
            continue;
        }
        let (name, k) = word(skip_ws(k));
        if !name.is_empty() && s.get(skip_ws(k)) == Some(&';') {
            out.push(TestDecl { path, name });
        }
    }
    out
}

/// The files that may declare a test file `p` as a module: with `#[path]`, any file in its directory (the path is
/// relative to the declaring file's directory); without, its parent module's file (`dir/mod.rs`, `dir.rs` beside
/// the directory, or the crate root's `lib.rs` or `main.rs`).
fn declared(p: &Path, root: &Path) -> bool {
    let dir = p.parent().unwrap();
    let file = p.file_name().unwrap().to_string_lossy().to_string();
    let stem = file.trim_end_matches(".rs");
    let read = |q: &Path| std::fs::read_to_string(q).unwrap_or_default();
    let by_path = (std::fs::read_dir(dir).unwrap())
        .map(|e| e.unwrap().path())
        .filter(|q| q != p && q.extension().is_some_and(|x| x == "rs"))
        .any(|q| {
            test_decls(&read(&q))
                .iter()
                .any(|d| d.path.as_deref() == Some(file.as_str()))
        });
    let mut parents = vec![dir.join("mod.rs")];
    if let Some(up) = dir.parent() {
        parents.push(up.join(format!("{}.rs", dir.file_name().unwrap().to_string_lossy())));
    }
    if dir == root {
        parents.extend([root.join("lib.rs"), root.join("main.rs")]);
    }
    let by_name = (parents.iter()).any(|q| {
        test_decls(&read(q))
            .iter()
            .any(|d| d.path.is_none() && d.name == stem)
    });
    by_path || by_name
}

/// The files production code pulls in with `include!("…")` (relative to the including file). The call is found in
/// code with its strings blanked, so `include!(` inside a string literal is not a call; its path is read from the
/// same place with strings kept.
fn includes(src: &str) -> Vec<String> {
    let p = production(src);
    let code: Vec<_> = code_only(&p).chars().collect();
    let kept: Vec<_> = blanked(&p, false).chars().collect();
    let pat: Vec<char> = "include!(".chars().collect();
    let mut out = Vec::new();
    for i in 0..code.len() {
        if !code[i..].starts_with(&pat) || (i > 0 && is_ident(code[i - 1])) {
            continue; // include_str!, include_bytes!: data, not code
        }
        let from = i + pat.len();
        let Some(q0) = (from..kept.len()).find(|&j| kept[j] == '"') else {
            continue;
        };
        if let Some(q1) = (q0 + 1..kept.len()).find(|&j| kept[j] == '"') {
            out.push(kept[q0 + 1..q1].iter().collect());
        }
    }
    out
}

/// How many times production code in `src` names the test-only constructor (as `quantity_state`, or its module path
/// alone).
fn names_it(src: &str) -> usize {
    let p = code_only(&production(src));
    let by_name = count_mentions(&p, NAME);
    let by_path =
        count_mentions(&p, MODULE_PATH) - count_mentions(&p, &format!("{MODULE_PATH}{NAME}"));
    by_name + by_path
}

/// How many times `code` mentions `word` as a whole identifier (or, for a path, starting at an identifier boundary).
fn count_mentions(code: &str, word: &str) -> usize {
    let ends_ident = word.ends_with(is_ident);
    (code.match_indices(word))
        .filter(|&(at, _)| {
            let before = code[..at].chars().next_back().is_none_or(|c| !is_ident(c));
            let after = !ends_ident
                || code[at + word.len()..]
                    .chars()
                    .next()
                    .is_none_or(|c| !is_ident(c));
            before && after
        })
        .count()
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
        for p in &files {
            let name = p.file_name().unwrap().to_string_lossy();
            if name == HOME && dir == CRATES[0] {
                continue;
            }
            let rel = p.strip_prefix(here).unwrap().display().to_string();
            if is_test_file(p) {
                // a test file is skipped only if its own parent module (or, by #[path], a file beside it) declares it
                // under #[cfg(test)]
                assert!(
                    declared(p, &root),
                    "{rel} is skipped as test code but is not declared under {TEST_ATTR}"
                );
                continue;
            }
            let text = std::fs::read_to_string(p).unwrap();
            let pulled: Vec<String> = (includes(&text).iter())
                .map(|f| std::fs::read_to_string(p.parent().unwrap().join(f)).unwrap())
                .collect();
            let names = names_it(&text) + pulled.iter().map(|t| names_it(t)).sum::<usize>();
            let allowed = (ALLOWED.iter())
                .find(|(f, _, _)| *f == rel)
                .map_or(0, |a| a.1);
            if names > allowed {
                found.push(format!("{rel} ({names} mentions, {allowed} allowed)"));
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
        assert!(names_it(src) > 0, "missed {what}: {src}");
    }
}

#[test]
fn the_allowed_use_is_still_there() {
    // an allowance that no longer names anything is stale: remove it with the use (T2)
    let here = Path::new(env!("CARGO_MANIFEST_DIR"));
    for (f, n, why) in ALLOWED {
        assert_eq!(
            names_it(&std::fs::read_to_string(here.join(f)).unwrap()),
            n,
            "{f} is allowed {n} use ({why}): it names it another number of times"
        );
    }
}

#[test]
fn a_byte_or_c_raw_string_is_a_raw_string() {
    // a raw string has no escapes: the backslash closes nothing, so the call after it is code
    assert_eq!(
        names_it("fn f() { let s = br\"\\\"; quantity_state(&t) }"),
        1
    );
    assert_eq!(
        names_it("fn f() { let s = cr#\"\\\"#; quantity_state(&t) }"),
        1
    );
    assert_eq!(names_it("fn f() { let s = br\"quantity_state\"; }"), 0);
    // an identifier ending in b or c before r"…" is not a prefix
    assert!(raw_start(&['b', 'r'], 1));
    assert!(!raw_start(&['x', 'b', 'r'], 2));
}

#[test]
fn a_test_declaration_is_read_with_its_path_and_name() {
    let d = |p: Option<&str>, n: &str| TestDecl {
        path: p.map(str::to_string),
        name: n.into(),
    };
    assert_eq!(
        test_decls("#[cfg(test)]\nmod tests;"),
        vec![d(None, "tests")]
    );
    assert_eq!(
        test_decls("#[cfg(test)]\n#[path = \"x_tests.rs\"]\nmod tests;"),
        vec![d(Some("x_tests.rs"), "tests")]
    );
    // an inline module is not a file declaration; a commented-out one is not one
    assert!(test_decls("#[cfg(test)]\nmod tests { }").is_empty());
    assert!(test_decls("// #[cfg(test)]\n// mod tests;").is_empty());
}

#[test]
fn a_test_file_is_declared_only_by_its_own_parent_module() {
    let root = std::env::temp_dir().join(format!("qlm-quarantine-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(root.join("a")).unwrap();
    std::fs::create_dir_all(root.join("b")).unwrap();
    let put = |f: &str, s: &str| std::fs::write(root.join(f), s).unwrap();
    put("lib.rs", "mod a;\nmod b;\n");
    put("a/mod.rs", "#[cfg(test)]\nmod tests;\n");
    put("a/tests.rs", "");
    put("b/mod.rs", "mod tests;\n"); // declared, but not under #[cfg(test)]
    put("b/tests.rs", "");
    put(
        "b/x.rs",
        "#[cfg(test)]\n#[path = \"x_tests.rs\"]\nmod tests;\n",
    );
    put("b/x_tests.rs", "");
    put("b/y_tests.rs", "");
    assert!(declared(&root.join("a/tests.rs"), &root));
    assert!(
        !declared(&root.join("b/tests.rs"), &root),
        "a's declaration does not cover b's tests.rs"
    );
    assert!(declared(&root.join("b/x_tests.rs"), &root));
    assert!(!declared(&root.join("b/y_tests.rs"), &root));
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn an_included_file_is_found_and_data_includes_are_not() {
    assert_eq!(includes("include!(\"gen.rs\");"), vec!["gen.rs"]);
    assert_eq!(includes("include!(concat!(\"a\", \"b.rs\"));"), vec!["a"]);
    assert!(includes("const S: &str = include_str!(\"x.json\");").is_empty());
    assert!(includes("#[cfg(test)]\nmod t { include!(\"t.rs\"); }").is_empty());
    // a string that spells a call is not one; a call after it is found, its path read
    assert!(includes("const S: &str = \"include!(\\\"x.rs\\\")\";").is_empty());
    assert_eq!(
        includes("const S: &str = \"include!(\"; include!(\"real.rs\");"),
        vec!["real.rs"]
    );
    // a second use beyond the allowance is counted
    assert_eq!(
        names_it("fn f() { quantity_state(&a); transitional::quantity_state(&b) }"),
        2
    );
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
        assert_eq!(names_it(src), 0, "false mention in {what}: {src}");
    }
}

#[test]
fn a_test_field_cannot_hide_the_next_production_use_or_include() {
    for src in [
        // Last field of Wake in slots/deferred/wake.rs.
        "struct Wake { #[cfg(test)] pub(super) first_effects: Vec<GraphWrite>, }",
        "struct S { #[cfg(test)] f: ([usize; 2], usize) }",
        "struct T(#[cfg(test)] (u8, u8));",
        "enum E { #[cfg(test)] Gone, Live }",
        "fn f() { S { #[cfg(test)] x: helper(1, 2), y: 0 } }",
    ] {
        let followed = format!("{src} fn live() {{ quantity_state(&t); }} include!(\"live.rs\");");
        assert_eq!(names_it(&followed), 1, "{src}");
        assert_eq!(includes(&followed), vec!["live.rs"], "{src}");
    }
    // Skipping to the end of the enclosing block masks a sibling as well.
    let s = "S { #[cfg(test)] first: quantity_state(&t), next: quantity_state(&u) }";
    assert_eq!(names_it(s), 1);
    let s = "S { #[cfg(test)] first: include!(\"test.rs\"), next: include!(\"live.rs\") }";
    assert_eq!(includes(s), vec!["live.rs"]);
}

#[test]
fn commas_inside_test_code_do_not_expose_test_only_calls() {
    for item in [
        "fn test<T, U>() { quantity_state(); include!(\"test.rs\"); }",
        "fn test<T>() where T: Copy, T: Eq { quantity_state(); include!(\"test.rs\"); }",
        "impl<T, U> Pair<T, U> { fn test() { quantity_state(); include!(\"test.rs\"); } }",
        "take::<u32, u64>(quantity_state(), include!(\"test.rs\"));",
        "let _ = |_: i32, _: i32| { quantity_state(); include!(\"test.rs\"); };",
    ] {
        let src = format!("#[cfg(test)] {item} quantity_state(); include!(\"live.rs\");");
        assert_eq!(names_it(&src), 1, "{item}");
        assert_eq!(includes(&src), vec!["live.rs"], "{item}");
    }
}

#[test]
fn conditional_parameters_leave_production_signatures_and_bodies_visible() {
    for sig in [
        "fn f<#[cfg(test)] 'a, T>(_: T)",
        "fn f<#[cfg(test)] const N: usize, T>(_: T)",
        "fn f<#[cfg(test)] const N: usize>()",
        "fn f(#[cfg(test)] mut n: i32)",
        "fn f(#[cfg(test)] (x, y): (u8, u8))",
    ] {
        let src = format!("// naïve\n{sig} {{ quantity_state(); include!(\"live.rs\"); }}");
        assert_eq!(names_it(&src), 1, "{sig}");
        assert_eq!(includes(&src), vec!["live.rs"], "{sig}");
    }
    for src in [
        "struct S<#[cfg(test)] const N: usize, const M: usize = {quantity_state()}>;",
        "fn f(#[cfg(test)] mut n: i32, live: [u8; quantity_state()]) {}",
        "fn f(#[cfg(test)] (x,y): (u8,u8), live: [u8; quantity_state()]) {}",
        "fn f() { let _ = |#[cfg(test)] _: i32, live: [u8; quantity_state()]| {}; }",
        "fn f() { match x { #[cfg(test)] 0 => quantity_state(), _ => quantity_state() } }",
    ] {
        assert_eq!(names_it(src), 1, "{src}");
    }
}

#[test]
fn a_conditional_pattern_binding_is_not_a_production_use() {
    let src = r#"
        struct Data { #[cfg(test)] field: usize, other: usize }
        fn inspect(data: Data) {
            let Data { #[cfg(test)] field: quantity_state, other } = data;
            quantity_state();
            let _ = include!("live.rs");
        }
    "#;
    assert_eq!(names_it(src), 1);
    assert_eq!(includes(src), vec!["live.rs"]);
}
