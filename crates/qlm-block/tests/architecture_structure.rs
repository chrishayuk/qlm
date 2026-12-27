//! QLM-ARCH structural ratchet. This checks Rust syntax, not inferred types or semantics.
use quote::ToTokens;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs, path::Path};
use syn::visit::{self, Visit};

const LEDGER: &str = "../../scripts/architecture/sites.txt";

#[derive(Default)]
struct Scan {
    file: String,
    scope: String,
    shared_impl: bool,
    sites: BTreeMap<String, usize>,
    log_calls: Vec<(String, String, String)>,
    projected: Vec<(String, String, String)>,
    probability_calls: Vec<(String, String, String)>,
    test_only: BTreeMap<std::path::PathBuf, bool>,
}

fn fixture(attrs: &[syn::Attribute]) -> bool {
    attrs
        .iter()
        .any(|a| a.path().is_ident("test") || a.meta.to_token_stream().to_string() == "cfg (test)")
}

impl Scan {
    fn record(&mut self, rule: &str, name: &str, site: &impl ToTokens) {
        // Ignore whitespace and line numbers, but not moving, replacing or duplicating a call.
        let hash = Sha256::digest(site.to_token_stream().to_string());
        let key = format!(
            "{rule} {} {} {name} {:.16}",
            self.file,
            self.scope,
            format!("{hash:x}")
        );
        *self.sites.entry(key).or_default() += 1;
    }

    fn call(&mut self, name: &str, site: &impl ToTokens) {
        let file = self.file.as_str();
        match name {
            "add_node"
            | "set_attr"
            | "set_provenance"
            | "add_edge"
            | "add_qualified_edge"
            | "set_edge"
            | "remove_edges"
            | "set_dense"
            | "set_dense_transformed"
            | "set_model_ref"
            | "set_surface"
                if !(file == "qlm-block/src/cycle/writes.rs" && self.scope == "apply_writes") =>
            {
                self.record("mutation", name, site)
            }
            // Shared selection may normalise scores. An independent definition still trips entry.
            "softmax" if file.starts_with("qlm-block/src/cycle/selection/") => {}
            // A graph projection and an exact traced invocation are
            // execution boundaries even when no scalar helper is called.
            "call" | "call_pure" | "call_traced" if file.starts_with("qlm-block/") => {
                self.projected.push((
                    self.file.clone(),
                    self.scope.clone(),
                    site.to_token_stream().to_string(),
                ))
            }
            "invoke_step"
            | "call_one"
            | "call_checked_under"
            | "apply_counted"
            | "execute"
            | "evaluate"
            | "softmax"
            | "argmax"
            | "max_by"
            | "max_by_key"
            | "apply_ordered"
            | "linear_in_probability" => self.record("decision", name, site),
            "unwrap_or" | "unwrap_or_else" | "unwrap_or_default" | "map_or" | "map_or_else"
            | "default"
                if file.contains("/sections/")
                    || file.ends_with("/sections.rs")
                    || file.contains("/model/load")
                    || file.contains("checkpoint") =>
            {
                self.record("loader", name, site)
            }
            _ if name.contains("legacy") || name.contains("compatib") => {
                self.record("legacy", name, site)
            }
            _ => {}
        }
    }

    fn function(&mut self, sig: &syn::Signature, body: &syn::Block, attrs: &[syn::Attribute]) {
        if fixture(attrs) {
            return;
        }
        let name = sig.ident.to_string();
        let old = std::mem::replace(&mut self.scope, name.clone());
        if matches!(
            name.as_str(),
            "invoke_step"
                | "run_cycle"
                | "execute"
                | "select"
                | "argmax"
                | "softmax"
                | "apply_writes"
        ) || (name == "apply" && !self.shared_impl)
            || name.contains("legacy")
            || name.contains("compatib")
        {
            self.record("entry", &name, &sig.ident);
        }
        self.visit_block(body);
        self.scope = old;
    }

    fn walk(&mut self, root: &Path, path: &Path) {
        if path.is_dir() {
            for child in fs::read_dir(path).unwrap() {
                self.walk(root, &child.unwrap().path());
            }
        } else if path.extension().is_some_and(|e| e == "rs") {
            self.file = path
                .strip_prefix(root)
                .unwrap()
                .to_str()
                .unwrap()
                .replace('\\', "/");
            self.scope = "<module>".into();
            self.visit_file(
                &syn::parse_file(&fs::read_to_string(path).unwrap())
                    .unwrap_or_else(|e| panic!("{}: {e}", self.file)),
            );
        }
    }

    // Require a live production call, independently of the removals-only
    // baseline. Compare the full expression, including the recording hook.
    fn single_probability_call(&self) -> bool {
        let expected: syn::Expr = syn::parse_quote! {
            self.apply_ordered(row.to_vec(), 1., proposal, Reduction::Mass, |i, _, term| {
                record(&(i, term))
            })
        };
        let mut calls = self
            .probability_calls
            .iter()
            .filter(|(file, _, _)| self.test_only.get(Path::new(file)) != Some(&true));
        let Some((file, scope, call)) = calls.next() else {
            return false;
        };
        file == "qlm-block/src/cycle/selection.rs"
            && scope == "apply_recorded"
            && *call == expected.to_token_stream().to_string()
            && calls.next().is_none()
    }

    // Log scores have different units from a probability mixture.
    // Pin the actual expressions in the parent independently of the
    // removals-only ledger, including scope, floor, scale and hook.
    fn logged(&self) -> Vec<(String, String, String)> {
        let mut calls: Vec<_> = self
            .log_calls
            .iter()
            .filter(|(file, _, _)| self.test_only.get(Path::new(file)) != Some(&true))
            .cloned()
            .collect();
        calls.sort();
        calls
    }

    // Require each typed entry point at its actual call. Neither an
    // additional invocation nor a deleted invocation meets this contract.
    fn projection_contract(&self) -> bool {
        let file = "qlm-block/src/invoke/scoped/contract.rs";
        let read: syn::Expr =
            syn::parse_quote!(self.policy.call(&self.cap.op, args, work, read, cancel));
        let pure: syn::Expr =
            syn::parse_quote!(self.policy.call_pure(&self.cap.op, args, &mut work, cancel));
        // The occurrence read's members run over the document's ordered symbols, not over graph references.
        let program: syn::Expr = syn::parse_quote!(Projection { limits, trace_bits }.call(
            m.op,
            &[Cell::int(order.len())],
            &mut work,
            view,
            &stop
        ));
        let mut calls: Vec<_> = self
            .projected
            .iter()
            .filter(|(f, _, _)| self.test_only.get(Path::new(f)) != Some(&true))
            .cloned()
            .collect();
        calls.sort();
        calls
            == vec![
                (
                    file.into(),
                    "call_read".into(),
                    read.to_token_stream().to_string(),
                ),
                (
                    file.into(),
                    "call_value".into(),
                    pure.to_token_stream().to_string(),
                ),
                (
                    "qlm-block/src/occurrence/program/member.rs".into(),
                    "decide".into(),
                    program.to_token_stream().to_string(),
                ),
            ]
    }

    fn inventory(self) -> String {
        self.sites
            .into_iter()
            .filter(|(k, _)| {
                let path = Path::new(k.split_whitespace().nth(1).unwrap());
                self.test_only.get(path) != Some(&true)
            })
            .flat_map(|(k, n)| (1..=n).map(move |i| format!("{k} #{i}\n")))
            .collect()
    }
}

impl<'ast> Visit<'ast> for Scan {
    fn visit_item_mod(&mut self, m: &'ast syn::ItemMod) {
        // Skip external modules only with explicit test gating. A filename is not a gate.
        if m.content.is_none() {
            let parent = Path::new(&self.file);
            let dir = parent.parent().unwrap_or(Path::new(""));
            let explicit = m.attrs.iter().find_map(|a| match &a.meta {
                syn::Meta::NameValue(v) if v.path.is_ident("path") => match &v.value {
                    syn::Expr::Lit(syn::ExprLit {
                        lit: syn::Lit::Str(s),
                        ..
                    }) => Some(s.value()),
                    _ => None,
                },
                _ => None,
            });
            let base = match parent.file_stem().and_then(|s| s.to_str()) {
                Some("mod" | "lib" | "main") => dir.to_owned(),
                _ => parent.with_extension(""),
            };
            let path =
                explicit.map_or_else(|| base.join(format!("{}.rs", m.ident)), |p| dir.join(p));
            *self.test_only.entry(path).or_insert(true) &= fixture(&m.attrs);
        }
        if !fixture(&m.attrs) {
            visit::visit_item_mod(self, m);
        }
    }
    fn visit_item_fn(&mut self, f: &'ast syn::ItemFn) {
        self.function(&f.sig, &f.block, &f.attrs);
    }
    fn visit_item_impl(&mut self, item: &'ast syn::ItemImpl) {
        let old = self.shared_impl;
        self.shared_impl = item.trait_.as_ref().is_some_and(|(_, p, _)| {
            matches!(
                p.segments.last().unwrap().ident.to_string().as_str(),
                "Operator" | "Transform"
            )
        });
        visit::visit_item_impl(self, item);
        self.shared_impl = old;
    }
    fn visit_impl_item_fn(&mut self, f: &'ast syn::ImplItemFn) {
        let handle = matches!(
            (self.file.as_str(), f.sig.ident.to_string().as_str()),
            ("qlm-block/src/compose/document.rs", "graph_mut" | "shared")
                | ("qlm-block/src/token_graph/mod.rs", "graph")
        );
        if handle && matches!(f.vis, syn::Visibility::Public(_)) {
            assert!(
                f.attrs.iter().any(|a| a.meta.to_token_stream().to_string()
                    == r#"cfg (feature = "reconstruct-fault")"#),
                "public writable graph handle outside the test feature in {}",
                self.file
            );
        }
        self.function(&f.sig, &f.block, &f.attrs);
    }
    fn visit_expr_method_call(&mut self, c: &'ast syn::ExprMethodCall) {
        let method = c.method.to_string();
        // add/write are also used by unrelated numerical and file APIs.
        if matches!(method.as_str(), "add" | "write") {
            let recv = c.receiver.to_token_stream().to_string();
            if matches!(recv.as_str(), "g" | "graph" | "self . g") || recv.contains("graph") {
                self.record("mutation", &method, c);
            }
        }
        if method == "apply_ordered" {
            // Only explicit log modes are incapable of applying probability
            // mass. A variable, alias or other expression must fail closed.
            let mode = c
                .args
                .iter()
                .nth(3)
                .map(|e| e.to_token_stream().to_string());
            let calls = match mode.as_deref() {
                Some("Reduction :: LogScore" | "Reduction :: RunningLogScore") => {
                    &mut self.log_calls
                }
                _ => &mut self.probability_calls,
            };
            calls.push((
                self.file.clone(),
                self.scope.clone(),
                c.to_token_stream().to_string(),
            ));
        } else {
            self.call(&method, c);
        }
        visit::visit_expr_method_call(self, c);
    }
    fn visit_expr_path(&mut self, p: &'ast syn::ExprPath) {
        // Also forbid indirect calls through a qualified function value.
        if p.path
            .segments
            .last()
            .is_some_and(|s| s.ident == "apply_ordered")
        {
            self.record("decision", "apply_ordered", p);
        }
        if let Some(name) = p.path.segments.last().map(|s| s.ident.to_string()) {
            if matches!(name.as_str(), "call" | "call_pure" | "call_traced") {
                self.call(&name, p);
            }
        }
        visit::visit_expr_path(self, p);
    }
    fn visit_expr_call(&mut self, c: &'ast syn::ExprCall) {
        if let syn::Expr::Path(p) = c.func.as_ref() {
            let name = p.path.segments.last().unwrap().ident.to_string();
            if matches!(name.as_str(), "add" | "write")
                && p.path.segments.iter().any(|s| s.ident == "Graph")
            {
                self.record("mutation", &name, c);
            } else if name == "apply" && p.path.segments.iter().any(|s| s.ident == "effects") {
                self.record("decision", "effects::apply", c);
            } else {
                self.call(&name, c);
            }
        }
        visit::visit_expr_call(self, c);
    }
    fn visit_use_name(&mut self, n: &'ast syn::UseName) {
        if n.ident == "apply" {
            self.record("decision", "import-apply", n);
        }
    }
    fn visit_item_use(&mut self, i: &'ast syn::ItemUse) {
        // An imported alias must not hide the direct use of a restricted primitive.
        if !fixture(&i.attrs) {
            visit::visit_item_use(self, i);
        }
    }
    fn visit_use_rename(&mut self, r: &'ast syn::UseRename) {
        self.call(&r.ident.to_string(), r);
        if r.ident == "apply" {
            self.record("decision", "apply", r);
        }
    }
    fn visit_item_struct(&mut self, item: &'ast syn::ItemStruct) {
        if !fixture(&item.attrs) {
            let old = std::mem::replace(&mut self.scope, item.ident.to_string());
            visit::visit_item_struct(self, item);
            self.scope = old;
        }
    }
    fn visit_field(&mut self, field: &'ast syn::Field) {
        let old = self.scope.clone();
        if let Some(name) = &field.ident {
            self.scope.push_str(&format!(".{name}"));
        }
        visit::visit_field(self, field);
        self.scope = old;
    }
    fn visit_attribute(&mut self, a: &'ast syn::Attribute) {
        if a.path().is_ident("serde")
            && a.meta
                .to_token_stream()
                .to_string()
                .split(|c: char| !c.is_alphanumeric())
                .any(|s| matches!(s, "default" | "alias"))
        {
            self.record("loader", "serde-default-or-alias", a);
        }
    }
}

fn registered_log_calls() -> Vec<(String, String, String)> {
    let site = |file: &str, scope: &str, call: syn::Expr| {
        (
            format!("qlm-block/src/{file}.rs"),
            scope.to_owned(),
            call.to_token_stream().to_string(),
        )
    };
    vec![
        site(
            "evidence_read/compute",
            "mix",
            syn::parse_quote! {
                Selection {floor:p.floor.map_or(crate::mix::Floor::None,crate::mix::Floor::Max), ..Opens::Always.selection(Empty::Scale)}
                    .apply_ordered(lp.to_vec(),1. + p.scale,proposal,Reduction::RunningLogScore,|_,_,_| {},)
            },
        ),
        site(
            "mix",
            "apply",
            syn::parse_quote! {
                Opens::Above(0.).selection(Empty::Scale)
                  .apply_ordered(lp.to_vec(),1.,proposal,Reduction::LogScore,|_,_,_| {})
            },
        ),
        site(
            "mix",
            "log_linear_recorded",
            syn::parse_quote! {
                Opens::Always.selection(Empty::Scale).apply_ordered(base_lp.to_vec(),k_base,proposal,Reduction::LogScore,|_,x,y| record(x,y),)
            },
        ),
        site(
            "selected_read/contribution",
            "settle",
            syn::parse_quote! {
                Opens::Above(0.).selection(Empty::Skip).apply_ordered(base.to_vec(),1.,proposal,Reduction::LogScore,|_,_,_| {},)
            },
        ),
    ]
}

fn inventory() -> String {
    let mut scan = Scan::default();
    let root = Path::new("..");
    for package in [
        "qlm-block",
        "qlm-python",
        "qlm-cli",
        "qlm-format",
        "qlm-api",
        "qlm-server",
    ] {
        scan.walk(root, &root.join(package).join("src"));
    }
    assert!(
        scan.single_probability_call(),
        "expected one probability mixture in Selection::apply_recorded, found {:?}",
        scan.probability_calls
    );
    assert_eq!(
        scan.logged(),
        registered_log_calls(),
        "log reduction sites changed"
    );
    assert!(
        scan.projection_contract(),
        "projected invocation boundary changed: {:?}",
        scan.projected
    );
    scan.inventory()
}

#[test]
fn production_sites_match_the_register() {
    let expected = fs::read_to_string(LEDGER).unwrap();
    let actual = inventory();
    if expected != actual {
        let lines = |s: &str| {
            s.lines()
                .map(String::from)
                .collect::<std::collections::BTreeSet<_>>()
        };
        let (old, new) = (lines(&expected), lines(&actual));
        for site in new.difference(&old) {
            eprintln!("new or changed: {site}");
        }
        for site in old.difference(&new) {
            eprintln!("remove allowance: {site}");
        }
        panic!("architecture inventory differs (including order or duplicates)");
    }
}

#[test]
fn checks_calls_not_text_and_counts_duplicates() {
    let mut s = Scan {
        file: "qlm-block/src/model/load.rs".into(),
        ..Scan::default()
    };
    s.visit_file(&syn::parse_file(r#"
        // g.set_attr()
        impl Operator for Shared { fn apply() {} }
        fn ok() {let _ = "x.add_edge()"; apply_writes(); run_cycle(); }
        #[cfg(test)] mod fixture {fn probe(){g.add_node();}}
        use example::invoke_step as hidden;
        fn bad() {g.add_edge(a,b,c,d); g.add_edge(a,b,c,d); Graph::set_attr(g); effects::apply(); p.unwrap_or(1);}
    "#).unwrap());
    let rows = s.inventory();
    assert_eq!(rows.lines().count(), 6);
    assert!(rows.contains("#2"));
    assert!(rows.contains("effects::apply"));
    assert!(rows.contains("unwrap_or"));
    assert!(rows.contains("invoke_step"));
}

#[test]
fn the_register_is_sensitive_to_replacement_and_removal() {
    let scan = |src: &str| {
        let mut s = Scan::default();
        s.visit_file(&syn::parse_file(src).unwrap());
        s.inventory()
    };
    let a = scan("fn f(){g.set_edge(a,b,c,d);}");
    assert_eq!(a, scan("fn f() { g.set_edge(a, b, c, d); }"));
    assert_ne!(a, scan("fn f(){g.set_edge(a,b,x,d);}"));
    assert_ne!(a, scan("fn h(){g.set_edge(a,b,c,d);}"));
    assert!(scan("fn f(){apply_writes(g, None, w);}").is_empty());
    assert!(scan("struct S { #[serde(default)] a: u32 }").contains("loader"));
    assert!(scan("fn legacy_v2(){}").contains("legacy"));
    assert!(scan("fn select(){}").contains("entry"));
}

#[test]
fn a_test_filename_alone_cannot_hide_a_mutation() {
    let scan = |module: &str| {
        let mut s = Scan {
            file: "qlm-block/src/lib.rs".into(),
            ..Scan::default()
        };
        s.visit_file(&syn::parse_file(module).unwrap());
        s.file = "qlm-block/src/example_tests.rs".into();
        s.visit_file(&syn::parse_file("fn helper(){g.set_attr(n,t,v);}").unwrap());
        s.inventory()
    };
    assert!(!scan("mod example_tests;").is_empty());
    assert!(scan("#[cfg(test)] mod example_tests;").is_empty());
    assert!(
        !scan("#[cfg(test)] mod example_tests; #[path=\"example_tests.rs\"] mod live;").is_empty()
    );
}

#[test]
fn a_second_probability_mixture_fails_the_contract() {
    let valid = |body: &str| {
        let mut s = Scan {
            file: "qlm-block/src/cycle/selection.rs".into(),
            ..Scan::default()
        };
        s.visit_file(&syn::parse_file(&format!("fn apply_recorded() {{ {body} }}")).unwrap());
        s.single_probability_call() && s.logged().is_empty() && s.inventory().is_empty()
    };
    let call = "self.apply_ordered(row.to_vec(), 1., proposal, Reduction::Mass, |i, _, term| {record(&(i, term))});";
    assert!(valid(call));
    assert!(!valid(""));
    assert!(!valid(&call.replace("Mass", "LogScore")));
    assert!(!valid(&call.replace("1.", "0.")));
    for extra in [
        call,
        "s.apply_ordered(x, 1., p, mode, cb);",
        "s.apply_ordered(x, 1., p, Reduction::LogScore, cb);",
        "s.apply_ordered(x, 1., p, Reduction::RunningLogScore, cb);",
        "Selection::apply_ordered(s, x, 1., p, Reduction::Mass, cb);",
        "let f = Selection::apply_ordered;",
        "linear_in_probability(x);",
    ] {
        assert!(!valid(&format!("{call} {extra}")), "{extra}");
    }
}

#[test]
fn log_sites_bind_the_exact_mode_and_scope_once() {
    for (file, scope, source) in registered_log_calls() {
        let scan = |name: &str, code: &str| {
            let mut s = Scan {
                file: file.clone(),
                ..Default::default()
            };
            s.visit_file(&syn::parse_file(&format!("fn {name}() {{ {code}; }}")).unwrap());
            s.logged()
        };
        let expected = vec![(file.clone(), scope.clone(), source.clone())];
        assert_eq!(scan(&scope, &source), expected);
        assert_ne!(scan("other", &source), expected);
        assert_ne!(scan(&scope, &format!("{source}; {source}")), expected);
        let mode = if source.contains("RunningLogScore") {
            "RunningLogScore"
        } else {
            "LogScore"
        };
        assert_ne!(scan(&scope, &source.replace(mode, "Mass")), expected);
    }
}

#[test]
fn projected_and_traced_operations_require_both_exact_entry_points() {
    let program = "fn decide(){Projection{limits,trace_bits}
        .call(m.op,&[Cell::int(order.len())],&mut work,view,&stop);}";
    let both = |body: &str, read: &str| {
        let mut s = Scan::default();
        for (file, code) in [
            ("qlm-block/src/invoke/scoped/contract.rs", body),
            ("qlm-block/src/occurrence/program/member.rs", read),
        ] {
            s.file = file.into();
            s.visit_file(&syn::parse_file(code).unwrap());
        }
        s.projection_contract()
    };
    let dispatch = |body: &str| both(body, program);
    let good = "fn call_read(){self.policy.call(&self.cap.op,args,work,read,cancel);}
                fn call_value(){self.policy.call_pure(&self.cap.op,args,&mut work,cancel);}";
    assert!(dispatch(good));
    for injection in [
        "fn extra(){self.policy.call(&self.cap.op,args,work,read,cancel);}",
        "fn extra(){self.policy.call_pure(&self.cap.op,args,&mut work,cancel);}",
        "fn extra(){exec::call_traced(op);}",
        "fn extra(){let f=Projection::call;}",
        "use qlm_program::exec::call_traced as other;",
    ] {
        assert!(!dispatch(&format!("{good}{injection}")));
    }
    assert!(!dispatch(&good.replace("cancel", "allow")));
    assert!(!dispatch(&good.replace("call_value", "other")));
    assert!(!dispatch(good.split("fn call_value").next().unwrap()));
    // the program read's one call, in its place, with its arguments
    for read in [
        String::new(),
        program.repeat(2),
        program.replace("decide", "other"),
        program.replace("order.len()", "1"),
        program.replace("trace_bits}", "trace_bits:0}"),
        program.replace("&stop", "&||false"),
    ] {
        assert!(!both(good, &read), "{read}");
    }
}
