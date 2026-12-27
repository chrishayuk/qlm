//! The model config's format-3 rules (docs/architecture/del4-native-format.md, "Accepted today, refused in
//! format 3"): no legacy key, and no key that an older format let default. The loader applies them to a
//! version 3 checkpoint, and `sections::write_native` applies them before it writes one.

use qlm_format::native::{refuse, NativeRefusal, POLICIES, POLICY_KEYS};
use qlm_format::Result;
use serde_json::{Map, Value};

/// Legacy keys, each with the key that replaced it: `use_ffn` (now `use_memory`) and `role` (now `roles`).
pub const LEGACY_KEYS: &[&str] = &["use_ffn", "role"];

/// Keys that older formats let default (`attention` from `top`; `memory_semantics` to version 1), and the
/// memory flag under its current name.
pub const DECLARED_KEYS: &[&str] = &["attention", "memory_semantics", "use_memory"];

/// Refuses a legacy key or an undeclared one in a format-3 model config.
pub fn check(config: &Map<String, Value>) -> Result<()> {
    if let Some(k) = LEGACY_KEYS.iter().find(|k| config.contains_key(**k)) {
        return refuse(NativeRefusal::LegacyKey(k));
    }
    if let Some(k) = DECLARED_KEYS.iter().find(|k| !config.contains_key(**k)) {
        return refuse(NativeRefusal::UndeclaredKey(k));
    }
    Ok(())
}

/// The base-model config keys format 3 admits: native-0a's stages (embedding, relevance, attention, readout) and the
/// memory flag (which must be false). Every other key is refused; see [`check_admitted`].
pub const ADMITTED_KEYS: &[&str] = &[
    "arm",
    "d",
    "dq",
    "top",
    "bands",
    "soft",
    "use_att",
    "use_memory",
    "memory_semantics",
    "attention",
];

/// The keys the writer sets (`requires`, `policies`): admitted, and checked by their own rules.
pub const WRITER_KEYS: &[&str] = &["requires", POLICIES];

/// The mechanism excluded from the architecture with no exception (owner, 13 Dec): refused, never admitted.
pub const EXCLUDED: &[&str] = &["interaction"];

/// What format 3 refuses in an admitted read section's content (named by the engine, [`NativeRefusal::Unadmitted`]).
pub const UNADMITTED_GATED_MIXTURE: &str =
    "config.mixture.exact: only \"log_linear\" (the gated, linear mixture is not admitted)";
pub const UNADMITTED_EMPTY_MIXTURE: &str =
    "config.mixture.exact: null (a mixture that composes no exact memory)";
pub const UNADMITTED_MASK_TERMS: &str =
    "config.mixture.mask_terms: not empty (the open vocabulary's mask evidence is not admitted)";
pub const UNADMITTED_STAGE: &str =
    "config.composition.stages: a stage other than exact_memory, occurrence_read, clause_read or selected_read";
pub const UNADMITTED_SLOT_RULES: &str = "config.composition.slot_rules (the slot stage)";
/// The memory flag's refusal.
pub const UNADMITTED_MEMORY_STAGE: &str = "config.use_memory: true (the memory stage)";

/// The mixture kind format 3 admits, and the one composition stage.
const LOG_LINEAR: &str = "log_linear";

/// The section `name` is admitted by name (a read of [`crate::sections::NATIVE_READS`]), or refused: the excluded
/// mechanism as [`NativeRefusal::Excluded`], any other section of [`crate::sections::FEATURES`] or
/// [`crate::sections::MODEL_FEATURES`] as [`NativeRefusal::UnwiredRead`], any other key outside [`ADMITTED_KEYS`] and
/// [`WRITER_KEYS`] as [`NativeRefusal::UnknownKey`] (an allow-list, not a deny-list).
pub fn check_admitted_name(name: &str) -> Result<()> {
    if let Some(x) = EXCLUDED.iter().find(|x| **x == name) {
        return refuse(NativeRefusal::Excluded(x));
    }
    if crate::sections::NATIVE_READS.contains(&name) {
        return Ok(());
    }
    let sections = crate::sections::FEATURES
        .iter()
        .chain(crate::sections::MODEL_FEATURES);
    if let Some((n, _)) = sections.clone().find(|(n, _)| *n == name) {
        return refuse(NativeRefusal::UnwiredRead(n));
    }
    if !ADMITTED_KEYS.contains(&name) && !WRITER_KEYS.contains(&name) {
        return refuse(NativeRefusal::UnknownKey(name.into()));
    }
    Ok(())
}

/// The features of the admitted reads ([`crate::sections::NATIVE_READS`]), as [`crate::sections::FEATURES`] names them.
pub fn admitted_features() -> impl Iterator<Item = &'static str> {
    crate::sections::FEATURES
        .iter()
        .filter(|(n, _)| crate::sections::NATIVE_READS.contains(n))
        .map(|(_, f)| *f)
}

/// An admitted read's content, beyond what its section reader checks: the mixture composes the exact memory
/// log-linearly and has no mask terms; the composition's stages are the exact memory only, with no slot rules.
fn check_read_content(name: &str, v: &Value) -> Result<()> {
    let at = |k: &str| v.get(k);
    match name {
        crate::occurrence::NAME => {
            crate::occurrence::Form::admitted(v, qlm_format::VERSION_NATIVE, None)?;
        }
        crate::clause_read::NAME => {
            crate::sections::clauses::check_semantics(v)?;
            let policy = crate::clause_read::ClauseRead::header(v);
            policy.ok_or_else(crate::sections::clauses::invalid)?;
        }
        crate::selected_read::NAME => {
            let policy = crate::selected_read::SelectedRead::header(v);
            policy.ok_or_else(crate::sections::selected::invalid)?;
        }
        n if n == crate::sections::NATIVE_READS[1] => {
            match at("exact") {
                None | Some(Value::Null) => {
                    return refuse(NativeRefusal::Unadmitted(UNADMITTED_EMPTY_MIXTURE))
                }
                Some(e) if e.get("kind").and_then(Value::as_str) != Some(LOG_LINEAR) => {
                    return refuse(NativeRefusal::Unadmitted(UNADMITTED_GATED_MIXTURE))
                }
                Some(_) => {}
            }
            if at("mask_terms")
                .and_then(Value::as_array)
                .is_some_and(|t| !t.is_empty())
            {
                return refuse(NativeRefusal::Unadmitted(UNADMITTED_MASK_TERMS));
            }
        }
        n if n == crate::sections::NATIVE_READS[2] => {
            let exact = crate::sections::CompositionStage::ExactMemory.name();
            let stages = at("stages").and_then(Value::as_array);
            if stages.is_some_and(|s| {
                let admitted = [
                    exact,
                    crate::occurrence::NAME,
                    crate::clause_read::NAME,
                    crate::selected_read::NAME,
                ];
                s.iter()
                    .any(|x| x.as_str().is_none_or(|k| !admitted.contains(&k)))
            }) {
                return refuse(NativeRefusal::Unadmitted(UNADMITTED_STAGE));
            }
            if at("slot_rules").is_some() {
                return refuse(NativeRefusal::Unadmitted(UNADMITTED_SLOT_RULES));
            }
        }
        _ => {}
    }
    Ok(())
}

/// Refuses what format 3 does not admit (docs/architecture/del4-native-format.md, guardian review e6ff2578):
/// - a feature in `requires` other than an admitted read's ([`admitted_features`]);
/// - every key not admitted by name ([`check_admitted_name`]);
/// - an admitted read whose content format 3 does not admit (a gated mixture, mask terms, another stage, slot rules);
/// - `use_memory: true` (the memory stage is not admitted);
/// - a policy group that is not null (no admitted read consumes one: the exact memory reads the document's Token
///   nodes and writes nothing, so no budget of [`POLICY_KEYS`] governs it).
pub fn check_admitted(config: &Map<String, Value>) -> Result<()> {
    if let Some(r) = config.get("requires").and_then(Value::as_array) {
        if let Some(f) = r.iter().find(|f| {
            !f.as_str()
                .is_some_and(|f| admitted_features().any(|a| a == f))
        }) {
            return refuse(NativeRefusal::UnadmittedFeature(
                f.as_str().map_or_else(|| f.to_string(), String::from),
            ));
        }
    }
    for (k, v) in config {
        check_admitted_name(k)?;
        check_read_content(k, v)?;
    }
    // a library is admitted for the read that runs one of its programs, never on its own
    let library = crate::sections::NATIVE_READS[6];
    let consumed = (config.get(crate::occurrence::NAME))
        .and_then(|r| crate::occurrence::Form::admitted(r, qlm_format::VERSION_NATIVE, None).ok())
        .is_some_and(|form| form.runs_a_capability());
    if config.contains_key(library) && !consumed {
        return refuse(NativeRefusal::UnwiredRead(library));
    }
    if config.get("use_memory").and_then(Value::as_bool) == Some(true) {
        return refuse(NativeRefusal::Unadmitted(UNADMITTED_MEMORY_STAGE));
    }
    if let Some(p) = config.get(POLICIES).and_then(Value::as_object) {
        if let Some(k) = POLICY_KEYS
            .iter()
            .find(|k| p.get(**k).is_some_and(|v| !v.is_null()))
        {
            return refuse(NativeRefusal::UnreadPolicy(k));
        }
    }
    Ok(())
}

/// [`check`] and [`check_admitted`] when `ck` is a version 3 checkpoint; nothing for an older one (its loader rules are
/// unchanged until format-2 loading is deleted).
pub fn check_checkpoint(ck: &qlm_format::Checkpoint) -> Result<()> {
    if ck.format_version() != qlm_format::VERSION_NATIVE {
        return Ok(());
    }
    match ck.manifest.get("config").and_then(Value::as_object) {
        Some(c) => check(c).and_then(|()| check_admitted(c)),
        None => Err(qlm_format::Error::Format("config is not an object".into())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn admitted() -> Map<String, Value> {
        let mut c = Map::new();
        for k in ADMITTED_KEYS {
            c.insert((*k).into(), Value::Null);
        }
        c.insert("use_memory".into(), json!(false));
        c.insert(
            POLICIES.into(),
            json!(Map::from_iter(
                POLICY_KEYS.iter().map(|k| ((*k).into(), Value::Null))
            )),
        );
        c.insert("requires".into(), json!([]));
        c
    }

    fn refusal(c: &Map<String, Value>) -> NativeRefusal {
        match check_admitted(c) {
            Err(qlm_format::Error::Native(r)) => r,
            other => panic!("{other:?}"),
        }
    }

    /// The control: every admitted key, all policies null, no feature.
    #[test]
    fn the_admitted_config_passes() {
        assert!(check_admitted(&admitted()).is_ok());
    }

    /// The admitted reads: the exact memory, a log-linear mixture with no mask terms, the composition's one stage.
    fn with_exact() -> Map<String, Value> {
        let mut c = admitted();
        c.insert(
            "requires".into(),
            json!(admitted_features().collect::<Vec<_>>()),
        );
        c.insert("exact_memory".into(), json!({"version": 1}));
        c.insert(
            "mixture".into(),
            json!({"version": 1, "exact": {"kind": "log_linear", "k_base": "0.7", "w": "0.3", "floor": "1e-30"},
                   "mask_terms": []}),
        );
        c.insert(
            "composition".into(),
            json!({"version": 1, "stages": ["exact_memory"]}),
        );
        c
    }

    /// The admitted reads pass, and are exactly the sections of [`crate::sections::NATIVE_READS`] and their features.
    #[test]
    fn the_exact_memory_composition_is_admitted() {
        assert!(check_admitted(&with_exact()).is_ok());
        assert_eq!(
            admitted_features().collect::<Vec<_>>(),
            [
                crate::occurrence::FEATURE,
                "exact-memory/1",
                "mixture/1",
                "capabilities/1",
                "composition/1",
                crate::clause_read::FEATURE,
                crate::selected_read::FEATURE,
            ]
        );
        for n in crate::sections::NATIVE_READS {
            assert!(check_admitted_name(n).is_ok(), "{n}");
        }
    }

    /// Inside an admitted read, each content format 3 does not admit is refused, typed and named; the control above
    /// differs from each case in that one value.
    #[test]
    fn an_admitted_read_with_unadmitted_content_is_refused() {
        let cases: [(&str, &str, Value, &str); 6] = [
            (
                "mixture",
                "exact",
                json!({"kind": "linear"}),
                UNADMITTED_GATED_MIXTURE,
            ),
            ("mixture", "exact", Value::Null, UNADMITTED_EMPTY_MIXTURE),
            (
                "mixture",
                "mask_terms",
                json!([{"g_unseen": "-1", "g_seen": "0.1"}]),
                UNADMITTED_MASK_TERMS,
            ),
            (
                "composition",
                "stages",
                json!(["exact_memory", "slots"]),
                UNADMITTED_STAGE,
            ),
            ("composition", "stages", json!(["spell"]), UNADMITTED_STAGE),
            (
                "composition",
                "slot_rules",
                json!({}),
                UNADMITTED_SLOT_RULES,
            ),
        ];
        for (sec, key, v, want) in cases {
            let mut c = with_exact();
            c[sec][key] = v;
            assert_eq!(refusal(&c), NativeRefusal::Unadmitted(want), "{sec}.{key}");
        }
        let mut c = with_exact();
        c["mixture"].as_object_mut().unwrap().remove("exact");
        assert_eq!(
            refusal(&c),
            NativeRefusal::Unadmitted(UNADMITTED_EMPTY_MIXTURE)
        );
        // an unadmitted feature beside the admitted ones
        let mut c = with_exact();
        c["requires"].as_array_mut().unwrap().push(json!("slots/1"));
        assert_eq!(
            refusal(&c),
            NativeRefusal::UnadmittedFeature("slots/1".into())
        );
    }

    /// Every section of both feature lists except the admitted reads, the excluded mechanism, an unknown key, a feature, the memory stage and
    /// each non-null policy group are refused, each typed.
    #[test]
    fn what_format_3_does_not_admit_is_refused() {
        for (name, feature) in crate::sections::FEATURES
            .iter()
            .chain(crate::sections::MODEL_FEATURES)
            .filter(|(n, _)| !crate::sections::NATIVE_READS.contains(n))
        {
            let mut c = admitted();
            c.insert((*name).into(), json!({}));
            let want = match EXCLUDED.contains(name) {
                true => NativeRefusal::Excluded(name),
                false => NativeRefusal::UnwiredRead(name),
            };
            assert_eq!(refusal(&c), want, "{name}");
            let mut r = admitted();
            r.insert("requires".into(), json!([feature]));
            assert_eq!(
                refusal(&r),
                NativeRefusal::UnadmittedFeature((*feature).into())
            );
        }
        for name in EXCLUDED {
            let mut c = admitted();
            c.insert((*name).into(), json!({}));
            assert_eq!(refusal(&c), NativeRefusal::Excluded(name), "{name}");
        }
        let mut c = admitted();
        c.insert("a_future_read".into(), json!({}));
        assert_eq!(
            refusal(&c),
            NativeRefusal::UnknownKey("a_future_read".into())
        );
        let mut c = admitted();
        c.insert("use_memory".into(), json!(true));
        assert_eq!(
            refusal(&c),
            NativeRefusal::Unadmitted(UNADMITTED_MEMORY_STAGE)
        );
        for k in POLICY_KEYS {
            let mut c = admitted();
            c[POLICIES][*k] = json!({});
            assert_eq!(refusal(&c), NativeRefusal::UnreadPolicy(k), "{k}");
        }
    }

    /// A library is admitted for the form that runs one of its programs, not for any occurrence read.
    #[test]
    fn a_library_beside_a_read_that_runs_no_program_is_refused() {
        use crate::occurrence::{gate, program, reuse, Form, Policy, Program, Read, Reuse};
        let text = crate::spell::SENTENCES_1;
        let (width, max_tokens) = (6, 16);
        let rules = Read {
            text: text.into(),
            weights: [0.5; 4],
            version: 1,
            policy: Policy::default(),
            max_tokens,
            max_paths: 1,
            width,
        };
        let reuse = Reuse {
            version: reuse::VERSION,
            text: text.into(),
            width,
            unknown: None,
            max_tokens,
            rarity_floor: 0.01,
            gate: vec![reuse::Weighted {
                evidence: gate::Input::NativeOdds,
                scale: 1.0,
                weight: 1.0,
            }],
            fitted_words: 2,
            paths: vec![reuse::Weighted {
                evidence: reuse::Path::SameSentence,
                scale: 1.0,
                weight: 1.0,
            }],
            run_limit: None,
            declared: None,
            rarity: vec![],
            rows: Default::default(),
        };
        let program = Program::new(program::Policy {
            text: text.into(),
            width,
            max_tokens,
            capability: "0".repeat(64).parse().unwrap(),
            symbols: vec![],
            weight: 0.75,
            limits: program::MAX_LIMITS,
        });
        for (form, runs) in [
            (Form::Rules(rules), false),
            (Form::Reuse(reuse), false),
            (Form::Program(program.unwrap()), true),
        ] {
            let mut c = admitted();
            c.insert(crate::occurrence::NAME.into(), form.to_value().unwrap());
            // the read itself is admitted, so only the library can be refused
            assert!(check_admitted(&c).is_ok(), "{form:?}");
            c.insert("capabilities".into(), json!({}));
            match runs {
                true => assert!(check_admitted(&c).is_ok()),
                false => assert_eq!(refusal(&c), NativeRefusal::UnwiredRead("capabilities")),
            }
        }
    }
}
