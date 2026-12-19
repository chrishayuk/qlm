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

/// Refuses what format 3 does not admit (docs/architecture/del4-native-format.md, guardian review e6ff2578):
/// - a feature in `requires` (every feature names a stage not admitted yet);
/// - an excluded mechanism ([`EXCLUDED`]);
/// - a section named in [`crate::sections::FEATURES`] or [`crate::sections::MODEL_FEATURES`] (`UnwiredRead`);
/// - any other key outside [`ADMITTED_KEYS`] and [`WRITER_KEYS`] (`UnknownKey`): an allow-list, not a deny-list;
/// - `use_memory: true` (the memory stage is not admitted);
/// - a policy group that is not null (no read consumes one yet).
pub fn check_admitted(config: &Map<String, Value>) -> Result<()> {
    if let Some(f) = (config.get("requires").and_then(Value::as_array)).and_then(|r| r.first()) {
        return refuse(NativeRefusal::UnadmittedFeature(
            f.as_str().map_or_else(|| f.to_string(), String::from),
        ));
    }
    for k in config.keys() {
        if let Some(x) = EXCLUDED.iter().find(|x| **x == k.as_str()) {
            return refuse(NativeRefusal::Excluded(x));
        }
        let sections = crate::sections::FEATURES
            .iter()
            .chain(crate::sections::MODEL_FEATURES);
        if let Some((name, _)) = sections.clone().find(|(name, _)| *name == k.as_str()) {
            return refuse(NativeRefusal::UnwiredRead(name));
        }
        if !ADMITTED_KEYS.contains(&k.as_str()) && !WRITER_KEYS.contains(&k.as_str()) {
            return refuse(NativeRefusal::UnknownKey(k.clone()));
        }
    }
    if config.get("use_memory").and_then(Value::as_bool) == Some(true) {
        return refuse(NativeRefusal::Unadmitted(
            "config.use_memory: true (the memory stage)",
        ));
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

    /// Every section of both feature lists, the excluded mechanism, an unknown key, a feature, the memory stage and
    /// each non-null policy group are refused, each typed.
    #[test]
    fn what_format_3_does_not_admit_is_refused() {
        for (name, feature) in crate::sections::FEATURES
            .iter()
            .chain(crate::sections::MODEL_FEATURES)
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
        let mut c = admitted();
        c.insert("a_future_read".into(), json!({}));
        assert_eq!(
            refusal(&c),
            NativeRefusal::UnknownKey("a_future_read".into())
        );
        let mut c = admitted();
        c.insert("use_memory".into(), json!(true));
        assert!(matches!(refusal(&c), NativeRefusal::Unadmitted(_)));
        for k in POLICY_KEYS {
            let mut c = admitted();
            c[POLICIES][*k] = json!({});
            assert_eq!(refusal(&c), NativeRefusal::UnreadPolicy(k), "{k}");
        }
    }
}
