//! The model config's format-3 rules (docs/architecture/del4-native-format.md, "Accepted today, refused in
//! format 3"): no legacy key, and no key that an older format let default. The loader applies them to a
//! version 3 checkpoint, and `sections::write_native` applies them before it writes one.

use qlm_format::native::{refuse, NativeRefusal};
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

/// [`check`] when `ck` is a version 3 checkpoint; nothing for an older one (its loader rules are unchanged until
/// format-2 loading is deleted).
pub fn check_checkpoint(ck: &qlm_format::Checkpoint) -> Result<()> {
    if ck.format_version() != qlm_format::VERSION_NATIVE {
        return Ok(());
    }
    match ck.manifest.get("config").and_then(Value::as_object) {
        Some(c) => check(c),
        None => Err(qlm_format::Error::Format("config is not an object".into())),
    }
}
