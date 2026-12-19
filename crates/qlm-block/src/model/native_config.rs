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

/// Refuses a read section ([`crate::sections::READ_SECTIONS`]) in a format-3 config: no read consumes the
/// declared policy groups yet, so a format-3 checkpoint is a language-only model.
pub fn check_reads(config: &Map<String, Value>) -> Result<()> {
    match crate::sections::READ_SECTIONS
        .iter()
        .find(|k| config.contains_key(**k))
    {
        Some(k) => refuse(NativeRefusal::UnwiredRead(k)),
        None => Ok(()),
    }
}

/// [`check`] and [`check_reads`] when `ck` is a version 3 checkpoint; nothing for an older one (its loader rules are
/// unchanged until format-2 loading is deleted).
pub fn check_checkpoint(ck: &qlm_format::Checkpoint) -> Result<()> {
    if ck.format_version() != qlm_format::VERSION_NATIVE {
        return Ok(());
    }
    match ck.manifest.get("config").and_then(Value::as_object) {
        Some(c) => check(c).and_then(|()| check_reads(c)),
        None => Err(qlm_format::Error::Format("config is not an object".into())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every read section is refused by name; a config without one passes.
    #[test]
    fn every_read_section_is_refused_in_format_3() {
        for k in crate::sections::READ_SECTIONS {
            let mut c = Map::new();
            c.insert((*k).into(), Value::Object(Map::new()));
            match check_reads(&c) {
                Err(qlm_format::Error::Native(NativeRefusal::UnwiredRead(r))) => assert_eq!(r, *k),
                other => panic!("{k}: {other:?}"),
            }
        }
        let mut c = Map::new();
        c.insert("attention".into(), Value::Null);
        assert!(check_reads(&c).is_ok());
    }
}
