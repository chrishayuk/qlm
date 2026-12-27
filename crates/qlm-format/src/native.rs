//! **Format version 3**, the native DEL4 checkpoint (docs/architecture/del4-native-format.md): written from fitted
//! parts alone, with no base checkpoint, every policy declared and its identity hashes recorded.
//!
//! What this crate checks (the format's own rules; what a policy *means* is checked by the engine that reads it):
//! - `config.policies` is an object holding every key of [`POLICY_KEYS`], each an object or an explicit `null`
//!   ("this checkpoint has no read that uses it"), and no other key;
//! - `provenance.hashes` holds the engine binary's and the acquisition population's sha256 (supplied by the caller,
//!   who built and drew them) and the config's (computed here from the canonical config, so it cannot disagree);
//! - `provenance` names no base: no `sections_base` and no `derived_from` (rule 1: no inherited checkpoint).
//!
//! The checkpoint's own hash is its id. A version 3 checkpoint may hold integer arrays, with every dtype given, as
//! version 2 does.

use crate::canonical::canonical;
use crate::checkpoint::{unwritten, write_versioned, Checkpoint};
use crate::{sha256_hex, Array, Error, IntArray, Result};
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::path::Path;

/// Format version of a native checkpoint.
pub const VERSION_NATIVE: u64 = 3;

/// The policy groups every native checkpoint declares (an object, or `null` when no read uses the group).
pub const POLICY_KEYS: &[&str] = &[
    "search",
    "versions",
    "identity",
    "commit",
    "reweight",
    "wake",
    "retention",
];

/// The config key holding the policy block.
pub const POLICIES: &str = "policies";
/// The provenance key holding the identity hashes.
pub const HASHES: &str = "hashes";
/// The identity hashes [`HASHES`] holds.
pub const HASH_ENGINE: &str = "engine";
pub const HASH_CONFIG: &str = "config";
pub const HASH_POPULATION: &str = "population";
/// Provenance keys that name a base checkpoint, refused in version 3.
pub const BASE_KEYS: &[&str] = &["sections_base", "derived_from"];

/// The caller's identity hashes: sha256 hex of the engine binary that fitted and wrote the checkpoint, and of the
/// acquisition population's manifest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeHashes {
    pub engine: String,
    pub population: String,
}

/// Why a version 3 checkpoint is refused: a format rule, named, never a string to parse.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NativeRefusal {
    /// `config.policies` is absent or not an object.
    NoPolicies,
    /// A policy group of [`POLICY_KEYS`] is absent (nothing defaults: `null` declares "no read uses it").
    MissingPolicy(&'static str),
    /// A policy group is neither an object nor `null`.
    PolicyType(&'static str),
    /// `config.policies` holds a key that is not a policy group.
    UnknownPolicy(String),
    /// `provenance` is not an object.
    Provenance,
    /// `provenance` names a base checkpoint (one of [`BASE_KEYS`]).
    Base(&'static str),
    /// `provenance.hashes` is absent or not an object.
    NoHashes,
    /// An identity hash is absent or not 64 lower-case hex digits.
    Hash(&'static str),
    /// `provenance.hashes.config` is not the config's canonical hash (the config changed after it was hashed).
    ConfigHash { recorded: String, computed: String },
    /// The caller gave `provenance.hashes`; the writer records them.
    HashesGiven,
    /// A config key that format 3 replaced (named by the engine that reads the config).
    LegacyKey(&'static str),
    /// A config key that format 3 requires and an older format let default.
    UndeclaredKey(&'static str),
    /// A section (named by the engine that reads the config) that format 3 has not admitted: no read consumes the
    /// declared policy groups yet, so format 3 holds language-only models. A section is admitted with its wiring and
    /// a test that its declared budget controls it, never on a policy block that nothing reads.
    UnwiredRead(&'static str),
    /// A mechanism excluded from the architecture (named by the engine), refused in format 3 with no exception.
    Excluded(&'static str),
    /// A feature in `config.requires`: every feature names a stage format 3 has not admitted.
    UnadmittedFeature(String),
    /// A config key format 3 does not admit (the base model's admitted keys are an allow-list).
    UnknownKey(String),
    /// A policy group declared non-null while no read consumes it: a budget that nothing reads.
    UnreadPolicy(&'static str),
    /// A value format 3 does not admit for an admitted key (named by the engine).
    Unadmitted(&'static str),
    /// A section that does not record the semantics it was fitted under, or records one this engine does not run: it
    /// is refused, never run under another meaning (`section`, and the semantics this engine runs, `runs`).
    FittedUnder {
        section: &'static str,
        recorded: Option<String>,
        runs: &'static str,
    },
}

impl std::fmt::Display for NativeRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let v = VERSION_NATIVE;
        match self {
            Self::NoPolicies => write!(
                f,
                "a v{v} checkpoint declares config.{POLICIES} (an object)"
            ),
            Self::MissingPolicy(k) => {
                write!(
                    f,
                    "config.{POLICIES} lacks {k:?} (an object, or null: nothing defaults)"
                )
            }
            Self::PolicyType(k) => write!(f, "config.{POLICIES}.{k} is not an object or null"),
            Self::UnknownPolicy(k) => write!(f, "config.{POLICIES}.{k} is not a policy group"),
            Self::Provenance => write!(f, "provenance is not an object"),
            Self::Base(k) => write!(f, "provenance.{k}: a v{v} checkpoint has no base"),
            Self::NoHashes => write!(f, "provenance.{HASHES} is required in a v{v} checkpoint"),
            Self::Hash(k) => {
                write!(
                    f,
                    "provenance.{HASHES}.{k} is not a sha256 (64 lower-case hex digits)"
                )
            }
            Self::ConfigHash { recorded, computed } => write!(
                f,
                "provenance.{HASHES}.{HASH_CONFIG} {recorded} is not the config's hash ({computed})"
            ),
            Self::HashesGiven => {
                write!(f, "provenance.{HASHES} is written by the writer, not given")
            }
            Self::LegacyKey(k) => {
                write!(
                    f,
                    "config.{k} is a legacy key, refused in a v{v} checkpoint"
                )
            }
            Self::UnwiredRead(k) => write!(
                f,
                "section {k} is a read, and no read consumes the declared policy groups yet: format 3 holds \
                 language-only models until the read is wired"
            ),
            Self::Excluded(k) => write!(
                f,
                "config.{k} is an excluded mechanism, refused in a v{v} checkpoint"
            ),
            Self::UnadmittedFeature(k) => write!(
                f,
                "config.requires names {k:?}: no stage behind a feature is admitted to a v{v} checkpoint yet"
            ),
            Self::UnknownKey(k) => write!(f, "config.{k} is not admitted to a v{v} checkpoint"),
            Self::UnreadPolicy(k) => write!(
                f,
                "config.{POLICIES}.{k} is declared, and no read consumes it: null until its read is wired"
            ),
            Self::Unadmitted(what) => write!(f, "{what} is not admitted to a v{v} checkpoint"),
            Self::FittedUnder {
                section,
                recorded: Some(r),
                runs,
            } => write!(f, "config.{section} was fitted under {r}; this engine runs {runs} only"),
            Self::FittedUnder { section, runs, .. } => write!(
                f,
                "config.{section} does not record the semantics it was fitted under (it predates {runs}); this engine runs {runs} only"
            ),
            Self::UndeclaredKey(k) => write!(
                f,
                "config.{k} is required in a v{v} checkpoint (an older format let it default)"
            ),
        }
    }
}

/// The refusal `r` as this crate's error.
pub fn refuse<T>(r: NativeRefusal) -> Result<T> {
    Err(Error::Native(r))
}

fn is_sha256(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// The sha256 of a config, canonically serialised.
pub fn config_hash(config: &Value) -> Result<String> {
    Ok(sha256_hex(canonical(config)?.as_bytes()))
}

/// [`check`] of a manifest's entries, which may be absent: an absent config has no policy block, an absent
/// provenance is not an object (each refused as such).
pub fn check_manifest(config: Option<&Value>, provenance: Option<&Value>) -> Result<()> {
    match (config, provenance) {
        (None, _) => refuse(NativeRefusal::NoPolicies),
        (_, None) => refuse(NativeRefusal::Provenance),
        (Some(c), Some(p)) => check(c, p),
    }
}

/// Checks a version 3 manifest's config and provenance (see the module documentation).
pub fn check(config: &Value, provenance: &Value) -> Result<()> {
    use NativeRefusal as R;
    let Some(policies) = config.get(POLICIES).and_then(Value::as_object) else {
        return refuse(R::NoPolicies);
    };
    for k in POLICY_KEYS {
        match policies.get(*k) {
            None => return refuse(R::MissingPolicy(k)),
            Some(Value::Object(_) | Value::Null) => {}
            Some(_) => return refuse(R::PolicyType(k)),
        }
    }
    if let Some(k) = policies.keys().find(|k| !POLICY_KEYS.contains(&k.as_str())) {
        return refuse(R::UnknownPolicy(k.clone()));
    }
    let Some(p) = provenance.as_object() else {
        return refuse(R::Provenance);
    };
    if let Some(k) = BASE_KEYS.iter().find(|k| p.contains_key(**k)) {
        return refuse(R::Base(k));
    }
    let Some(h) = p.get(HASHES).and_then(Value::as_object) else {
        return refuse(R::NoHashes);
    };
    for k in [HASH_ENGINE, HASH_CONFIG, HASH_POPULATION] {
        if !h.get(k).and_then(Value::as_str).is_some_and(is_sha256) {
            return refuse(R::Hash(k));
        }
    }
    let computed = config_hash(config)?;
    let recorded = h
        .get(HASH_CONFIG)
        .and_then(Value::as_str)
        .unwrap_or_default();
    if recorded != computed {
        return refuse(R::ConfigHash {
            recorded: recorded.into(),
            computed,
        });
    }
    Ok(())
}

/// `provenance` with the identity hashes recorded and the manifest checked: what both [`write_native`] and
/// [`unwritten_native`] record.
fn hashed(config: &Value, provenance: Map<String, Value>, hashes: &NativeHashes) -> Result<Value> {
    let mut provenance = provenance;
    if provenance.contains_key(HASHES) {
        return refuse(NativeRefusal::HashesGiven);
    }
    let mut h = Map::new();
    h.insert(HASH_ENGINE.into(), hashes.engine.clone().into());
    h.insert(HASH_CONFIG.into(), config_hash(config)?.into());
    h.insert(HASH_POPULATION.into(), hashes.population.clone().into());
    provenance.insert(HASHES.into(), Value::Object(h));
    let provenance = Value::Object(provenance);
    check(config, &provenance)?;
    Ok(provenance)
}

/// Write a native (version 3) checkpoint from its parts: the arrays, the vocabulary, the config (with its policy
/// block), data, provenance and the caller's [`NativeHashes`]. The config hash is computed and recorded with them in
/// `provenance.hashes`. Refuses what [`check`] refuses, and everything [`crate::write_typed`] refuses (an existing
/// `out` among them: checkpoints are immutable). Returns the checkpoint id.
#[allow(clippy::too_many_arguments)]
pub fn write_native(
    out: impl AsRef<Path>,
    arrays: &BTreeMap<String, Array>,
    ints: &BTreeMap<String, IntArray>,
    vocab: &[String],
    config: Value,
    data: Value,
    provenance: Map<String, Value>,
    hashes: &NativeHashes,
    created: &str,
) -> Result<String> {
    let provenance = hashed(&config, provenance, hashes)?;
    write_versioned(
        out,
        arrays,
        ints,
        vocab,
        config,
        data,
        provenance,
        created,
        VERSION_NATIVE,
    )
}

/// The checkpoint [`write_native`] would write from the same parts with the same `created`, assembled by the same
/// code and not written: the same manifest and the same checkpoint id, with an empty `path`. Refuses what
/// [`write_native`] refuses of the parts.
#[allow(clippy::too_many_arguments)]
pub fn unwritten_native(
    arrays: BTreeMap<String, Array>,
    ints: BTreeMap<String, IntArray>,
    vocab: Vec<String>,
    config: Value,
    data: Value,
    provenance: Map<String, Value>,
    hashes: &NativeHashes,
    created: &str,
) -> Result<Checkpoint> {
    let provenance = hashed(&config, provenance, hashes)?;
    unwritten(
        arrays,
        ints,
        vocab,
        config,
        data,
        provenance,
        created,
        VERSION_NATIVE,
    )
}
