//! Format version 3, the native checkpoint (`qlm_format::native`):
//! - `write_native` writes version 3 from parts alone, with no base, and it opens with identical arrays, its policy
//!   block and its three identity hashes (the config hash computed by the writer and equal to the config's);
//! - refusals at write: a policy group missing, a wrong type, an unknown group, no policy block, a base named in
//!   provenance, hashes given by the caller, a malformed engine or population hash, and an existing output;
//! - refusals at open: a version 3 manifest edited to drop a policy group, to name a base or to carry a stale config
//!   hash (each re-identified, so only that rule can refuse it), and an array without a dtype.

mod common;
use common::{hashes, ENGINE, POPULATION};
use qlm_format::native::{
    config_hash, BASE_KEYS, HASHES, HASH_CONFIG, HASH_ENGINE, HASH_POPULATION, POLICIES,
    POLICY_KEYS,
};
use qlm_format::{
    canonical, sha256_hex, write_native, Array, Checkpoint, Error, IntArray, IntData, NativeHashes,
    NativeRefusal, VERSION_NATIVE,
};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

const CREATED: &str = "2026-12-19T00:00:00Z";

struct Tmp(PathBuf);
impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = make_writable(&self.0);
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn make_writable(p: &Path) -> std::io::Result<()> {
    for e in fs::read_dir(p)?.flatten() {
        let q = e.path();
        if q.is_dir() {
            make_writable(&q)?;
        }
        let mut perm = fs::metadata(&q)?.permissions();
        #[allow(clippy::permissions_set_readonly_false)]
        perm.set_readonly(false);
        fs::set_permissions(&q, perm)?;
    }
    Ok(())
}

fn tmp(tag: &str) -> Tmp {
    let d = std::env::temp_dir().join(format!("qlm-native-{tag}-{}", std::process::id()));
    let _ = make_writable(&d);
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    Tmp(d)
}

fn policies() -> Value {
    let mut p = Map::new();
    for k in POLICY_KEYS {
        p.insert((*k).into(), Value::Null);
    }
    p.insert("search".into(), json!({"beam": 4, "depth": 3}));
    Value::Object(p)
}

fn config_with(policies: Value) -> Value {
    json!({"dims": 4, POLICIES: policies})
}

fn parts() -> (
    BTreeMap<String, Array>,
    BTreeMap<String, IntArray>,
    Vec<String>,
) {
    let mut a = BTreeMap::new();
    a.insert(
        "embed".to_string(),
        Array::new(vec![2, 2], vec![0.5, -1.0, 2.0, 0.25]),
    );
    let mut i = BTreeMap::new();
    i.insert(
        "ids".to_string(),
        IntArray {
            shape: vec![3],
            data: IntData::U4(vec![1, 2, 3]),
        },
    );
    (a, i, vec!["a".into(), "b".into()])
}

fn provenance() -> Map<String, Value> {
    let mut p = Map::new();
    p.insert("sections".into(), json!({"embed": "fit::embed ppmi+svd"}));
    p
}

fn native_at(out: &Path, config: Value, prov: Map<String, Value>) -> qlm_format::Result<String> {
    let (a, i, v) = parts();
    write_native(out, &a, &i, &v, config, json!({}), prov, &hashes(), CREATED)
}

#[test]
fn writes_version_3_from_parts_and_opens() {
    let t = tmp("ok");
    let out = t.0.join("n0");
    let config = config_with(policies());
    let id = native_at(&out, config.clone(), provenance()).unwrap();
    let c = Checkpoint::open(&out).unwrap();
    assert_eq!(c.id, id);
    assert_eq!(c.manifest["format_version"], VERSION_NATIVE);
    assert_eq!(c.array("embed").unwrap().data, vec![0.5, -1.0, 2.0, 0.25]);
    assert_eq!(c.int_array("ids").unwrap().data, IntData::U4(vec![1, 2, 3]));
    assert_eq!(c.config(POLICIES), config.get(POLICIES));
    let h = &c.provenance()[HASHES];
    assert_eq!(h[HASH_ENGINE], ENGINE);
    assert_eq!(h[HASH_POPULATION], POPULATION);
    assert_eq!(h[HASH_CONFIG], config_hash(&config).unwrap());
    assert_eq!(
        config_hash(&config).unwrap(),
        sha256_hex(canonical(&config).unwrap().as_bytes())
    );
    // no base anywhere
    for k in BASE_KEYS {
        assert!(c.provenance().get(*k).is_none());
    }
}

fn refused(r: qlm_format::Result<String>, want: NativeRefusal) {
    match r {
        Err(Error::Native(got)) => assert_eq!(got, want),
        other => panic!("{other:?}: wanted the refusal {want:?}"),
    }
}

/// A refusal of the parts themselves: its message.
fn refused_as_format(r: qlm_format::Result<String>, says: &str) {
    match r {
        Err(Error::Format(m)) => assert!(m.contains(says), "{m} does not say {says:?}"),
        other => panic!("{other:?}: wanted a format refusal saying {says:?}"),
    }
}

#[test]
fn write_refuses_incomplete_or_inherited_declarations() {
    let t = tmp("refuse");
    let out = t.0.join("n0");
    let mut p = policies();
    p.as_object_mut().unwrap().remove("wake");
    refused(
        native_at(&out, config_with(p), provenance()),
        NativeRefusal::MissingPolicy("wake"),
    );
    let mut p = policies();
    p["retention"] = json!(7);
    refused(
        native_at(&out, config_with(p), provenance()),
        NativeRefusal::PolicyType("retention"),
    );
    let mut p = policies();
    p["shortcut"] = json!({});
    refused(
        native_at(&out, config_with(p), provenance()),
        NativeRefusal::UnknownPolicy("shortcut".into()),
    );
    refused(
        native_at(&out, json!({"dims": 4}), provenance()),
        NativeRefusal::NoPolicies,
    );
    for k in BASE_KEYS {
        let mut prov = provenance();
        prov.insert((*k).into(), json!("b2y-mv16"));
        refused(
            native_at(&out, config_with(policies()), prov),
            NativeRefusal::Base(k),
        );
    }
    let mut prov = provenance();
    prov.insert(HASHES.into(), json!({}));
    refused(
        native_at(&out, config_with(policies()), prov),
        NativeRefusal::HashesGiven,
    );
    let (a, i, v) = parts();
    for (bad, which) in [
        (
            NativeHashes {
                engine: "abc".into(),
                population: POPULATION.into(),
            },
            HASH_ENGINE,
        ),
        (
            NativeHashes {
                engine: ENGINE.to_uppercase(),
                population: POPULATION.into(),
            },
            HASH_ENGINE,
        ),
        (
            NativeHashes {
                engine: ENGINE.into(),
                population: String::new(),
            },
            HASH_POPULATION,
        ),
    ] {
        refused(
            write_native(
                &out,
                &a,
                &i,
                &v,
                config_with(policies()),
                json!({}),
                provenance(),
                &bad,
                CREATED,
            ),
            NativeRefusal::Hash(which),
        );
    }
    // nothing was written by any refusal
    assert!(!out.exists());
    // and a written checkpoint is immutable
    native_at(&out, config_with(policies()), provenance()).unwrap();
    refused_as_format(
        native_at(&out, config_with(policies()), provenance()),
        "immutable",
    );
}

/// Rewrites a written checkpoint's manifest with `edit`, re-identified so that only the version 3 rules can refuse it.
fn tamper(dir: &Path, edit: impl Fn(&mut Map<String, Value>)) {
    make_writable(dir).unwrap();
    let mp = dir.join("manifest.json");
    let mut m: Map<String, Value> = serde_json::from_slice(&fs::read(&mp).unwrap()).unwrap();
    edit(&mut m);
    let mut body = m.clone();
    body.remove("checkpoint_id");
    body.remove("created");
    let id = sha256_hex(canonical(&Value::Object(body)).unwrap().as_bytes());
    m.insert("checkpoint_id".into(), id.into());
    fs::write(
        &mp,
        serde_json::to_string_pretty(&Value::Object(m)).unwrap(),
    )
    .unwrap();
}

#[test]
fn open_refuses_a_tampered_version_3() {
    enum Want {
        Native(NativeRefusal),
        Format(&'static str),
    }
    let stale = config_hash(&config_with(policies())).unwrap();
    let mut edited = config_with(policies());
    edited["dims"] = json!(5);
    let edited = config_hash(&edited).unwrap();
    let cases: Vec<(&str, Box<dyn Fn(&mut Map<String, Value>)>, Want)> = vec![
        (
            "policy",
            Box::new(|m| {
                m["config"][POLICIES]
                    .as_object_mut()
                    .unwrap()
                    .remove("commit");
            }),
            Want::Native(NativeRefusal::MissingPolicy("commit")),
        ),
        (
            "base",
            Box::new(|m| {
                m["provenance"]["sections_base"] = json!("b2y");
            }),
            Want::Native(NativeRefusal::Base("sections_base")),
        ),
        (
            "stale",
            Box::new(|m| {
                m["config"]["dims"] = json!(5);
            }),
            Want::Native(NativeRefusal::ConfigHash {
                recorded: stale.clone(),
                computed: edited.clone(),
            }),
        ),
        (
            "dtype",
            Box::new(|m| {
                m["arrays"]["ids"].as_object_mut().unwrap().remove("dtype");
            }),
            Want::Format("gives no dtype"),
        ),
    ];
    for (tag, edit, want) in cases {
        let t = tmp(&format!("tamper-{tag}"));
        let out = t.0.join("n0");
        native_at(&out, config_with(policies()), provenance()).unwrap();
        Checkpoint::open(&out).unwrap();
        tamper(&out, edit);
        match (Checkpoint::open(&out), want) {
            (Err(Error::Native(got)), Want::Native(w)) => assert_eq!(got, w, "{tag}"),
            (Err(Error::Format(m)), Want::Format(w)) => assert!(m.contains(w), "{tag}: {m}"),
            (r, _) => panic!("{tag}: {:?}", r.map(|c| c.id)),
        }
    }
}
