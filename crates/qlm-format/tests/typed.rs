//! Integer arrays and format version 2:
//! - `.npy` bytes of every integer dtype equal numpy's `np.save` (sha256 of numpy's output
//!   pinned), and parse back;
//! - `write` (float64 only) still writes version 1, with the same checkpoint id as before
//!   (pinned; computed independently with Python's json.dumps and hashlib);
//! - `write_typed` with integer arrays writes version 2, which opens with identical arrays;
//! - refusals: an integer dtype in a version 1 manifest, a version 2 array without a dtype, a
//!   manifest dtype that differs from the file's, a name given twice.

use qlm_format::{
    npy_bytes_int, npy_parse, npy_parse_any, sha256_hex, write, write_typed, Array, Checkpoint,
    IntArray, IntData, NpyArray,
};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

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
    let d = std::env::temp_dir().join(format!("qlm-typed-{tag}-{}", std::process::id()));
    let _ = make_writable(&d);
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    Tmp(d)
}

#[test]
fn integer_npy_bytes_equal_numpys() {
    let cases = [
        (
            IntArray::vector(IntData::U1(vec![0, 1, 255])),
            "076d754b42a42748d0e10479dcde9caf47bc796d9bc8da7811776e4073ebc1e1",
        ),
        (
            IntArray::vector(IntData::U2(vec![0, 65535, 7])),
            "cd1e7f10f218186a9fa06859c5aea8ccb13eaa9b69b39be1096266fc30bc3f1c",
        ),
        (
            IntArray::vector(IntData::U4(vec![0, u32::MAX, 12])),
            "6c32e2909cc8baa03a2444c9d6ceb46141d190d06a17bee13f85938faa2faadb",
        ),
        (
            IntArray::vector(IntData::U8(vec![0, u64::MAX, (1 << 56) + 3])),
            "638a5251d1d61e3008363dcc3c9fca63624da69f15789ee4593617ab364d3db9",
        ),
        (
            IntArray::vector(IntData::I8(vec![-1, i64::MAX, i64::MIN])),
            "a6ed1ded0efb13622f2645b060cdb3e67c8ae7377373946a84593482af952650",
        ),
        (
            IntArray::new(vec![2, 3], IntData::U4((0..6).collect())),
            "2219729ba4e1bcecaa823225e585caa4f9d5fc29956b5c65eca2a7c04b188341",
        ),
        (
            IntArray::new(vec![0, 2], IntData::I8(vec![])),
            "55737cf1229ed3c3f82eb23b50874fb56749277d1c3a190bccfa1f3a991a57de",
        ),
    ];
    for (a, want) in cases {
        let b = npy_bytes_int(&a);
        assert_eq!(sha256_hex(&b), want, "{}", a.data.descr());
        assert_eq!(npy_parse_any(&b).unwrap(), NpyArray::Int(a.clone()));
        let e = npy_parse(&b).expect_err("float64 only");
        assert!(e.to_string().contains("only '<f8'"), "{e}");
    }
}

fn floats() -> BTreeMap<String, Array> {
    BTreeMap::from([(
        "w".to_string(),
        Array::new(vec![2, 2], vec![1.0, -2.0, 3.5, 0.0]),
    )])
}

fn vocab() -> Vec<String> {
    vec!["a".into(), "b".into()]
}

#[test]
fn float_only_checkpoints_are_version_1_with_the_same_id() {
    let t = tmp("v1");
    let out = t.0.join("ck");
    let prov = json!({"engine_revision": "fixed"});
    let id = write(
        &out,
        &floats(),
        &vocab(),
        json!({"d": 2}),
        json!({}),
        prov.clone(),
        "now",
    )
    .unwrap();
    // json.dumps(body, sort_keys=True, separators=(",", ":")) hashed with hashlib, from the
    // same files: the id write() gave before format version 2 existed
    assert_eq!(
        id,
        "b0c99b9b67dfa9d3c26c397077c11517e6b294178a8f7b38544e736f4411b72d"
    );
    let ck = Checkpoint::open(&out).unwrap();
    assert_eq!(ck.format_version(), 1);
    assert!(ck.ints.is_empty());
    let out2 = t.0.join("ck2");
    let id2 = write_typed(
        &out2,
        &floats(),
        &BTreeMap::new(),
        &vocab(),
        json!({"d": 2}),
        json!({}),
        prov,
        "later",
    )
    .unwrap();
    assert_eq!(id2, id, "write_typed without integers is write");
}

fn ints() -> BTreeMap<String, IntArray> {
    BTreeMap::from([
        (
            "keys".to_string(),
            IntArray::vector(IntData::U8(vec![3, 1 << 40, u64::MAX])),
        ),
        (
            "mask".to_string(),
            IntArray::vector(IntData::U1(vec![1, 0])),
        ),
        (
            "rows".to_string(),
            IntArray::new(vec![2, 2], IntData::I8(vec![-1, 4, 5, -1])),
        ),
    ])
}

fn typed(t: &Tmp, name: &str) -> (PathBuf, String) {
    let out = t.0.join(name);
    let id = write_typed(
        &out,
        &floats(),
        &ints(),
        &vocab(),
        json!({"d": 2}),
        json!({}),
        json!({}),
        "now",
    )
    .unwrap();
    (out, id)
}

#[test]
fn integer_arrays_make_version_2_and_round_trip() {
    let t = tmp("v2");
    let (out, id) = typed(&t, "ck");
    let ck = Checkpoint::open(&out).unwrap();
    assert_eq!(ck.id, id);
    assert_eq!(ck.format_version(), 2);
    assert_eq!(ck.ints, ints());
    assert_eq!(ck.arrays, floats());
    assert_eq!(ck.manifest["arrays"]["keys"]["dtype"], "<u8");
    assert_eq!(ck.manifest["arrays"]["mask"]["dtype"], "|u1");
    assert!(ck.int_array("nope").is_err());
    // the same content gives the same id
    let (_, id2) = typed(&t, "ck2");
    assert_eq!(id2, id);
    // a name given twice
    let mut both = ints();
    both.insert("w".into(), IntArray::vector(IntData::U1(vec![0, 0, 0, 0])));
    let e = write_typed(
        t.0.join("ck3"),
        &floats(),
        &both,
        &vocab(),
        json!({}),
        json!({}),
        json!({}),
        "now",
    )
    .unwrap_err();
    assert!(e.to_string().contains("both"), "{e}");
}

/// Rewrite a manifest and its id (as a writer that made the change would).
fn edit(ck: &Path, f: impl FnOnce(&mut serde_json::Map<String, Value>)) {
    make_writable(ck).unwrap();
    let mp = ck.join("manifest.json");
    let mut m: Value = serde_json::from_slice(&fs::read(&mp).unwrap()).unwrap();
    let o = m.as_object_mut().unwrap();
    f(o);
    let mut body = o.clone();
    body.remove("checkpoint_id");
    body.remove("created");
    let id = sha256_hex(
        qlm_format::canonical(&Value::Object(body))
            .unwrap()
            .as_bytes(),
    );
    o.insert("checkpoint_id".into(), id.into());
    fs::write(&mp, serde_json::to_string_pretty(&m).unwrap()).unwrap();
}

fn refused(ck: &Path, want: &str) {
    let e = Checkpoint::open(ck).expect_err(want);
    assert!(e.to_string().contains(want), "{want}: {e}");
}

#[test]
fn version_and_dtype_refusals() {
    let t = tmp("refuse");
    let (a, _) = typed(&t, "a");
    edit(&a, |m| {
        m.insert("format_version".into(), 1.into());
    });
    refused(&a, "only \"<f8\" in a v1 checkpoint");
    let (b, _) = typed(&t, "b");
    edit(&b, |m| {
        m["arrays"]["keys"].as_object_mut().unwrap().remove("dtype");
    });
    refused(&b, "gives every array's dtype");
    let (c, _) = typed(&t, "c");
    edit(&c, |m| {
        m["arrays"]["keys"]["dtype"] = "<i8".into();
    });
    refused(&c, "differs from the manifest's <i8");
    let (d, _) = typed(&t, "d");
    edit(&d, |m| {
        m["arrays"]["keys"]["dtype"] = "<f4".into();
    });
    refused(&d, "is not supported");
}
