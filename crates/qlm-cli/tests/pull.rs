//! `qlm pull` against a local registry and file:// archives: a verified checkpoint is placed at
//! the directory; a wrong archive hash, a wrong checkpoint id, an unpublished entry or an unknown
//! name are refused and leave nothing behind; pulling again over the same checkpoint succeeds.
use qlm_format::{sha256_hex, write, Array};
use serde_json::json;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("qlm-pull-test-{tag}-{}", std::process::id()));
    chmod_rw(&d);
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn chmod_rw(p: &Path) {
    if let Ok(rd) = fs::read_dir(p) {
        for e in rd.flatten() {
            let e = e.path();
            if e.is_dir() {
                chmod_rw(&e);
            }
            let mut perm = fs::metadata(&e).unwrap().permissions();
            #[allow(clippy::permissions_set_readonly_false)]
            perm.set_readonly(false);
            fs::set_permissions(&e, perm).unwrap();
        }
    }
}

/// A small checkpoint `name` under `d`, archived as `name.tar.gz`; returns (archive, id).
fn archive(d: &Path, name: &str) -> (PathBuf, String) {
    let mut arrays = BTreeMap::new();
    arrays.insert("w".to_string(), Array::new(vec![2], vec![1.0, -2.0]));
    let id = write(
        d.join(name),
        &arrays,
        &["a".to_string()],
        json!({"d": 1}),
        json!({"train": "x"}),
        json!({"producer": "test"}),
        "now",
    )
    .unwrap();
    let tgz = d.join(format!("{name}.tar.gz"));
    let st = Command::new("tar")
        .arg("-czf")
        .arg(&tgz)
        .arg("-C")
        .arg(d)
        .arg(name)
        .status()
        .unwrap();
    assert!(st.success());
    (tgz, id)
}

fn registry(d: &Path, entries: serde_json::Value) -> PathBuf {
    let p = d.join("checkpoints.json");
    fs::write(
        &p,
        serde_json::to_vec(&json!({"version": 1, "checkpoints": entries})).unwrap(),
    )
    .unwrap();
    p
}

fn entry(tgz: &Path, sha: &str, id: &str) -> serde_json::Value {
    json!({"url": format!("file://{}", tgz.display()), "sha256": sha, "checkpoint_id": id,
           "licence": "test licence", "attribution": "test attribution"})
}

fn qlm(args: &[&str]) -> (bool, String, String) {
    let o = Command::new(env!("CARGO_BIN_EXE_qlm"))
        .args(args)
        .output()
        .unwrap();
    (
        o.status.success(),
        String::from_utf8_lossy(&o.stdout).into(),
        String::from_utf8_lossy(&o.stderr).into(),
    )
}

#[test]
fn a_pull_verifies_and_places_the_checkpoint() {
    let d = scratch("ok");
    let (tgz, id) = archive(&d, "ck");
    let sha = sha256_hex(&fs::read(&tgz).unwrap());
    let reg = registry(&d, json!({"toy": entry(&tgz, &sha, &id)}));
    let out = d.join("pulled").join("toy");
    let (ok, stdout, stderr) = qlm(&[
        "pull",
        "toy",
        "--dir",
        out.to_str().unwrap(),
        "--registry",
        reg.to_str().unwrap(),
    ]);
    assert!(ok, "{stderr}");
    assert!(
        stdout.contains(&id) && stdout.contains("test attribution"),
        "{stdout}"
    );
    assert_eq!(qlm_format::Checkpoint::open(&out).unwrap().id, id);
    // pulling again over the same verified checkpoint succeeds
    let (ok, _, stderr) = qlm(&[
        "pull",
        "toy",
        "--dir",
        out.to_str().unwrap(),
        "--registry",
        reg.to_str().unwrap(),
    ]);
    assert!(ok, "{stderr}");
    chmod_rw(&d);
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn bad_pulls_are_refused_and_leave_nothing() {
    let d = scratch("bad");
    let (tgz, id) = archive(&d, "ck");
    let sha = sha256_hex(&fs::read(&tgz).unwrap());
    let reg = registry(
        &d,
        json!({
            "badhash": entry(&tgz, &"0".repeat(64), &id),
            "badid": entry(&tgz, &sha, &"f".repeat(64)),
            "unpublished": {"checkpoint_id": id},
        }),
    );
    for (name, want) in [
        ("badhash", "sha256"),
        ("badid", "id"),
        ("unpublished", "not published"),
        ("nosuch", "no checkpoint"),
    ] {
        let out = d.join("out").join(name);
        let (ok, _, stderr) = qlm(&[
            "pull",
            name,
            "--dir",
            out.to_str().unwrap(),
            "--registry",
            reg.to_str().unwrap(),
        ]);
        assert!(!ok, "{name} was accepted");
        assert!(stderr.contains(want), "{name}: {stderr}");
        assert!(!out.exists(), "{name} left {}", out.display());
    }
    // an existing directory holding another checkpoint is refused
    let (tgz2, _) = archive(&d, "other");
    let _ = tgz2;
    let (ok, _, stderr) = qlm(&[
        "pull",
        "badid",
        "--dir",
        d.join("other").to_str().unwrap(),
        "--registry",
        reg.to_str().unwrap(),
    ]);
    assert!(!ok && stderr.contains("exists"), "{stderr}");
    chmod_rw(&d);
    let _ = fs::remove_dir_all(&d);
}

/// One ustar member: (path, type flag, link target, contents).
#[cfg(unix)]
type Member<'a> = (&'a str, u8, &'a str, &'a [u8]);

#[cfg(unix)]
fn ustar_member(out: &mut Vec<u8>, name: &str, kind: u8, link: &str, data: &[u8]) {
    let mut h = [0u8; 512];
    let put = |h: &mut [u8; 512], at: usize, s: &[u8]| h[at..at + s.len()].copy_from_slice(s);
    put(&mut h, 0, name.as_bytes());
    put(&mut h, 100, b"0000644\0");
    put(&mut h, 108, b"0000000\0");
    put(&mut h, 116, b"0000000\0");
    put(&mut h, 124, format!("{:011o}\0", data.len()).as_bytes());
    put(&mut h, 136, b"00000000000\0");
    h[156] = kind;
    put(&mut h, 157, link.as_bytes());
    put(&mut h, 257, b"ustar\x0000");
    put(&mut h, 148, b"        ");
    let sum: u32 = h.iter().map(|&b| b as u32).sum();
    put(&mut h, 148, format!("{sum:06o}\0 ").as_bytes());
    out.extend_from_slice(&h);
    out.extend_from_slice(data);
    out.resize(out.len().div_ceil(512) * 512, 0);
}

/// A gzipped tar of the members, written to `path`.
#[cfg(unix)]
fn evil_archive(path: &Path, members: &[Member]) {
    let mut tar = Vec::new();
    for (name, kind, link, data) in members {
        ustar_member(&mut tar, name, *kind, link, data);
    }
    tar.resize(tar.len() + 1024, 0);
    let raw = path.with_extension("raw");
    fs::write(&raw, tar).unwrap();
    let gz = Command::new("gzip").arg("-c").arg(&raw).output().unwrap();
    assert!(gz.status.success());
    fs::write(path, gz.stdout).unwrap();
}

#[cfg(unix)]
#[test]
fn unsafe_archives_are_refused_before_anything_escapes() {
    let d = scratch("evil");
    let victim = d.join("victim");
    let cases: Vec<(&str, Vec<Member>)> = vec![
        ("dotdot", vec![("ck/../../victim", b'0', "", b"x")]),
        (
            "absolute",
            vec![("/tmp/qlm-pull-absolute-victim", b'0', "", b"x")],
        ),
        ("symlink", vec![("ck/link", b'2', "/etc", b"")]),
        ("hardlink", vec![("ck/link", b'1', "/etc/hosts", b"")]),
        ("device", vec![("ck/fifo", b'6', "", b"")]),
    ];
    for (tag, members) in &cases {
        let tgz = d.join(format!("{tag}.tar.gz"));
        evil_archive(&tgz, members);
        let sha = sha256_hex(&fs::read(&tgz).unwrap());
        let reg = registry(&d, json!({"toy": entry(&tgz, &sha, &"0".repeat(64))}));
        let out = d.join("out").join(tag);
        let (ok, _, stderr) = qlm(&[
            "pull",
            "toy",
            "--dir",
            out.to_str().unwrap(),
            "--registry",
            reg.to_str().unwrap(),
        ]);
        assert!(!ok, "{tag} was accepted");
        assert!(stderr.contains("unsafe archive"), "{tag}: {stderr}");
        assert!(!out.exists() && !victim.exists(), "{tag} left files");
    }
    assert!(!Path::new("/tmp/qlm-pull-absolute-victim").exists());
    chmod_rw(&d);
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn only_https_or_file_urls_are_fetched() {
    let d = scratch("http");
    let reg = registry(
        &d,
        json!({"toy": {"url": "http://example.invalid/x.tar.gz", "sha256": "0".repeat(64),
                        "checkpoint_id": "0".repeat(64), "licence": "l", "attribution": "a"}}),
    );
    let out = d.join("out");
    let (ok, _, stderr) = qlm(&[
        "pull",
        "toy",
        "--dir",
        out.to_str().unwrap(),
        "--registry",
        reg.to_str().unwrap(),
    ]);
    assert!(!ok && stderr.contains("only https"), "{stderr}");
    assert!(!out.exists());
    let _ = fs::remove_dir_all(&d);
}
