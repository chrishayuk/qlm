//! `qlm pull NAME [--dir DIR] [--registry URL-OR-FILE]`: download a published checkpoint and
//! verify it before it is used.
//!
//! The registry (`checkpoints.json` at the repository root, fetched from `main` unless
//! `--registry` names another URL or a local file) lists each published checkpoint: the archive's
//! URL and sha256, the checkpoint id, its licence and attribution. A pull
//! 1. downloads the archive (`curl`, present on macOS, Linux and Windows 10+),
//! 2. checks the archive's sha256 against the registry,
//! 3. unpacks it (`tar`) into DIR (default `./NAME`, so `qlm block predict NAME ...` works next),
//! 4. opens the checkpoint, which verifies every file's sha256 and the manifest id
//!    ([`qlm_format::Checkpoint::open`]), and checks the id against the registry.
//!
//! Nothing is left at DIR unless every check passes. An entry without a URL is not published yet.

use qlm_format::{sha256_hex, Checkpoint};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Command;

pub const REGISTRY: &str = "https://raw.githubusercontent.com/chrishayuk/qlm/main/checkpoints.json";

/// One registry entry.
#[derive(Debug)]
pub struct Entry {
    pub url: String,
    pub sha256: String,
    pub checkpoint_id: String,
    pub licence: String,
    pub attribution: String,
}

fn fetch(url: &str, out: &Path) -> Result<(), String> {
    let st = Command::new("curl")
        .args(["-fsSL", "--retry", "2", "-o"])
        .arg(out)
        .arg(url)
        .status()
        .map_err(|e| format!("could not run curl: {e}"))?;
    if st.success() {
        Ok(())
    } else {
        Err(format!("download failed ({st}): {url}"))
    }
}

/// The registry's text: a local file, or a URL fetched with curl.
fn registry_text(src: &str, tmp: &Path) -> Result<String, String> {
    if Path::new(src).is_file() {
        return std::fs::read_to_string(src).map_err(|e| format!("{src}: {e}"));
    }
    let p = tmp.join("checkpoints.json");
    fetch(src, &p)?;
    std::fs::read_to_string(&p).map_err(|e| e.to_string())
}

/// The registry entry for `name`.
pub fn entry(registry: &str, name: &str) -> Result<Entry, String> {
    let v: Value =
        serde_json::from_str(registry).map_err(|e| format!("the registry is not JSON: {e}"))?;
    if v["version"] != 1 {
        return Err("the registry's version must be 1".into());
    }
    let cps = v["checkpoints"]
        .as_object()
        .ok_or("the registry has no checkpoints")?;
    let e = cps.get(name).ok_or_else(|| {
        let names: Vec<&str> = cps.keys().map(String::as_str).collect();
        format!("no checkpoint {name:?} (published: {})", names.join(", "))
    })?;
    let s = |k: &str| e[k].as_str().map(str::to_string);
    let url = s("url").ok_or_else(|| format!("{name} is not published yet"))?;
    let need = |k: &str| s(k).ok_or_else(|| format!("registry entry {name} lacks {k}"));
    Ok(Entry {
        url,
        sha256: need("sha256")?,
        checkpoint_id: need("checkpoint_id")?,
        licence: need("licence")?,
        attribution: need("attribution")?,
    })
}

/// Download, verify and unpack checkpoint `name` into `dir`; returns the checkpoint's path.
pub fn pull(name: &str, dir: &Path, registry: &str) -> Result<(PathBuf, Entry), String> {
    if dir.exists() {
        // already pulled: accept it only if it is the registry's checkpoint, verified
        let tmp = tempdir()?;
        let e = entry(&registry_text(registry, &tmp)?, name)?;
        cleanup(&tmp);
        let ck = Checkpoint::open(dir).map_err(|err| {
            format!(
                "{} exists and is not a valid checkpoint: {err}",
                dir.display()
            )
        })?;
        if ck.id != e.checkpoint_id {
            return Err(format!(
                "{} exists and holds checkpoint {}, not {name}'s {}",
                dir.display(),
                ck.id,
                e.checkpoint_id
            ));
        }
        return Ok((dir.to_path_buf(), e));
    }
    let tmp = tempdir()?;
    let res = pull_into(name, dir, registry, &tmp);
    cleanup(&tmp);
    res
}

fn pull_into(
    name: &str,
    dir: &Path,
    registry: &str,
    tmp: &Path,
) -> Result<(PathBuf, Entry), String> {
    let e = entry(&registry_text(registry, tmp)?, name)?;
    let archive = tmp.join("checkpoint.tar.gz");
    fetch(&e.url, &archive)?;
    let bytes = std::fs::read(&archive).map_err(|err| err.to_string())?;
    let got = sha256_hex(&bytes);
    if got != e.sha256 {
        return Err(format!(
            "the archive's sha256 is {got}, not the registry's {}",
            e.sha256
        ));
    }
    let unpacked = tmp.join("unpacked");
    std::fs::create_dir_all(&unpacked).map_err(|err| err.to_string())?;
    let st = Command::new("tar")
        .arg("-xzf")
        .arg(&archive)
        .arg("-C")
        .arg(&unpacked)
        .status()
        .map_err(|err| format!("could not run tar: {err}"))?;
    if !st.success() {
        return Err(format!("could not unpack the archive ({st})"));
    }
    // the archive holds one checkpoint directory (or the checkpoint's files at its top level)
    let src = match std::fs::read_dir(&unpacked)
        .map_err(|err| err.to_string())?
        .filter_map(|x| x.ok())
        .map(|x| x.path())
        .collect::<Vec<_>>()
        .as_slice()
    {
        [one] if one.is_dir() => one.clone(),
        _ => unpacked.clone(),
    };
    let ck = Checkpoint::open(&src)
        .map_err(|err| format!("the checkpoint fails verification: {err}"))?;
    if ck.id != e.checkpoint_id {
        return Err(format!(
            "the checkpoint's id is {}, not the registry's {}",
            ck.id, e.checkpoint_id
        ));
    }
    if let Some(parent) = dir.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|err| err.to_string())?;
    }
    std::fs::rename(&src, dir)
        .or_else(|_| copy_dir(&src, dir))
        .map_err(|err| format!("could not place the checkpoint at {}: {err}", dir.display()))?;
    Ok((dir.to_path_buf(), e))
}

fn copy_dir(from: &Path, to: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(to)?;
    for x in std::fs::read_dir(from)? {
        let x = x?;
        let t = to.join(x.file_name());
        if x.file_type()?.is_dir() {
            copy_dir(&x.path(), &t)?;
        } else {
            std::fs::copy(x.path(), t)?;
        }
    }
    Ok(())
}

/// Remove a temporary directory (checkpoint files are written read-only).
fn cleanup(p: &Path) {
    fn writable(p: &Path) {
        if let Ok(rd) = std::fs::read_dir(p) {
            for e in rd.flatten() {
                let e = e.path();
                if e.is_dir() {
                    writable(&e);
                }
                if let Ok(m) = std::fs::metadata(&e) {
                    let mut perm = m.permissions();
                    #[allow(clippy::permissions_set_readonly_false)]
                    perm.set_readonly(false);
                    let _ = std::fs::set_permissions(&e, perm);
                }
            }
        }
    }
    writable(p);
    let _ = std::fs::remove_dir_all(p);
}

fn tempdir() -> Result<PathBuf, String> {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let p = std::env::temp_dir().join(format!("qlm-pull-{}-{nanos}", std::process::id()));
    std::fs::create_dir_all(&p).map_err(|e| e.to_string())?;
    Ok(p)
}

/// The command: `qlm pull NAME [--dir DIR] [--registry URL-OR-FILE]`.
pub fn main(args: &[String]) {
    let value = |f: &str| {
        args.iter()
            .position(|a| a == f)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let Some(name) = args.first().filter(|a| !a.starts_with("--")) else {
        eprintln!("qlm: give a checkpoint name: qlm pull fr");
        std::process::exit(2)
    };
    let dir = PathBuf::from(value("--dir").unwrap_or_else(|| name.clone()));
    let registry = value("--registry").unwrap_or_else(|| REGISTRY.to_string());
    match pull(name, &dir, &registry) {
        Ok((path, e)) => {
            println!(
                "{name}: checkpoint {} verified at {}",
                e.checkpoint_id,
                path.display()
            );
            println!("licence: {}", e.licence);
            println!("attribution: {}", e.attribution);
        }
        Err(err) => {
            eprintln!("qlm: {err}");
            std::process::exit(2)
        }
    }
}
