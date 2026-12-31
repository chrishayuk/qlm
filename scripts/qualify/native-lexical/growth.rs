//! Compare checkout-specific public libraries under a growing inventory.
use qlm_api::{foundation2::Model, sha256};
use std::{
    env, fs,
    path::Path,
    time::{Duration, Instant},
};

fn bytes(root: &Path) -> std::io::Result<u64> {
    let mut total = 0;
    for file in fs::read_dir(root)? {
        let file = file?;
        total += if file.file_type()?.is_dir() {
            bytes(&file.path())?
        } else {
            file.metadata()?.len()
        };
    }
    Ok(total)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args().collect();
    let [_, file, dir] = args.as_slice() else {
        return Err("expected training stream, fresh directory".into());
    };
    let start = Instant::now();
    let cancel = || start.elapsed() > Duration::from_secs(300);
    let raw = fs::read_to_string(file)?;
    assert_eq!(
        sha256(raw.as_bytes()),
        "ca0e7287b59920c4fae29509782b7e4c757c23dc48b36b5ed6c431cd2881061a"
    );
    let docs: Vec<_> = raw.split('\0').take(1010).map(str::to_owned).collect();
    drop(raw);
    let dir = Path::new(dir);
    fs::create_dir(dir)?;
    let path = dir.join("model.db");
    let old = Model::fit(&path, &docs[..1000], &cancel)?;
    let before = bytes(dir)?;
    let t = Instant::now();
    let new = Model::append(&path, &old, &docs[1000..], &cancel)?;
    let ms = t.elapsed().as_millis();
    let size = bytes(dir)? - before;
    let model = Model::open(&path, &new, &cancel)?;
    assert_eq!(model.stories(), docs);
    let mut receipt = Vec::new();
    for doc in &docs[1000..] {
        for i in 0..=doc.len() {
            for v in model.predict(&doc.as_bytes()[..i])? {
                receipt.extend(v.to_le_bytes());
            }
        }
        receipt.extend(model.score(doc, &cancel)?.bits.to_le_bytes());
        for mut proposal in model.proposals(doc, &cancel)? {
            proposal.pin.clear();
            receipt.extend(format!("{proposal:?}").bytes());
        }
    }
    println!("{old} {new} {before} {size} {ms} {}", sha256(&receipt));
    Ok(())
}
