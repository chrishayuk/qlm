//! Fit the already exposed training prefix. Each command runs in its own
//! process. No confirmation or competition text is needed.
use qlm_lexical::Model;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    env, fs,
    path::Path,
    time::{Duration, Instant},
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args().collect();
    let [_, phase, file, count, dir, seconds] = args.as_slice() else {
        return Err("phase train count dir seconds".into());
    };
    let n = count.parse::<usize>()?;
    let budget = Duration::from_secs(seconds.parse()?);
    if !(1..=100000).contains(&n) || budget.is_zero() {
        return Err("invalid budget".into());
    }
    let dir = Path::new(dir);
    let db = dir.join("model.db");
    let receipt = dir.join("pin");
    let start = Instant::now();
    let cancel = || start.elapsed() > budget;
    match phase.as_str() {
        "fit" => {
            if fs::metadata(file)?.len() != 88_550_836 {
                return Err("unexpected size".into());
            }
            let raw = fs::read_to_string(file)?;
            assert_eq!(
                format!("{:x}", Sha256::digest(raw.as_bytes())),
                "ca0e7287b59920c4fae29509782b7e4c757c23dc48b36b5ed6c431cd2881061a"
            );
            let docs: Vec<_> = raw.split('\0').take(n).map(str::to_owned).collect();
            assert_eq!(docs.len(), n);
            drop(raw);
            fs::create_dir(dir)?;
            let t = Instant::now();
            let pin = Model::build_with(&db, &docs, &cancel)?;
            let ms = t.elapsed().as_millis();
            fs::write(receipt, &pin)?;
            println!("{}", json!({"n":n,"pin":pin,"fit_ms":ms}));
        }
        "open" | "edit" => {
            let pin = fs::read_to_string(receipt)?;
            let t = Instant::now();
            let m = Model::open_with(&db, &pin, &cancel)?;
            let opening = t.elapsed().as_millis();
            assert_eq!(m.stories().len(), n);
            let mut rows = Sha256::new();
            for line in include_str!("../fixtures/authority.txt").lines() {
                for i in 0..=line.len() {
                    for v in m.predict(&line.as_bytes()[..i])? {
                        rows.update(v.to_le_bytes());
                    }
                }
            }
            let mut result = json!({"n":n,"pin":pin,"open_ms":opening,"inventory":m.inventory(),"rows":format!("{:x}",rows.finalize())});
            if phase == "edit" {
                let t = Instant::now();
                let next = Model::set_spans_with(&db, m.pin(), &[(b"un", false)], &cancel)?;
                result["edit_us"] = json!(t.elapsed().as_micros());
                result["withdrawal"] = json!(next);
            }
            println!("{result}");
        }
        "verify-edit" => {
            let m = Model::open_head(&db, &cancel)?;
            let t = Instant::now();
            Model::verify(&db, m.pin(), &cancel)?;
            let replay = t.elapsed().as_millis();
            assert_eq!(m.stories().len(), n);
            assert_eq!(m.withdrawals(), [b"un".to_vec()]);
            println!("{}", json!({"n":n,"verified":m.pin(),"replay_ms":replay}));
        }
        _ => return Err("phase".into()),
    }
    Ok(())
}
