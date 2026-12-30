//! `qlm pull NAME [--dir DIR] [--registry URL-OR-FILE]`: the command over [`qlm_format::pull`].

use crate::{fail, options::Declared};
use qlm_format::pull::{pull, REGISTRY};
use std::path::PathBuf;

/// The command: `qlm pull NAME [--dir DIR] [--registry URL-OR-FILE]`.
const DIR: &str = "--dir";
const FROM: &str = "--registry";
const DECLARED: Declared = Declared {
    valued: &[DIR, FROM],
    switches: &[],
    places: 1,
};

pub fn main(args: &[String]) {
    let args = DECLARED.read(args).unwrap_or_else(|e| fail(&e));
    let Some(name) = args.place(0) else {
        fail("give a checkpoint name: qlm pull fr")
    };
    let dir = PathBuf::from(args.value(DIR).unwrap_or(name));
    let registry = args.value(FROM).unwrap_or(REGISTRY);
    match pull(name, &dir, registry) {
        Ok((path, e)) => {
            println!(
                "{name}: checkpoint {} verified at {}",
                e.checkpoint_id,
                path.display()
            );
            println!("licence: {}", e.licence);
            println!("attribution: {}", e.attribution);
        }
        Err(err) => fail(&err.to_string()),
    }
}
