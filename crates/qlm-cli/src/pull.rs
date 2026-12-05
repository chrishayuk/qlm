//! `qlm pull NAME [--dir DIR] [--registry URL-OR-FILE]`: the command over [`qlm_format::pull`].

use qlm_format::pull::{pull, REGISTRY};
use std::path::PathBuf;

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
