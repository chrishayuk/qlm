//! Reuse the previous benchmark's shell, history access and byte alphabet unchanged.
#[allow(dead_code)]
mod native {
    include!("../identity/main.rs");
    include!("observe.rs");
    include!("evidence.rs");
    include!("learn.rs");
    include!("transfer.rs");
    include!("tests.rs");
}
fn main() -> Result<(), String> {
    let args = std::env::args().collect::<Vec<_>>();
    match args.get(1).map(String::as_str) {
        Some("fit") if args.len() == 7 => native::qualify(&args),
        Some("observe") if args.len() == 5 => native::observe(&args[2], &args[3], &args[4]),
        _ => Err("observe root subset full|reverse|cut".into()),
    }
}
