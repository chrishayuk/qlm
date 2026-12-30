#[allow(dead_code)]
mod native {
 include!("../identity/main.rs");
 include!("search.rs");
 include!("test_panel.rs");
}
fn main() -> Result<(),Box<dyn std::error::Error>> {native::trial()}
