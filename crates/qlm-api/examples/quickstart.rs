use qlm_api::{Limits, Runner};
use serde_json::json;
fn main() -> Result<(), String> {
    let limits = Limits {
        max_stories: 10000,
        max_tokens: 3000000,
        max_steps: 32,
        max_evidence: 32,
    };
    let path = std::env::args().nth(1).ok_or("model path required")?;
    let mut model = Runner::open(&path, limits)?;
    let params = json!({"prompt":"Jo has a","steps":5,"seed":7,
                        "evidence_offset":0,"evidence_limit":4});
    let out = model.execute("model.run", params, &|| false)?;
    println!("{}", out["result"]["continuation"]);
    Ok(())
}
