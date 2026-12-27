//! One supplied address budget for the vocabulary learned by the stock empirical model.
use super::*;
pub(super) fn declare(base: &str, tokens: usize) -> R<Vec<String>> {
    let api = Engine::open(base, tokens)?;
    let replay = api.run(&json!({"prompt":"","distribution":true,"max_tokens":0}))?;
    let d = &replay["distribution"];
    if d["replay_equal"] != true {
        return Err("unverified vocabulary".into());
    }
    let mut top = None;
    for (i, s) in d["vocab"]
        .as_array()
        .ok_or("missing vocabulary")?
        .iter()
        .enumerate()
    {
        let name = s.as_str().ok_or("bad vocabulary")?;
        if name == "<other>" || name.is_empty() {
            continue;
        }
        let p = d["log_probs"][i].as_f64().ok_or("no lexical probability")?;
        if top.is_none_or(|(_, v)| p > v) {
            top = Some((name, p));
        }
    }
    Ok(vec![top.ok_or("empty lexical base")?.0.to_owned()])
}
