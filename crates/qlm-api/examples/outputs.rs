//! What a checkpoint answers, one JSON line per stage of each request, for `scripts/qualify/compare_outputs.py`.
//!
//! Compiles against the comparison's base revision as well: copy this file into that tree.
//!
//! ```text
//! outputs CKPT MAX_TOKENS < requests.jsonl
//! request  a `model.run` request, optionally with "token_sets": [[TOKEN INDEX, WORD ID], ...]
//! line     {"request", "stage", "forms": [node ids of the graph's Form nodes], "output"}
//! ```
//! Stage "run" is the answer and the evidence at its end. Stage "read" is the prompt's distribution (as bits),
//! evidence, mentions, reads and record; stage "edit" is the same with the edits up to each one made before any read
//! (an open read holds the Tokens it reads), or that edit's refusal.
use qlm_api::{Engine, Session};
use qlm_block::compose::edit_request::GraphEditRequest;
use qlm_block::compose::graph_edit::MentionView;
use qlm_block::compose::Composition;
use qlm_block::spell::TextLayer;
use qlm_block::state::{Graph, Mode};
use qlm_block::{Model, Policy, Sections};
use serde_json::{json, Value};
use std::io::BufRead;
use std::sync::Arc;

/// By name: the base revision may have no such kind.
const FORM_KIND: &str = "Form";

fn forms(g: &Graph) -> Vec<usize> {
    let is_form = |n: &usize| g.kind(*n).is_some_and(|k| format!("{k:?}") == FORM_KIND);
    (0..g.len()).filter(is_form).collect()
}

fn mention(m: &MentionView) -> Value {
    json!({"node": m.node, "token": m.token, "value": m.value.as_ref().map(|v| v.to_string()), "is": m.is,
           "identities": m.identities.as_ref().map_err(|e| e.to_string())})
}

fn reads(s: &Session) -> Vec<Value> {
    (s.reads().iter())
        .map(|r| {
            let said: Vec<Value> = (r.said.iter())
                .map(|x| json!({"token": x.token, "expresses": x.expresses, "author": x.author.map(|m| m.name())}))
                .collect();
            json!({"step": r.step, "goal": r.goal, "operands": r.operands, "results": r.results,
                   "committed": r.committed, "held": r.held, "said": said})
        })
        .collect()
}

fn observe(s: &mut Session) -> Value {
    let read = match s.next_with_evidence() {
        Ok((lp, e)) => {
            let bits: Vec<u64> = lp.iter().map(|x| x.to_bits()).collect();
            json!({"log_prob_bits": bits, "evidence": e.to_json()})
        }
        Err(e) => json!({"refusal": format!("{e:?}")}),
    };
    let mentions: Vec<Value> = s.mentions().iter().map(mention).collect();
    json!({"read": read, "mentions": mentions, "reads": reads(s), "record": s.record(), "tokens": s.document().tokens()})
}

fn emit(request: usize, stage: &str, g: &Graph, output: Value) {
    let line = json!({"request": request, "stage": stage, "forms": forms(g), "output": output});
    println!("{line}");
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let [_, path, max_tokens] = args.as_slice() else {
        return Err("outputs CKPT MAX_TOKENS < requests.jsonl".into());
    };
    let max_tokens: usize = max_tokens.parse()?;
    let mut engine = Engine::open(path, max_tokens)?;
    // the engine keeps its session to itself: an edit is made on one opened here, from the same checkpoint
    let ck = qlm_format::Checkpoint::open(path)?;
    let sections = Sections::from_checkpoint(&ck)?;
    let text = TextLayer::for_sections(ck.vocab.clone(), &sections)?;
    let composition = Composition::from_sections(sections, &ck.vocab)?.of_checkpoint(&ck.id);
    let model = Arc::new(Model::from_checkpoint_base_only(&ck)?);
    for (i, line) in std::io::stdin().lock().lines().enumerate() {
        let mut request: Value = serde_json::from_str(&line?)?;
        let edits: Vec<(usize, u32)> =
            match request.as_object_mut().and_then(|o| o.remove("token_sets")) {
                Some(v) => serde_json::from_value(v)?,
                None => vec![],
            };
        match engine.open_session(&request) {
            Err(e) => println!(
                "{}",
                json!({"request": i, "stage": "run", "forms": [], "output": {"refusal": e.to_string()}})
            ),
            Ok(opened) => {
                let id = opened["session"].as_u64().ok_or("no session")?;
                let s = engine.session(id)?;
                let evidence = match s.evidence(s.pushed()) {
                    Ok(e) => e.to_json(),
                    Err(e) => json!({"refusal": format!("{e:?}")}),
                };
                let out = json!({"answer": opened["answer"], "evidence": evidence});
                emit(i, "run", &s.document().graph(), out);
            }
        }
        let prompt = text.encode(request["prompt"].as_str().ok_or("no prompt")?)?;
        for made in 0..=edits.len() {
            let mut s = composition.session(model.clone(), Policy::Threshold, max_tokens)?;
            for &id in &prompt {
                s.push_unscored_from(id, Mode::Observed)?;
            }
            let mut refusal = None;
            for &(at, token) in &edits[..made] {
                let node = *(s.document().graph().token_nodes().get(at)).ok_or("no such Token")?;
                let edit = GraphEditRequest::TokenSet { node, token }.at(s.epoch());
                refusal = s.apply_graph_edit(edit).err();
            }
            let out = match refusal {
                None => observe(&mut s),
                Some(e) => json!({"refusal": e.to_string()}),
            };
            let stage = if made == 0 { "read" } else { "edit" };
            emit(i, stage, &s.document().graph(), out);
        }
    }
    Ok(())
}
