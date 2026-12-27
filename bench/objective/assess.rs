//! Read hidden worlds only after acquisition is frozen. No label reaches selection.
use super::*;
fn read(d: &Path, name: &str) -> R<Value> {
    Ok(serde_json::from_slice(&fs::read(d.join(name))?)?)
}
fn get(l: &Library, id: &Value) -> R<Operation> {
    Ok(l.get(codec::id_of(id)?).map_err(|e| format!("{e:?}"))?)
}
fn verified(op: &Operation, cases: &[(i64, Option<i64>)], work: &mut Work) -> R<Value> {
    let value = codec::operation_json(op)?;
    let mut t = task();
    t.frame = codec::frame(&value["frame"])?;
    t.output = op.outputs[0].0;
    let mut hits = 0;
    let mut valid = 0;
    let mut refused = 0;
    for &(x, truth) in cases {
        let Some(y) = truth else { continue };
        valid += 1;
        let fast = eval::call_one(op, &[x], &[], work);
        if fast.is_none() {
            refused += 1;
        }
        let mut ex = example(x, y);
        ex.inputs[0].0 = op.inputs[0].0;
        let ok =
            qlm_synth::exact::reproduces(&t, &op.graph, &ex, Limits::bounded(4096, 8192), work)
                .map_err(|_| "verification budget")?;
        if ok != (fast == Some(y)) {
            return Err("exact disagreement".into());
        }
        hits += usize::from(ok);
    }
    Ok(json!([hits, valid, refused]))
}
pub(super) fn run(d: &Path, steps: u64) -> R<()> {
    let (lib, ops) = worlds::load(d)?;
    let ids: Vec<_> = lib.entries().map(|(id, _)| id.to_string()).collect();
    let grown = codec::capabilities(&json!({"capabilities":read(d,"grown.json")?}))?;
    let selection = read(d, "selection.json")?;
    let truth = read(d, "truth.json")?;
    let original = read(d, "worlds.json")?;
    let mut work = Work::new(steps);
    let mut outputs = vec![];
    let mut source = vec![];
    for item in original["sources"].as_array().ok_or("sources")? {
        let teacher = codec::operation_from_json(&item["hidden"])?;
        let op = get(&lib, &item["id"])?;
        let cases = held(&teacher, &mut work);
        source.push(verified(&op, &cases, &mut work)?);
    }
    let logs = selection["logs"].as_array().ok_or("no decisions")?;
    if logs.len() != truth.as_array().ok_or("no worlds")?.len() {
        return Err("world mismatch".into());
    }
    for (i, log) in logs.iter().enumerate() {
        let record = &truth[i];
        let target = &record["id"];
        let teacher = if record["family"] == "member" {
            get(&lib, target)?
        } else {
            get(&codec::capabilities(record)?, target)?
        };
        let cases = held(&teacher, &mut work);
        let mut answers = serde_json::Map::new();
        let mut cache = std::collections::BTreeMap::new();
        for (name, q) in log["answers"].as_object().ok_or("answer")? {
            let Some(j) = q.as_u64().map(|v| v as usize) else {
                answers.insert(name.clone(), Value::Null);
                continue;
            };
            if let std::collections::btree_map::Entry::Vacant(e) = cache.entry(j) {
                e.insert(verified(&ops[j], &cases, &mut work)?);
            }
            answers.insert(
                name.clone(),
                json!({"hit":ids[j]==*target,"test":cache[&j]}),
            );
        }
        for kind in ["fresh", "compose"] {
            let found = &log[kind]["id"];
            let val = if found.is_null() {
                Value::Null
            } else {
                json!({"hit":found==target,"test":verified(&get(&grown,found)?,&cases,&mut work)?})
            };
            answers.insert(kind.into(), val);
        }
        outputs.push(json!({"family":record["family"],"target":target,"scores":answers}));
    }
    if work.used >= work.limit {
        return Err("evaluation exhausted".into());
    }
    write(
        &d.join("held.json"),
        &json!({"steps":work.used,"source":source,"outputs":outputs}),
    )?;
    Ok(())
}
fn held(op: &Operation, work: &mut Work) -> Vec<(i64, Option<i64>)> {
    (-127..=-64)
        .chain(64..=127)
        .map(|x| (x, eval::call_one(op, &[x], &[], work)))
        .collect()
}
