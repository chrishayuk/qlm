//! A research caller of the existing QLM interfaces. No interpreter or search here.
use qlm_alu::{AluOp, Limits, Value as Cell};
use qlm_api::rpc::Engine;
use qlm_block::{
    model_library::ModelLibrary,
    occurrence::program::{Policy, Program, MAX_LIMITS},
    sections::{write_native, CompositionStage, EntryPoint, NativeModel, Sections},
};
use qlm_format::{native::NativeHashes, sha256_hex, Checkpoint};
use qlm_program::{
    capability::Library,
    graph::{Memory, Operation, StepBound},
};
use qlm_store::Reg;
use qlm_synth::{
    budget::Meter,
    library::Entry,
    refine::{acquire_within, Plan},
    search::Order,
    space::Space,
    task::{Example, Frame, Task, Vocabulary},
};
use serde_json::{json, Value};
use std::{collections::BTreeMap, fs, path::Path, time::Instant};
type R<T> = Result<T, Box<dyn std::error::Error>>;
const CREATED: &str = "2026-12-27T14:21:30Z";
fn task() -> Task {
    Task {
        frame: Frame {
            data: 3,
            constants: vec![1, 0],
        },
        vocabulary: Vocabulary {
            ops: vec![AluOp::Sub],
            read: true,
        },
        output: 1,
        further: vec![2],
    }
}
fn example(n: usize, memory: Vec<i64>, symbol: i64, steps: u64) -> Example {
    Example {
        inputs: vec![(0, n as i64)],
        memory,
        output: i64::from(symbol != 0),
        further: vec![symbol],
        budget: steps,
        size: n as u64,
    }
}
fn observe(api: &Engine, row: &Value, steps: u64) -> R<Example> {
    let prompt = row["prompt"].as_str().ok_or("prompt")?;
    let response = api.run(&json!({"prompt":prompt,"max_tokens":0,"distribution":true}))?;
    let d = &response["distribution"];
    let e = &d["evidence"];
    let terms = &e["decisions"][0]["terms"];
    let order = terms["occurrences"]
        .as_array()
        .ok_or_else(|| format!("no program evidence {response}"))?;
    let tokens = e["tokens"].as_array().ok_or("no tokens")?;
    let mut memory = Vec::new();
    let target = row.get("answer").ok_or("need answer")?;
    let mut result = if target.is_null() { Some(0) } else { None };
    for item in order {
        let s = item[1].as_i64().ok_or("unresolved identity")?;
        memory.push(s);
        let token = tokens
            .iter()
            .find(|x| x[0] == item[0])
            .ok_or("missing occurrence")?;
        let idx = token[1].as_u64().ok_or("missing form")? as usize;
        if !target.is_null() && &d["vocab"][idx] == target {
            if result.is_some_and(|v| v != s) {
                return Err("inconsistent symbol".into());
            }
            result = Some(s);
        }
    }
    eprintln!(
        "{}",
        json!({"prompt":prompt,"terms":terms,"tokens":tokens,"answer":target,"symbol":result})
    );
    Ok(example(
        order.len(),
        memory,
        result.ok_or("answer outside observed forms")?,
        steps,
    ))
}
fn bank(paths: &[String], task: &Task) -> R<Vec<Entry>> {
    let mut entries = vec![];
    for path in paths {
        let ck = Checkpoint::open(path)?;
        let sections = Sections::from_checkpoint(&ck)?;
        let id = ck.manifest["config"]["occurrence_read"]["capability"]
            .as_str()
            .ok_or("missing policy")?
            .parse()
            .map_err(|_| "id")?;
        let op = sections
            .capabilities
            .as_ref()
            .and_then(|l| l.get(id))
            .ok_or("unknown capability")?;
        if op.data != task.frame.data
            || op.constants != constants(task)
            || op.inputs != [Reg(0)]
            || op.outputs != [Reg(1), Reg(2)]
            || op.memory != Memory::ReadOnly
            || !op.graph.operations.is_empty()
        {
            return Err("incompatible frame".into());
        }
        entries.push(Entry {
            graph: op.graph.clone(),
            frame: task.frame.clone(),
        });
    }
    Ok(entries)
}
fn constants(t: &Task) -> Vec<Cell> {
    t.frame
        .constants
        .iter()
        .map(|v| Cell::Int((*v).into()))
        .collect()
}
fn save(base: &Checkpoint, op: &Operation, out: &str, record: Value, tokens: usize) -> R<String> {
    let mut library = Library::new();
    let id = library.insert(op).map_err(|e| format!("{e:?}"))?;
    let config = &base.manifest["config"];
    let read = &config["occurrence_read"];
    let program = Program::new(Policy {
        text: read["text"].as_str().ok_or("text")?.into(),
        width: read["width"].as_u64().ok_or("width")? as usize,
        max_tokens: tokens,
        capability: id,
        symbols: vec![],
        weight: 0.75,
        limits: MAX_LIMITS,
    })?;
    let sections = Sections {
        occurrences: Some(program.into()),
        capabilities: Some(ModelLibrary::new(library)?),
        composition: vec![CompositionStage::Occurrences],
        ..Default::default()
    };
    let model = NativeModel {
        arrays: base.arrays.clone(),
        ints: base.ints.clone(),
        vocab: base.vocab.clone(),
        provenance: base.provenance()["model"].clone(),
        config: config
            .as_object()
            .ok_or("config")?
            .iter()
            .filter(|(k, _)| {
                !["requires", "policies", "occurrence_read", "composition"].contains(&k.as_str())
            })
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect(),
    };
    let provenance: BTreeMap<String, Value> = ["capabilities", "occurrence_read", "composition"]
        .map(|k| (k.into(), record.clone()))
        .into();
    let hashes = NativeHashes {
        engine: sha256_hex(&fs::read(std::env::current_exe()?)?),
        population: record["sources"][0]["sha256"]
            .as_str()
            .ok_or("hash")?
            .into(),
    };
    Ok(write_native(
        &model,
        &sections,
        config["policies"].clone(),
        &provenance,
        &[],
        &hashes,
        EntryPoint::ProgramExample,
        Path::new(out),
        CREATED,
    )?)
}
fn main() -> R<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [base, probe, train, out, tokens, steps, nodes, exp, work, prior @ ..] = args.as_slice()
    else {
        return Err(
            "native-fit BASE PROBE|- TRAIN OUT TOKENS STEPS NODES EXPANSIONS WORK [PRIOR...]"
                .into(),
        );
    };
    let (tokens, steps, nodes, exp, work) = (
        tokens.parse::<usize>()?,
        steps.parse::<u64>()?,
        nodes.parse::<usize>()?,
        exp.parse::<u64>()?,
        work.parse::<u64>()?,
    );
    if !(1..=512).contains(&tokens)
        || !(1..=1024).contains(&steps)
        || !(1..=12).contains(&nodes)
        || exp == 0
        || work == 0
        || prior.len() > 16
        || Path::new(out).exists()
    {
        return Err("invalid limits or existing output".into());
    }
    let base = Checkpoint::open(base)?;
    let raw = fs::read(train)?;
    if raw.len() > 1_048_576 {
        return Err("oversize corpus".into());
    }
    let data: Vec<Value> = serde_json::from_slice(&raw)?;
    let mut examples = Vec::new();
    let mut instrument = Value::Null;
    if probe == "-" {
        if !data.is_empty() || !prior.is_empty() {
            return Err("empty bootstrap only".into());
        }
        for n in 0..=tokens {
            examples.push(example(n, vec![], 0, steps));
        }
    } else {
        let engine = Engine::open(probe, tokens)?;
        instrument = json!(engine.id());
        for row in &data {
            examples.push(observe(&engine, row, steps)?);
        }
    }
    if examples.is_empty() {
        return Err("empty experience".into());
    }
    let t = task();
    let entries = bank(prior, &t)?;
    let plan = Plan {
        max_nodes: nodes,
        max_expansions_per_query: exp,
        max_steps_per_query: work,
        max_rounds: examples.len() + 1,
        limits: Limits::bounded(4096, 8192),
        order: Order::HaltFirst,
        call_slots: 0,
    };
    let now = Instant::now();
    let space = Space::with_library(&t, &entries).map_err(|e| format!("{e:?}"))?;
    let mut meter = Meter::new(exp, work);
    let a = acquire_within(&t, &space, &examples, &[], plan, &mut meter, None)
        .map_err(|e| format!("{e:?}"))?;
    let us = now.elapsed().as_micros();
    let origins = prior
        .iter()
        .map(|p| Checkpoint::open(p).map(|c| c.id))
        .collect::<Result<Vec<_>, _>>()?;
    let rec = json!({"writer":"experimental/native-fit/0.1","sources":[{"path":"experience.json","sha256":sha256_hex(&raw)}],"base":base.id,"projection":instrument,"imports":origins,"limits":[tokens,steps,nodes,exp,work],"examples":examples.len(),"expansions":meter.expansions,"work":meter.work.used,"blocks":space.blocks.len(),"queries":format!("{:?}",a.queries)});
    let Some(graph) = a.program else {
        println!("{}", json!({"fit":rec,"us":us,"checkpoint":null}));
        return Ok(());
    };
    let op = Operation {
        graph,
        data: t.frame.data,
        constants: constants(&t),
        inputs: vec![Reg(0)],
        outputs: vec![Reg(1), Reg(2)],
        steps: StepBound {
            base: steps,
            per_unit: 0,
            max: steps,
        },
        memory: Memory::ReadOnly,
    };
    let id = save(&base, &op, out, rec.clone(), tokens)?;
    let engine = Engine::open(out, tokens)?;
    if engine.id() != id {
        return Err("unexpected id".into());
    }
    println!(
        "{}",
        json!({"fit":rec,"us":us,"checkpoint":id,"graph":qlm_program::capability::json::operation_json(&op)?})
    );
    Ok(())
}
