//! Writes a native checkpoint whose occurrence read is a SUPPLIED program, from a research checkpoint that embeds the
//! program as rules (`config.occurrence_read`, version 25, which the engine refuses and keeps refusing).
//!
//!     cargo run --release -p qlm-block --example program_read -- SOURCE OUT CREATED
//!
//! The rules become one operation (`qlm_program::lower`) in the `capabilities` section, and the read names it by
//! content id as its one member. The source's weight is the member's `lambda`, with the whole share: supplied, not
//! fitted (`qlm_block::fit::programs` fits the weights of a read). The base model's arrays, vocabulary and config are copied. The source's id and manifest hash are
//! recorded as a dependency. The copy is another checkpoint with another id: it is qualified on its own.
use qlm_block::model_library::ModelLibrary;
use qlm_block::occurrence::program::{Member, Policy, Program, Weights, MAX_LIMITS};
use qlm_block::sections::{
    write_native, CompositionStage, Dependency, EntryPoint, NativeModel, Sections,
};
use qlm_format::native::NativeHashes;
use qlm_format::{sha256_hex, Checkpoint};
use qlm_program::capability::Library;
use qlm_program::lower::{lower, Exit, Frame};
use qlm_program::parse_rules;
use qlm_step::ParseLimits;
use qlm_store::Reg;
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::{fs, path::Path};

const SOURCE_VERSION: u64 = 25;
const MAX_LITERAL: usize = 64;
/// The config keys the writer or the new sections set.
const REPLACED: [&str; 4] = ["requires", "policies", "occurrence_read", "composition"];

type Fallible<T> = Result<T, Box<dyn std::error::Error>>;

fn main() -> Fallible<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [source, out, created] = args.as_slice() else {
        return Err("program_read SOURCE OUT CREATED".into());
    };
    let manifest = fs::read(Path::new(source).join("manifest.json"))?;
    let ck = Checkpoint::open(source)?;
    let config = ck.manifest["config"].as_object().ok_or("no config")?;
    let read = &config["occurrence_read"];
    let policy_is_empty = read["policy"] == json!({"rules": [], "veto": null});
    if read["version"] != json!(SOURCE_VERSION) || !policy_is_empty {
        return Err("the source is not a program-only read of version 25".into());
    }
    let program = &read["program"];
    let number = |v: &Value| v.as_u64().and_then(|n| usize::try_from(n).ok());
    let count = |k: &str| number(&program[k]).ok_or(format!("program.{k}"));
    let string = |k: &str| program[k].as_str().ok_or(format!("program.{k}"));
    if (count("stride")?, count("suffix")?) != (1, 0) {
        return Err("only whole documents, one Token at a time".into());
    }
    let limits = ParseLimits {
        max_literal_chars: MAX_LITERAL,
    };
    let rules = parse_rules(string("rules")?, limits)?;
    let exits =
        [("reject", 0), ("emit", 1)].map(|(k, code)| string(k).map(|label| Exit { label, code }));
    let [reject, emit] = exits;
    let frame = Frame {
        registers: count("registers")?,
        inputs: &[Reg(count("length")?)],
        outputs: &[Reg(count("output")?)],
        steps: count("steps")? as u64,
    };
    let op = lower(&rules, string("entry")?, frame, &[reject?, emit?])?;
    let mut library = Library::new();
    let id = library.insert(&op).map_err(|e| format!("{e:?}"))?;

    let symbols: Vec<String> = (string("symbols")?.split_whitespace())
        .map(String::from)
        .collect();
    let rows = program["rows"].as_array().ok_or("program.rows")?;
    let named = |(s, row): (&String, &Value)| number(row).and_then(|r| ck.vocab.get(r)) == Some(s);
    if rows.len() != symbols.len() || !symbols.iter().zip(rows).all(named) {
        return Err("a symbol is not the word of its row".into());
    }
    let weight = read["weights"][count("weight")?].as_str().ok_or("weight")?;
    let program = Program::new(Policy {
        text: read["text"].as_str().ok_or("text")?.into(),
        width: number(&read["width"]).ok_or("width")?,
        max_tokens: number(&read["max_tokens"]).ok_or("max_tokens")?,
        members: vec![Member {
            capability: id,
            symbols,
            limits: MAX_LIMITS,
        }],
        weights: Weights {
            lambda: weight.parse()?,
            shares: vec![1.0],
        },
    })?;
    let sections = Sections {
        occurrences: Some(program.into()),
        capabilities: Some(ModelLibrary::new(library)?),
        composition: vec![CompositionStage::Occurrences],
        ..Sections::default()
    };
    let kept: Map<String, Value> = (config.iter())
        .filter(|(k, _)| !REPLACED.contains(&k.as_str()))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let model = NativeModel {
        vocab: ck.vocab.clone(),
        arrays: ck.arrays.clone(),
        ints: ck.ints.clone(),
        config: kept,
        provenance: ck.provenance()["model"].clone(),
    };
    let sha = sha256_hex(&manifest);
    let source_record = json!({"writer": EntryPoint::ProgramExample.name(), "source_checkpoint": ck.id,
        "supplied": "rules", "weights": "supplied", "sources": [{"path": "manifest.json", "sha256": sha}]});
    let provenance: BTreeMap<String, Value> = ["occurrence_read", "capabilities", "composition"]
        .map(|k| (k.to_string(), source_record.clone()))
        .into();
    let hashes = NativeHashes {
        engine: sha256_hex(&fs::read(std::env::current_exe()?)?),
        population: (ck.provenance()["hashes"]["population"].as_str())
            .ok_or("the source records no population")?
            .into(),
    };
    let written = write_native(
        &model,
        &sections,
        config["policies"].clone(),
        &provenance,
        &[] as &[Dependency],
        &hashes,
        EntryPoint::ProgramExample,
        out,
        created,
    )?;
    println!(
        "{}",
        json!({"checkpoint_id": written, "source": ck.id, "capability": id.to_string(), "rules": rules.len(),
            "nodes": op.graph.nodes.len()})
    );
    Ok(())
}
