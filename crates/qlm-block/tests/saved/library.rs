//! A library of two programs: an addition, and add(x, 1) that was promoted from it with the record of its promotion.
use qlm_block::{
    capability_address::{fit_capability_address, CapabilityAddress, CapabilityRecord},
    execution_contracts::ExecutionContracts,
    ModelLibrary,
};
use qlm_program::capability::Id;
use serde_json::json;
use std::collections::BTreeMap;

/// The library, the addition and the program promoted from it.
pub fn library() -> (ModelLibrary, Id, Id) {
    use qlm_program::template::{Kind, Ref, Template, TemplateStep};
    use qlm_synth::compose::{from_template, json::provenance_json, CallBounds, Case, VerifyPlan};
    let add = qlm_program::capability::json::operation_from_json(&json!({
        "frame": {"data": 4, "constants": [0, 1]},
        "nodes": [["ADD", 0, 1, 2, 4, 4, [1, 1, 1]]], "operations": [],
        "interface": {"inputs": [1, 2], "output": 0, "memory": "none",
                      "steps": {"base": 6, "per_unit": 4, "max": 16384}}}))
    .unwrap();
    let mut all = qlm_program::capability::Library::new();
    let add = all.insert(&add).unwrap();
    let step = TemplateStep {
        kind: Kind::Invoke,
        op: add,
        operands: vec![Ref::Input(0), Ref::Constant(0)],
    };
    let int = qlm_alu::Value::int;
    let case = |n: i64| Case {
        inputs: vec![int(n)],
        output: int(n + 1),
    };
    let plan = VerifyPlan {
        cases: (0..6).map(case).collect(),
        domain: "integers 0..=5".into(),
    };
    let alu = qlm_alu::Alu::new(qlm_alu::Limits::bounded(64, 128));
    let bounds = CallBounds {
        work: 1000,
        store_bits: 1 << 12,
    };
    let mut meter = qlm_synth::budget::Meter::new(u64::MAX, 1 << 20);
    let p = from_template(
        &Template { steps: vec![step] },
        &[int(1)],
        &mut all,
        &plan,
        &alu,
        bounds,
        &mut meter,
    )
    .unwrap();
    let records = BTreeMap::from([(p.id, provenance_json(&p.provenance))]);
    (
        ModelLibrary::new(all)
            .unwrap()
            .with_provenance(records)
            .unwrap(),
        add,
        p.id,
    )
}
/// One contract, for the addition of two integers in 0..=9.
pub fn contracts() -> ExecutionContracts {
    let (library, add, _) = library();
    let contract = json!({"format": "execution-contract/1", "program": add.to_string(),
        "inputs": [{"type": "integer", "min": "0", "max": "9"}, {"type": "integer", "min": "0", "max": "9"}],
        "outputs": ["integer"], "calls": {},
        "limits": {"total_steps": "4096", "result_bits": "64", "work_bits": "256", "store_bits": "4096"}});
    let id = qlm_program::contract::json::contract(&contract, 64)
        .unwrap()
        .id()
        .to_string();
    let contracts = json!({"version": 1, "policy": "execution-qualification/1",
        "top": {add.to_string(): id.clone()}, "contracts": {id: contract}, "evidence": {}});
    ExecutionContracts::from_json(&contracts, &library).unwrap()
}
/// A fitted address over the promoted program.
pub fn address() -> CapabilityAddress {
    let records = [CapabilityRecord {
        features: vec!["n:1".into()],
        capability: library().2,
    }];
    fit_capability_address(&records, 0.5, &["inputs.count".to_string()]).unwrap()
}
