//! Execution contracts (`qlm_program::contract`): identity against ids computed independently in Python, strict
//! reading, the checks against a program and what it calls, the check of a call's arguments, and outcomes.

use qlm_alu::{Alu, BigInt, Limits, Value};
use qlm_program::capability::json::operation_from_json;
use qlm_program::capability::{id, Id};
use qlm_program::contract::json::{contract, contract_json};
use qlm_program::contract::{
    Contract, ContractError, ContractId, Contracts, Limit, Malformed, Outcome,
};
use qlm_program::exec::{self, ExecError, Work};
use qlm_program::graph::Operation;
use serde_json::{json, Value as Json};

const DIGITS: usize = 64;

fn file(path: &str) -> Json {
    let path = format!("{}/{path}", env!("CARGO_MANIFEST_DIR"));
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn program(name: &str) -> Operation {
    let export = file("../qlm-synth/tests/fixtures/curriculum001-library.json");
    operation_from_json(&export["capabilities"][name]["operation"]).unwrap()
}

fn int(v: i64) -> Value {
    Value::Int(BigInt::from(v))
}

/// The worked example of the approved design: `quotient` on 0..=200 by 1..=200.
const QUOTIENT: &str = r#"{"calls":{},"format":"execution-contract/1","inputs":[{"max":"200","min":"0","type":"integer"},{"max":"200","min":"1","type":"integer"}],"limits":{"result_bits":"256","store_bits":"4096","total_steps":"16384","work_bits":"1024"},"outputs":["integer"],"program":"28e135309c7965796b1a06b4e1665b5306530c6ea9e7719e9f9f3648c17bbe50"}"#;

fn quotient() -> Contract {
    contract(&serde_json::from_str(QUOTIENT).unwrap(), DIGITS).unwrap()
}

/// `QUOTIENT` with one change made to its JSON.
fn changed(f: impl Fn(&mut Json)) -> Result<Contract, ContractError> {
    let mut v: Json = serde_json::from_str(QUOTIENT).unwrap();
    f(&mut v);
    contract(&v, DIGITS)
}

#[test]
fn the_worked_example_has_the_id_written_in_the_design() {
    let c = quotient();
    assert_eq!(c.canonical(), QUOTIENT);
    assert_eq!(
        c.id().to_string(),
        "49fc1486bd27f1bdf297da05081c3fca01c5dcf383b3d0c71f7a55b7c21c0743"
    );
    assert_eq!(contract(&contract_json(&c), DIGITS).unwrap(), c);
}

#[test]
fn ids_agree_with_python_and_each_contract_is_for_its_program() {
    let records = file("tests/fixtures/execution-contracts-v1.json");
    let records = records["records"].as_array().unwrap();
    assert_eq!(records.len(), 10);
    let mut all = Contracts::new();
    for r in records {
        let c = contract(&r["contract"], DIGITS).unwrap();
        assert_eq!(c.id().to_string(), r["contract_id"].as_str().unwrap());
        let op = program(&format!("arithmetic.{}", r["name"].as_str().unwrap()));
        assert_eq!(c.check(&op), Ok(()));
        let cid = all.insert(c).unwrap();
        assert_eq!(all.closed(cid, &op), Ok(()));
    }
    // two boxes for one program are two contracts
    assert_eq!(all.len(), 10);
}

#[test]
fn the_id_covers_every_enforced_field_and_nothing_else() {
    let base = quotient().id();
    let ids = [
        changed(|v| v["inputs"][0]["max"] = json!("201")),
        changed(|v| v["inputs"][1]["min"] = json!("2")),
        changed(|v| v["limits"]["total_steps"] = json!("16385")),
        changed(|v| v["limits"]["result_bits"] = json!("255")),
        changed(|v| v["limits"]["work_bits"] = json!("1025")),
        changed(|v| v["limits"]["store_bits"] = json!("4097")),
        changed(|v| v["program"] = json!("0".repeat(64))),
        changed(|v| v["calls"] = json!({"1".repeat(64): "2".repeat(64)})),
    ]
    .map(|c| c.unwrap().id());
    for (i, a) in ids.iter().enumerate() {
        assert_ne!(*a, base);
        assert!(ids[..i].iter().all(|b| b != a));
    }
    // the order and spacing of the text read are not part of the identity
    let spaced = r#"{ "program": "28e135309c7965796b1a06b4e1665b5306530c6ea9e7719e9f9f3648c17bbe50", "outputs": ["integer"],
        "limits": {"work_bits": "1024", "total_steps": "16384", "store_bits": "4096", "result_bits": "256"},
        "inputs": [{"type": "integer", "min": "0", "max": "200"}, {"min": "1", "type": "integer", "max": "200"}],
        "format": "execution-contract/1", "calls": {} }"#;
    let spaced = contract(&serde_json::from_str(spaced).unwrap(), DIGITS).unwrap();
    assert_eq!(spaced.id(), base);
}

#[test]
fn bounds_have_no_size_limit_but_the_callers() {
    // beyond 2^53 and beyond 64 bits: exact, and in the identity
    let big = "340282366920938463463374607431768211456"; // 2^128
    let c = changed(|v| v["inputs"][0]["max"] = json!(big)).unwrap();
    assert_eq!(c.inputs[0].max.to_string(), big);
    let near = changed(|v| v["inputs"][0]["max"] = json!("9007199254740993")).unwrap();
    let nearer = changed(|v| v["inputs"][0]["max"] = json!("9007199254740992")).unwrap();
    assert_ne!(near.id(), nearer.id());
    assert!(c.canonical().contains(big));
    // the caller's bound on the text of an integer
    let v = contract_json(&c);
    assert!(matches!(
        contract(&v, 38),
        Err(ContractError::Integer { .. })
    ));
    assert!(contract(&v, 39).is_ok());
    let negative =
        changed(|v| v["inputs"][0]["min"] = json!("-340282366920938463463374607431768211456"));
    assert_eq!(
        negative.unwrap().inputs[0].min.to_string(),
        format!("-{big}")
    );
}

#[test]
fn a_record_that_is_not_exactly_the_format_is_refused() {
    use ContractError as E;
    assert_eq!(
        changed(|v| v["note"] = json!("x")),
        Err(E::UnknownField("contract.note".into()))
    );
    assert_eq!(
        changed(|v| v["inputs"][0]["step"] = json!("2")),
        Err(E::UnknownField("inputs[0].step".into()))
    );
    assert_eq!(
        changed(|v| v["limits"]["trace_bits"] = json!("2")),
        Err(E::UnknownField("limits.trace_bits".into()))
    );
    for field in ["calls", "format", "inputs", "limits", "outputs", "program"] {
        let r = changed(|v| drop(v.as_object_mut().unwrap().remove(field)));
        assert_eq!(r, Err(E::MissingField(format!("contract.{field}"))));
    }
    // no unbounded side
    let r = changed(|v| drop(v["inputs"][0].as_object_mut().unwrap().remove("max")));
    assert_eq!(r, Err(E::MissingField("inputs[0].max".into())));
    let r = changed(|v| drop(v["limits"].as_object_mut().unwrap().remove("store_bits")));
    assert_eq!(r, Err(E::MissingField("limits.store_bits".into())));
    assert_eq!(
        changed(|v| v["format"] = json!("execution-contract/2")),
        Err(E::Format("execution-contract/2".into()))
    );
    // every integer is a decimal string in canonical text
    for bad in ["+1", "01", "-0", "", "-", "1.0", "1e3", " 1", "0x10", "١"] {
        let r = changed(|v| v["inputs"][0]["min"] = json!(bad));
        assert!(matches!(r, Err(E::Integer { .. })), "{bad}");
        let r = changed(|v| v["limits"]["total_steps"] = json!(bad));
        assert!(matches!(r, Err(E::Integer { .. })), "{bad}");
    }
    assert!(matches!(
        changed(|v| v["inputs"][0]["min"] = json!(0)),
        Err(E::Shape(_))
    ));
    assert!(matches!(
        changed(|v| v["limits"]["work_bits"] = json!(1024)),
        Err(E::Shape(_))
    ));
    // limits: not negative, and at most 2^64 - 1 (never clamped)
    assert!(matches!(
        changed(|v| v["limits"]["work_bits"] = json!("-1")),
        Err(E::Integer { .. })
    ));
    assert!(changed(|v| v["limits"]["total_steps"] = json!("18446744073709551615")).is_ok());
    assert!(matches!(
        changed(|v| v["limits"]["total_steps"] = json!("18446744073709551616")),
        Err(E::LimitTooLarge { .. })
    ));
    assert_eq!(
        changed(|v| v["inputs"][0]["type"] = json!("rational")),
        Err(E::Type("rational".into()))
    );
    assert_eq!(
        changed(|v| v["outputs"] = json!(["truth"])),
        Err(E::Type("truth".into()))
    );
    assert_eq!(
        changed(|v| v["inputs"][1]["min"] = json!("201")),
        Err(E::EmptyRange { input: 1 })
    );
    assert!(changed(|v| v["inputs"][1]["min"] = json!("200")).is_ok());
    for bad in ["28e1", &"G".repeat(64), &"A".repeat(64)] {
        assert_eq!(
            changed(|v| v["program"] = json!(bad)),
            Err(E::BadId(bad.to_string()))
        );
        let r = changed(|v| v["calls"] = json!({"1".repeat(64): bad}));
        assert_eq!(r, Err(E::BadId(bad.to_string())));
        let r = changed(|v| v["calls"] = json!({bad: "1".repeat(64)}));
        assert_eq!(r, Err(E::BadId(bad.to_string())));
    }
    assert!(matches!(contract(&json!([]), DIGITS), Err(E::Shape(_))));
}

#[test]
fn arguments_are_checked_before_any_step() {
    let c = quotient();
    // just inside and just outside every bound
    for (a, b) in [(0, 1), (200, 200), (0, 200), (200, 1)] {
        assert_eq!(c.admit(&[int(a), int(b)]), Ok(()));
    }
    assert_eq!(
        c.admit(&[int(-1), int(1)]),
        Err(Outcome::OutsideDomain { argument: 0 })
    );
    assert_eq!(
        c.admit(&[int(201), int(1)]),
        Err(Outcome::OutsideDomain { argument: 0 })
    );
    assert_eq!(
        c.admit(&[int(0), int(0)]),
        Err(Outcome::OutsideDomain { argument: 1 })
    );
    assert_eq!(
        c.admit(&[int(0), int(201)]),
        Err(Outcome::OutsideDomain { argument: 1 })
    );
    // the first argument outside is the one named
    assert_eq!(
        c.admit(&[int(-1), int(0)]),
        Err(Outcome::OutsideDomain { argument: 0 })
    );
    // a malformed call is never reported as outside the domain
    let arity = |given| Outcome::Malformed(Malformed::Arity { expected: 2, given });
    assert_eq!(c.admit(&[int(1)]), Err(arity(1)));
    assert_eq!(c.admit(&[int(1), int(1), int(1)]), Err(arity(3)));
    assert_eq!(c.admit(&[]), Err(arity(0)));
    let not = |argument| Err(Outcome::Malformed(Malformed::NotInteger { argument }));
    assert_eq!(c.admit(&[int(999), Value::Bool(true)]), not(1));
    let half = Value::from_ratio(qlm_alu::BigRational::new(BigInt::from(1), BigInt::from(2)));
    assert_eq!(c.admit(&[half, int(1)]), not(0));
    // a truth value is the integer 0 or 1, checked by value
    let truth =
        changed(|v| v["inputs"][0] = json!({"type": "integer", "min": "0", "max": "1"})).unwrap();
    assert_eq!(truth.admit(&[int(1), int(1)]), Ok(()));
    assert_eq!(
        truth.admit(&[int(2), int(1)]),
        Err(Outcome::OutsideDomain { argument: 0 })
    );
    // a bound beyond 64 bits is compared exactly
    let wide =
        changed(|v| v["inputs"][0]["max"] = json!("340282366920938463463374607431768211456"))
            .unwrap();
    let at = Value::Int(BigInt::from(1) << 128);
    let over = Value::Int((BigInt::from(1) << 128) + 1);
    assert_eq!(wide.admit(&[at, int(1)]), Ok(()));
    assert_eq!(
        wide.admit(&[over, int(1)]),
        Err(Outcome::OutsideDomain { argument: 0 })
    );
}

fn limits() -> qlm_program::contract::Limits {
    quotient().limits
}

fn contract_for(op: &Operation, calls: &[(Id, ContractId)]) -> Contract {
    Contract {
        program: id(op).unwrap(),
        inputs: (op.inputs.iter())
            .map(|_| qlm_program::contract::Input {
                kind: qlm_program::contract::Type::Integer,
                min: BigInt::from(0),
                max: BigInt::from(9),
            })
            .collect(),
        outputs: vec![qlm_program::contract::Type::Integer; op.outputs.len()],
        limits: limits(),
        calls: calls.iter().copied().collect(),
    }
}

#[test]
fn a_contract_is_checked_against_its_program() {
    let (q, m) = (
        program("arithmetic.quotient"),
        program("arithmetic.multiply"),
    );
    let c = quotient();
    assert_eq!(c.check(&q), Ok(()));
    let other = c.check(&m);
    assert_eq!(
        other,
        Err(ContractError::Program {
            contract: c.program,
            operation: id(&m).unwrap()
        })
    );
    let mut wrong = contract_for(&q, &[]);
    wrong.inputs.pop();
    assert_eq!(
        wrong.check(&q),
        Err(ContractError::Inputs {
            contract: 1,
            operation: 2
        })
    );
    let mut wrong = contract_for(&q, &[]);
    wrong.outputs.push(qlm_program::contract::Type::Integer);
    assert_eq!(
        wrong.check(&q),
        Err(ContractError::Outputs {
            contract: 2,
            operation: 1
        })
    );
    // `calls` must name exactly what the program calls: nothing, for a program that calls nothing
    let extra = contract_for(&q, &[(id(&m).unwrap(), c.id())]);
    assert_eq!(
        extra.check(&q),
        Err(ContractError::Calls {
            missing: vec![],
            extra: vec![id(&m).unwrap()]
        })
    );
    // a program that reads its caller's memory can have no version 1 contract
    let mut reader = q.clone();
    reader.memory = qlm_program::graph::Memory::ReadOnly;
    assert_eq!(
        contract_for(&reader, &[]).check(&reader),
        Err(ContractError::ReadsMemory)
    );
    let mut empty = contract_for(&q, &[]);
    empty.inputs[0].min = BigInt::from(10);
    assert_eq!(empty.check(&q), Err(ContractError::EmptyRange { input: 0 }));
    assert_eq!(
        Contracts::new().insert(empty),
        Err(ContractError::EmptyRange { input: 0 })
    );
}

#[test]
fn nested_calls_are_held_to_the_contracts_their_caller_names() {
    let outer = program("program.josephus");
    let inner = outer.graph.operations.clone();
    assert!(!inner.is_empty());
    let mut all = Contracts::new();
    let mut named = Vec::new();
    for o in &inner {
        let cid = all.insert(contract_for(o, &[])).unwrap();
        named.push((id(o).unwrap(), cid));
    }
    let top = all.insert(contract_for(&outer, &named)).unwrap();
    assert_eq!(all.closed(top, &outer), Ok(()));

    // a dependency missing from `calls`
    let short = contract_for(&outer, &named[1..]);
    let r = short.check(&outer);
    if named[0].0 == named[named.len() - 1].0 {
        assert_eq!(r, Ok(())); // the program calls one program twice
    } else {
        assert_eq!(
            r,
            Err(ContractError::Calls {
                missing: vec![named[0].0],
                extra: vec![]
            })
        );
    }
    // a named contract that is not in the set
    let absent = quotient().id();
    let mut swapped = named.clone();
    swapped[0].1 = absent;
    let top = all.insert(contract_for(&outer, &swapped)).unwrap();
    assert_eq!(
        all.closed(top, &outer),
        Err(ContractError::Unresolved(absent))
    );
    // a named contract that is for another program
    let q = all.insert(quotient()).unwrap();
    assert_eq!(
        all.closed(top, &outer),
        Err(ContractError::Program {
            contract: quotient().program,
            operation: named[0].0
        })
    );
    assert!(all.closed(q, &outer).is_err());
    // the top contract itself absent
    assert_eq!(
        Contracts::new().closed(top, &outer),
        Err(ContractError::Unresolved(top))
    );
}

#[test]
fn execution_errors_are_told_apart() {
    let q = program("arithmetic.quotient");
    let run = |args: &[Value], result_bits, work_bits, store_bits, steps| {
        let alu = Alu::new(Limits::bounded(result_bits, work_bits));
        let mut work = Work::new(steps);
        match exec::call(&q, args, &alu, store_bits, None, &mut work) {
            Ok(v) => Outcome::Success(v),
            Err(e) => Outcome::of_error(&e),
        }
    };
    let l = limits();
    let ok = run(
        &[int(17), int(5)],
        l.result_bits,
        l.work_bits,
        l.store_bits,
        l.total_steps,
    );
    assert_eq!(ok, Outcome::Success(vec![int(3)]));
    assert_eq!(ok.values(), Some(&[int(3)][..]));
    assert_eq!(ok.name(), "success");
    // each limit, reached, is named
    let spent = run(
        &[int(17), int(5)],
        l.result_bits,
        l.work_bits,
        l.store_bits,
        2,
    );
    assert_eq!(spent, Outcome::Exhausted(Limit::TotalSteps));
    assert_eq!((spent.name(), spent.values()), ("exhausted", None));
    let store = run(
        &[int(17), int(5)],
        l.result_bits,
        l.work_bits,
        2,
        l.total_steps,
    );
    assert_eq!(store, Outcome::Exhausted(Limit::StoreBits));
    let arity = run(
        &[int(17)],
        l.result_bits,
        l.work_bits,
        l.store_bits,
        l.total_steps,
    );
    assert_eq!(
        arity,
        Outcome::Malformed(Malformed::Arity {
            expected: 2,
            given: 1
        })
    );

    // by construction, at any depth of nesting
    use qlm_alu::{AluError, AluOp};
    use qlm_program::step::StepError;
    let nested = |e: ExecError| ExecError::Call {
        node: 3,
        error: Box::new(ExecError::Call {
            node: 1,
            error: Box::new(e),
        }),
    };
    let alu = |e| ExecError::Step(StepError::Alu(e));
    let size = || qlm_program::store::StoreError::SizeExceeded {
        bits: 9,
        capacity: 8,
    };
    let cells = || qlm_program::store::StoreError::CapacityExceeded {
        cells: 9,
        capacity: 8,
    };
    let cases = [
        (ExecError::Work, Limit::TotalSteps),
        (
            ExecError::Step(StepError::BudgetExhausted { steps: 4 }),
            Limit::OwnSteps,
        ),
        (
            alu(AluError::ResultTooLarge {
                op: AluOp::Mul,
                bits: 9,
                limit: 8,
            }),
            Limit::ResultBits,
        ),
        (
            alu(AluError::WorkExceeded {
                op: AluOp::Mul,
                bits: 9,
                limit: 8,
            }),
            Limit::WorkBits,
        ),
        // the store's size bound, wherever it is met: a step's write, a register read, a caller memory built
        (ExecError::Step(StepError::Store(size())), Limit::StoreBits),
        (ExecError::Read(size()), Limit::StoreBits),
        (ExecError::Memory(size()), Limit::StoreBits),
        // the store's cell capacity, the same three ways; and a step trace's budget
        (
            ExecError::Step(StepError::Store(cells())),
            Limit::StoreCells,
        ),
        (ExecError::Read(cells()), Limit::StoreCells),
        (ExecError::Memory(cells()), Limit::StoreCells),
        (
            ExecError::Step(StepError::TraceFull { bits: 64 }),
            Limit::TraceBits,
        ),
    ];
    for (e, limit) in cases {
        assert_eq!(Outcome::of_error(&e), Outcome::Exhausted(limit));
        assert_eq!(Outcome::of_error(&nested(e)), Outcome::Exhausted(limit));
    }
    // anything else is a failure that keeps its cause and its path; never "undefined", never a value
    let zero = alu(AluError::DivisionByZero { op: AluOp::Quot });
    assert_eq!(Outcome::of_error(&zero), Outcome::Failed(zero.clone()));
    assert_eq!(
        Outcome::of_error(&nested(zero.clone())),
        Outcome::Failed(nested(zero))
    );
    assert_eq!(
        Outcome::of_error(&ExecError::NoRule { node: 2 }).name(),
        "failed"
    );
    // a nested wrong arity is a failure of the outer program, not a malformed outer call
    let inner_arity = nested(ExecError::Arity {
        expected: 2,
        given: 1,
    });
    assert_eq!(
        Outcome::of_error(&inner_arity),
        Outcome::Failed(inner_arity.clone())
    );
    let names: Vec<_> = [
        Outcome::NoContract,
        Outcome::Undefined,
        Outcome::OutsideDomain { argument: 0 },
    ]
    .iter()
    .map(Outcome::name)
    .collect();
    assert_eq!(names, ["no contract", "undefined", "outside domain"]);
}
