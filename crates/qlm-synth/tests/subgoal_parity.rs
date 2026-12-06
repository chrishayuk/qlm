//! Sub-goals and refutation (`qlm_synth::subgoal` over `qlm_synth::rows`) agree with their Python
//! reference, the dynamic arm of q-lm `mid/address002.py`, on a fixture exported by q-lm
//! `mid/export_rust_rows.py`: five capabilities acquired from input/output examples (one reads
//! memory); for three tasks, the known value vectors and the domain of the reference's forward
//! pass, every hypothesis for the target, the survivors with their sub-goals, how many hypotheses
//! each operator made and how many survived, and what the rows cost (rows, expansions at 40
//! executions each, logical steps: equal after allowing for one step per call stopped by its
//! allowance, which the two count differently).
//!
//! Not compared: the expansions charged for the hypotheses themselves (the reference refutes
//! known arguments with the same first value together and charges per group; here every
//! hypothesis is one expansion).

use qlm_alu::AluOp;
use qlm_program::graph::Operation;
use qlm_synth::budget::Meter;
use qlm_synth::json::capabilities;
use qlm_synth::rows::{Domain, RowPlan, Rows};
use qlm_synth::subgoal::{hypotheses, target, Allowed, Known};
use qlm_synth::term::Operator;
use serde_json::Value as Json;

fn fnv1a64(data: &[u8]) -> String {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    format!("{h:016x}")
}

fn ints(v: &Json) -> Vec<i64> {
    (v.as_array().unwrap().iter())
        .map(|x| x.as_i64().unwrap())
        .collect()
}

fn text(subgoal: &[Allowed]) -> String {
    let one = |a: &Allowed| {
        let v: Vec<String> = a.values().iter().map(ToString::to_string).collect();
        v.join(",")
    };
    subgoal.iter().map(one).collect::<Vec<_>>().join("|")
}

#[test]
fn hypotheses_agree_with_the_python_reference() {
    let doc: Json = serde_json::from_str(include_str!("fixtures/rows_parity.json")).unwrap();
    let library = capabilities(&doc).unwrap();
    let operations: Vec<Operation> = (doc["operations"].as_array().unwrap().iter())
        .map(|id| library.get(id.as_str().unwrap().parse().unwrap()).unwrap())
        .collect();
    let mut operators = vec![
        (Operator::Alu(AluOp::Add), 2),
        (Operator::Alu(AluOp::Sub), 2),
        (Operator::Read, 1),
    ];
    operators
        .extend((operations.iter().enumerate()).map(|(j, o)| (Operator::Call(j), o.inputs.len())));
    let (mut cases, mut survivors, mut full) = (0, 0, 0);
    for case in doc["cases"].as_array().unwrap() {
        let memories: Vec<Vec<i64>> = (case["memories"].as_array().unwrap().iter())
            .map(ints)
            .collect();
        let memories: Vec<&[i64]> = memories.iter().map(Vec::as_slice).collect();
        let known: Vec<Vec<i64>> = case["known"].as_array().unwrap().iter().map(ints).collect();
        let domain = ints(&case["domain"]);
        let plan = RowPlan {
            domain: Domain {
                lo: domain[0],
                hi: domain[1],
            },
            executions_per_expansion: 40,
            max_rows: 1 << 16,
        };
        let mut rows = Rows::new(&operations, plan).unwrap();
        let mut meter = Meter::new(1 << 30, 1 << 40);
        let known = Known {
            values: &known,
            leaves: case["leaves"].as_u64().unwrap() as usize,
        };
        let goal = target(&ints(&case["target"]));
        let (found, survival) =
            hypotheses(&mut rows, &operators, known, &goal, &memories, &mut meter).unwrap();

        // the reference lists survivors in its own order (grouped by first value): compare as sets
        let mut got: Vec<(usize, usize, Vec<usize>, String)> = (found.iter())
            .map(|h| {
                let o = operators.iter().position(|(op, _)| *op == h.op).unwrap();
                (o, h.position, h.known.clone(), text(&h.subgoal))
            })
            .collect();
        let mut want: Vec<(usize, usize, Vec<usize>, String)> =
            (case["survivors"].as_array().unwrap().iter())
                .map(|s| {
                    let known = ints(&s[2]).into_iter().map(|k| k as usize).collect();
                    let (o, p) = (s[0].as_u64().unwrap(), s[1].as_u64().unwrap());
                    (
                        o as usize,
                        p as usize,
                        known,
                        s[3].as_str().unwrap().to_string(),
                    )
                })
                .collect();
        assert_eq!(got.len(), want.len(), "{}", case["task"]);
        got.sort();
        want.sort_by(|a, b| (a.0, a.1, &a.2).cmp(&(b.0, b.1, &b.2)));
        for (g, w) in got.iter().zip(&want) {
            assert_eq!((g.0, g.1, &g.2), (w.0, w.1, &w.2), "{}", case["task"]);
            // sub-goals in full for some, by hash for the rest
            if w.3.len() == 16 && !w.3.contains('|') {
                assert_eq!(fnv1a64(g.3.as_bytes()), w.3, "{g:?}");
            } else {
                assert_eq!(g.3, w.3);
                full += 1;
            }
            survivors += 1;
        }
        for (s, w) in survival.iter().zip(case["survival"].as_array().unwrap()) {
            assert_eq!(
                ints(w),
                [s.hypotheses as i64, s.survivors as i64],
                "{}",
                case["task"]
            );
        }
        let stats = rows.stats();
        assert_eq!(stats.rows as u64, case["rows"].as_u64().unwrap());
        assert_eq!(stats.expansions, case["row_expansions"].as_u64().unwrap());
        // a call stopped by its allowance: the reference counts one step beyond the allowance, the
        // engine's evaluator counts the allowance. Equal once those calls are counted.
        let cut = case["row_calls_cut"].as_u64().unwrap();
        let want = case["row_steps"].as_u64().unwrap();
        assert_eq!(stats.steps + cut, want, "{}", case["task"]);
        // everything was charged to the one meter: the rows, and one expansion per hypothesis
        let made: u64 = survival.iter().map(|s| s.hypotheses).sum();
        assert_eq!(meter.expansions, stats.expansions + made);
        assert_eq!(meter.work.used, stats.steps);
        cases += 1;
    }
    assert_eq!((cases, survivors, full), (3, 1647, 72));
}
