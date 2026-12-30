//! Every table and every setting of a base model, broken in turn in the saved graph: opening refuses it, or gives a
//! model that predicts a distribution. It never panics.
use super::{
    small::{bits, model, words},
    tools::{edited, open, plus, revision, stored},
};
use knotrail::ordered2::{Edit, Value};
use qlm_block::{
    saved::{
        self,
        revision::Revision,
        schema::{name, role, MODEL_ID},
        Opened,
    },
    Policy, Sections, Session,
};
use std::panic::{catch_unwind, AssertUnwindSafe};

const TABLES: [&str; 4] = [
    role::EMBEDDING,
    role::ADDRESS_KEYS,
    role::RELEVANCE,
    role::READOUT,
];
const SETTINGS: [&str; 7] = [
    "width",
    "key_width",
    "top",
    "attention",
    "band_0",
    "band_1",
    "band_2",
];

/// Why the model is refused, or nothing when it predicts.
fn outcome(opened: saved::Result<Opened>, what: &str) -> Option<String> {
    let m = match opened {
        Err(e) => return Some(e.to_string()),
        Ok(o) => o.model,
    };
    let mut s = Session::new(&m, Policy::Threshold, 3).unwrap();
    for t in [1, 2, 1] {
        let p: f64 = s.next_log_probs().iter().map(|l| l.exp()).sum();
        assert!((p - 1.0).abs() < 1e-9, "{what}: probabilities sum to {p}");
        s.push(t);
    }
    None
}
/// The outcome after this edit.
fn after(what: &str, edit: impl Fn(&Revision<'_>) -> Edit) -> Option<String> {
    let (mut store, at) = stored(&model(), &Sections::default(), &words());
    let edit = edit(&revision(&store, at));
    let next = edited(&mut store, at, &[edit]);
    catch_unwind(AssertUnwindSafe(|| outcome(open(&store, next), what)))
        .unwrap_or_else(|_| panic!("{what}: a panic, not a refusal"))
}

#[test]
fn a_table_of_another_size_is_refused() {
    for table in TABLES {
        for n in [0_u64, 1, 2, u64::MAX, u64::MAX / 8 + 1] {
            let what = format!("{table} of {n} rows");
            let said = after(&what, |s| {
                plus(
                    s,
                    s.one(MODEL_ID, table).unwrap(),
                    name::ROWS,
                    Value::Uint(n),
                )
            });
            let same = table == role::RELEVANCE && n == 2;
            assert_eq!(said.is_none(), same, "{what}: {said:?}");
        }
        for bytes in [0, 1, 8, 24] {
            let what = format!("{table} of {bytes} bytes");
            let few = vec![0; bytes];
            let said = after(&what, |s| {
                let block = s.uses(s.one(MODEL_ID, table).unwrap(), role::BLOCK);
                plus(s, block.unwrap()[0], name::VALUES, Value::Bytes(&few))
            });
            assert!(said.is_some(), "{what} opened");
        }
        let what = format!("no {table}");
        let said = after(&what, |s| {
            let row = s.graph.row(MODEL_ID).unwrap();
            let edge = row.uses().iter().find(|u| u.record.label == table);
            Edit::RemoveEdge(edge.unwrap().id)
        });
        assert!(said.is_some(), "{what} opened");
    }
}

#[test]
fn a_setting_of_another_value_is_refused_or_gives_a_distribution() {
    let values = [
        Value::Uint(0),
        Value::Uint(1),
        Value::Uint(u64::MAX),
        Value::Uint(u64::MAX / 2 + 1),
        Value::Int(-1),
        Value::Text("2"),
        Value::Bool(true),
        Value::Bool(false),
        Value::Float(2.),
    ];
    let mut refused = 0;
    for setting in SETTINGS {
        for value in values {
            let what = format!("{setting} = {value:?}");
            let said = after(&what, |s| plus(s, MODEL_ID, setting, value));
            refused += usize::from(said.is_some());
        }
    }
    assert!(refused > 0);
    // and the model that nobody broke predicts
    let (store, at) = stored(&model(), &Sections::default(), &words());
    let whole = open(&store, at).unwrap();
    assert_eq!(bits(&whole.model), bits(&model()));
    assert_eq!(outcome(Ok(whole), "whole"), None);
}
