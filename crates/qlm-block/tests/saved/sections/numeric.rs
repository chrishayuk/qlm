//! The numeric read's own rules: its address table, its programs, its END, and what its scorer asks of the policy.
use super::{made::*, reopen};
use crate::library::library;
use qlm_block::{
    compose::{self, EndPrior, NumericConfigError, NumericReadConfig},
    execution_contracts::MAX_DIGITS,
    sections::{ReadPolicySection, ScorerParamNames},
    *,
};
use serde_json::json;
use std::sync::Arc;

#[test]
fn read_templates_need_their_policy_and_its_parameters() {
    let mut s = all(false);
    s.read_policy = None;
    let e = s.check().unwrap_err().to_string();
    assert!(e.contains("read templates without"), "{e}");
    // misspelt facts and fields are refused, not ignored
    let mut names = serde_json::to_value(read_templates().params).unwrap();
    names["thetas"] = "theta".into();
    assert!(serde_json::from_value::<ScorerParamNames>(names).is_err());

    let t = read_templates();
    let vocab = ["pens".to_string(), "books".to_string()];
    let scorer = |edit: &dyn Fn(&mut ReadPolicySection)| {
        let table = |r: usize, c: usize| parameter(vec![r, c], vec![0.5; r * c]);
        let mut p = ReadPolicySection {
            name: "test/1".into(),
            description: json!({}),
            params: vec![
                ("theta".into(), parameter(vec![1 << 20], vec![0.0; 1 << 20])),
                ("w".into(), table(t.templates.dense.len(), 3)),
                ("classes".into(), parameter(vec![2], vec![4.0, 0.0])),
                ("e".into(), table(2, 3)),
            ],
        };
        edit(&mut p);
        t.scorer(&p, &vocab, []).map(|_| ())
    };
    scorer(&|_| ()).unwrap();
    type Edit = Box<dyn Fn(&mut ReadPolicySection)>;
    let cases: Vec<(&str, Edit)> = vec![
        ("no parameter \"e\"", Box::new(|p| drop(p.params.pop()))),
        ("not a class", Box::new(|p| p.params[2].1.data[0] = 0.5)),
        ("not a table", Box::new(|p| p.params[1].1.shape = vec![36])),
        (
            "wide",
            Box::new(|p| p.params[3].1 = parameter(vec![3, 2], vec![0.5; 6])),
        ),
        ("rows for", Box::new(|p| p.params[1].1.shape[0] += 1)),
        ("theta holds", Box::new(|p| p.params[0].1.data.truncate(1))),
    ];
    for (want, edit) in cases {
        let e = scorer(&*edit).unwrap_err();
        assert!(e.contains(want), "{want}: {e}");
    }
}

/// The numeric read's address table comes back equal, and a read without one has none.
#[test]
fn the_numeric_address_table_comes_back_and_is_absent_without_one() {
    let plain = all(false);
    let back = reopen(&plain).unwrap().numeric.unwrap();
    assert!(back.data.address.is_none());
    let mut with = all(false);
    let vocab = words();
    let p2 = GateParams {
        a: 100.0,
        b: 20000.0,
        s: 2000.0,
        width: 3,
        coarse_len: 2,
        min_lam: 0.1,
    };
    let entries = vec![
        (vec![Some("2"), Some("1"), Some("c4")], 12000, 9500),
        (vec![Some("2"), Some("N"), None], 3000, 10),
        (vec![Some("0"), Some("0"), Some("")], 50000, 2),
    ];
    let value = CountedGate::from_counts(&vocab, entries.clone(), p2).unwrap();
    let boolean = CountedGate::from_counts(&[], entries, p2).unwrap();
    let mut classes = vec![0u32; V1];
    classes[3] = 5;
    with.numeric.as_mut().unwrap().data.address = Some(
        compose::AddressTable::new(
            ["R", "Q", "c1"].map(String::from).to_vec(),
            vec![vec![0, 1, 2], vec![0, 1, 2], vec![]],
            Arc::new(classes),
            Arc::new(value),
            Some(Arc::new(boolean)),
            V1,
        )
        .unwrap(),
    );
    let got = reopen(&with).unwrap();
    assert_eq!(got.numeric, with.numeric);
    assert_ne!(got.numeric, plain.numeric);
    let a = got.numeric.unwrap().data.address.unwrap();
    let key = |k: [Option<&str>; 3]| k.map(|x| x.map(String::from)).to_vec();
    let l = a
        .lam(&key([Some("2"), Some("1"), Some("c4")]), false)
        .unwrap()
        .unwrap();
    // CountedGate's estimate: the coarse key (2, 1) holds only this cell
    let lc = (9500.0 + 100.0) / (12000.0 + 100.0 + 20000.0);
    assert!(
        (l - (9500.0 + 2000.0 * lc) / (12000.0 + 2000.0)).abs() < 1e-12,
        "{l}"
    );
    assert!(a
        .lam(&key([Some("2"), Some("1"), Some("c4")]), true)
        .unwrap()
        .is_some());
}

#[test]
fn numeric_config_refuses_dangling_ids() {
    let mut read = all(false).numeric.unwrap().config.to_json();
    let id = qlm_program::capability::Id::from_bytes([0; 32]);
    read["capabilities"] =
        json!([{"id":id.to_string(),"name":"missing","domain":"any","work":1,"store_bits":64}]);
    assert_eq!(
        NumericReadConfig::from_json_with(&read, None).unwrap_err(),
        NumericConfigError::NoLibrary
    );
    assert_eq!(
        NumericReadConfig::from_json_with(&read, Some(&library().0)).unwrap_err(),
        NumericConfigError::MissingCapability(id)
    );
}

#[test]
fn the_total_of_the_end_prior_is_finite() {
    let mut section = all(false);
    let mut set = |end: f64| {
        let n = section.numeric.as_mut().unwrap();
        n.config.post_n = end;
        n.data.end_prior = EndPrior::new(0., end).unwrap();
        section.clone()
    };
    let said = reopen(&set(f64::MAX)).unwrap_err().to_string();
    assert!(said.contains("finite post_n + a + b"), "{said}");
    let finite = set(f64::MAX / 4.);
    assert_eq!(reopen(&finite).unwrap(), finite);
}

#[test]
fn the_end_prior_is_its_own_and_not_the_gates() {
    for (a, b) in [
        (0., 0.),
        (-1., 2.),
        (1., -1.),
        (0., f64::INFINITY),
        (f64::MAX, f64::MAX),
        (f64::NAN, 1.),
    ] {
        assert!(EndPrior::new(a, b).is_err());
    }
    let mut section = all(false);
    section.numeric.as_mut().unwrap().data.end_prior = EndPrior::new(0., 123.).unwrap();
    assert_eq!(reopen(&section).unwrap(), section);
}

#[test]
fn a_number_words_value_has_a_bounded_number_of_digits() {
    let with = |digits: usize| {
        let mut s = all(false);
        let value = qlm_alu::Value::parse_bounded(&"9".repeat(digits), digits).unwrap();
        let lexicon = &mut s.numeric.as_mut().unwrap().data.lexicon;
        Arc::make_mut(lexicon)
            .number_words
            .insert("big".into(), value);
        s
    };
    let most = with(MAX_DIGITS);
    assert!(reopen(&most).unwrap() == most);
    let said = reopen(&with(MAX_DIGITS + 1));
    let said = said.unwrap_err().to_string();
    assert!(said.contains("4097 characters, limit 4096"), "{said}");
}
