use super::*;

fn uses() -> Reach {
    Reach::Uses {
        relation: "r".into(),
    }
}

fn value(outcome: Outcome) -> f64 {
    match outcome {
        Outcome::Value(x) => x,
        Outcome::Absent => panic!("absent"),
    }
}

fn subject_path(relation: &str) -> Path {
    Path::new(Origin::Subject, vec![Step::out(relation)])
}

fn sum(of: Feature) -> Feature {
    let over = subject_path("r");
    Feature::new(
        Quantity::Sum {
            over,
            of: Box::new(of),
        },
        Shape::Identity,
    )
}

/// One over a number, and of zero nothing: never an infinity.
#[test]
fn a_reciprocal_of_zero_is_absent() {
    assert_eq!(Shape::Reciprocal.of_count(4), Outcome::Value(0.25));
    assert_eq!(Shape::Reciprocal.of_real(-2.0), Outcome::Value(-0.5));
    assert_eq!(Shape::Reciprocal.of_count(0), Outcome::Absent);
    assert_eq!(Shape::Reciprocal.of_real(0.0), Outcome::Absent);
    assert_eq!(Shape::Reciprocal.of_real(-0.0), Outcome::Absent);
}

/// A sum adds one feature that reads the graph alone. It is one level: no sum, product or engine input inside
/// it, and it is no factor of a product. What it adds is checked as any feature is.
#[test]
fn a_sum_is_one_level_over_the_graph_alone() {
    let count = || {
        Feature::new(
            Quantity::Count(Reach::Path(subject_path("s"))),
            Shape::Reciprocal,
        )
    };
    let plain = sum(count());
    assert_eq!(plain.check(), Ok(()));
    let unit = Feature::new(Quantity::Unit, Shape::Identity);
    let input = Feature::new(Quantity::Input(EngineInput::Rarity), Shape::Identity);
    let product = Feature::new(
        Quantity::Product(Box::new(unit.clone()), Box::new(count())),
        Shape::Identity,
    );
    for inner in [plain.clone(), product, input] {
        assert_eq!(sum(inner).check(), Err(Undeclarable::Sum));
    }
    let factor = Quantity::Product(Box::new(plain.clone()), Box::new(unit.clone()));
    assert_eq!(
        Feature::new(factor, Shape::Identity).check(),
        Err(Undeclarable::Sum)
    );
    // a sum is no count, so it has no bin; and what it adds is checked too
    let mut binned = plain.clone();
    binned.shape = Shape::Within { lo: 1, hi: None };
    assert_eq!(binned.check(), Err(Undeclarable::Bin));
    let empty = Feature::new(
        Quantity::Count(Reach::Path(subject_path(""))),
        Shape::Identity,
    );
    assert_eq!(sum(empty).check(), Err(Undeclarable::Relation));
    let picked = Path::new(Origin::Picked, vec![Step::out("s")]);
    let misplaced = Feature::new(Quantity::Count(Reach::Path(picked)), Shape::Identity);
    assert_eq!(sum(misplaced).check(), Err(Undeclarable::Origin));
    // its paths are the one it goes over and the ones of what it adds, and their steps are its charge
    assert_eq!(plain.paths().count(), 2);
    assert_eq!(plain.steps(), 2);
    // the subject of what it adds is a reached node: only the path it goes over says whether it reads a candidate
    assert!(plain.reads_candidate());
    let open = Path::new(Origin::Open, vec![Step::back("r")]);
    let of_position = Feature::new(
        Quantity::Sum {
            over: open,
            of: Box::new(count()),
        },
        Shape::Identity,
    );
    assert!(!of_position.reads_candidate());
    // one spelling
    let spelled = serde_json::to_value(&plain).unwrap();
    assert_eq!(
        spelled,
        serde_json::json!({"of": {"sum": {
            "over": {"from": "subject", "steps": [{"relation": "r", "way": "out", "times": "once"}], "keep": null},
            "of": {"of": {"count": {"path": {"from": "subject", "steps": [
                {"relation": "s", "way": "out", "times": "once"}], "keep": null}}}, "shape": "reciprocal"}}},
            "shape": "identity"})
    );
    assert_eq!(serde_json::from_value::<Feature>(spelled).unwrap(), plain);
}

#[test]
fn a_shape_is_exactly_the_transform_it_names() {
    let bin = Shape::Within { lo: 2, hi: Some(3) };
    assert_eq!(
        [1, 2, 3, 4].map(|n| value(bin.of_count(n))),
        [0.0, 1.0, 1.0, 0.0]
    );
    let open = Shape::Within { lo: 2, hi: None };
    assert_eq!(
        [1, 2, u64::MAX].map(|n| value(open.of_count(n))),
        [0.0, 1.0, 1.0]
    );
    assert_eq!(value(Shape::Identity.of_count(3)), 3.0);
    assert_eq!(
        value(Shape::Ln.of_count(3)).to_bits(),
        3.0_f64.ln().to_bits()
    );
    assert_eq!(
        value(Shape::Ln1p.of_count(2)).to_bits(),
        2.0_f64.ln_1p().to_bits()
    );
    assert_eq!(value(Shape::SignedSquare.of_real(-1.5)), -2.25);
    assert_eq!(value(Shape::SignedSquare.of_real(1.5)), 2.25);
}

#[test]
fn a_declaration_is_checked_before_anything_reads_it() {
    let count = || Feature::new(Quantity::Count(uses()), Shape::Identity);
    let rarity = || Feature::new(Quantity::Input(EngineInput::Rarity), Shape::Identity);
    let product = |a, b| Feature::new(Quantity::Product(Box::new(a), Box::new(b)), Shape::Ln);
    assert_eq!(count().check(), Ok(()));
    assert_eq!(product(count(), rarity()).check(), Ok(()));
    // no expression language: a product's factors are not products
    let nested = product(product(count(), rarity()), rarity());
    assert_eq!(nested.check(), Err(Undeclarable::NestedProduct));
    // a bin is of a count, and its ends are in order
    let bin = |lo, hi| Shape::Within { lo, hi: Some(hi) };
    assert_eq!(
        Feature::new(rarity().of, bin(0, 1)).check(),
        Err(Undeclarable::Bin)
    );
    assert_eq!(
        Feature::new(count().of, bin(2, 1)).check(),
        Err(Undeclarable::Bin)
    );
    let mut binned = product(count(), rarity());
    binned.shape = bin(0, 1);
    assert_eq!(binned.check(), Err(Undeclarable::Bin));
    // a factor is checked too
    let bad = Feature::new(rarity().of, bin(0, 1));
    assert_eq!(product(count(), bad).check(), Err(Undeclarable::Bin));
    let unnamed = Feature::new(
        Quantity::Distinct {
            relation: String::new(),
        },
        Shape::Identity,
    );
    assert_eq!(unnamed.check(), Err(Undeclarable::Relation));
    let matched = |relation: &str| {
        Feature::new(
            Quantity::Measure {
                reach: uses(),
                pick: Pick::Longest {
                    relation: relation.into(),
                },
                measure: Measure::Steps,
            },
            Shape::Identity,
        )
    };
    assert_eq!(matched(qlm_wgraph::occurrence::MATCH).check(), Ok(()));
    assert_eq!(
        matched("other.match").check(),
        Err(Undeclarable::Match("other.match".into()))
    );
}

#[test]
fn what_a_declaration_reads_is_found_through_its_factors() {
    let odds = Feature::new(Quantity::Input(EngineInput::NativeOdds), Shape::Identity);
    let count = Feature::new(Quantity::Count(uses()), Shape::Identity);
    let open = Path::new(
        Origin::Open,
        vec![Step::back(qlm_wgraph::sequence::IN_SENTENCE)],
    );
    let segment = Feature::new(Quantity::Count(Reach::Path(open)), Shape::Ln1p);
    let run = Feature::new(
        Quantity::Measure {
            reach: Reach::Linked {
                relation: "s".into(),
            },
            pick: Pick::Latest,
            measure: Measure::Match {
                relation: qlm_wgraph::occurrence::MATCH.into(),
            },
        },
        Shape::Identity,
    );
    assert!(odds.reads_odds() && !odds.reads_candidate() && !odds.reads_match());
    assert!(count.reads_candidate() && !count.reads_odds());
    assert!(!segment.reads_candidate() && segment.relations().next().is_none());
    assert!(run.reads_match() && !run.reads_candidate());
    let both = Feature::new(
        Quantity::Product(Box::new(count), Box::new(run)),
        Shape::Identity,
    );
    assert!(both.reads_candidate() && both.reads_match() && !both.reads_odds());
    assert_eq!(both.relations().collect::<Vec<_>>(), ["r", "s"]);
}

#[test]
fn a_declaration_has_one_spelling() {
    let f = Feature::new(
        Quantity::Measure {
            reach: uses(),
            pick: Pick::Latest,
            measure: Measure::Steps,
        },
        Shape::Within { lo: 3, hi: Some(4) },
    );
    let spelled = serde_json::to_value(&f).unwrap();
    assert_eq!(
        spelled,
        serde_json::json!({
            "of": {"measure": {"reach": {"uses": {"relation": "r"}}, "pick": "latest", "measure": "steps"}},
            "shape": {"within": {"lo": 3, "hi": 4}}
        })
    );
    assert_eq!(serde_json::from_value::<Feature>(spelled).unwrap(), f);
    // every part is written, and an unknown key is refused
    let plain = Feature::new(Quantity::Unit, Shape::Identity);
    assert_eq!(
        serde_json::to_value(&plain).unwrap(),
        serde_json::json!({"of": "unit", "shape": "identity"})
    );
    let extra = serde_json::json!({"of": "unit", "shape": "identity", "anchor": "candidate"});
    assert!(serde_json::from_value::<Feature>(extra).is_err());
}
