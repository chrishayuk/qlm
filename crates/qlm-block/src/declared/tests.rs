use super::*;

fn uses() -> Reach {
    Reach::Uses {
        relation: "r".into(),
    }
}

#[test]
fn a_shape_is_exactly_the_transform_it_names() {
    let bin = Shape::Within { lo: 2, hi: Some(3) };
    assert_eq!([1, 2, 3, 4].map(|n| bin.of_count(n)), [0.0, 1.0, 1.0, 0.0]);
    let open = Shape::Within { lo: 2, hi: None };
    assert_eq!([1, 2, u64::MAX].map(|n| open.of_count(n)), [0.0, 1.0, 1.0]);
    assert_eq!(Shape::Identity.of_count(3), 3.0);
    assert_eq!(Shape::Ln.of_count(3).to_bits(), 3.0_f64.ln().to_bits());
    assert_eq!(Shape::Ln1p.of_count(2).to_bits(), 2.0_f64.ln_1p().to_bits());
    assert_eq!(Shape::SignedSquare.of_real(-1.5), -2.25);
    assert_eq!(Shape::SignedSquare.of_real(1.5), 2.25);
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
