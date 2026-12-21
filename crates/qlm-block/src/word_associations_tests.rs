use super::*;

fn entry(row: u32, stories: u32, lift: f64) -> Related {
    Related { row, stories, lift }
}

/// Five words in two classes: word 0 gives no evidence, words 1 and 2 have entries, word 3 has none, word 4 is the
/// unknown row.
fn parts() -> Parts {
    Parts {
        limit: 3,
        unknown: Some(4),
        class: vec![0, 0, 1, 1, 0],
        class_lift: vec![0.1, 0.2, 0.3, 0.4],
        evidence: vec![false, true, true, true, false],
        starts: vec![0, 0, 2, 3, 3, 3],
        entries: vec![entry(0, 3, 0.5), entry(3, 0, -1.0), entry(1, 2, 0.7)],
    }
}

#[test]
fn a_pair_has_its_entry_and_its_classes_value() {
    let t = WordAssociations::new(parts()).unwrap();
    assert_eq!(t.classes(), 2);
    assert_eq!(t.related(1), [entry(0, 3, 0.5), entry(3, 0, -1.0)]);
    assert_eq!(t.related(2), [entry(1, 2, 0.7)]);
    // the evidence's class comes first, so the two directions differ
    assert_eq!(t.unlisted(1, 2), Some(0.2));
    assert_eq!(t.unlisted(2, 1), Some(0.3));
    assert_eq!(t.unlisted(1, 0), Some(0.1), "given for a listed pair too");
    // a word without entries still has its classes' value; a word that gives no evidence has neither
    assert!(t.related(3).is_empty());
    assert_eq!(t.unlisted(3, 2), Some(0.4));
    for row in [0, 4, 5, u32::MAX] {
        assert!(t.related(row).is_empty(), "{row}");
        assert_eq!(t.unlisted(row, 2), None, "{row}");
    }
    for other in [1, 4, 5, u32::MAX] {
        assert_eq!(t.unlisted(1, other), None, "{other}");
    }
}

#[test]
fn parts_that_make_no_table_are_refused() {
    type Change = fn(&mut Parts);
    let cases: [(Change, Invalid); 15] = [
        (|p| p.class.clear(), Invalid::Length("evidence")),
        (|p| p.evidence.truncate(4), Invalid::Length("evidence")),
        (|p| p.starts.truncate(5), Invalid::Length("starts")),
        (|p| p.class_lift.truncate(3), Invalid::Length("class lift")),
        (
            |p| p.limit = 2,
            Invalid::Limit {
                limit: 2,
                entries: 3,
            },
        ),
        (|p| p.class[3] = 2, Invalid::Class { row: 3 }),
        (
            |p| p.class_lift[1] = f64::NAN,
            Invalid::NotFinite("class lift"),
        ),
        (
            |p| p.entries[1].lift = f64::NEG_INFINITY,
            Invalid::NotFinite("lift"),
        ),
        (|p| p.starts = vec![0, 2, 1, 3, 3, 3], Invalid::Starts),
        (|p| p.starts[5] = 2, Invalid::Starts),
        (|p| p.evidence[1] = false, Invalid::Evidence { row: 1 }),
        (|p| p.evidence[4] = true, Invalid::Evidence { row: 4 }),
        (
            |p| p.entries.swap(0, 1),
            Invalid::Entry { row: 1, other: 0 },
        ),
        (
            |p| p.entries[1].row = 4,
            Invalid::Entry { row: 1, other: 4 },
        ),
        (
            |p| p.entries[2].row = 2,
            Invalid::Entry { row: 2, other: 2 },
        ),
    ];
    for (change, want) in cases {
        let mut p = parts();
        change(&mut p);
        assert_eq!(WordAssociations::new(p), Err(want));
    }
}
