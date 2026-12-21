use super::*;

const WORDS: [&str; 7] = [".", "the", "park", "swing", "sick", "<unk>", "doctor"];

type Documents = Vec<Vec<u32>>;
const END: u32 = 7;

fn slices(docs: &Documents) -> Vec<&[u32]> {
    docs.iter().map(Vec::as_slice).collect()
}

fn vocab() -> Vec<String> {
    WORDS.map(String::from).to_vec()
}

fn docs(stories: &[&str]) -> Documents {
    let id = |w: &str| WORDS.iter().position(|x| *x == w).unwrap_or(5) as u32;
    // one END before the document and one after each sentence, as the text is encoded
    let sentence = |s: &str| -> Vec<u32> { s.split_whitespace().map(id).chain([END]).collect() };
    (stories.iter())
        .map(|s| {
            [END]
                .into_iter()
                .chain(s.split('/').flat_map(sentence))
                .collect()
        })
        .collect()
}

fn corpus() -> Documents {
    docs(&[
        "the park . / the swing swing .",
        "the park the swing .",
        "the doctor . / the sick zorp .",
        "the doctor the sick .",
        "the park the doctor .",
        "the .",
    ])
}

fn settings(entries: usize) -> Settings {
    Settings {
        forms: Forms::Letters,
        common: 2,
        smoothing: 5.0,
        class_smoothing: 1.0,
        classes: 2,
        rounds: 9,
        limits: Limits {
            stories: 6,
            pairs: 1000,
            entries,
        },
    }
}

const CLASS: [u16; 7] = [0, 0, 1, 1, 1, 0, 1];

fn made(docs: &Documents, s: &Settings) -> Result<(WordAssociations, Measured)> {
    let gives = evidence(&vocab(), &occurrences(&slices(docs), 7)?, s.forms, s.common);
    let counted = Counted::new(&slices(docs), &gives, s.limits, &|| false)?;
    table(&counted, gives, Some(5), CLASS.to_vec(), s, &|| false)
}

#[test]
fn evidence_is_a_word_of_letters_that_is_not_common() {
    let counts = occurrences(&slices(&corpus()), 7).unwrap();
    assert_eq!(counts, [8, 11, 3, 3, 2, 1, 3]);
    let gives = |common| evidence(&vocab(), &counts, Forms::Letters, common);
    assert_eq!(gives(0), [false, true, true, true, true, false, true]);
    assert_eq!(gives(2), [false, false, true, true, true, false, true]);
    assert_eq!(gives(3), [false, false, false, true, true, false, true]);
    let any = evidence(&vocab(), &counts, Forms::Any, 0);
    assert_eq!(any, [true, true, true, true, true, false, true]);
}

/// Every count and value against the definition, computed without the rows, lists and pools of the count.
#[test]
fn the_table_is_its_definition_over_every_pair() {
    let docs = corpus();
    let (t, m) = made(&docs, &settings(100)).unwrap();
    let gives = [false, false, true, true, true, false, true];
    let holds = |s: &Vec<u32>, w: usize| s.iter().any(|&x| x as usize == w);
    let n = |a: usize, b: usize| {
        let both = docs.iter().filter(|s| holds(s, a) && holds(s, b)).count();
        if gives[a] && a != b {
            both as f64
        } else {
            0.0
        }
    };
    let of = |test: &dyn Fn(usize, usize) -> bool| -> f64 {
        let pairs = (0..7).flat_map(|a| (0..7).map(move |b| (a, b)));
        pairs
            .filter(|&(a, b)| test(a, b))
            .map(|(a, b)| n(a, b))
            .sum()
    };
    let total = of(&|_, _| true);
    assert_eq!(m.pairs as f64, total);
    assert_eq!((m.stories, m.evidence), (6, 4));
    let mut listed = 0;
    for a in 0..7 {
        for b in 0..7 {
            let found = t.related(a as u32).iter().find(|e| e.row == b as u32);
            if !gives[a] || a == b || b == 5 {
                assert_eq!((found, t.unlisted(a as u32, b as u32)), (None, None));
                continue;
            }
            let expected = of(&|x, _| x == a) * of(&|_, y| y == b) / total;
            let (p, q) = (CLASS[a], CLASS[b]);
            let held = of(&|x, y| CLASS[x] == p && CLASS[y] == q);
            let chance = of(&|x, _| CLASS[x] == p) * of(&|_, y| CLASS[y] == q) / total;
            let like = (held + 1.0) / (chance + 1.0);
            let want = ((n(a, b) + 5.0 * like) / (expected + 5.0)).ln();
            let class = t.unlisted(a as u32, b as u32).unwrap();
            assert!((class - like.ln()).abs() < 1e-12);
            let e = found.unwrap_or_else(|| panic!("{a} {b}"));
            assert_eq!(f64::from(e.stories), n(a, b));
            assert!((e.lift - want).abs() < 1e-12, "{a} {b}");
            listed += 1;
        }
    }
    assert_eq!(listed, m.entries);
    // park and swing share two stories; park and sick none, and that is an entry too
    let park = t.related(2);
    assert_eq!(park.iter().find(|e| e.row == 3).unwrap().stories, 2);
    let sick = park.iter().find(|e| e.row == 4).unwrap();
    assert!(sick.stories == 0 && sick.lift < t.unlisted(2, 4).unwrap());
}

#[test]
fn a_smaller_table_holds_the_entries_that_tell_most() {
    let docs = corpus();
    let (full, all) = made(&docs, &settings(100)).unwrap();
    let gives = evidence(
        &vocab(),
        &occurrences(&slices(&docs), 7).unwrap(),
        Forms::Letters,
        2,
    );
    let c = Counted::new(&slices(&docs), &gives, settings(1).limits, &|| false).unwrap();
    let mut ranked: Vec<(f64, u32, Related)> = (0..7u32)
        .flat_map(|a| full.related(a).iter().map(move |e| (a, *e)))
        .map(|(a, e)| {
            let expected =
                c.given[a as usize] as f64 * c.received[e.row as usize] as f64 / c.pairs as f64;
            let off = e.lift - full.unlisted(a, e.row).unwrap();
            (expected * off * off, a, e)
        })
        .collect();
    ranked.sort_by(|x, y| {
        y.0.total_cmp(&x.0)
            .then((x.1, x.2.row).cmp(&(y.1, y.2.row)))
    });
    for limit in [0, 1, 5, all.entries] {
        let (t, m) = made(&docs, &settings(limit)).unwrap();
        assert_eq!(m.entries, limit);
        assert_eq!(t.parts().class_lift, full.parts().class_lift);
        let mut want: Vec<(u32, Related)> = ranked[..limit].iter().map(|r| (r.1, r.2)).collect();
        want.sort_by_key(|(a, e)| (*a, e.row));
        let got: Vec<(u32, Related)> = (0..7)
            .flat_map(|a| t.related(a).iter().map(move |e| (a, *e)))
            .collect();
        assert_eq!(got, want, "{limit}");
    }
}

#[test]
fn a_story_counts_a_pair_once_and_stories_do_not_mix() {
    let one = docs(&["the park park . / swing park swing ."]);
    let two = docs(&["the park . / the park .", "swing . / swing ."]);
    let mut s = settings(100);
    s.common = 0;
    let count = |d: &Documents| {
        let gives = evidence(
            &vocab(),
            &occurrences(&slices(d), 7).unwrap(),
            Forms::Letters,
            0,
        );
        Counted::new(&slices(d), &gives, s.limits, &|| false)
            .unwrap()
            .row(2)
    };
    assert_eq!(count(&one), [1, 1, 0, 1, 0, 0, 0]);
    assert_eq!(count(&two), [1, 1, 0, 0, 0, 0, 0]);
}

#[test]
fn a_count_beyond_its_budget_or_without_a_pair_is_refused() {
    let d = corpus();
    let with = |change: fn(&mut Settings)| {
        let mut s = settings(9);
        change(&mut s);
        made(&d, &s).unwrap_err()
    };
    assert!(matches!(
        with(|s| s.limits.stories = 5),
        Refusal::Stories { limit: 5, found: 6 }
    ));
    let pairs = made(&d, &settings(9)).unwrap().1.pairs;
    assert!(
        matches!(with(|s| s.limits.pairs = 1), Refusal::Pairs { limit: 1, found } if found == pairs)
    );
    assert!(matches!(with(|s| s.common = 7), Refusal::NoPairs));
    assert!(matches!(
        with(|s| s.smoothing = 0.0),
        Refusal::Setting("smoothing")
    ));
    assert!(matches!(
        with(|s| s.class_smoothing = f64::NAN),
        Refusal::Setting("class_smoothing")
    ));
    assert!(matches!(
        with(|s| s.classes = 1),
        Refusal::Table(Invalid::Class { row: 2 })
    ));
    assert!(matches!(
        occurrences(&[&[1, 9]], 7),
        Err(Refusal::Word { story: 0, id: 9 })
    ));
    let gives = evidence(
        &vocab(),
        &occurrences(&slices(&d), 7).unwrap(),
        Forms::Letters,
        2,
    );
    let limits = settings(9).limits;
    assert!(matches!(
        Counted::new(&slices(&d), &gives, limits, &|| true),
        Err(Refusal::Cancelled)
    ));
    let counted = Counted::new(&slices(&d), &gives, limits, &|| false).unwrap();
    let stopped = table(
        &counted,
        gives,
        Some(5),
        CLASS.to_vec(),
        &settings(9),
        &|| true,
    );
    assert!(matches!(stopped, Err(Refusal::Cancelled)));
}
