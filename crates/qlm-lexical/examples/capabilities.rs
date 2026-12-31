//! Public examinations. The answer is read only after proposal generation.
use qlm_lexical::{Model, Result};
use serde_json::json;
fn main() -> Result<()> {
    let tmp = tempfile::tempdir().map_err(|e| e.to_string())?;
    let db = tmp.path().join("model.db");
    let docs = include_str!("../fixtures/teaching.txt")
        .lines()
        .cycle()
        .take(100)
        .map(str::to_owned)
        .collect::<Vec<_>>();
    let pin = Model::build(&db, &docs)?;
    let m = Model::open(&db, &pin)?;
    let names = [
        "flibberwock",
        "Névo",
        "🐦猫",
        "Zarphin",
        "004928",
        "Qxø",
        "unbird",
        "happygate",
    ];
    let mut trials = Vec::new();
    let mut addition = vec![];
    let mut old = Vec::new();
    for w in names {
        assert!(!docs.iter().any(|s| s.contains(w)));
        let prompt = format!("I saw a {w} near the tree. Later I saw a");
        let p = m.proposals(&prompt)?;
        let generated = m.generate(&format!("{prompt} "), 96, None)?;
        let constructed = m.generate("I saw a ", 96, None)?;
        let occurrence = m.prompt_words(&prompt)?[3].clone();
        assert_eq!(&prompt[occurrence.start..occurrence.end], w);
        let score = m.score(w)?;
        assert!(score.bits.is_finite());
        trials.push(json!({"form":w,"bits":score.bits,"offered":p.iter().any(|o|o.form==w),
         "generated_after_observation":generated.text.split_ascii_whitespace().next()==Some(w),
         "constructed_without_observation":constructed.text.split_ascii_whitespace().next()==Some(w)}));
        old.push(occurrence.identity);
        addition.push(format!("I saw a {w} near the tree."));
    }
    let child = Model::append(&db, &pin, &addition)?;
    let learned = Model::open(&db, &child)?;
    for (i, identity) in old.iter().enumerate() {
        let occ = &learned.words(docs.len() + i)?[3];
        assert_eq!(&occ.identity, identity);
        assert_eq!(learned.resolve(occ)?, names[i].as_bytes());
    }
    let mut improved = 0;
    let mut degraded = 0;
    let mut net = 0.;
    // This is retention of training forms, not fresh predictive evidence.
    for doc in docs.iter().take(10) {
        let delta = m.score(doc)?.bits - learned.score(doc)?.bits;
        improved += usize::from(delta > 0.);
        degraded += usize::from(delta < 0.);
        net += delta;
    }
    // Prefix pairs share the final 16 bytes. The varying word moves
    // from third to fourth before the prediction boundary.
    let histories = [
        "amber abcdefghi klmnopqrs A",
        "indigo abcdefghi klmnopqrs B",
        "amber extra abcdefghi klmnopqrs X",
        "indigo extra abcdefghi klmnopqrs Y",
    ]
    .into_iter()
    .cycle()
    .take(100)
    .map(str::to_string)
    .collect::<Vec<_>>();
    let db2 = tmp.path().join("reach.db");
    let rev = Model::build(&db2, &histories)?;
    let reach = Model::open(&db2, &rev)?;
    let mut distances = vec![];
    for i in [0, 2] {
        let prefix = |j: usize| histories[j].as_bytes().split_last().unwrap().1;
        let left = prefix(i);
        let right = prefix(i + 1);
        assert_eq!(&left[left.len() - 16..], &right[right.len() - 16..]);
        let a = reach.predict(left)?;
        let b = reach.predict(right)?;
        distances.push(a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum::<f64>() * 0.5);
    }
    assert!(distances[0] > 0.);
    assert_eq!(distances[1], 0.);
    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({"pin":pin,"child":child,"acquired_identities":old.len(),"trials":trials,
    "training_story_retention":{"improved":improved,"degraded":degraded,"saved_bits":net},
    "address_probe":{"pin":rev,"third_word_tv":distances[0],"fourth_word_tv":distances[1]}})
        )
        .unwrap()
    );
    Ok(())
}
