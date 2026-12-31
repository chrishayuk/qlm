use qlm_lexical::{Model, Result, EOS};
#[test]
fn independently_factor_proposed_spelling_and_sum_all_endings() -> Result<()> {
    let path = tempfile::tempdir().unwrap();
    let db = path.path().join("model.db");
    let docs = include_str!("../fixtures/teaching.txt")
        .lines()
        .cycle()
        .take(100)
        .map(str::to_owned)
        .collect::<Vec<_>>();
    let pin = Model::build(&db, &docs)?;
    let m = Model::open(&db, &pin)?;
    let mut n = 0;
    for prompt in [
        "Ada",
        "The",
        "A little",
        "A bright red",
        "A little bird",
        "The happy girl",
        "At dawn",
    ] {
        let offers = m.proposals(prompt)?;
        let mut sum = 0.;
        let prefix = format!("{prompt} ");
        let first = m.predict(prefix.as_bytes())?;
        let start = first
            .iter()
            .take(256)
            .enumerate()
            .filter(|(b, _)| !(*b as u8).is_ascii_whitespace())
            .map(|(_, p)| p)
            .sum::<f64>();
        for p in offers {
            let mut bytes = prefix.as_bytes().to_vec();
            let mut mass = 1.;
            for (i, b) in p.form.bytes().enumerate() {
                mass *= m.predict(&bytes)?[b as usize];
                if i == 0 {
                    mass /= start;
                }
                bytes.push(b);
            }
            let d = m.predict(&bytes)?;
            mass *= [EOS, 9, 10, 12, 13, 32].iter().map(|&b| d[b]).sum::<f64>();
            assert_eq!(mass, p.probability);
            assert_eq!(p.identity, m.prompt_words(&p.form)?[0].identity);
            sum += mass;
            n += 1;
        }
        assert!(sum < 1.);
    }
    assert!(n > 0);
    Ok(())
}
