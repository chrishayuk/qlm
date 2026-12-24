use super::*;
#[path = "panel.rs"]
mod panel;
use panel::{probe, Rows};
#[test]
fn dependency_quantity_scorer() {
    let t = templates();
    let vocab = ["pens", "books", "bought", "lost", "tom"].map(String::from);
    let p = params(&t, vocab.len());
    let cases = json(include_str!("../fixtures/read_scorer/expected.json"));
    let lex = lexicon();
    let eval = |p: &ScorerParams| -> Result<Rows, String> {
        let data = ScorerData::new(
            qlm_block::PolicyIdentity::Caller,
            t.clone(),
            p.clone(),
            &vocab,
            lex.number_words.keys(),
        )?;
        let mut s = TemplateScorer::new(Arc::new(data));
        let mut scores = vec![];
        let mut mass = vec![];
        for c in cases.as_array().unwrap().iter().take(4) {
            let state = qlm_block::transitional::quantity_state(
                &strings::<Vec<_>>(&c["tokens"]),
                &lex,
                &alu(),
            )
            .unwrap();
            let d = derive(&state, &mut s, &config(), &alu()).unwrap();
            scores.extend(panel::bits(&d.scores));
            mass.extend(panel::bits(&d.probs));
        }
        Ok((scores, mass))
    };
    macro_rules! field { ($($k:ident),*)=>{$(
    probe("B1.6",stringify!($k),&p,panel::series(&p.$k),|x,v|x.$k=v,eval);
)*}}
    field!(theta, dense, word_vectors);
    probe(
        "B1.6",
        "word_classes",
        &p,
        [0, 4, 7],
        |x, v| x.word_classes.fill(v),
        eval,
    );
}
