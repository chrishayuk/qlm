use super::*;
#[path = "panel.rs"]
mod panel;
use panel::{probe, Rows};
#[test]
fn dependency_graph_reads() {
    let m = models().remove(0).1;
    let prompt = bench_data::sentence(8, m.v, 4);
    let eval = |m: &Model| -> Result<Rows, String> {
        let a = run(m, ReadPath::Array, &prompt, 12);
        let g = run(m, ReadPath::Graph { max_tokens: 32 }, &prompt, 12);
        assert_eq!(a, g);
        Ok((
            a.iter().flat_map(|x| x.1.clone()).collect(),
            g.into_iter().flat_map(|x| x.0).collect(),
        ))
    };
    let ids = "B1.5,B5.2,B5.6";
    probe(
        ids,
        "temperature",
        &m,
        [1., 0.71, 0.25],
        |m, v| m.attention.weighting = Weighting::Softmax { temp: v },
        eval,
    );
    probe(
        ids,
        "selection",
        &m,
        [
            Selection::Positive,
            Selection::TopK(2),
            Selection::PositiveTopK(1),
        ],
        |m, v| m.attention.selection = v,
        eval,
    );
    probe(
        ids,
        "window",
        &m,
        [Some(0), Some(6), Some(1)],
        |m, v| m.attention.candidates.window = v,
        eval,
    );
    for field in ["start", "self_node"] {
        let mut alt = m.clone();
        if field == "start" {
            alt.attention.candidates.start = false;
        } else {
            alt.attention.candidates.self_node = false;
        }
        assert_eq!(eval(&m), eval(&m));
        assert_eq!(eval(&alt), eval(&alt));
        assert_ne!(eval(&m), eval(&alt));
    }
}
