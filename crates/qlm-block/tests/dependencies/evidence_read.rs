use super::*;
#[path = "panel.rs"]
mod panel;
use panel::{probe, Rows};
#[test]
fn dependency_evidence_read() {
    let x = fixture();
    let p = params(&x);
    let eval = |p: &EvidenceParams| -> Result<Rows, String> {
        p.check()?;
        let mut mid = vec![];
        let mut out = vec![];
        for c in x["cases"].as_array().unwrap() {
            let words: Vec<_> = c["history"]
                .as_array()
                .unwrap()
                .iter()
                .map(|u| (n(&u[0]) as u32, Mode::from_name(u[1].as_str().unwrap())))
                .collect();
            let mut g = graph(&words);
            let h = history(&g, p.end).unwrap();
            let pos = position(&mut g, &f(&c["x"]), &f(&c["base"]), &f(&c["story"]));
            let st = state(p, &g, pos).map_err(|e| format!("{e:?}"))?;
            let ev = evidence(p, &h, &st).map_err(|e| format!("{e:?}"))?;
            mid.extend(panel::bits(&st));
            mid.extend(panel::bits(&ev));
            out.extend(panel::bits(
                &mix(p, &f(&c["lp"]), ev).map_err(|e| format!("{e:?}"))?,
            ));
        }
        Ok((mid, out))
    };
    macro_rules! field { ($($k:ident),*)=>{$(
probe("B2.5",stringify!($k),&p,panel::series(&p.$k),|x,v|x.$k=v,eval);
)*}}
    field!(
        vectors,
        bias,
        rec,
        rec_word,
        word_free,
        count,
        gate,
        state_word,
        match1,
        match1_word,
        match2,
        context,
        topic,
        topic_scale,
        fades,
        state_scale
    );
    macro_rules! trust { ($($k:ident),*)=>{$(
probe("B2.5",concat!("trust.",stringify!($k)),&p,panel::series(&p.trust[1].1.$k),|x,v|x.trust[1].1.$k=v,eval);
)*}}
    trust!(recency, count, match1, match2, context);
    for (i, g) in p.state.groups.iter().enumerate() {
        probe(
            "B2.5",
            &format!("group{i}.mean"),
            &p,
            panel::series(&g.mean),
            |x, v| x.state.groups[i].mean = v,
            eval,
        );
        probe(
            "B2.5",
            &format!("group{i}.matrix"),
            &p,
            panel::series(&g.matrix),
            |x, v| x.state.groups[i].matrix = v,
            eval,
        );
    }
    probe(
        "B2.5",
        "scale",
        &p,
        [0., p.scale + 0.01, 0.1],
        |x, v| x.scale = v,
        eval,
    );
    probe(
        "B2.5",
        "floor",
        &p,
        [None, Some(1e-7), Some(0.02)],
        |x, v| x.floor = v,
        eval,
    );
    probe(
        "B2.5",
        "window",
        &p,
        [0, p.window + 1, 1],
        |x, v| x.window = v,
        eval,
    );
    probe(
        "B2.5",
        "state.scale",
        &p,
        panel::series(&p.state.scale),
        |x, v| x.state.scale = v,
        eval,
    );
    probe(
        "B2.5",
        "cleared",
        &p,
        [vec![], vec![1], vec![2, 3]],
        |x, v| x.cleared = v,
        eval,
    );
}
