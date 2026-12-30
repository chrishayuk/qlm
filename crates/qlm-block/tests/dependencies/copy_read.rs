use super::*;
#[path = "panel.rs"]
mod panel;
use panel::{probe, Rows};
#[test]
fn dependency_copy_read() {
    let x = fixture();
    let p = params(&x);
    let end = x["end"].as_u64().unwrap() as u32;
    let eval = |p: &CopyParams| -> Result<Rows, String> {
        p.check()?;
        let mut mid = vec![];
        let mut out = vec![];
        for c in x["cases"].as_array().unwrap() {
            let words: Vec<_> = c["words"]
                .as_array()
                .unwrap()
                .iter()
                .map(|u| {
                    (
                        u[0].as_u64().unwrap() as u32,
                        if u[1] == "observed" {
                            Mode::Observed
                        } else {
                            Mode::Statistical
                        },
                    )
                })
                .collect();
            let mut running = vec![0.; p.rates.len()];
            let mut prev: Option<Vec<f64>> = None;
            let mut q = vec![];
            let mut before: Option<(Option<Reading>, Vec<f64>)> = None;
            for (i, s) in c["steps"].as_array().unwrap().iter().enumerate() {
                if let Some((r, ev)) = &before {
                    running = settle(p, r.as_ref(), words[i].0, ev, &running)?;
                }
                let z = project(p, &nums(&s["state"]))?;
                q.push(match prev {
                    Some(ref b) => address(p, &z, b)?,
                    None => vec![],
                });
                prev = Some(z);
                let ev = nums(&s["evidence"]);
                let r = read(p, &history(&words[..=i], end), &q, &ev, &running)?;
                mid.extend(panel::bits(&running));
                if let Some(ref reading) = r {
                    mid.push(reading.gate.to_bits());
                    mid.extend(panel::bits(&reading.weights));
                }
                out.extend(panel::bits(&mix(p, r.as_ref(), &nums(&s["row"]))?));
                before = Some((r, ev));
            }
        }
        Ok((mid, out))
    };
    let ids = "B1.4,B3.1";
    macro_rules! field { ($($k:ident),*)=>{$(
probe(ids,stringify!($k),&p,panel::series(&p.$k),|x,v|x.$k=v,eval);
)*}}
    field!(
        mean,
        projection,
        address,
        feature_mean,
        feature_scale,
        gate,
        rates
    );
    macro_rules! scalar { ($($k:ident),*)=>{$(
probe(ids,stringify!($k),&p,[0.,p.$k*0.97,0.35],|x,v|x.$k=v,eval);
)*}}
    scalar!(logit_clip, threshold, delta_clip, copy_floor, entropy_floor);
    // the last is near the most that may be added over all words (more is refused: `tests/saved/extremes.rs`)
    let tiny = [0., p.tiny * 0.97, 1e-8];
    probe(ids, "tiny", &p, tiny, |x, v| x.tiny = v, eval);
    probe(
        ids,
        "sources",
        &p,
        [
            vec![],
            vec![Mode::Observed, Mode::Statistical],
            vec![Mode::Statistical],
        ],
        |x, v| x.sources = v,
        eval,
    );
    probe(
        "B5.9",
        "fitted_under",
        &p,
        ["", "qlm-block/copy-read/1", "unsupported"],
        |x, v| x.fitted_under = v.into(),
        eval,
    );
}
