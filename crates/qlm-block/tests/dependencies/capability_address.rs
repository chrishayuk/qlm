use super::*;
#[path = "panel.rs"]
mod panel;
use panel::{probe, Rows};
#[test]
fn dependency_capability_address() {
    let rows = records(&evidence().train, false);
    let base = (rows, 0.5, all_families());
    let eval =
        |(rows, smoothing, f): &(Vec<CapabilityRecord>, f64, Vec<String>)| -> Result<Rows, String> {
            let table =
                fit_capability_address(rows, *smoothing, f).map_err(|e| format!("{e:?}"))?;
            let mut scores = vec![];
            let mut winners = vec![];
            for s in &evidence().train {
                let sc = table.log_scores(&s.all, &s.candidates);
                winners.push(
                    (0..sc.len())
                        .max_by(|&i, &j| sc[i].total_cmp(&sc[j]))
                        .unwrap() as u64,
                );
                scores.extend(panel::bits(&sc));
            }
            Ok((scores, winners))
        };
    probe(
        "B1.8",
        "smoothing",
        &base,
        [0., 0.51, 3.],
        |x, v| x.1 = v,
        eval,
    );
    probe(
        "B1.8",
        "families",
        &base,
        [vec![], base.2[1..].to_vec(), families(INPUT_FAMILIES)],
        |x, v| x.2 = v,
        eval,
    );
    probe(
        "B1.8",
        "records",
        &base,
        [
            vec![],
            base.0[1..].to_vec(),
            base.0[..base.0.len() / 2].to_vec(),
        ],
        |x, v| x.0 = v,
        eval,
    );
}
