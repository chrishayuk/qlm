//! The explain report: one prediction, stage by stage.

use super::text::word;
use super::{fail, Loaded};

/// A distance band as the distances it covers: bands [1, 3, 7] are "1", "2-3", "4-7", "8+".
fn band_name(l: &Loaded, b: usize) -> String {
    let e = l.m.address.bands;
    if b == 3 {
        return format!("{}+", e[2] + 1);
    }
    let lo = if b == 0 { 1 } else { e[b - 1] + 1 };
    if lo == e[b] {
        format!("{lo}")
    } else {
        format!("{lo}-{}", e[b])
    }
}

/// Print every stage of one next-word prediction ([`qlm_block::Model::explain`]).
/// With `attend` (a 1-based position, as printed), the engine's route is replaced by weight 1 on
/// that earlier word ([`qlm_block::Model::explain_with_route`]): an intervention on attention.
pub(super) fn explain(l: &Loaded, prefix: &[usize], k: usize, attend: Option<usize>) {
    let m = &l.m;
    let e = match attend {
        None => m.explain(prefix),
        Some(j) => {
            if j == 0 || j > prefix.len() {
                fail("--attend takes a position of the prefix (1-based, as printed)");
            }
            let route = vec![qlm_block::Slot {
                node: j - 1,
                weight: 1.0,
            }];
            m.explain_with_route(prefix, &route)
        }
    }
    .unwrap_or_else(|err| fail(&err));
    println!(
        "prefix   {}",
        prefix
            .iter()
            .map(|&x| word(l, x))
            .collect::<Vec<_>>()
            .join(" ")
    );
    println!(
        "query    {} (the current word), predicting word {}",
        word(l, e.query),
        e.t + 1
    );
    if let Some(j) = attend {
        println!(
            "intervention   attention replaced: weight 1 on position {j} ({}), 0 on every other word",
            word(l, prefix[j - 1])
        );
    }

    // 1. where to look
    if !m.arm.attention {
        println!("\nwhere to look   this model has no attention");
    } else if e.candidates.is_empty() {
        println!("\nwhere to look   no earlier word to read yet");
    } else {
        println!(
            "\nwhere to look   score = content + distance + by-query; weight = the engine's {}",
            m.attention.to_json()["weighting"]
                .as_str()
                .unwrap_or("weighting")
        );
        println!(
            "  {:>3}  {:<12} {:>4} {:>5}  {:>8} {:>9} {:>9} {:>8}  {:>7}",
            "pos", "word", "dist", "band", "content", "distance", "by-query", "score", "weight"
        );
        for c in &e.candidates {
            println!(
                "  {:>3}  {:<12} {:>4} {:>5}  {:>+8.3} {:>+9.3} {:>+9.3} {:>+8.3}  {:>6.1}% {}",
                c.node + 1,
                word(l, c.token),
                c.dist,
                band_name(l, c.band),
                c.content,
                c.distance,
                c.by_query,
                c.score,
                100.0 * c.weight,
                "#".repeat((c.weight * 40.0).round() as usize)
            );
        }
        println!(
            "  {} candidates; effective reads {:.2} (entropy {:.2} bits)",
            e.candidates.len(),
            e.effective_reads,
            e.entropy_bits
        );
    }

    // 2. what it reads
    let near = e.nearest_to_read(m, 6);
    if !near.is_empty() {
        let rn = e.read.iter().map(|a| a * a).sum::<f64>().sqrt();
        println!("\nwhat it reads   the weighted blend of those words' vectors (length {rn:.3})");
        println!(
            "  closest words to the blend (cosine): {}",
            near.iter()
                .map(|&(w, c)| format!("{} {c:.2}", word(l, w)))
                .collect::<Vec<_>>()
                .join(", ")
        );
    }

    // 3. how it is used, and the prediction with the read removed (recomputed)
    let (p, p0) = (probs(e.probs()), probs(e.probs_without_read()));
    println!("\nnext word       logit = current word + read + bias");
    println!(
        "  {:<12} {:>7}  {:>8} {:>8} {:>8}  {:>12}",
        "word", "p", "current", "read", "bias", "without read"
    );
    for c in qlm_block::explain::top(&p, k) {
        let [zc, zr, zb] = e.contributions(m, c);
        print!(
            "  {:<12} {:>6.2}%  {:>+8.3} {:>+8.3}",
            word(l, c),
            100.0 * p[c],
            zc,
            zr
        );
        println!(" {:>+8.3}  {:>11.2}%", zb, 100.0 * p0[c]);
    }
    println!(
        "  with the read removed (state recomputed with r = 0): {}",
        qlm_block::explain::top(&p0, k)
            .into_iter()
            .map(|c| format!("{} {:.2}%", word(l, c), 100.0 * p0[c]))
            .collect::<Vec<_>>()
            .join(", ")
    );
    if attend.is_some() {
        let p1 = probs(m.explain(prefix).unwrap_or_else(|err| fail(&err)).probs());
        println!(
            "  without the intervention (the engine's own route): {}",
            qlm_block::explain::top(&p1, k)
                .into_iter()
                .map(|c| format!("{} {:.2}%", word(l, c), 100.0 * p1[c]))
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
}

/// A reported distribution, or the refusal when the logits have none.
fn probs(p: Option<Vec<f64>>) -> Vec<f64> {
    p.unwrap_or_else(|| fail(qlm_block::NO_DISTRIBUTION))
}
