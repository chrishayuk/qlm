//! The explain and probe reports: one prediction, stage by stage; and the probe arms.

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
        println!("\nwhere to look   this checkpoint has no attention");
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
    if m.roles.is_empty() {
        println!("\nnext word       logit = current word + read + bias");
        println!(
            "  {:<12} {:>7}  {:>8} {:>8} {:>8}  {:>12}",
            "word", "p", "current", "read", "bias", "without read"
        );
    } else {
        let kinds: Vec<&str> = m.roles.iter().map(|r| r.kind.name()).collect();
        println!(
            "\nnext word       logit = current word + read + role blocks ({}) + bias",
            kinds.join(", ")
        );
        print!(
            "  {:<12} {:>7}  {:>8} {:>8}",
            "word", "p", "current", "read"
        );
        kinds.iter().for_each(|k| print!(" {k:>10}"));
        println!(" {:>8}  {:>12}", "bias", "without read");
    }
    for c in qlm_block::explain::top(&p, k) {
        let [zc, zr, zb] = e.contributions(m, c);
        print!(
            "  {:<12} {:>6.2}%  {:>+8.3} {:>+8.3}",
            word(l, c),
            100.0 * p[c],
            zc,
            zr
        );
        e.role_contributions(m, c)
            .iter()
            .for_each(|z| print!(" {z:>+10.3}"));
        println!(" {:>+8.3}  {:>11.2}%", zb, 100.0 * p0[c]);
    }
    let how = if m.roles_read_route() {
        "state recomputed with r = 0 and the attended role block reading nothing"
    } else {
        "state recomputed with r = 0"
    };
    println!(
        "  with the read removed ({how}): {}",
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

/// A diagnostic for QLM-NAME-RECALL-002: the next-word prediction with one stage changed, printed
/// for every class as tab-separated `word p current read bias`. Arms:
/// - `A0` the model as fitted (`Model::explain`);
/// - `A1` distance removed: band biases and query-dependent band offsets set to zero, content only;
/// - `A2` the route forced to weight 1 on `--node`, read through the engine's own `read`;
/// - `A3a` the read set to the value row of the token at `--node` (A2 must equal it exactly);
/// - `A3b` the read set to the readout's read-block column for that token, at that row's norm.
///
/// Only inputs to the existing stages change; the logits are the engine's readout.
pub(super) fn probe(l: &Loaded, prefix: &[usize], arm: &str, node: Option<usize>) {
    let m = &l.m;
    if m.arm.memory || !m.arm.attention || !m.roles.is_empty() {
        // its arms rebuild the state as [current word; read], so role columns would be dropped
        fail("probe covers attention-only checkpoints (F1) without role blocks");
    }
    let need_node = || {
        let j = node.unwrap_or_else(|| fail(&format!("{arm} needs --node")));
        if j >= prefix.len().saturating_sub(1) {
            fail("--node must be an earlier word (before the current word)");
        }
        j
    };
    let d = m.d();
    let e = match arm {
        "A0" => m.explain(prefix).unwrap_or_else(|x| fail(&x)),
        "A1" => {
            let mut m1 = m.clone();
            m1.relevance.bb = [0.0; 4];
            m1.relevance.qb = None;
            m1.explain(prefix).unwrap_or_else(|x| fail(&x))
        }
        "A2" | "A3a" | "A3b" => {
            let j = need_node();
            let mut e = m.explain(prefix).unwrap_or_else(|x| fail(&x));
            let read = match arm {
                "A2" => m
                    .read_values(
                        prefix,
                        &vec![qlm_block::Slot {
                            node: j,
                            weight: 1.0,
                        }],
                    )
                    .unwrap_or_else(|e| fail(&format!("{e:?}"))),
                "A3a" => m.value_table().row(prefix[j]),
                _ => {
                    let tok = prefix[j];
                    let v1 = m.readout.v1;
                    let col: Vec<f64> = (0..d).map(|i| m.readout.w[(d + i) * v1 + tok]).collect();
                    let cn = col.iter().map(|x| x * x).sum::<f64>().sqrt();
                    let en = m
                        .value_table()
                        .row(tok)
                        .iter()
                        .map(|x| x * x)
                        .sum::<f64>()
                        .sqrt();
                    col.iter().map(|x| x * en / cn.max(1e-300)).collect()
                }
            };
            let mut x = e.current.clone();
            x.extend_from_slice(&read);
            e.logits = m.readout.logits(&x, 1);
            e.read = read;
            for c in e.candidates.iter_mut() {
                c.weight = if c.node == j { 1.0 } else { 0.0 };
            }
            e
        }
        _ => fail("--arm is one of A0, A1, A2, A3a, A3b"),
    };
    let w_node = node
        .and_then(|j| e.candidates.iter().find(|c| c.node == j))
        .map(|c| c.weight);
    println!(
        "# arm {arm}; node {}; weight on node {}; checkpoint {}",
        node.map(|j| j.to_string()).unwrap_or("-".into()),
        w_node.map(|w| format!("{w:.6}")).unwrap_or("-".into()),
        l.ck.id
    );
    println!("word\tp\tcurrent\tread\tbias");
    let p = probs(e.probs());
    for (c, pc) in p.iter().enumerate() {
        let [zc, zr, zb] = e.contributions(m, c);
        println!(
            "{}\t{:.9e}\t{:.9}\t{:.9}\t{:.9}",
            word(l, c),
            pc,
            zc,
            zr,
            zb
        );
    }
}

/// A reported distribution, or the refusal when the logits have none.
fn probs(p: Option<Vec<f64>>) -> Vec<f64> {
    p.unwrap_or_else(|| fail(qlm_block::NO_DISTRIBUTION))
}
