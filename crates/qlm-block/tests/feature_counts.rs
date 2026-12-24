//! Characterisation of the two public counted selectors at afd6c836.
//! The prior division is mathematically cancellable but observable in binary64.
use qlm_block::capability_address::{fit_capability_address, CapabilityAddress, CapabilityRecord};
use qlm_block::invoke::CountedKeys;
use qlm_program::capability::Id;

fn words(s: &str) -> Vec<String> {
    s.split_whitespace().map(String::from).collect()
}

// Count by scanning the original records for each term. This deliberately
// uses neither a fitted index nor the production posterior implementation.
fn reference(
    training: &[CapabilityRecord],
    features: &[String],
    ids: &[Id],
    smoothing: f64,
    full_prior: bool,
) -> Vec<u64> {
    let vocab: std::collections::BTreeSet<_> = training.iter().flat_map(|x| &x.features).collect();
    let mut scores = Vec::new();
    for id in ids {
        let records = training.iter().filter(|r| r.capability == *id);
        let mass = records.clone().count() as f64 + smoothing;
        let mut score = if full_prior {
            (mass / (training.len() as f64 + smoothing * ids.len() as f64)).ln()
        } else {
            mass.ln()
        };
        let seen: Vec<_> = records.flat_map(|r| &r.features).collect();
        for f in features {
            if vocab.contains(f) {
                let hits = seen.iter().filter(|&&t| t == f).count();
                score += ((hits as f64 + smoothing)
                    / (seen.len() as f64 + smoothing * vocab.len() as f64))
                    .ln();
            }
        }
        scores.push(score);
    }
    let z = qlm_wgraph::linalg::logsumexp(&scores);
    scores.iter().map(|x| (x - z).to_bits()).collect()
}

fn bits(xs: &[f64]) -> Vec<u64> {
    xs.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn counted_selection_preserves_both_prior_conventions() {
    let ids = [1, 2, 3, 4].map(|v| Id::from_bytes([v; 32]));
    let mut different = 0;
    for alpha in [0.001, 0.5, 1., 19.75] {
        let mut dense = CountedKeys::new(ids.len(), alpha).unwrap();
        let mut records = Vec::new();
        assert_eq!(
            bits(&dense.log_posterior(&[])),
            reference(&records, &[], &ids, alpha, true)
        );
        for (i, tokens) in [
            (2, ""),
            (0, "n:1 n:2 n:1"),
            (1, "n:2"),
            (0, "n:2 n:3"),
            (2, "n:1 n:1 n:3"),
        ] {
            let features = words(tokens);
            dense.count(i, &features).unwrap();
            records.push(CapabilityRecord {
                capability: ids[i],
                features,
            });
            let fitted = fit_capability_address(&records, alpha, &words("inputs.count")).unwrap();
            let address = CapabilityAddress::from_json(&fitted.to_json()).unwrap();
            assert_eq!(address, fitted);
            for probe in ["", "n:4", "n:1 n:1 n:2", "n:3 n:2 n:1 n:3", "n:1 n:4 n:2"] {
                let features = words(probe);
                let a = dense.log_posterior(&features);
                let b = address.log_scores(&features, &ids);
                for (x, y) in a.iter().zip(&b) {
                    assert!((x - y).abs() < 1e-12);
                    different += usize::from(x.to_bits() != y.to_bits());
                }
                assert_eq!(bits(&a), reference(&records, &features, &ids, alpha, true));
                assert_eq!(bits(&b), reference(&records, &features, &ids, alpha, false));
                let alt = address.log_scores(&features, &[ids[3], ids[0], ids[3], ids[1]]);
                assert_eq!(alt[0].to_bits(), alt[2].to_bits());
                assert!(address.log_scores(&features, &[]).is_empty());
                assert_eq!(
                    bits(&alt),
                    reference(
                        &records,
                        &features,
                        &[ids[3], ids[0], ids[3], ids[1]],
                        alpha,
                        false
                    )
                );
            }
        }
    }
    assert!(
        different > 0,
        "fixture must distinguish the two arithmetic orders"
    );
}

#[test]
fn nonfinite_partitions_retain_the_original_mask_contract() {
    // A finite smoothing parameter can still overflow the full prior total.
    let dense = CountedKeys::new(2, f64::MAX).unwrap();
    assert!(dense.log_posterior(&[]).iter().all(|x| x.is_nan()));
    let id = Id::from_bytes([5; 32]);
    let features = words("n:1 n:2");
    let table = fit_capability_address(
        &[CapabilityRecord {
            capability: id,
            features: features.clone(),
        }],
        f64::MAX,
        &words("inputs.count"),
    )
    .unwrap();
    assert_eq!(table.log_scores(&features, &[id]), vec![f64::NEG_INFINITY]);
}
