//! The public softmax (`qlm_block::softmax`, the probabilities `explain` reports) at its limits: scores that make no
//! distribution are `None`, never a panic, a uniform or a row of NaN; finite scores keep their exact arithmetic.

use qlm_block::softmax;

const NEG: f64 = f64::NEG_INFINITY;

#[test]
fn no_mass_to_share_is_no_distribution() {
    assert_eq!(softmax(&[NEG; 2]), None);
    assert_eq!(softmax(&[NEG]), None);
}

#[test]
fn a_nan_or_infinite_score_is_no_distribution() {
    assert_eq!(softmax(&[0.0, f64::NAN]), None);
    assert_eq!(softmax(&[f64::NAN]), None);
    assert_eq!(softmax(&[0.0, f64::INFINITY]), None);
    assert_eq!(softmax(&[f64::INFINITY, f64::INFINITY]), None);
    assert_eq!(softmax(&[NEG, f64::INFINITY]), None);
}

#[test]
fn no_scores_is_the_empty_distribution() {
    assert_eq!(softmax(&[]), Some(vec![]));
}

#[test]
fn a_mask_with_one_finite_score_gives_it_all_the_mass() {
    assert_eq!(softmax(&[NEG, 1.5, NEG]), Some(vec![0.0, 1.0, 0.0]));
}

#[test]
fn finite_scores_are_exp_of_score_minus_logsumexp() {
    let z = [0.25, -1.0, 3.0, 3.0];
    let m = 3.0_f64;
    let lse = m + z.iter().map(|x| (x - m).exp()).sum::<f64>().ln();
    let p = softmax(&z).unwrap();
    for (pi, zi) in p.iter().zip(z) {
        assert_eq!(pi.to_bits(), (zi - lse).exp().to_bits());
    }
    assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-15);
}
