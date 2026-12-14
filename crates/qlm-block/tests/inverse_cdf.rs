//! The sessions' inverse-CDF draw (`qlm_block::sample::inverse_cdf`): the first token whose running sum of
//! probabilities exceeds `u` (strictly), with no renormalisation; the last if `u` is above the total.
use qlm_block::sample::inverse_cdf;

#[test]
fn the_first_token_whose_running_sum_exceeds_u() {
    let lp: Vec<f64> = [0.25f64, 0.25, 0.5].iter().map(|p| p.ln()).collect();
    assert_eq!(inverse_cdf(&lp, 0.0), 0);
    assert_eq!(inverse_cdf(&lp, 0.24), 0);
    // strictly exceeds: at exactly a running sum the next token is drawn
    let (a0, a1) = (lp[0].exp(), lp[0].exp() + lp[1].exp());
    assert_eq!(inverse_cdf(&lp, a0), 1);
    assert_eq!(inverse_cdf(&lp, a1), 2);
    assert_eq!(inverse_cdf(&lp, 0.3), 1);
    assert_eq!(inverse_cdf(&lp, 0.999), 2);
}

#[test]
fn a_draw_above_an_unnormalised_total_is_the_last_token() {
    // no renormalisation: mass 0.5 in all, so u = 0.7 falls past every token
    let lp: Vec<f64> = [0.2f64, 0.3, 0.0].iter().map(|p| p.ln()).collect();
    assert_eq!(inverse_cdf(&lp, 0.7), 2);
    assert_eq!(inverse_cdf(&lp, 0.3), 1);
}
