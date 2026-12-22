#[test]
fn delivery_mass() {
    use qlm_block::cycle::Selection;
    let base = [0.03, 0.07, 0.15, 0.25, 0.5_f64].map(f64::ln);
    for mask in 0..16 {
        for delta in [-2., 0., 2.] {
            let scores: Vec<_> = (0..4)
                .filter(|i| mask & (1 << i) != 0)
                .map(|i| (i, if i % 2 == 0 { delta } else { -delta }))
                .collect();
            let mass = |r: &[f64]| scores.iter().map(|&(i, _)| r[i].exp()).sum::<f64>();
            for odds in [None, Some(-2.), Some(0.), Some(2.)] {
                let row = Selection::redistribute(&base, &scores, odds.map(|x| (x, &[4usize][..])))
                    .unwrap();
                assert_eq!(row[4].to_bits(), base[4].to_bits());
                assert!((row.iter().map(|x| x.exp()).sum::<f64>() - 1.).abs() < 1e-14);
                if odds.is_none() || mask == 0 || mask == 15 {
                    assert!((mass(&row) - mass(&base)).abs() < 1e-14);
                } else {
                    let m = mass(&row);
                    assert!(((m / (0.5 - m)).ln() - odds.unwrap()).abs() < 1e-13);
                }
                println!(
                    "B2 {mask} {delta} {odds:?} {:?}",
                    row.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                );
            }
        }
    }
}
