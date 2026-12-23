#[test]
fn retirement_policy_masses() {
    use crate::cycle::Selection;
    let base = [0.03, 0.07, 0.15, 0.25, 0.5_f64].map(f64::ln);
    let mut active = 0;
    let mut changed = 0;
    let mut outside = 0;
    for mask in 0..16 {
        for delta in [-2., 0., 2.] {
            let scores: Vec<_> = (0..4)
                .filter(|i| mask & (1 << i) != 0)
                .map(|i| (i, if i % 2 == 0 { delta } else { -delta }))
                .collect();
            let mass = |r: &[f64]| scores.iter().map(|&(i, _)| r[i].exp()).sum::<f64>();
            let fixed = Selection::redistribute(&base, &scores, None).unwrap();
            assert!((mass(&fixed) - mass(&base)).abs() < 1e-14);
            let support = Selection::support(&base, scores.iter().copied(), Some(&[4])).unwrap();
            let Some(odds) = support.branches().native_odds() else {
                let closed = Selection::redistribute(&base, &scores, Some((2., &[4]))).unwrap();
                assert_eq!(bits(&closed), bits(&base));
                if mask == 15 && delta != 0. {
                    assert_ne!(bits(&closed), bits(&fixed));
                }
                println!("C {mask} {delta} {:?} {:?}", bits(&closed), bits(&fixed));
                continue;
            };
            active += 1;
            let learned = |x| Selection::redistribute(&base, &scores, Some((x, &[4]))).unwrap();
            let native = learned(odds);
            let shifted = learned(odds + 1.);
            assert_eq!(native[4].to_bits(), base[4].to_bits());
            assert_eq!(shifted[4].to_bits(), base[4].to_bits());
            assert!((mass(&native) - mass(&base)).abs() < 1e-14);
            assert!(mass(&shifted) > mass(&fixed));
            if bits(&fixed) != bits(&native) {
                changed += 1
            }
            if (0..4).any(|i| mask & (1 << i) == 0 && fixed[i].to_bits() != native[i].to_bits()) {
                outside += 1
            }
            println!(
                "M {mask} {delta} {:?} {:?} {:?}",
                bits(&fixed),
                bits(&native),
                bits(&shifted)
            );
        }
    }
    assert_eq!(active, 42);
    assert_eq!((changed, outside), (19, 9));
    println!("TOTAL masses active {active} different {changed} outside {outside}");
    for scores in [
        vec![(7, 0.)],
        vec![(1, 0.), (0, 0.)],
        vec![(1, f64::INFINITY)],
    ] {
        assert!(Selection::redistribute(&base, &scores, None).is_ok());
        let e = Selection::redistribute(&base, &scores, Some((0., &[4]))).unwrap_err();
        println!("E {scores:?} {e:?}");
    }
}
