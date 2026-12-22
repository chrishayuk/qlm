#[test]
fn delivery_reuse() {
    for mask in 0..16 {
        let mut ids: Vec<_> = (0..4).filter(|i| mask & (1 << i) != 0).collect();
        ids.extend([END, UNKNOWN_ID]);
        let d = document(&ids);
        let g = d.graph();
        for odds in [-40., -1., 0., 1., 40.] {
            for slope in [-1., 0., 1.] {
                let r = gated(&[(Input::Constant, odds)], &[(Path::BaseLogp, slope)]);
                for blocked in [false, true] {
                    let mut p = base();
                    if blocked {
                        p[1] = f64::NEG_INFINITY;
                        p[0] = (0.3_f64).ln();
                    }
                    let (out, evidence) = r.evidence(&g, &p).unwrap();
                    assert_eq!(bits(&out), bits(&r.predict(&g, &p).unwrap()));
                    assert_eq!(bits(&out[4..]), bits(&p[4..]));
                    assert!((out.iter().map(|x| x.exp()).sum::<f64>() - 1.).abs() < 1e-13);
                    if blocked {
                        assert_eq!(out[1], f64::NEG_INFINITY);
                    }
                    if evidence["gate"].is_null() {
                        assert_eq!(bits(&out), bits(&p));
                    }
                    println!(
                        "B26 {mask} {odds} {slope} {blocked} {evidence} {:?}",
                        bits(&out)
                    );
                }
            }
        }
    }
}
