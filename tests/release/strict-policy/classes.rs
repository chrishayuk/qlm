#[test]
fn retirement_policy_classes() {
    use crate::correct::Classes;
    use crate::cycle::Selection;
    let row = base();
    let mut changes = 0;
    let mut total = 0;
    let mut largest = 0f64;
    for mask in 0..(1 << WIDTH) {
        let groups: Vec<u32> = (0..WIDTH).map(|i| ((mask >> i) & 1) as u32).collect();
        let classes = Classes::new(groups.clone(), 3).unwrap();
        for scale in [-2., 0., 0.25, 1.] {
            let scores: Vec<_> = (0..WIDTH).map(|i| ((i % 5) as f64 - 1.5) / 2.).collect();
            let mut dense = row.clone();
            Selection::within_classes(&mut dense, &classes, &scores, scale);
            let mut sparse = row.clone();
            for class in [0, 1, 2] {
                let terms: Vec<_> = (0..WIDTH)
                    .filter(|&i| groups[i] == class)
                    .map(|i| (i, scale * scores[i]))
                    .collect();
                sparse = Selection::redistribute(&sparse, &terms, None).unwrap();
                let mass = |v: &[f64]| terms.iter().map(|&(i, _)| v[i].exp()).sum::<f64>();
                assert!((mass(&dense) - mass(&row)).abs() < 1e-14);
                assert!((mass(&sparse) - mass(&row)).abs() < 1e-14);
            }
            let delta = dense
                .iter()
                .zip(&sparse)
                .map(|(x, y)| (x - y).abs())
                .fold(0., f64::max);
            largest = largest.max(delta);
            changes += usize::from(bits(&dense) != bits(&sparse));
            total += 1;
            println!("M {mask} {scale} {:?} {:?}", bits(&dense), bits(&sparse));
        }
    }
    assert_eq!(total, 2048);
    assert_eq!(changes, 1040);
    assert!(largest < 1e-13);
    println!("TOTAL class {total} differing {changes} largest {largest:e}");
}
#[test]
fn retirement_policy_links() {
    let stage = read(&[(Evidence::SharedOnce, 2.)], 0.5);
    let d = document(&FACTS);
    let mut g = d.graph_mut();
    let t = *g.token_nodes().last().unwrap();
    let s = selected(0.5);
    assert_eq!(bits(&s.predict(&g, &base()).unwrap()), bits(&base()));
    stage.write_selection(&mut g).unwrap();
    let relation = g.types.get(SELECTS).unwrap();
    let c = g.nodes_of(qlm_wgraph::NodeKind::Clause);
    assert_eq!(c.len(), 2);
    let mut last = f64::NEG_INFINITY;
    let mut n = 0;
    for p in [0.125, 0.25, 0.5, 0.75, 0.875] {
        let mut arms = vec![];
        for reverse in [false, true] {
            g.remove_edges(t, relation).unwrap();
            for i in if reverse { [1, 0] } else { [0, 1] } {
                g.add_edge(t, relation, c[i], if i == 0 { p } else { 1. - p })
                    .unwrap();
            }
            let pre = stage.apply(&g, t, t, &base()).unwrap();
            assert_eq!(bits(&pre.row), bits(&base()));
            let members = s.found(&g).unwrap();
            let post = s.predict(&g, &pre.row).unwrap();
            let ratio = post[ANN as usize] - post[BEN as usize];
            let shift = ratio - base()[ANN as usize] + base()[BEN as usize];
            assert!((shift - 0.5 * (p / (1. - p)).ln()).abs() < 1e-12);
            assert!(ratio > last);
            arms.push((bits(&post), ratio));
            println!("O edge {p} {reverse} {members:?} {:?}", bits(&post));
            n += 1;
        }
        assert_eq!(arms[0], arms[1]);
        last = arms[0].1;
    }
    g.remove_edges(t, relation).unwrap();
    assert_eq!(bits(&s.predict(&g, &base()).unwrap()), bits(&base()));
    println!("TOTAL graph {n}");
}
