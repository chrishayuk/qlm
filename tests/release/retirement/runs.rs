#[test]
fn delivery_runs() {
    for reverse in [false, true] {
        let (a, b) = if reverse { (3, 2) } else { (2, 3) };
        for last in [a, b] {
            let ids = [0, 1, a, END, 0, 1, last, 0, 1];
            let d = document(&ids);
            let g = d.graph();
            for depth in [1, 2, 4, 8] {
                let mut r = runs(depth);
                r.paths[0].weight = 1.;
                let spans = sequence(&g, WIDTH, 16).unwrap().runs(depth).unwrap();
                let mut observations = Vec::new();
                for pos in [2, 6] {
                    let (token, span) = spans.at(pos).unwrap();
                    assert_eq!(span.length, depth.min(2));
                    observations.push((token, span.length));
                }
                assert_ne!(observations[0].0, observations[1].0);
                let found = r.read(&g, &base()).unwrap();
                let winners: Vec<_> = found
                    .candidates
                    .iter()
                    .filter(|c| c.word == a || c.word == last)
                    .map(|c| (c.word, c.run.witness, c.run.length))
                    .collect();
                // Ties select the later occurrence of a form. Distinct forms
                // keep both witnesses, in vocabulary order.
                let mut expected = vec![(last, Some(observations[1].0), depth.min(2))];
                if a != last {
                    expected.push((a, Some(observations[0].0), depth.min(2)));
                    expected.sort_by_key(|x| x.0);
                }
                assert_eq!(winners, expected);
                println!(
                    "B3 {reverse} {last} {depth} {observations:?} {winners:?} {:?}",
                    bits(&r.predict(&g, &base()).unwrap())
                );
            }
        }
    }
}
