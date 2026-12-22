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
                assert_eq!(winners.len(), if a == last { 1 } else { 2 });
                println!(
                    "B3 {reverse} {last} {depth} {observations:?} {winners:?} {:?}",
                    bits(&r.predict(&g, &base()).unwrap())
                );
            }
        }
    }
}
