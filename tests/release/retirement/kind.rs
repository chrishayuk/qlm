#[test]
fn delivery_kind() {
    let m = model();
    let (_, c) = compositions(&m);
    let mut data = c.data().clone();
    let mut settings = params(1);
    settings.coarse_len = 1;
    let gate = CountedGate::from_counts(
        &[],
        [
            (vec![Some("number")], 100, 97),
            (vec![Some("word")], 100, 3),
            (vec![Some("end")], 100, 50),
        ],
        settings,
    )
    .unwrap();
    let a = AddressTable::new(
        vec!["K".into()],
        vec![vec![]],
        Arc::new(vec![0; m.v1()]),
        Arc::new(gate),
        None,
        m.v1(),
    )
    .unwrap();
    data.numeric.as_mut().unwrap().address = Some(a.clone());
    let c = Composition::new(config(&m), data, m.v1()).unwrap();
    for number in ["3", "4", "7"] {
        let mut ids = document(&m);
        ids[2] = id(number);
        let mut s = c
            .session_with(m.clone(), Policy::Threshold, 64, Some(Box::new(Flat)))
            .unwrap();
        for (i, &t) in ids.iter().enumerate() {
            s.push_unscored(t).unwrap();
            let row = s.next_log_probs().unwrap();
            {
                let g = s.document().graph();
                let n = *g.token_nodes().last().unwrap();
                let key = a
                    .key_of_row(g.dense(n, g.types.get(NUMERIC_READ_KEY).unwrap()).unwrap())
                    .expect("the graph must contain a complete numeric address");
                let kind = if t == m.end() as u32 {
                    "end"
                } else if ["3", "4", "7"].iter().any(|w| id(w) == t) {
                    "number"
                } else {
                    "word"
                };
                assert_eq!(key, [Some(kind.to_owned())]);
                let weight = g.dense(n, g.types.get(NUMERIC_READ).unwrap()).unwrap()[0];
                assert_eq!(
                    weight.to_bits(),
                    a.lam(&key, false).unwrap().unwrap().to_bits()
                );
                println!(
                    "B5 {number} {i} {kind} {} {:?}",
                    weight.to_bits(),
                    row.iter().map(|p| p.to_bits()).collect::<Vec<_>>()
                );
            }
        }
        assert!(s.replay_difference().unwrap().is_none());
    }
}
