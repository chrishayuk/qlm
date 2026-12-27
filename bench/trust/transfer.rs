// Reference-only transfer. Remove spelling and normalize on the already-addressable reference set.
fn reference(data: &[Event], p: &Panel) -> Value {
    let mut n = 0;
    let mut loss = [0.; 4];
    for e in data.iter().filter(|r| !r.new) {
        let (mask, arm) = p.policy.masks(e);
        n += 1;
        for (j, (m, bits)) in [
            (&p.mem, 255),
            (&p.graph, 255),
            (&p.graph, mask),
            (&p.graph, arm),
        ]
        .into_iter()
        .enumerate()
        {
            let w = m.alpha[e.group];
            let q = w
                .iter()
                .enumerate()
                .skip(1)
                .map(|(i, x)| {
                    x * e.p[if i >= 7 && bits & (1 << (i - 7)) == 0 {
                        3
                    } else {
                        i
                    }]
                })
                .sum::<f64>()
                / (1. - w[0]);
            loss[j] -= q.log2();
        }
    }
    json!({"n":n,"bits":loss.map(|x|x/n as f64)})
}
fn transfer(b: &Path, p: &Panel) -> R<Value> {
    let text = fs::read_to_string(b.join("data/other_memory.txt")).unwrap();
    let bank = Bank::new(&text, 4, 0)?;
    let eval = bank.collect(b, "other_test", "full")?;
    let raw = reference(&eval, p);
    // Bijective lexical renaming leaves identity and history intact.
    let renamed = fs::read_to_string(b.join("data/other_disjoint.txt")).unwrap();
    let second = Bank::new(&renamed, 4, 0)?;
    let remapped = second.collect(b, "other_disjoint_test", "full")?;
    for (x, y) in eval.iter().zip(&remapped) {
        assert_eq!(x.p[1..], y.p[1..]);
        assert_eq!((x.group, x.tag, x.new), (y.group, y.tag, y.new));
    }
    assert_eq!(raw, reference(&remapped, p));
    Ok(json!({"original":raw,"renamed":reference(&remapped,p)}))
}
