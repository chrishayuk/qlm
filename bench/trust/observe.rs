use std::path::Path;
pub(super) fn observe(root: &str, which: &str, mode: &str) -> R<()> {
    let root = Path::new(root);
    assert!(matches!(mode, "full" | "reverse" | "cut"));
    assert!(matches!(
        which,
        "cal" | "screen" | "smoke" | "test" | "other_test" | "other_disjoint_test"
    ));
    let shell = Shell::new(root.join("header").to_str().unwrap(), mode != "cut")?;
    let input = fs::read_to_string(root.join(format!("data/{which}.txt"))).unwrap();
    assert!(input.lines().count() <= 512);
    let stem = root.join(format!("graph/{which}.{mode}"));
    let mut out = BufWriter::new(fs::File::create_new(stem).unwrap());
    let reads = ADDRESS.map(|a| reader(66, a));
    let reverse = mode == "reverse";
    let mut calls = 0;
    let mut active = 0;
    let mut ticks = [0u128; 3];
    for (doc, words) in input.lines().enumerate() {
        let mut session = shell.start()?;
        let mut ids = if reverse { vec![u32::MAX; 64] } else { vec![] };
        let mut seen = BTreeMap::new();
        let ws = words.split_whitespace().collect::<Vec<_>>();
        assert_eq!(ws.len(), 64);
        for (t, w) in ws.iter().enumerate() {
            let y = seen.get(w).copied().unwrap_or(seen.len() as u32);
            if t >= 16 {
                let tick = Instant::now();
                let g = session.document().graph();
                let h = history(&g, &ids)?;
                assert_eq!(h.len(), t);
                for (&word, &id) in ws[..t].iter().zip(&h) {
                    assert_eq!(seen[word], id)
                }
                let mut short = [0.; 3];
                for (j, order) in [1, 2, 4].into_iter().enumerate() {
                    let m = ExactMemory::build(
                        &h,
                        seen.len().max(2),
                        ExactConfig {
                            order,
                            discount: 0.75,
                            floor: 0.1,
                        },
                    )?;
                    let d = m.dist(&h)?;
                    assert!(seen.len() >= 2);
                    short[j] = d.get(y as usize).copied().unwrap_or(0.);
                }
                let repeated = h[..t - 1].contains(&h[t - 1]);
                ticks[1] += tick.elapsed().as_nanos();
                let tick = Instant::now();
                let mut base = vec![1e-100f64.ln(); 66];
                base[64] = 0.;
                let mut direct = [0.; 8];
                let mut residue = [0.; 8];
                let mut paths: [Vec<_>; 8] = std::array::from_fn(|_| vec![]);
                for (j, r) in reads.iter().enumerate() {
                    let row = r
                        .predict(&g, &base, |x| {
                            paths[j].push((x.query, x.source, x.destination))
                        })
                        .map_err(|e| format!("{e:?}"))?;
                    calls += 1;
                    let d = row.into_iter().map(f64::exp).collect::<Vec<_>>();
                    assert!((d.iter().sum::<f64>() - 1.).abs() < 1e-10);
                    residue[j] = d
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| ids.get(*i).copied().unwrap_or(u32::MAX) == u32::MAX)
                        .map(|(_, p)| p)
                        .sum();
                    direct[j] = ids.iter().position(|&id| id == y).map_or(0., |i| d[i]);
                    active += usize::from(!paths[j].is_empty());
                }
                let mut tag = [0usize; 8];
                for (j, a) in paths.iter().enumerate() {
                    if a.is_empty() {
                        continue;
                    }
                    let shared = a.iter().any(|x| {
                        paths
                            .iter()
                            .enumerate()
                            .any(|(k, p)| k != j && p.iter().any(|y| y.2 == x.2))
                    });
                    tag[j] = 1 + usize::from(a.len() > 1) + 2 * usize::from(shared);
                }
                ticks[2] += tick.elapsed().as_nanos();
                writeln!(
                    out,
                    "{}",
                    json!([doc, t, y, short, direct, residue, tag, repeated, paths])
                )
                .unwrap();
            }
            let tick = Instant::now();
            seen.insert(*w, y);
            session.push_unscored_from(slot(&mut ids, y, reverse), qlm_wgraph::Mode::Observed)?;
            ticks[0] += tick.elapsed().as_nanos();
        }
    }
    out.flush().unwrap();
    println!(
        "{}",
        json!({"task":which,"mode":mode,"calls":calls,"active":active,"ns":ticks,"docs":input.lines().count()})
    );
    Ok(())
}
