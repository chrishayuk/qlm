use super::*;
fn get(p: &Path) -> R<Value> {
    serde_json::from_slice(&fs::read(p).map_err(|e| e.to_string())?).map_err(|e| e.to_string())
}
pub(super) fn ground(path: &str, d: &Path, dest: &Path) -> R<()> {
    let shell = Shell::new(path, true)?;
    let rows = data::read(&d.join("source/test.json"), 18)?;
    let model = get(&d.join("learn/fitted.json"))?;
    let w: Vec<f64> =
        serde_json::from_value(model["weights"]["sparse"].clone()).map_err(|e| e.to_string())?;
    let src = Sources::new(18, &[])?;
    let mut rng = data::Rng(890317);
    let mut results = vec![];
    for row in rows {
        let mut names: Vec<u32> = (0..18).collect();
        for i in (1..16).rev() {
            names.swap(i, rng.next() as usize % (i + 1));
        }
        let mut s = shell.start()?;
        for &t in &row[..24] {
            s.push_unscored_from(names[t as usize], qlm_wgraph::Mode::Observed)?;
        }
        let p = fit::combine(&src.rows(&s.document().graph(), &mut vec![], false)?, &w)?;
        let t = row[24] as usize;
        results.push(json!([p[names[t] as usize], p[t], names]));
    }
    put(dest, &json!(results))
}
fn cost_score(
    shell: &Shell,
    policies: &[Read],
    lp: &[f64],
    vocab: &[String],
    text: &str,
) -> R<Value> {
    let mut categories = vec![[0.; 3]; policies.len()];
    let mut hits = vec![0; policies.len()];
    let mut losses = vec![0.; policies.len()];
    let mut ends = vec![0; policies.len()];
    let mut count = 0;
    let mut oov = 0;
    let mut per = vec![];
    for line in text.lines() {
        let mut s = shell.start()?;
        let mut linebits = vec![0.; policies.len()];
        for token in line.split_whitespace().map(Some).chain([None]) {
            let y = if let Some(t) = token {
                vocab.iter().position(|w| w == t).unwrap_or(vocab.len() - 1)
            } else {
                vocab.len()
            };
            count += 1;
            oov += usize::from(y == vocab.len() - 1);
            for (i, r) in policies.iter().enumerate() {
                let p = r
                    .predict(&s.document().graph(), lp, |_| {})
                    .map_err(|e| format!("{e:?}"))?;
                let bits = -p[y] / std::f64::consts::LN_2;
                let bin = if y == vocab.len() {
                    2
                } else if y == vocab.len() - 1 {
                    1
                } else {
                    0
                };
                categories[i][bin] += bits;
                let best = (0..vocab.len() - 1)
                    .max_by(|&a, &b| p[a].total_cmp(&p[b]))
                    .unwrap();
                hits[i] += usize::from(best == y);
                losses[i] += bits;
                linebits[i] += bits;
                ends[i] += usize::from(p.iter().all(|v| v <= p.last().unwrap()));
            }
            if token.is_some() {
                s.push_unscored_from(y as u32, qlm_wgraph::Mode::Observed)?;
            }
        }
        per.push(linebits);
    }
    Ok(
        json!({"categories":categories,"named_hits":hits,"loss":losses,"lines":per,"ends":ends,"n":count,"unknown":oov}),
    )
}
pub(super) fn cost(book: &Path, input: &Path, out: &Path) -> R<()> {
    let path = book.join("model");
    let name = path.to_str().ok_or("path")?;
    let s = Shell::new(name, true)?;
    let empty = Shell::new(name, false)?;
    let vocab = qlm_format::Checkpoint::open(name)
        .map_err(|e| e.to_string())?
        .vocab;
    let lp = empty.start()?.next_log_probs()?;
    let ledger = fs::read_to_string(book.join("ledger")).map_err(|e| e.to_string())?;
    let trials: Vec<Value> = ledger
        .lines()
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()
        .map_err(|e| e.to_string())?;
    let mut indices = vec![0];
    let factors = [0., 0.25, 0.5, 1.];
    for factor in factors {
        let price = |i: usize| {
            trials[i]["loss"].as_f64().unwrap() + factor * trials[i]["bits"].as_f64().unwrap()
        };
        indices.push(
            (0..trials.len())
                .min_by(|&a, &b| price(a).total_cmp(&price(b)))
                .unwrap(),
        );
    }
    let policies = indices
        .iter()
        .map(|&i| {
            let mut r = reader(s.width, 0);
            r.policy = serde_json::from_value(trials[i]["policy"].clone()).unwrap();
            r
        })
        .collect::<Vec<_>>();
    let train = cost_score(
        &s,
        &policies,
        &lp,
        &vocab,
        &fs::read_to_string(book.join("train")).map_err(|e| e.to_string())?,
    )?;
    for (i, &j) in indices.iter().enumerate() {
        let diff = train["loss"][i].as_f64().unwrap() - trials[j]["loss"].as_f64().unwrap();
        if diff.abs() > 1e-8 {
            return Err(format!("training parity {diff}"));
        }
    }
    let held = cost_score(
        &s,
        &policies,
        &lp,
        &vocab,
        &fs::read_to_string(input).map_err(|e| e.to_string())?,
    )?;
    put(
        out,
        &json!({"indices":indices,"train":train,"held":held,"policies":policies,"charge":factors}),
    )
}
