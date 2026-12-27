//! Benchmark generator only. Teacher graphs and provenance stay on the evaluator side.
use super::*;
pub(super) fn load(path: &Path) -> R<(Library, Vec<Operation>)> {
    let raw = fs::read(path.join("library.json"))?;
    let v: Value = serde_json::from_slice(&raw)?;
    let lib = codec::capabilities(&json!({"capabilities":v}))?;
    if lib.len() != 1000 {
        return Err("expected exactly 1000".into());
    }
    let ops = lib
        .entries()
        .map(|(id, _)| lib.get(id).map_err(|e| format!("{e:?}")))
        .collect::<Result<Vec<_>, _>>()?;
    Ok((lib, ops))
}
pub(super) fn chain(t: &Task, ops: &[Operation], r: &mut Rng, n: usize) -> R<Operation> {
    let mut a = Arena::default();
    let mut arg = a.leaf(Term::Input(0));
    for _ in 0..n {
        arg = a.apply(Operator::Call(r.draw(ops.len())), &[arg]);
    }
    Ok(operation(
        term::lower(t, &a, ops, arg).map_err(|e| format!("{e:?}"))?,
    ))
}
pub(super) fn observations(op: &Operation, w: &mut Work) -> R<Vec<i64>> {
    (-16..=16).map(|x| predict(op, x, w)).collect()
}
pub(super) fn make(d: &Path, seed: u64, n: usize, tries: usize) -> R<()> {
    if seed == 0 || !(4..=100).contains(&n) || tries > 50000 {
        return Err("trial limits".into());
    }
    let (lib, ops) = load(d)?;
    let t = task();
    let mut w = Work::new(200_000_000);
    let mut rng = Rng(seed);
    let mut signatures = BTreeSet::new();
    let mut order: Vec<_> = (0..ops.len()).collect();
    rng.permute(&mut order);
    let ids: Vec<_> = lib.entries().map(|(id, _)| id.to_string()).collect();
    let mut input = vec![];
    let mut gold = vec![];
    let mut partial = 0;
    for i in order {
        let Ok(ys) = observations(&ops[i], &mut w) else {
            partial += 1;
            continue;
        };
        if !signatures.insert(ys.clone()) {
            continue;
        }
        if input.len() < n {
            input.push(ys);
            gold.push(json!({"family":"member","id":ids[i]}));
        }
    }
    let classes = signatures.len();
    for (name, k) in [("novel", 0), ("pair", 2), ("triple", 3)] {
        let mut count = 0;
        for _ in 0..tries {
            let op = if k == 0 {
                teacher(&t, &mut rng)?
            } else {
                chain(&t, &ops, &mut rng, k)?
            };
            let Ok(ys) = observations(&op, &mut w) else {
                continue;
            };
            if ys.iter().all(|y| *y == ys[0]) || !signatures.insert(ys.clone()) {
                continue;
            }
            let mut hidden = Library::new();
            let id = hidden.insert(&op).map_err(|e| format!("{e:?}"))?;
            gold.push(json!({"family":name,"id":id.to_string(),"capabilities":codec::capabilities_json(&hidden)?}));
            input.push(ys);
            count += 1;
            if count == n / 4 {
                break;
            }
        }
        if count != n / 4 {
            return Err("insufficient unique goals".into());
        }
    }
    let mut shuffle: Vec<_> = (0..input.len()).collect();
    rng.permute(&mut shuffle);
    write(
        &d.join("feedback.json"),
        &json!(shuffle.iter().map(|&i| &input[i]).collect::<Vec<_>>()),
    )?;
    write(
        &d.join("truth.json"),
        &json!(shuffle.iter().map(|&i| &gold[i]).collect::<Vec<_>>()),
    )?;
    println!(
        "{}",
        json!({"partial":partial,"probe_classes":classes,"seed":seed,"total":input.len(),"teacher_steps":w.used})
    );
    Ok(())
}
