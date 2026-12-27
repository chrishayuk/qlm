//! Optional workload on the pinned compute feature. Inputs are QLM training likelihoods.
//! No test labels. The probe measures one local replacement before hard model selection.
use knotrail::{
    compute::{Call, Operations, Options, Session},
    ordered2::{commit, Body, EdgeDecl, Edit, Graph, Store},
    pin, Id, Pin,
};
use serde_json::json;
use std::{convert::Infallible, fmt::Debug, time::Instant};
struct Abort(String);
impl<E: Debug> From<E> for Abort {
    fn from(e: E) -> Self {
        Self(format!("{e:?}"))
    }
}
type R<T> = Result<T, Abort>;
const WIN: Id = 1000;
struct Objective;
impl Operations for Objective {
    type Value = Vec<u64>;
    type Error = Infallible;
    fn version(&self) -> Pin {
        pin(b"negative log2 loss, first minimum, 1")
    }
    fn identity(&self, v: &Vec<u64>) -> Pin {
        pin(&v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
    }
    fn run(&self, call: Call<'_, Vec<u64>>) -> Result<Vec<u64>, Infallible> {
        let vals = || call.inputs.iter().filter_map(|s| s.value());
        Ok(match call.node.record.label {
            "Column" => call.observed.cloned().unwrap_or_default(),
            "Loss" => vals()
                .next()
                .map(|col| {
                    vec![col
                        .iter()
                        .map(|&b| -f64::from_bits(b).log2())
                        .sum::<f64>()
                        .to_bits()]
                })
                .unwrap_or_default(),
            "Winner" => vals()
                .enumerate()
                .filter(|(_, v)| !v.is_empty())
                .min_by(|a, b| a.1[0].cmp(&b.1[0]))
                .map(|(i, v)| vec![i as u64, v[0]])
                .unwrap_or_default(),
            _ => unreachable!(),
        })
    }
}
fn row(id: Id, inputs: impl Iterator<Item = Id>) -> R<Edit> {
    let mut edge = vec![];
    for (j, target) in inputs.enumerate() {
        edge.push(EdgeDecl {
            id: 100 * id + j as Id,
            target,
            body: Body::new("reads", 1, &[])?,
            weight: 1.,
            port: 0,
        });
    }
    Ok(Edit::SetRow(id, edge))
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{}", e.0);
        std::process::exit(1)
    }
}
fn run() -> R<()> {
    let args: Vec<_> = std::env::args().collect();
    assert_eq!(args.len(), 4);
    let cap: usize = args[2].parse()?;
    let repeat: usize = args[3].parse()?;
    assert!((1..=100).contains(&repeat) && cap <= 10000);
    let r: Vec<Vec<f64>> = serde_json::from_slice(&std::fs::read(&args[1])?)?;
    let n = r[0].len();
    assert!((65..=67).contains(&n) && r.len() <= 6000);
    assert!(r
        .iter()
        .all(|row| row.len() == n && row.iter().all(|p| *p > 0. && *p <= 1.)));
    let inputs = (0..n)
        .map(|i| {
            (
                i as Id + 1,
                r.iter().map(|x| x[i].to_bits()).collect::<Vec<_>>(),
            )
        })
        .collect::<Vec<_>>();
    let start = Instant::now();
    let mut store = Store::new();
    let mut edits = vec![];
    for i in 1..=n as Id {
        edits.push(Edit::PutNode(i, Body::new("Column", 1, &[])?));
        edits.push(Edit::PutNode(i + 100, Body::new("Loss", 1, &[])?));
    }
    edits.push(Edit::PutNode(WIN, Body::new("Winner", 1, &[])?));
    for i in 1..=n as Id {
        edits.push(row(i + 100, std::iter::once(i))?);
    }
    edits.push(row(WIN, 101..101 + n as Id)?);
    let tip = commit(&store, &[], &edits)?.admit(&mut store)?;
    let g = Graph::open(&store, tip)?;
    let options = Options {
        operations: cap,
        workers: 1,
        remembered: 0,
        ..Options::DEFAULT
    };
    let mut s = Session::new(Objective, &g, options.clone())?;
    let first = s.observe(&g, inputs.clone())?.ran();
    let original = s.value(0, WIN).unwrap().clone();
    let prep = start.elapsed().as_micros();
    let mut stats = vec![];
    for i in 0..n {
        let changed = inputs[(i + 1) % n].1.clone();
        let mut ran = 0;
        let mut cold = 0;
        let mut t = 0;
        let mut c = 0;
        let mut winner = vec![];
        for _ in 0..repeat {
            let tick = Instant::now();
            let (result, k) = s.probe(|p| -> R<_> {
                let tr = p.intervene(&g, 0, i as u64 + 1, Some(changed.clone()))?;
                Ok((p.value(0, WIN).unwrap().clone(), tr.ran()))
            })?;
            t += tick.elapsed().as_nanos();
            ran += k;
            assert_eq!(s.value(0, WIN), Some(&original));
            assert_eq!(s.value(0, i as Id + 1), Some(&inputs[i].1));
            let tick = Instant::now();
            let mut fresh = Session::new(Objective, &g, options.clone())?;
            let mut data = inputs.clone();
            data[i].1 = changed.clone();
            cold += fresh.observe(&g, data)?.ran();
            c += tick.elapsed().as_nanos();
            assert_eq!(fresh.value(0, WIN), Some(&result));
            winner = result;
        }
        stats.push(
            json!({"replace":i,"winner":winner,"probe":ran,"cold":cold,"probe_ns":t,"cold_ns":c}),
        );
    }
    println!(
        "{}",
        json!({"base":original,"initial":first,"n":n,"rows":r.len(),"repeat":repeat,"prep_us":prep,"all":stats})
    );
    Ok(())
}
