//! Post hoc equivalence audit, never part of the learner.
//! For each regular stride, the d residue classes are independent documents.
//! A zero-discount bigram then counts transitions separated by d input positions.
use qlm_block::{ExactConfig, ExactMemory};
use serde_json::{json, Value};
use std::{collections::BTreeMap, env, fs, path::Path};
const A: [usize; 8] = [0, 1, 8, 9, 16, 18, 24, 27];
#[derive(Default)]
struct Audit {
    n: usize,
    active: usize,
    changed: usize,
    multi: usize,
    largest: f64,
    max_rel: f64,
    hit: usize,
}
fn pairs(hist: &[u32], y: u32, width: usize, a: usize) -> (f64, f64, usize) {
    let q = hist.len() - 1 - a % 8;
    let d = 1 + a / 8;
    let strands = (0..d)
        .map(|start| {
            hist[start..q]
                .iter()
                .step_by(d)
                .copied()
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let parts = strands.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let mem = ExactMemory::build_documents(
        &parts,
        width,
        ExactConfig {
            order: 2,
            discount: 0.,
            floor: 0.1,
        },
    )
    .unwrap();
    let ctx = [hist[q]];
    let count = mem
        .evidence(&ctx)
        .iter()
        .find(|e| e.length == 1)
        .map_or(0, |e| e.total as usize);
    if count == 0 {
        return (0., 1., 0);
    }
    let dist = mem.dist(&ctx).unwrap();
    assert!((dist.iter().sum::<f64>() - 1.).abs() < 1e-10);
    (
        0.875 * dist.get(y as usize).copied().unwrap_or(0.),
        0.125,
        count,
    )
}
fn ids<'a>(seq: impl Iterator<Item = &'a str>) -> Vec<u32> {
    let mut book = BTreeMap::new();
    seq.map(|s| {
        let n = book.len() as u32;
        *book.entry(s).or_insert(n)
    })
    .collect()
}
impl Audit {
    fn compare(&mut self, actual: f64, alt: f64, count: usize, cut: f64) {
        let delta = (actual - alt).abs();
        self.n += 1;
        self.active += usize::from(count > 0);
        self.multi += usize::from(count > 1);
        self.largest = self.largest.max(delta);
        if alt > 1e-90 {
            self.max_rel = self.max_rel.max(delta / alt);
        }
        self.changed += usize::from((actual - cut).abs() > 1e-12);
        self.hit += usize::from(alt > cut + 1e-12);
        assert!(delta < 1e-12, "{actual} {alt}");
    }
    fn print(&self, name: &str) {
        println!(
            "{}",
            json!({"split":name,"n":self.n,"active":self.active,"multi":self.multi,"max_abs":self.largest,"max_relative_over_1e90_inverse":self.max_rel,"diff_from_cut":self.changed,"raised_target":self.hit})
        );
    }
}
fn tiny(b: &Path, name: &str) {
    let raw = fs::read_to_string(b.join(format!("data/{name}.txt"))).unwrap();
    let cache = fs::read_to_string(b.join(format!("graph/{name}.full"))).unwrap();
    let mut evidence = cache.lines();
    let mut audit = Audit::default();
    for (j, s) in raw.lines().enumerate() {
        let w = ids(s.split_whitespace());
        for t in 16..64 {
            let r: Value = serde_json::from_str(evidence.next().unwrap()).unwrap();
            assert_eq!(r[0], j);
            assert_eq!(r[1], t);
            assert_eq!(r[2], w[t]);
            let width = 1 + *w[..t].iter().max().unwrap() as usize;
            for (i, a) in A.into_iter().enumerate() {
                let (p, residual, count) = pairs(&w[..t], w[t], width, a);
                assert_eq!(count, r[8][i].as_array().unwrap().len());
                assert!((residual - r[5][i].as_f64().unwrap()).abs() < 1e-12);
                audit.compare(r[4][i].as_f64().unwrap(), p, count, 0.);
            }
        }
    }
    assert!(evidence.next().is_none());
    audit.print(name);
}
fn book(b: &Path, name: &str) {
    let txt = fs::read_to_string(b.join(format!("{name}.words"))).unwrap();
    let data = fs::read_to_string(b.join(format!("{name}.full"))).unwrap();
    let mut audit = Audit::default();
    for line in data.lines() {
        let r: Value = serde_json::from_str(line).unwrap();
        let t = r[0].as_u64().unwrap() as usize;
        let off = (t / 32 - 1) * 32;
        let w = ids(txt.lines().skip(off).take(t - off + 1));
        let k = w.len() - 1;
        let width = 1 + *w[..k].iter().max().unwrap() as usize;
        let base = r[6][3].as_f64().unwrap();
        for (i, a) in A.into_iter().enumerate() {
            let (p, residual, count) = pairs(&w[..k], w[k], width, a);
            audit.compare(
                r[6][10 + i].as_f64().unwrap(),
                p + residual * base,
                count,
                base,
            );
        }
    }
    audit.print(name);
}
fn main() {
    let a: Vec<_> = env::args().collect();
    let root = Path::new(&a[1]);
    for name in ["cal", "screen", "test", "other_test"] {
        tiny(root, name);
    }
    tiny(&root.join("second"), "test");
    for name in [
        "frankenstein",
        "moby_dick",
        "pride_and_prejudice",
        "pg14668",
        "pg15659",
        "pg21",
        "pg6685",
    ] {
        book(&root.join("v05"), name)
    }
}
