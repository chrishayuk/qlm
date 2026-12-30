//! Retain common suffix witnesses. All transitions come from executed graphs.
//! No interpretation of a movement, operator or token is used in inference.
use super::*;
use std::time::Instant;
#[derive(Serialize, Deserialize)]
pub struct Input {
    base: Spec,
    repeated: bool,
}
#[derive(Default, Serialize, Deserialize, Debug)]
struct Verdict {
    fit: usize,
    program: Option<Vec<usize>>,
    reads: usize,
    visits: usize,
    slots: usize,
    us: u128,
}
impl Verdict {
    fn offer(&mut self, prefix: &[usize], op: usize, suffix: &[usize]) {
        self.fit += 1;
        let len = prefix.len() + 1 + suffix.len();
        if self.program.as_ref().is_none_or(|p| len < p.len()) {
            self.program = Some([prefix, &[op], suffix].concat())
        }
    }
}
#[derive(Serialize, Deserialize)]
struct Row {
    n: usize,
    arm: String,
    ids: Vec<usize>,
    rank_us: u128,
    rank_checks: usize,
    fast: Verdict,
    plain: Option<Verdict>,
}
#[derive(Serialize, Deserialize)]
pub struct Report {
    input: Input,
    ops: Vec<Code>,
    words: Vec<Vec<usize>>,
    rows: Vec<Row>,
    compile_us: u128,
    nodes: u64,
    edges: u64,
}
fn paths(parents: &[usize]) -> Vec<Vec<usize>> {
    let mut w = vec![vec![]];
    for &i in parents {
        w.push(vec![i])
    }
    for &i in parents {
        for &j in parents {
            w.push(vec![i, j])
        }
    }
    assert!(w.len() <= 64);
    w
}
fn follow(ix: &Index, p: &[usize], mut j: usize, cost: &mut Verdict) -> usize {
    for &i in p {
        cost.reads += 1;
        j = ix.maps[&i][j] as usize;
        if j == 0 {
            break;
        }
    }
    j
}
fn exact(ix: &Index, n: usize, ids: &[usize], words: &[Vec<usize>]) -> Verdict {
    let timer = Instant::now();
    let mut z = Verdict::default();
    let data = ix.data.data();
    let end = data
        .iter()
        .position(|row| row[0] as usize > n)
        .unwrap_or(data.len());
    let mut masks = vec![0u64; end];
    z.slots = masks.len();
    for j in 1..end {
        let label = ix.labels[data[j][0] as usize - 1];
        for (i, w) in words.iter().enumerate() {
            let k = follow(ix, w, j, &mut z);
            if k != 0 && data[k][2] == label {
                masks[j] |= 1 << i
            }
        }
    }
    for p in words {
        let start = ix.q[..n]
            .iter()
            .map(|&q| follow(ix, p, q, &mut z))
            .collect::<Vec<_>>();
        for &op in ids {
            z.visits += 1;
            let mut yes = u64::MAX;
            for &j in &start {
                z.reads += 1;
                yes &= masks[ix.maps[&op][j] as usize];
                if yes == 0 {
                    break;
                }
            }
            while yes != 0 {
                z.offer(p, op, &words[yes.trailing_zeros() as usize]);
                yes &= yes - 1;
            }
        }
    }
    z.us = timer.elapsed().as_micros();
    z
}
// Independent exhaustive scoring loop. No shared path cache or bit signatures.
fn audit(ix: &Index, n: usize, ids: &[usize], words: &[Vec<usize>]) -> Verdict {
    let timer = Instant::now();
    let mut z = Verdict::default();
    for p in words {
        for &op in ids {
            'candidate: for q in words {
                z.visits += 1;
                for row in 0..n {
                    let mut j = ix.q[row];
                    for i in p.iter().chain(std::iter::once(&op)).chain(q) {
                        z.reads += 1;
                        j = ix.maps[i][j] as usize;
                        if j == 0 {
                            continue 'candidate;
                        }
                    }
                    if ix.data.data()[j][2] != ix.labels[row] {
                        continue 'candidate;
                    }
                }
                z.offer(p, op, q)
            }
        }
    }
    z.us = timer.elapsed().as_micros();
    z
}
fn fit(input: Input, xs: Vec<Example>) -> Report {
    let s = &input.base;
    let (ops, allow) = grammar(s);
    let ix = Index::compile(&xs, &ops, &(0..ops.len()).collect::<Vec<_>>(), s.visits);
    let words = paths(&allow["parents"]);
    assert_eq!(s.depth, 5);
    assert!(s.counts.iter().all(|&n| n > 0 && n <= xs.len()));
    let mut rows = vec![];
    for &n in &s.counts {
        for arm in [
            "both", "random", "both_bad", "split", "shared", "old", "inverted",
        ] {
            let (ids, rank_us, rank_checks) = if let Some(list) = allow.get(arm) {
                (list.clone(), 0, 0)
            } else {
                let z = shortlist(&ix, n, &allow, s, arm);
                (z.subset, z.us, z.checks)
            };
            assert!(ids.len() * words.len() * words.len() <= s.limit);
            let plain_first = (s.seed ^ n as u64) & 1 == 0;
            let reference = || (arm == "split").then(|| audit(&ix, n, &ids, &words));
            let mut plain = if plain_first { reference() } else { None };
            let fast = exact(&ix, n, &ids, &words);
            if !plain_first {
                plain = reference()
            }
            if let Some(t) = &plain {
                assert_eq!(t.fit, fast.fit);
                assert_eq!(t.program, fast.program)
            }
            if let Some(p) = &fast.program {
                let z = execute(&xs[..n], &ops, Some(p), s.visits, false);
                assert_eq!(z.correct, n)
            }
            rows.push(Row {
                n,
                arm: arm.into(),
                ids,
                rank_us,
                rank_checks,
                fast,
                plain,
            })
        }
    }
    Report {
        input,
        ops,
        words,
        rows,
        compile_us: ix.us,
        nodes: ix.nodes,
        edges: ix.edges,
    }
}
fn sample(s: &Spec, n: usize, salt: u64, tied: bool) -> Vec<Example> {
    let mut xs = cases(s, n, salt);
    if tied {
        let mut rng = Rng(s.seed ^ ((salt + 299) << 40));
        for x in &mut xs {
            let key = x.seq.text[x.seq.trail[0]];
            for token in &mut x.seq.text {
                if *token != key {
                    *token = 1_000_000_001 + rng.pick(4) as u32
                }
            }
            x.seq.goal = x.seq.text[x.seq.referent];
            assert_ne!(key, x.seq.goal)
        }
    }
    xs
}
pub fn train(input: Input) -> Report {
    let xs = sample(
        &input.base,
        *input.base.counts.last().unwrap(),
        1,
        input.repeated,
    );
    fit(input, xs)
}
pub fn test(m: Report) -> serde_json::Value {
    let s = &m.input.base;
    let mut scores = vec![];
    for (salt, regime) in [(2, "ordinary"), (3, "long")] {
        for tied in [false, true] {
            let xs = sample(s, s.examples, salt, tied);
            let mut cache = BTreeMap::new();
            for r in &m.rows {
                let out = cache.entry(r.fast.program.clone()).or_insert_with(|| {
                    execute(
                        &xs,
                        &m.ops,
                        r.fast.program.as_deref(),
                        s.visits,
                        salt == 3 && !tied,
                    )
                });
                scores.push(json!({"regime":regime,"tied":tied,"arm":r.arm,"count":r.n,"out":out}))
            }
        }
    }
    json!({"seed":s.seed,"repeated":m.input.repeated,"scores":scores})
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_suffixes_equal_naive() {
        let ops = language();
        let mut xs = vec![];
        for bits in 0..64 {
            let text = (0..6).map(|j| 1 + ((bits >> j) & 1)).collect::<Vec<_>>();
            xs.push(Example {
                start: 2,
                seq: Trial {
                    goal: text[4],
                    text,
                    referent: 4,
                    trail: vec![],
                    revoke: 0,
                    sham: 0,
                    other: 0,
                },
            })
        }
        let ids = [0, 1, 2, 3, 4, 5, 7, 21];
        let words = paths(&[0, 1, 3, 5]);
        let ix = Index::compile(&xs, &ops, &ids, 6);
        for n in [1, 4, 32, 64] {
            let a = exact(&ix, n, &ids, &words);
            let b = audit(&ix, n, &ids, &words);
            assert_eq!(a.program, b.program);
            assert_eq!(a.fit, b.fit);
            assert!(a.fit > 0)
        }
    }
}
