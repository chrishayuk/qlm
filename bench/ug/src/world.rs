use crate::graph::V;
pub struct Rng(pub u64);
impl Rng {
    pub fn pick(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut a = self.0;
        a = (a ^ (a >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        a = (a ^ (a >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((a ^ (a >> 31)) % (n as u64)) as usize
    }
    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            v.swap(i, self.pick(i + 1))
        }
    }
}
#[derive(Debug, Clone)]
pub struct Case {
    pub rows: Vec<Vec<u32>>,
    pub gold: usize,
    pub via: Vec<usize>,
}
pub fn pack(cases: &[Case]) -> (V, Vec<(usize, usize)>) {
    let mut data = vec![[0; 3]];
    let mut qa = vec![];
    let mut row = 0;
    for (i, c) in cases.iter().enumerate() {
        qa.push((data.len(), data.len() + c.gold));
        for r in &c.rows {
            row += 1;
            for &v in r {
                data.push([i as u32, row, v]);
            }
        }
    }
    (V::Data(data), qa)
}
// Oracle generates a chain independently of the program algebra. Every row
// carries a key, one response, and varying private noise on either side.
pub fn chain(rng: &mut Rng, steps: &[i32], extra: usize, versions: usize, collide: bool) -> Case {
    let mut pool = (1..=2048).collect::<Vec<u32>>();
    rng.shuffle(&mut pool);
    let ids: Vec<_> = (0..=steps.len()).map(|_| pool.pop().unwrap()).collect();
    let mut records = vec![];
    let mut make = |a: u32, b: u32, delta: i32, tag: usize, rng: &mut Rng| {
        let pad = rng.pick(3);
        let mut row: Vec<_> = (0..pad + 1 + delta.unsigned_abs() as usize + rng.pick(3))
            .map(|_| pool.pop().unwrap())
            .collect();
        let i = pad + (-delta).max(0) as usize;
        let j = pad + delta.max(0) as usize;
        row[i] = a;
        row[j] = b;
        (row, i, j, tag)
    };
    for (t, &d) in steps.iter().enumerate() {
        for _ in 1..versions {
            records.push(make(
                ids[t],
                rng.pick(10000) as u32 + 4096,
                d,
                usize::MAX,
                rng,
            ));
        }
        records.push(make(ids[t], ids[t + 1], d, t, rng));
    }
    for i in 0..extra {
        let b = if collide && i == 0 {
            ids[steps.len()]
        } else {
            (25000 + i) as u32
        };
        records.push(make(
            20000 + i as u32,
            b,
            steps[rng.pick(steps.len())],
            usize::MAX,
            rng,
        ));
    }
    // Stable chronological ordering within key only.
    rng.shuffle(&mut records);
    for (t, &key) in ids[..steps.len()].iter().enumerate() {
        let i = records.iter().position(|x| x.3 == t).unwrap();
        let j = records.iter().rposition(|x| x.0[x.1] == key).unwrap();
        records.swap(i, j);
    }
    let mut rows = vec![vec![ids[0]]];
    let mut pos = 1;
    let mut via = vec![0; steps.len() * 2];
    for (r, i, j, t) in records {
        if t != usize::MAX {
            via[2 * t] = pos + i;
            via[2 * t + 1] = pos + j
        }
        pos += r.len();
        rows.push(r)
    }
    Case {
        rows,
        gold: *via.last().unwrap(),
        via,
    }
}

// A second, dense generator. The oracle carries indices of latent states, not
// executable paths. Every field is a valid input to the next layer.
pub fn lattice(rng: &mut Rng, steps: &[i32], width: usize, versions: usize, reverse: bool) -> Case {
    let mut labels = std::collections::BTreeSet::new();
    let mut fresh = |rng: &mut Rng| loop {
        let x = 1_000_100_000 + rng.pick(1_000_000_000) as u32;
        if labels.insert(x) {
            break x;
        }
    };
    let mut keys = (0..width).map(|_| fresh(rng)).collect::<Vec<_>>();
    let mut at = rng.pick(width);
    let q = keys[at];
    let mut records = vec![];
    for (i, &d) in steps.iter().enumerate() {
        let end = i + 1 == steps.len();
        let outputs = (0..width).map(|_| fresh(rng)).collect::<Vec<_>>();
        let mut choice = None;
        for t in 0..versions {
            let mut order = (0..width).collect::<Vec<_>>();
            rng.shuffle(&mut order);
            for j in order {
                let l = 2 + rng.pick(2);
                let h = l + 3 + rng.pick(2);
                let mut row = vec![];
                for k in 0..h {
                    if k == l {
                        row.push(keys[j]);
                        continue;
                    }
                    let v = rng.pick(width);
                    row.push(if end { fresh(rng) } else { outputs[v] });
                    if j == at
                        && t + 1 == versions
                        && k == l.checked_add_signed(d as isize).unwrap()
                    {
                        choice = Some(v);
                    }
                }
                let mark = (j == at && t + 1 == versions).then_some((
                    i,
                    l,
                    l.checked_add_signed(d as isize).unwrap(),
                ));
                records.push((row, mark));
            }
        }
        keys = outputs;
        at = choice.unwrap();
    }
    if reverse {
        records.reverse()
    }
    let mut rows = vec![vec![q]];
    let mut pos = 1;
    let mut via = vec![0; steps.len() * 2];
    for (row, mark) in records {
        if let Some((i, x, y)) = mark {
            via[i * 2] = pos + x;
            via[i * 2 + 1] = pos + y
        }
        pos += row.len();
        rows.push(row);
    }
    Case {
        rows,
        gold: *via.last().unwrap(),
        via,
    }
}
pub fn reverse_case(mut c: Case) -> Case {
    let total = c.rows.iter().map(Vec::len).sum::<usize>();
    let mut p = 1;
    for row in &c.rows[1..] {
        for k in &mut c.via {
            if (p..p + row.len()).contains(&*k) {
                *k = total + 1 + (total - p - row.len() + 1) + (*k - p)
            }
        }
        p += row.len();
    }
    for k in &mut c.via {
        *k -= total + 1
    }
    c.gold = *c.via.last().unwrap();
    c.rows[1..].reverse();
    c
}
