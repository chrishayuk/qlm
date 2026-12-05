use super::*;

pub(super) fn lcg(seed: &mut u64) -> f64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*seed >> 11) as f64 / (1u64 << 53) as f64) - 0.5
}

/// Random vocabulary (words, END = zero row, START), addressing vectors with a final 1.
fn vocab(words: usize, d: usize, dq: usize, seed: &mut u64) -> (Vec<f64>, Vec<f64>) {
    let rows = words + 2;
    let mut emb: Vec<f64> = (0..rows * d).map(|_| lcg(seed)).collect();
    emb[words * d..(words + 1) * d]
        .iter_mut()
        .for_each(|x| *x = 0.0);
    let mut eq = Vec::with_capacity(rows * (dq + 1));
    for r in 0..rows {
        let h = &emb[r * d..r * d + dq];
        let nrm = h.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
        eq.extend(h.iter().map(|x| x / nrm));
        eq.push(1.0);
    }
    (emb, eq)
}

/// Sentences of the given lengths (END last) from `words` word ids.
fn sentences(lens: &[usize], words: usize, seed: &mut u64) -> Sequences {
    let mut tok = Vec::new();
    let mut offsets = vec![0];
    for &l in lens {
        for t in 0..l {
            tok.push(if t + 1 == l {
                words
            } else {
                ((lcg(seed) + 0.5) * words as f64) as usize % words
            });
        }
        offsets.push(tok.len());
    }
    Sequences { tok, offsets }
}

/// The reference, pair by pair as lcurve.py's `pairs`/`attend`/`attn_grad`.
pub(super) struct Naive {
    pub(super) pos: Vec<usize>,
    q: Vec<usize>,
    pub(super) k: Vec<usize>,
    b: Vec<usize>,
}

pub(super) fn naive_pairs(st: &AttnStep) -> Naive {
    let mut nv = Naive {
        pos: vec![],
        q: vec![],
        k: vec![],
        b: vec![],
    };
    let off = &st.seqs.offsets;
    for si in 0..off.len() - 1 {
        let o = off[si];
        for t in 0..off[si + 1] - o {
            for j in 0..t.saturating_sub(1) {
                nv.pos.push(o + t);
                nv.q.push(st.cur[o + t]);
                nv.k.push(st.seqs.tok[o + j]);
                nv.b.push(st.bands.band(t - 1 - j));
            }
        }
    }
    nv
}

pub(super) fn naive_attend(st: &AttnStep, nv: &Naive, p: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let (q1, d, nb, n) = (st.q1, st.d, st.bands.count(), st.n());
    let m = &p[..q1 * q1];
    let bb = &p[q1 * q1..q1 * q1 + nb];
    let qb = &p[q1 * q1 + nb..];
    let s: Vec<f64> = (0..nv.pos.len())
        .map(|i| {
            let (eq, ek) = (st.eqv(nv.q[i]), st.eqv(nv.k[i]));
            let mut v = 0.0;
            for a in 0..q1 {
                for c in 0..q1 {
                    v += eq[a] * m[a * q1 + c] * ek[c];
                }
            }
            v + bb[nv.b[i]] + dot(eq, &qb[nv.b[i] * q1..(nv.b[i] + 1) * q1])
        })
        .collect();
    let mut mx = vec![f64::NEG_INFINITY; n];
    for i in 0..s.len() {
        mx[nv.pos[i]] = mx[nv.pos[i]].max(s[i]);
    }
    let mut z = vec![0.0; n];
    for i in 0..s.len() {
        z[nv.pos[i]] += (s[i] - mx[nv.pos[i]]).exp();
    }
    let al: Vec<f64> = (0..s.len())
        .map(|i| (s[i] - mx[nv.pos[i]]).exp() / z[nv.pos[i]])
        .collect();
    let mut r = vec![0.0; n * d];
    for i in 0..s.len() {
        for c in 0..d {
            r[nv.pos[i] * d + c] += al[i] * st.embv(nv.k[i])[c];
        }
    }
    (al, r)
}

fn naive_grad(st: &AttnStep, nv: &Naive, al: &[f64], g: &[f64]) -> Vec<f64> {
    let (q1, d, nb, n) = (st.q1, st.d, st.bands.count(), st.n());
    let a: Vec<f64> = (0..al.len())
        .map(|i| dot(&g[nv.pos[i] * d..(nv.pos[i] + 1) * d], st.embv(nv.k[i])))
        .collect();
    let mut abar = vec![0.0; n];
    for i in 0..al.len() {
        abar[nv.pos[i]] += al[i] * a[i];
    }
    let mut out = vec![0.0; n_params(q1, nb)];
    for i in 0..al.len() {
        let ds = al[i] * (a[i] - abar[nv.pos[i]]);
        let (eq, ek) = (st.eqv(nv.q[i]), st.eqv(nv.k[i]));
        for x in 0..q1 {
            for y in 0..q1 {
                out[x * q1 + y] += ds * eq[x] * ek[y];
            }
        }
        out[q1 * q1 + nv.b[i]] += ds;
        for x in 0..q1 {
            out[q1 * q1 + nb + nv.b[i] * q1 + x] += ds * eq[x];
        }
    }
    out
}

pub(super) struct Case {
    pub(super) st: AttnStep,
    pub(super) p: Vec<f64>,
    pub(super) g: Vec<f64>,
    pub(super) words: usize,
}

pub(super) fn case(lens: &[usize], edges: Vec<usize>, story: bool, seed: u64) -> Case {
    let mut s = seed;
    let (words, d, dq) = (23, 7, 4);
    let (emb, eq) = vocab(words, d, dq, &mut s);
    let mut seqs = sentences(lens, words, &mut s);
    if story {
        // chunks spanning several sentences: concatenate pairs of sentences
        let off = &seqs.offsets;
        let mut o2: Vec<usize> = off.iter().step_by(2).cloned().collect();
        if *o2.last().unwrap() != seqs.tok.len() {
            o2.push(seqs.tok.len());
        }
        seqs.offsets = o2;
    }
    let cur = queries(&seqs, words + 1, story.then_some(words));
    let st = AttnStep::new(emb, d, eq, dq + 1, seqs, cur, Bands::new(edges).unwrap()).unwrap();
    let p: Vec<f64> = (0..st.n_params()).map(|_| 2.0 * lcg(&mut s)).collect();
    let g: Vec<f64> = (0..st.n() * d).map(|_| lcg(&mut s)).collect();
    Case { st, p, g, words }
}

pub(super) fn assert_close(a: &[f64], b: &[f64], tol: f64, what: &str) {
    assert_eq!(a.len(), b.len());
    let scale = b.iter().fold(0.0f64, |m, x| m.max(x.abs())).max(1.0);
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() <= tol * scale, "{what}[{i}]: {x} vs {y}");
    }
}

pub(super) const LENS: [usize; 12] = [1, 2, 3, 9, 14, 5, 22, 2, 0, 17, 8, 30];

fn check_against_naive(c: &Case) {
    let nv = naive_pairs(&c.st);
    assert_eq!(nv.pos.len() as u64, c.st.pairs());
    let (al, r) = naive_attend(&c.st, &nv, &c.p);
    assert_close(&c.st.read(&c.p), &r, 1e-13, "read");
    let x = c.st.states(&c.p);
    let d = c.st.d;
    for i in 0..c.st.n() {
        assert_eq!(&x[i * 2 * d..i * 2 * d + d], c.st.embv(c.st.cur[i]));
    }
    assert_close(
        &c.st.grad(&c.p, &c.g),
        &naive_grad(&c.st, &nv, &al, &c.g),
        1e-13,
        "grad",
    );
}

#[test]
fn matches_naive_sentences() {
    check_against_naive(&case(&LENS, vec![1, 3, 7], false, 3));
}

#[test]
fn matches_naive_many_bands_and_story_chunks() {
    let lens: Vec<usize> = (0..40).map(|i| 3 + (i * 7) % 29).collect();
    let c = case(&lens, vec![1, 3, 7, 15, 31, 63], true, 5);
    assert_eq!(c.st.n_params(), 25 + 7 + 7 * 5);
    assert!(c.st.seqs.offsets.windows(2).any(|w| w[1] - w[0] > 32));
    check_against_naive(&c);
}

#[test]
fn bands_and_queries() {
    let b = Bands::new(vec![1, 3, 7]).unwrap();
    let got: Vec<usize> = (0..10).map(|x| b.band(x)).collect();
    assert_eq!(got, vec![0, 0, 1, 1, 2, 2, 2, 2, 3, 3]);
    assert!(Bands::new(vec![3, 3]).is_err());
    assert_eq!(Bands::new(vec![]).unwrap().band(5), 0);
    // a story chunk: [a b END c END d]; END = 9, START = 10
    let seqs = Sequences {
        tok: vec![1, 2, 9, 3, 9, 4],
        offsets: vec![0, 6],
    };
    assert_eq!(queries(&seqs, 10, Some(9)), vec![10, 1, 2, 10, 3, 10]);
    assert_eq!(queries(&seqs, 10, None), vec![10, 1, 2, 9, 3, 9]);
}

#[test]
fn end_resets_query_but_keeps_candidates() {
    let c = case(&[4, 5], vec![1, 3, 7], true, 9);
    // one chunk of 9 tokens with END at index 3: position 4's query is START (not END),
    // and its candidates are tokens 0..3 (the END itself, at t - 1, is excluded, as the
    // current word always is); later positions still see the END and the first sentence.
    assert_eq!(c.st.seqs.offsets, vec![0, 9]);
    assert_eq!(c.st.cur[4], c.words + 1);
    assert_eq!(c.st.cur[3], c.st.seqs.tok[2]);
    check_against_naive(&c);
}

#[test]
fn empty_candidate_positions_read_zero_and_have_no_gradient() {
    // sequences of length 0, 1 and 2: no position has a candidate
    let c = case(&[1, 2, 0, 2, 1], vec![1, 3, 7], false, 13);
    assert_eq!(c.st.pairs(), 0);
    assert!(c.st.read(&c.p).iter().all(|&x| x == 0.0));
    assert!(c.st.grad(&c.p, &c.g).iter().all(|&x| x == 0.0));
    // and in a longer sentence, positions 0 and 1 read zero
    let c = case(&[6], vec![1, 3, 7], false, 13);
    let r = c.st.read(&c.p);
    assert!(r[..2 * c.st.d].iter().all(|&x| x == 0.0));
    assert!(r[2 * c.st.d..3 * c.st.d].iter().any(|&x| x != 0.0));
}

/// f(p) = Σ g · read(p) is linear in the read, so its gradient is grad(p, g).
fn check_finite_differences(c: &Case) {
    let f = |p: &[f64]| dot(&c.g, &c.st.read(p));
    let gr = c.st.grad(&c.p, &c.g);
    let (q1, nb) = (c.st.q1, c.st.bands.count());
    let groups = [
        ("M", 0, q1 * q1),
        ("bb", q1 * q1, q1 * q1 + nb),
        ("qb", q1 * q1 + nb, n_params(q1, nb)),
    ];
    let h = 1e-6;
    for (name, lo, hi) in groups {
        for i in lo..hi {
            let mut pp = c.p.clone();
            pp[i] += h;
            let mut pm = c.p.clone();
            pm[i] -= h;
            let fd = (f(&pp) - f(&pm)) / (2.0 * h);
            assert!(
                (fd - gr[i]).abs() < 1e-7 * (1.0 + gr[i].abs()),
                "{name}[{}]: fd {fd} vs {}",
                i - lo,
                gr[i]
            );
        }
    }
}

#[test]
fn finite_differences_every_parameter() {
    check_finite_differences(&case(&LENS, vec![1, 3, 7], false, 17));
    let lens: Vec<usize> = (0..10).map(|i| 4 + (i * 11) % 23).collect();
    check_finite_differences(&case(&lens, vec![1, 3, 7, 15, 31, 63], true, 19));
}

#[test]
fn loss_grad_matches_composition_and_finite_differences() {
    let c = case(&LENS, vec![1, 3, 7], false, 29);
    let d = c.st.d;
    let v = c.words + 1;
    let mut s = 31u64;
    let w: Vec<f64> = (0..(2 * d + 1) * v).map(|_| lcg(&mut s)).collect();
    let (f, gr) = c.st.loss_grad(&c.p, &w, v);
    let x = c.st.states(&c.p);
    let (f0, g0) = linear::nll_grad_input(&x, &c.st.seqs.tok, 2 * d, &w, v, d, 2 * d);
    assert_eq!(f, f0);
    assert_eq!(gr, c.st.grad(&c.p, &g0));
    assert_eq!(
        c.st.loss(&c.p, &w, v),
        linear::nll(&x, &c.st.seqs.tok, 2 * d, &w, v)
    );
    let h = 1e-6;
    for i in [0, 7, 24, 25, 28, 29, 40, c.st.n_params() - 1] {
        let mut pp = c.p.clone();
        pp[i] += h;
        let mut pm = c.p.clone();
        pm[i] -= h;
        let fd = (c.st.loss(&pp, &w, v) - c.st.loss(&pm, &w, v)) / (2.0 * h);
        assert!((fd - gr[i]).abs() < 1e-8, "p[{i}]: fd {fd} vs {}", gr[i]);
    }
}

#[test]
fn deterministic_across_thread_counts() {
    // enough sequences for every group to be used
    let lens: Vec<usize> = (0..300).map(|i| 1 + (i * 13) % 40).collect();
    let c = case(&lens, vec![1, 3, 7], true, 37);
    assert!(c.st.groups.len() > 32);
    let run = |k: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(k)
            .build()
            .unwrap();
        pool.install(|| (c.st.states(&c.p), c.st.grad(&c.p, &c.g)))
    };
    let (x1, g1) = run(1);
    let (x4, g4) = run(4);
    let (x7, g7) = run(7);
    assert!(x1
        .iter()
        .zip(&x4)
        .chain(x1.iter().zip(&x7))
        .all(|(a, b)| a.to_bits() == b.to_bits()));
    assert!(g1
        .iter()
        .zip(&g4)
        .chain(g1.iter().zip(&g7))
        .all(|(a, b)| a.to_bits() == b.to_bits()));
}

#[test]
fn rejects_bad_input() {
    let mut s = 1u64;
    let (emb, eq) = vocab(5, 3, 2, &mut s);
    let b = || Bands::new(vec![1, 3, 7]).unwrap();
    let seqs = |off: Vec<usize>| Sequences {
        tok: vec![1, 2, 3],
        offsets: off,
    };
    assert!(AttnStep::new(
        emb.clone(),
        3,
        eq.clone(),
        3,
        seqs(vec![0, 2]),
        vec![6, 1, 2],
        b()
    )
    .is_err());
    assert!(AttnStep::new(
        emb.clone(),
        3,
        eq.clone(),
        3,
        seqs(vec![0, 3]),
        vec![6, 1],
        b()
    )
    .is_err());
    assert!(AttnStep::new(
        emb.clone(),
        3,
        eq.clone(),
        3,
        seqs(vec![0, 3]),
        vec![7, 1, 2],
        b()
    )
    .is_err());
    assert!(AttnStep::new(
        emb.clone(),
        3,
        eq[3..].to_vec(),
        3,
        seqs(vec![0, 3]),
        vec![6, 1, 2],
        b()
    )
    .is_err());
    assert!(AttnStep::new(emb, 3, eq, 3, seqs(vec![0, 1, 3]), vec![6, 1, 6], b()).is_ok());
}

#[test]
fn pair_weights_are_the_kernel_weights() {
    for c in [
        case(&LENS, vec![1, 3, 7], false, 3),
        case(&[4, 0, 11, 1, 6], vec![1, 3, 7], true, 5),
    ] {
        let nv = naive_pairs(&c.st);
        let (al, _) = naive_attend(&c.st, &nv, &c.p);
        let (w, starts) = c.st.weights_of(&c.p);
        assert_eq!(w.len() as u64, c.st.pairs());
        assert_eq!(starts.len(), c.st.n() + 1);
        assert_eq!(*starts.last().unwrap(), w.len());
        assert_close(&w, &al, 1e-13, "alpha");
        // pair i belongs to position nv.pos[i]; each position's weights sum to 1 (or it has none)
        for (t, se) in starts.windows(2).enumerate() {
            assert!(nv.pos[se[0]..se[1]].iter().all(|&p| p == t));
            let z: f64 = w[se[0]..se[1]].iter().sum();
            assert!(
                se[0] == se[1] || (z - 1.0).abs() < 1e-12,
                "position {t}: {z}"
            );
        }
        // Σ α v(k) over a position's slice is its read
        let (r, d) = (c.st.read(&c.p), c.st.d);
        for (t, se) in starts.windows(2).enumerate() {
            let mut x = vec![0.0; d];
            for (i, &a) in (se[0]..se[1]).zip(&w[se[0]..se[1]]) {
                for (o, &e) in x.iter_mut().zip(c.st.embv(nv.k[i])) {
                    *o += a * e;
                }
            }
            assert_eq!(&x[..], &r[t * d..(t + 1) * d], "position {t}");
        }
    }
}
