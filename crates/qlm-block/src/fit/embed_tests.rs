use super::*;

const BUDGET: SvdBudget = SvdBudget {
    oversample: 4,
    power_iters: 4,
    seed: 0,
    max_sweeps: 64,
};

fn spec() -> PpmiSpec {
    PpmiSpec {
        offsets: vec![-2, -1, 1, 2],
        alpha: 0.75,
    }
}

/// The value at (row, col), 0 when not stored.
fn at(p: &Csr, r: usize, c: usize) -> f64 {
    let (a, b) = (p.indptr()[r], p.indptr()[r + 1]);
    (a..b)
        .find(|&e| p.indices()[e] == c)
        .map_or(0.0, |e| p.data()[e])
}

#[test]
fn ppmi_counts_positional_contexts_with_padding() {
    // one sentence "0 1" over V = 2: END = 2, START = 3, width 4
    let p = ppmi(&[vec![0, 1]], 2, &spec()).unwrap();
    assert_eq!((p.rows(), p.cols()), (2, 16));
    // 8 co-occurrences, each (word, context) once: word 0 at t = 0 sees START (-2, -1), 1 (+1), END (+2)
    let ctx0 = [3, 4 + 3, 8 + 1, 12 + 2];
    let ctx1 = [3, 4, 8 + 2, 12 + 2];
    // p_w = 1/2; context counts: (-2, START) twice, (+2, END) twice, the rest once
    let alpha = 0.75f64;
    let z = 2.0 * 2f64.powf(alpha) + 4.0;
    let pmi = |n: f64, cnt: f64| (n / 8.0 / (0.5 * (cnt.powf(alpha) / z))).ln();
    for &c in &ctx0 {
        let cnt = if c == 3 || c == 14 { 2.0 } else { 1.0 };
        let want = pmi(1.0, cnt);
        assert_eq!(
            at(&p, 0, c),
            if want > 0.0 { want } else { 0.0 },
            "word 0 context {c}"
        );
    }
    for &c in &ctx1 {
        let cnt = if c == 3 || c == 14 { 2.0 } else { 1.0 };
        let want = pmi(1.0, cnt);
        assert_eq!(
            at(&p, 1, c),
            if want > 0.0 { want } else { 0.0 },
            "word 1 context {c}"
        );
    }
    // only positive values are stored, in increasing column order
    assert!(p.data().iter().all(|&x| x > 0.0));
}

#[test]
fn ppmi_refuses_malformed_input() {
    assert_eq!(
        ppmi(&[vec![0]], 0, &spec()),
        Err(EmbedError::EmptyVocabulary)
    );
    assert_eq!(ppmi(&[vec![]], 3, &spec()), Err(EmbedError::EmptyCorpus));
    assert_eq!(ppmi(&[], 3, &spec()), Err(EmbedError::EmptyCorpus));
    assert_eq!(
        ppmi(&[vec![0], vec![1, 5]], 3, &spec()),
        Err(EmbedError::WordOutOfRange { sentence: 1, id: 5 })
    );
    for offsets in [
        vec![0],
        vec![3],
        vec![-3],
        vec![1, 1],
        vec![i64::MIN],
        vec![i64::MAX],
    ] {
        let bad = PpmiSpec {
            offsets: offsets.clone(),
            alpha: 0.75,
        };
        assert!(
            matches!(ppmi(&[vec![0]], 1, &bad), Err(EmbedError::Offset(_))),
            "{offsets:?}"
        );
    }
    // sizes from the vocabulary are checked, never wrapped
    assert_eq!(
        ppmi(&[vec![0]], usize::MAX, &spec()),
        Err(EmbedError::Overflow("vocabulary + 2"))
    );
    assert_eq!(
        ppmi(&[vec![0]], usize::MAX / 2, &spec()),
        Err(EmbedError::Overflow("offsets x (vocabulary + 2)"))
    );
    // guardian, 2c6314ab: sizes that fit a usize but not an allocation were a capacity panic
    let one = PpmiSpec {
        offsets: vec![1],
        alpha: 0.75,
    };
    assert_eq!(
        ppmi(&[vec![0]], usize::MAX - 2, &one),
        Err(EmbedError::Overflow("vocabulary + 1 values"))
    );
    assert_eq!(
        ppmi(&[vec![0]], qlm_wgraph::factorise::MAX_VALUES - 1, &one),
        Err(EmbedError::Overflow("offsets x (vocabulary + 2) values"))
    );
    let none = PpmiSpec {
        offsets: vec![],
        alpha: 0.75,
    };
    assert_eq!(ppmi(&[vec![0]], 1, &none), Err(EmbedError::NoOffsets));
    for alpha in [0.0, -1.0, 1.5, f64::NAN] {
        let bad = PpmiSpec {
            offsets: vec![1],
            alpha,
        };
        assert!(matches!(
            ppmi(&[vec![0]], 1, &bad),
            Err(EmbedError::Alpha(_))
        ));
    }
}

#[test]
fn ppmi_does_not_depend_on_sentence_order_within_a_count() {
    let s = vec![vec![0, 1, 2], vec![2, 1, 0], vec![1, 1]];
    let mut r = s.clone();
    r.reverse();
    assert_eq!(ppmi(&s, 3, &spec()).unwrap(), ppmi(&r, 3, &spec()).unwrap());
}

/// A small corpus with structure: two word classes that occur in different frames.
fn corpus() -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    for i in 0..40usize {
        let (a, b) = (i % 4, 4 + (i / 4) % 4);
        out.push(vec![8, a, 9, b]);
        out.push(vec![b, 10, a, 11]);
    }
    out
}

#[test]
fn the_embedding_is_u_root_s_and_deterministic() {
    let p = ppmi(&corpus(), 12, &spec()).unwrap();
    let e = embedding(&p, 3, &BUDGET).unwrap();
    assert_eq!((e.rows(), e.cols()), (12, 3));
    assert_eq!(e, embedding(&p, 3, &BUDGET).unwrap());
    let svd = truncated_svd(&p, 3, &BUDGET).unwrap();
    for r in 0..12 {
        for c in 0..3 {
            let want = svd.u[r * 3 + c] * svd.s[c] / svd.s[c].max(SINGULAR_FLOOR).sqrt();
            assert_eq!(e.row(r)[c], want);
        }
    }
}

#[test]
fn the_embedding_refuses_an_impossible_rank() {
    let p = ppmi(&corpus(), 12, &spec()).unwrap();
    assert!(matches!(
        embedding(&p, 0, &BUDGET),
        Err(EmbedError::Factorise(FactoriseError::Rank { .. }))
    ));
    assert!(matches!(
        embedding(&p, 13, &BUDGET),
        Err(EmbedError::Factorise(FactoriseError::Rank { .. }))
    ));
}
