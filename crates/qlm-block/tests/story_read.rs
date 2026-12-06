//! The story read ([`qlm_block::story::StoryRead`], [`qlm_block::fit::story_read`]):
//! - story sessions (scored and unscored appends) equal `score_story` bit for bit, with and
//!   without an interaction block and story memory, on single-read and second-pass models;
//! - a position's state is the sentence's own state, plus the read of the story's recent
//!   sentences from its first-pass state, then the interaction block (an independent
//!   reconstruction), with and without distance parts; the window bounds what is read; stories
//!   do not leak into each other; zero distance parts change nothing;
//! - a sentence on its own, a zero value table and a story's first sentence read nothing;
//! - the corpus kernel's reads equal story execution's, and its credit equals finite
//!   differences (values, Q, K and the distance parts M, U, beta), alone and end to end through an interaction block and the
//!   frozen readout; credit does not depend on the thread count;
//! - refusals: unsupported models, mismatched shapes, malformed candidates and credit;
//!   interventions and explanations refuse a model with a story read.

mod common;

use common::roles::with_roles;
use common::{memory, PARAMS};
use qlm_block::bench_data::{self, lcg};
use qlm_block::readout::linear::{nll, nll_grad_input};
use qlm_block::*;

fn rand(n: usize, scale: f64, seed: u64) -> Vec<f64> {
    let mut s = seed;
    (0..n).map(|_| scale * lcg(&mut s)).collect()
}

fn story_read(m: &Model, window: usize, rank: usize, seed: u64) -> StoryRead {
    let (rows, d, din) = (m.embed.rows(), m.d(), m.first_pass_width());
    StoryRead::new(StoryReadParts {
        window,
        d,
        din,
        rank,
        values: rand(rows * d, 0.5, seed),
        q: rand(din * rank, 0.6, seed + 1),
        k: rand(d * rank, 0.6, seed + 2),
        distance: None,
    })
    .unwrap()
}

/// The same read with distance parts: per-distance value maps and a distance preference.
fn distance_aware(read: &StoryRead, seed: u64) -> StoryRead {
    let mut p = read.parts().clone();
    p.distance = Some(DistanceParts {
        value_maps: rand(p.window * p.d * p.d, 0.4, seed),
        query_bias: rand(p.din * p.window, 0.5, seed + 1),
        bias: rand(p.window, 0.8, seed + 2),
    });
    StoryRead::new(p).unwrap()
}

fn block(m: &Model, seed: u64) -> Interaction {
    let (din, rank, dout) = (m.width(), 3, 2 * m.d());
    Interaction::new(InteractionParts {
        din,
        rank,
        dout,
        at: 0,
        mu: rand(din, 0.3, seed),
        sd: rand(din, 0.4, seed + 1)
            .iter()
            .map(|x| 0.6 + x.abs())
            .collect(),
        p: rand(din * rank, 0.4, seed + 2),
        r: rand(din * rank, 0.4, seed + 3),
        o: rand(rank * dout, 0.4, seed + 4),
    })
    .unwrap()
}

/// A single-read model, and a second-pass model with role blocks and a context map.
fn bases() -> Vec<Model> {
    let mut second = with_roles(false, &[RoleKind::Occurrence, RoleKind::Attended], 4);
    let (din, d) = (second.first_pass_width(), second.d());
    second.context = Some(ContextValue::new(din, d, rand(din * d, 0.2, 5)).unwrap());
    vec![
        bench_data::model(bench_data::Sizes::SMALL, false, 21),
        second,
    ]
}

/// Stories of sentences, each ending in END (one sentence is END alone).
fn stories(m: &Model) -> Vec<Vec<Vec<usize>>> {
    (0..3)
        .map(|k| {
            (0..4)
                .map(|i| {
                    if k == 1 && i == 2 {
                        return vec![m.end()];
                    }
                    let mut s = bench_data::sentence(3 + (k + i) % 4, m.v, (10 * k + i) as u64);
                    *s.last_mut().unwrap() = m.end();
                    s
                })
                .collect()
        })
        .collect()
}

const LIMITS: StoryLimits = StoryLimits { max_tokens: 1000 };

#[test]
fn sessions_equal_score_story_and_an_independent_reconstruction() {
    for base in bases() {
        for (window, with_block, with_memory, with_distance) in [
            (1, false, false, false),
            (2, true, false, false),
            (1, true, true, false),
            (3, true, true, true),
            (2, false, false, true),
        ] {
            let mut read = story_read(&base, window, 2, 3);
            if with_distance {
                read = distance_aware(&read, 17);
            }
            let mut m = base.clone().with_story_read(Some(read.clone())).unwrap();
            let blk = block(&base, 9);
            if with_block {
                m = m.with_interaction(Some(blk.clone())).unwrap();
            }
            if with_memory {
                m.story = Some(memory(m.v1(), PARAMS, 7));
            }
            let (w, d, din) = (m.width(), m.d(), m.first_pass_width());
            let mut acted = false;
            for story in stories(&m) {
                let full = score_story(&m, &story, &Policy::Threshold, LIMITS).unwrap();
                let mut s = StorySession::new(&m, Policy::Threshold, LIMITS).unwrap();
                let mut at = 0;
                for (i, sent) in story.iter().enumerate() {
                    // the reconstruction: the base model's states, the read from the last
                    // `window` sentences' words, the block
                    let bx = base.run(sent, &Policy::Threshold).x;
                    let first = base.first_pass_states(std::slice::from_ref(sent)).unwrap();
                    let lo = i.saturating_sub(window);
                    let recent: Vec<&[usize]> =
                        story[lo..i].iter().map(|p| &p[..p.len() - 1]).collect();
                    let ctx = read.context(&base.embed, recent.into_iter());
                    for (t, &y) in sent.iter().enumerate() {
                        let mut x = bx[t * w..(t + 1) * w].to_vec();
                        if let Some(c) = &ctx {
                            let before = x.clone();
                            let mut sr = vec![0.0; d];
                            read.add_read(&first[t * din..(t + 1) * din], c, &mut sr);
                            x[d..2 * d].iter_mut().zip(&sr).for_each(|(a, b)| *a += b);
                            acted |= x != before;
                        }
                        if with_block {
                            blk.apply(&mut x);
                        }
                        assert_eq!(
                            s.base_logits(),
                            m.readout.logits(&x, 1),
                            "sentence {i} position {t}"
                        );
                        if (at + t) % 4 == 2 {
                            s.push_unscored(y).unwrap();
                        } else {
                            assert_eq!(s.push(y).unwrap(), full[at + t], "token {}", at + t);
                        }
                    }
                    at += sent.len();
                }
            }
            assert!(acted, "the story read acts (the test is not vacuous)");
        }
    }
}

#[test]
fn nothing_to_read_changes_nothing() {
    for base in bases() {
        let read = story_read(&base, 2, 2, 3);
        let m = base.clone().with_story_read(Some(read.clone())).unwrap();
        // a sentence on its own (no story) is the base model's
        let seq = bench_data::sentence(7, m.v, 4);
        assert_eq!(
            m.run(&seq, &Policy::Threshold).z,
            base.run(&seq, &Policy::Threshold).z
        );
        assert_eq!(
            m.execute(&seq, &Policy::Threshold, Mode::Fast).logp,
            base.execute(&seq, &Policy::Threshold, Mode::Fast).logp
        );
        // a zero value table reads zero
        let mut parts = read.parts().clone();
        parts.values.iter_mut().for_each(|x| *x = 0.0);
        let zero = base
            .clone()
            .with_story_read(Some(StoryRead::new(parts).unwrap()))
            .unwrap();
        for story in stories(&m) {
            assert_eq!(
                score_story(&zero, &story, &Policy::Threshold, LIMITS).unwrap(),
                score_story(&base, &story, &Policy::Threshold, LIMITS).unwrap()
            );
            // a story's first sentence has nothing to read
            let n = story[0].len();
            assert_eq!(
                score_story(&m, &story, &Policy::Threshold, LIMITS).unwrap()[..n],
                score_story(&base, &story, &Policy::Threshold, LIMITS).unwrap()[..n]
            );
        }
        // fast story execution equals the full path
        let story = &stories(&m)[0];
        let ctx = m.story_context(std::iter::once(&story[0][..story[0].len() - 1]));
        assert!(ctx.is_some());
        assert_eq!(
            m.execute_in_story(&story[1], &Policy::Threshold, Mode::Fast, ctx.as_ref())
                .logp,
            m.run_in_story(&story[1], &Policy::Threshold, ctx.as_ref())
                .logp
        );
        assert!(m.with_story_read(None).unwrap().story_read.is_none());
    }
}

/// A corpus: the stories' sentences in order, with story ids.
fn corpus(m: &Model) -> (Vec<Vec<usize>>, Vec<usize>) {
    let (mut seqs, mut ids) = (Vec::new(), Vec::new());
    for (k, story) in stories(m).into_iter().enumerate() {
        for s in story {
            seqs.push(s);
            ids.push(k);
        }
    }
    (seqs, ids)
}

#[test]
fn the_corpus_kernel_reads_what_story_execution_reads() {
    for base in bases() {
        for (window, with_distance) in [(1, false), (3, false), (3, true)] {
            let mut read = story_read(&base, window, 2, 3);
            if with_distance {
                read = distance_aware(&read, 17);
            }
            let m = base.clone().with_story_read(Some(read.clone())).unwrap();
            let (seqs, ids) = corpus(&m);
            let cands = StoryCandidates::of(&seqs, &ids, window, m.end()).unwrap();
            let first = m.first_pass_states(&seqs).unwrap();
            let r = read.reads(&m.embed, &first, &cands).unwrap();
            assert_eq!(cands.positions(), seqs.iter().map(Vec::len).sum::<usize>());
            // story execution's states minus the base model's are the kernel's reads
            let (w, d) = (m.width(), m.d());
            let mut at = 0;
            for story in stories(&m) {
                let mut st = StoryState::new(m.end(), LIMITS).keeping(window);
                for sent in &story {
                    let ctx = m.story_context(st.recent());
                    let x = m.run_in_story(sent, &Policy::Threshold, ctx.as_ref()).x;
                    let bx = base.run(sent, &Policy::Threshold).x;
                    for t in 0..sent.len() {
                        let mut want = bx[t * w..(t + 1) * w].to_vec();
                        want[d..2 * d]
                            .iter_mut()
                            .zip(&r[(at + t) * d..(at + t + 1) * d])
                            .for_each(|(a, b)| *a += b);
                        assert_eq!(&x[t * w..(t + 1) * w], &want[..]);
                    }
                    at += sent.len();
                    sent.iter().for_each(|&y| {
                        st.push(y).unwrap();
                    });
                }
            }
        }
    }
}

#[test]
fn candidates_stay_inside_the_story_and_the_window() {
    let seqs = vec![
        vec![1, 2, 9],
        vec![3, 9],
        vec![4, 5, 9],
        vec![6, 9],
        vec![7],
    ];
    let c = StoryCandidates::of(&seqs, &[0, 0, 0, 1, 1], 2, 9).unwrap();
    assert_eq!(
        (c.sentences(), c.positions(), c.candidates()),
        (5, 11, 2 + 3 + 1)
    );
    let one = StoryCandidates::of(&seqs, &[0, 0, 0, 1, 1], 1, 9).unwrap();
    assert_eq!(one.candidates(), 2 + 1 + 1, "END is not a candidate");
    assert!(
        StoryCandidates::of(&seqs, &[0, 0], 1, 9).is_err(),
        "ids per sentence"
    );
    assert!(
        StoryCandidates::of(&seqs, &[0, 0, 0, 1, 1], 0, 9).is_err(),
        "window 0"
    );
}

fn fd(v: &[f64], i: usize, f: &dyn Fn(&[f64]) -> f64) -> f64 {
    let h = 1e-6;
    let (mut a, mut b) = (v.to_vec(), v.to_vec());
    a[i] += h;
    b[i] -= h;
    (f(&a) - f(&b)) / (2.0 * h)
}

fn check_fd(ana: &[f64], v: &[f64], f: &dyn Fn(&[f64]) -> f64, what: &str) {
    let mut nonzero = 0;
    for i in (0..v.len()).step_by((v.len() / 40).max(1)) {
        let num = fd(v, i, f);
        nonzero += (num.abs() > 1e-9) as usize;
        assert!(
            (num - ana[i]).abs() <= 1e-6 * (1.0 + num.abs()),
            "{what}[{i}]: analytic {} vs finite difference {num}",
            ana[i]
        );
    }
    assert!(nonzero > 0, "{what}: every checked entry is zero");
}

#[test]
fn credit_equals_finite_differences() {
    for (base, with_distance) in bases()
        .into_iter()
        .zip([true, false])
        .chain(bases().into_iter().zip([false, true]))
    {
        let mut read = story_read(&base, 2, 3, 3);
        if with_distance {
            read = distance_aware(&read, 17);
        }
        let (seqs, ids) = corpus(&base);
        let cands = StoryCandidates::of(&seqs, &ids, 2, base.end()).unwrap();
        let first = base.first_pass_states(&seqs).unwrap();
        let d = base.d();
        // a linear loss of the reads
        let c = rand(cands.positions() * d, 1.0, 8);
        let lin = |p: &StoryReadParts| -> f64 {
            let r = StoryRead::new(p.clone()).unwrap();
            let out = r.reads(&base.embed, &first, &cands).unwrap();
            out.iter().zip(&c).map(|(a, b)| a * b).sum()
        };
        let g = read.grads(&base.embed, &first, &cands, &c).unwrap();
        let parts = read.parts().clone();
        let with = |set: fn(&mut StoryReadParts, Vec<f64>)| {
            let parts = parts.clone();
            let lin = &lin;
            move |v: &[f64]| {
                let mut q = parts.clone();
                set(&mut q, v.to_vec());
                lin(&q)
            }
        };
        check_fd(&g.values, &parts.values, &with(|q, v| q.values = v), "dVP");
        check_fd(&g.q, &parts.q, &with(|q, v| q.q = v), "dQ");
        check_fd(&g.k, &parts.k, &with(|q, v| q.k = v), "dK");
        assert_eq!(g.distance.is_some(), with_distance);
        if let (Some(dg), Some(dp)) = (&g.distance, &parts.distance) {
            let m = with(|q, v| q.distance.as_mut().unwrap().value_maps = v);
            check_fd(&dg.value_maps, &dp.value_maps, &m, "dM");
            let u = with(|q, v| q.distance.as_mut().unwrap().query_bias = v);
            check_fd(&dg.query_bias, &dp.query_bias, &u, "dU");
            let b = with(|q, v| q.distance.as_mut().unwrap().bias = v);
            check_fd(&dg.bias, &dp.bias, &b, "dbeta");
        }

        // end to end: the read, an interaction block downstream, the frozen readout's NLL
        let blk = block(&base, 9);
        let plan = base.read_plan(&seqs).unwrap();
        let (x0, y) = (plan.states(&base).unwrap(), plan.targets());
        let (w, v1) = (base.width(), base.v1());
        let state = |r: &StoryRead| -> Vec<f64> {
            let sr = r.reads(&base.embed, &first, &cands).unwrap();
            let mut x = x0.clone();
            for (row, add) in x.chunks_mut(w).zip(sr.chunks(d)) {
                row[d..2 * d].iter_mut().zip(add).for_each(|(a, b)| *a += b);
            }
            x
        };
        let loss = |p: &StoryReadParts| -> f64 {
            let mut x = state(&StoryRead::new(p.clone()).unwrap());
            x.chunks_mut(w).for_each(|row| blk.apply(row));
            nll(&x, &y, w, &base.readout.w, v1)
        };
        let xs = state(&read);
        let mut xf = xs.clone();
        xf.chunks_mut(w).for_each(|row| blk.apply(row));
        let (_, gx) = nll_grad_input(&xf, &y, w, &base.readout.w, v1, 0, w);
        let go: Vec<f64> = gx
            .chunks(w)
            .flat_map(|r| r[..blk.dout()].to_vec())
            .collect();
        let through = blk.grads(&xs, &go).unwrap().state;
        let gr: Vec<f64> = gx
            .chunks(w)
            .zip(through.chunks(w))
            .flat_map(|(a, b)| (d..2 * d).map(|c| a[c] + b[c]).collect::<Vec<_>>())
            .collect();
        let g = read.grads(&base.embed, &first, &cands, &gr).unwrap();
        let with = |set: fn(&mut StoryReadParts, Vec<f64>)| {
            let parts = parts.clone();
            let loss = &loss;
            move |v: &[f64]| {
                let mut q = parts.clone();
                set(&mut q, v.to_vec());
                loss(&q)
            }
        };
        check_fd(
            &g.q,
            &parts.q,
            &with(|q, v| q.q = v),
            "dQ through the block",
        );
        check_fd(
            &g.k,
            &parts.k,
            &with(|q, v| q.k = v),
            "dK through the block",
        );
        if let (Some(dg), Some(dp)) = (&g.distance, &parts.distance) {
            let m = with(|q, v| q.distance.as_mut().unwrap().value_maps = v);
            check_fd(&dg.value_maps, &dp.value_maps, &m, "dM through the block");
            let b = with(|q, v| q.distance.as_mut().unwrap().bias = v);
            check_fd(&dg.bias, &dp.bias, &b, "dbeta through the block");
        }
    }
}

#[test]
fn credit_is_independent_of_the_thread_count() {
    let base = &bases()[1];
    let read = distance_aware(&story_read(base, 2, 2, 3), 17);
    let seqs: Vec<Vec<usize>> = (0..120)
        .map(|k| bench_data::sentence(3 + k % 5, base.v, 300 + k as u64))
        .collect();
    let ids: Vec<usize> = (0..120).map(|k| k / 5).collect();
    let cands = StoryCandidates::of(&seqs, &ids, 2, base.end()).unwrap();
    let g = rand(cands.positions() * base.d(), 1.0, 5);
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let first = base.first_pass_states(&seqs).unwrap();
                (
                    read.reads(&base.embed, &first, &cands).unwrap(),
                    read.grads(&base.embed, &first, &cands, &g).unwrap(),
                )
            })
    };
    assert_eq!(run(1), run(4));
}

#[test]
fn unsupported_models_and_malformed_inputs_are_refused() {
    let base = &bases()[0];
    let read = story_read(base, 1, 2, 3);
    let mem = bench_data::model(bench_data::Sizes::SMALL, true, 21);
    assert!(mem.first_pass_states(&[vec![1, 2]]).is_err());
    let e = mem.with_story_read(Some(read.clone())).unwrap_err();
    assert!(e.contains("memory"), "{e}");
    // a second-pass model's first-pass state is wider: this read does not fit it
    let e = bases()[1]
        .clone()
        .with_story_read(Some(read.clone()))
        .unwrap_err();
    assert!(e.contains("the model needs"), "{e}");
    assert!(base.first_pass_states(&[vec![base.v + 5]]).is_err());

    let (seqs, ids) = corpus(base);
    let cands = StoryCandidates::of(&seqs, &ids, 1, base.end()).unwrap();
    let first = base.first_pass_states(&seqs).unwrap();
    let d = base.d();
    let g = rand(cands.positions() * d, 1.0, 5);
    assert!(read.reads(&base.embed, &first[1..], &cands).is_err());
    let mut bad = first.clone();
    bad[0] = f64::NAN;
    assert!(read.reads(&base.embed, &bad, &cands).is_err());
    assert!(read.grads(&base.embed, &first, &cands, &g[1..]).is_err());
    let mut badg = g.clone();
    badg[2] = f64::INFINITY;
    assert!(read.grads(&base.embed, &first, &cands, &badg).is_err());
    // candidates beyond the value table (START as a word)
    let wild = StoryCandidates::of(&seqs, &ids, 1, base.embed.rows() + 9).unwrap();
    let mut far = seqs.clone();
    far[0][0] = base.embed.rows() + 3;
    let wild2 = StoryCandidates::of(&far, &ids, 1, base.embed.rows() + 9).unwrap();
    assert!(read.reads(&base.embed, &first, &wild).is_ok());
    assert!(read.reads(&base.embed, &first, &wild2).is_err());

    let m = base.clone().with_story_read(Some(read)).unwrap();
    let seq = bench_data::sentence(6, m.v, 1);
    assert!(
        m.explain(&seq[..3]).is_err(),
        "explanations refuse a story read"
    );
    let tr = m.run(&seq, &Policy::Threshold);
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| m.intervene(&tr, &[])));
    assert!(r.is_err(), "interventions refuse a story read");
}

#[test]
fn zero_distance_parts_change_nothing() {
    let base = &bases()[0];
    let read = story_read(base, 3, 2, 3);
    let mut p = read.parts().clone();
    p.distance = Some(DistanceParts::zeros(p.window, p.d, p.din));
    let zero = StoryRead::new(p).unwrap();
    let (seqs, ids) = corpus(base);
    let cands = StoryCandidates::of(&seqs, &ids, 3, base.end()).unwrap();
    let first = base.first_pass_states(&seqs).unwrap();
    assert_eq!(
        zero.reads(&base.embed, &first, &cands).unwrap(),
        read.reads(&base.embed, &first, &cands).unwrap()
    );
    let aware = distance_aware(&read, 17);
    assert_ne!(
        aware.reads(&base.embed, &first, &cands).unwrap(),
        read.reads(&base.embed, &first, &cands).unwrap(),
        "distance parts act"
    );
}
