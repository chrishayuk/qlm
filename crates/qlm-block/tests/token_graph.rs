//! Token prediction over the working graph ([`qlm_block::token_graph`]):
//! - token nodes are written with their positions and addressing rows, within budget, and a
//!   refused write changes nothing;
//! - the attention [`Address`] scores and candidates equal the array reader's bit for bit (and the content term
//!   equals a direct product);
//! - routes and logits equal a reader of the token array, for every attention configuration and
//!   policy, sessions and story sessions; greedy generation is identical for 200 steps; a
//!   session is deterministic.

mod common;
use common::array_reader::{candidates, scores, ArrayReader};

use qlm_block::bench_data::{self, Sizes};
use qlm_block::reads::Address;
use qlm_block::state::{NodeKind, StateError};
use qlm_block::token_graph::KEY;
use qlm_block::*;

fn bits(x: &[f64]) -> Vec<u64> {
    x.iter().map(|v| v.to_bits()).collect()
}

fn check_unresolved(g: &qlm_block::state::Graph, expected: usize) {
    use qlm_block::lexical::{cause, form_of, FormlessCause, Unresolved};
    let tokens = g.token_sequence().unwrap();
    assert_eq!(tokens.len(), expected);
    assert_eq!(tokens.as_slice(), g.token_nodes());
    for token in tokens {
        assert_eq!(cause(g, token), Some(FormlessCause::NoTextPolicy));
        assert_eq!(form_of(g, token), Err(Unresolved::NoForm(token)));
    }
    assert!(g.nodes_of(NodeKind::Form).is_empty());
}

/// The synthetic model under several attention configurations (and with query-dependent band
/// offsets and memory).
fn models() -> Vec<(String, Model)> {
    let base = bench_data::model(Sizes::SMALL, false, 21);
    let mut out = vec![("damped top".to_string(), base.clone())];
    let cfgs = [
        (
            Candidates::default(),
            Selection::All,
            Weighting::Softmax { temp: 1.0 },
        ),
        (
            Candidates {
                self_node: true,
                start: true,
                window: None,
            },
            Selection::All,
            Weighting::Softmax { temp: 0.7 },
        ),
        (
            Candidates {
                self_node: true,
                start: true,
                window: Some(3),
            },
            Selection::TopK(3),
            Weighting::Uniform,
        ),
        (
            Candidates {
                self_node: false,
                start: true,
                window: Some(2),
            },
            Selection::Positive,
            Weighting::UnitSum,
        ),
    ];
    for (i, (candidates, selection, weighting)) in cfgs.into_iter().enumerate() {
        let mut m = base.clone();
        m.attention = AttentionConfig {
            candidates,
            selection,
            weighting,
        };
        m.attention.validate().unwrap();
        out.push((format!("config {i}"), m));
    }
    let mut qb = out[2].1.clone();
    let q1 = qb.address.q1;
    let mut s = 11;
    qb.relevance.qb = Some((0..4 * q1).map(|_| bench_data::lcg(&mut s)).collect());
    out.push(("qb".into(), qb));
    out.push(("F3".into(), bench_data::model(Sizes::SMALL, true, 4)));
    out
}

fn sentences(v: usize) -> Vec<Vec<usize>> {
    (0..5)
        .map(|k| {
            let mut s = bench_data::sentence(4 + 5 * k, v, 40 + k as u64);
            if s.len() > 5 {
                s[4] = s[1];
            }
            s
        })
        .collect()
}

fn matched(m: &Model) -> Policy {
    let mut r = m.relevance.clone();
    r.bb = [0.3, 0.1, -0.2, 0.0];
    r.m.iter_mut().step_by(3).for_each(|x| *x = -*x);
    Policy::Matched(r)
}

#[test]
fn token_nodes_carry_their_rows_and_sentences_their_order() {
    let m = bench_data::model(Sizes::SMALL, false, 3);
    let seq = bench_data::sentence(6, m.v, 2);
    let mut tg = TokenGraph::new(&m, 32).unwrap();
    let s0 = tg.sentence();
    for &y in &seq {
        tg.push(&m, y).unwrap();
    }
    let s1 = tg.begin_sentence(&m).unwrap();
    tg.push(&m, seq[0]).unwrap();
    let g = tg.graph();
    let g = g.borrow();
    let key = g.types.get(KEY).unwrap();
    assert_eq!(key, tg.key());
    assert_eq!(g.token_nodes().len(), seq.len() + 1);
    check_unresolved(&g, seq.len() + 1);
    for (n, want) in [(s0, NodeKind::Sentence), (s1, NodeKind::Sentence)] {
        assert_eq!(g.kind(n), Some(want));
        assert_eq!(g.dense(n, key).unwrap(), m.address.vector(m.start()));
    }
    for (i, &n) in g.token_nodes().iter().enumerate() {
        let (tok, sentence, p) = match i < seq.len() {
            true => (seq[i], s0, i),
            false => (seq[0], s1, 0),
        };
        assert_eq!(g.kind(n), Some(NodeKind::Token));
        assert_eq!(g.token(n), Some(tok as i64));
        assert_eq!(g.dense(n, key).unwrap(), m.address.vector(tok));
        assert_eq!(g.sentence_order(sentence).unwrap()[p], n);
    }
    assert_eq!(tg.len(), 1);
    assert_eq!(tg.query(), *g.token_nodes().last().unwrap());
}

#[test]
fn a_refused_token_changes_nothing() {
    let m = bench_data::model(Sizes::SMALL, false, 3);
    let mut tg = TokenGraph::new(&m, 3).unwrap();
    for y in [1, 2, 3] {
        tg.push(&m, y).unwrap();
    }
    let g = tg.graph();
    let before = (g.borrow().len(), g.borrow().dense_values(), tg.len());
    assert_eq!(tg.push(&m, 4), Err(StateError::Budget("max_tokens")));
    assert_eq!(tg.check_token(), Err(StateError::Budget("max_tokens")));
    assert_eq!(
        (g.borrow().len(), g.borrow().dense_values(), tg.len()),
        before
    );

    // a session refuses atomically: tokens, history and the next prediction are unchanged
    let mut s = Session::new(&m, Policy::Threshold, 2).unwrap();
    s.push(5);
    s.push_unscored(6);
    let before = s.token_graph().graph_ref().mutation_revision();
    let (z, r) = s.next_logits();
    assert_eq!(s.try_push(7), Err(StateError::Budget("max_tokens")));
    assert_eq!(
        s.try_push_unscored(7),
        Err(StateError::Budget("max_tokens"))
    );
    assert_eq!(&s.tokens()[..], &[5, 6]);
    {
        let tg = s.token_graph().graph_ref();
        check_unresolved(&tg, 2);
        assert_eq!(tg.mutation_revision(), before);
    }
    assert_eq!(s.history().len(), 2);
    assert_eq!(s.next_logits_uncached(), z);
    // a token out of range is refused the same way (an error, not a panic)
    let out = Err(StateError::Malformed("a token out of range"));
    assert_eq!(s.try_push(m.v + 1).map(|_| ()), out);
    assert_eq!(s.try_push_unscored(m.v + 1), out);
    assert_eq!(&s.tokens()[..], &[5, 6]);
    {
        let tg = s.token_graph().graph_ref();
        check_unresolved(&tg, 2);
        assert_eq!(tg.mutation_revision(), before);
    }
    assert_eq!(s.next_logits_uncached(), z);
    assert_eq!(s.next_logits().1, r);
    // the budgets cover a sentence node per token, and one more
    let b = qlm_block::token_graph::budgets(3, 17);
    assert_eq!((b.max_nodes, b.max_dense_values), (4, 7 * 17));
}

#[test]
fn the_address_scores_equal_the_array_addressing() {
    for (name, m) in models() {
        for seq in sentences(m.v) {
            let mut tg = TokenGraph::new(&m, 64).unwrap();
            for t in 0..seq.len() {
                let from = tg.query();
                let g = tg.graph();
                let g = g.borrow();
                // earlier words only: the array reader's, every earlier word in position order
                let words = m.graph_attention(&tg, &m.relevance, Candidates::default());
                let got = words.scored(&g, from).unwrap();
                assert_eq!(
                    bits(&got.iter().map(|x| x.1).collect::<Vec<_>>()),
                    bits(&scores(&m, &seq, t, &m.relevance)),
                    "{name} t {t}"
                );
                // with the configured candidates: the array reader's, node for node
                let at = m.graph_attention(&tg, &m.relevance, m.attention.candidates);
                let order = g.sentence_order(tg.sentence()).unwrap();
                let position = |n| match n == tg.sentence() {
                    true => qlm_block::START_NODE,
                    false => order.iter().position(|&t| t == n).unwrap(),
                };
                let got: Vec<(usize, u64)> = (at.scored(&g, from).unwrap().iter())
                    .map(|&(n, s)| (position(n), s.to_bits()))
                    .collect();
                let want: Vec<(usize, u64)> = (candidates(&m, &seq, t).iter())
                    .map(|&(n, s)| (n, s.to_bits()))
                    .collect();
                assert_eq!(got, want, "{name} t {t}");
                // the Address contract: the same scores, highest first, ties by node id
                let mut sorted = at.scored(&g, from).unwrap();
                sorted.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                assert_eq!(at.scores(&g, from).unwrap(), sorted);
                drop(g);
                tg.push(&m, seq[t]).unwrap();
            }
        }
    }
}

#[test]
fn the_content_term_is_the_mapped_query_times_the_key() {
    for (_, m) in models() {
        let q1 = m.address.q1;
        let seq = bench_data::sentence(9, m.v, 8);
        let mut tg = TokenGraph::new(&m, 64).unwrap();
        for &y in &seq[..8] {
            tg.push(&m, y).unwrap();
        }
        let g = tg.graph();
        let g = g.borrow();
        let from = tg.query();
        let row = |n| g.dense(n, tg.key()).unwrap();
        // query · M, summed in row order, then its product with the key's row
        let mut mapped = vec![0.0; q1];
        for (r, x) in row(from).iter().enumerate() {
            for (o, w) in mapped.iter_mut().zip(&m.relevance.m[r * q1..]) {
                *o += x * w;
            }
        }
        let content = |n| {
            (row(n).iter().zip(&mapped))
                .map(|(k, q)| k * q)
                .sum::<f64>()
        };
        let zero = Relevance {
            m: m.relevance.m.clone(),
            bb: [0.0; 4],
            qb: None,
        };
        let at = m.graph_attention(&tg, &zero, Candidates::default());
        for (n, s) in at.scored(&g, from).unwrap() {
            // bb = 0 and no qb: the score is the content term plus 0.0 twice
            assert_eq!(s.to_bits(), (content(n) + 0.0 + 0.0).to_bits());
        }
    }
}

/// Every position's logits and route, and the scored history.
type Trace = (Vec<(Vec<u64>, Route)>, Vec<Option<(Route, u64)>>);

/// Every third token is appended unscored.
fn scored(position: usize) -> bool {
    position % 3 != 2
}

fn trace(m: &Model, seq: &[usize], policy: &Policy) -> Trace {
    let mut s = Session::new(m, policy.clone(), seq.len()).unwrap();
    let mut out = Vec::new();
    for (t, &y) in seq.iter().enumerate() {
        let (z, r) = s.next_logits();
        out.push((bits(&z), r));
        match scored(t) {
            true => drop(s.push(y)),
            false => s.push_unscored(y),
        }
    }
    let (z, r) = s.next_logits();
    out.push((bits(&z), r));
    let h = (s.history().iter())
        .map(|h| h.as_ref().map(|(r, lp)| (r.clone(), lp.to_bits())))
        .collect();
    (out, h)
}

/// The same positions by the reference.
fn reference(m: &Model, seq: &[usize], policy: &Policy) -> Trace {
    let mut r = ArrayReader::new(m, policy.clone());
    let (mut out, mut history) = (Vec::new(), Vec::new());
    for (t, &y) in seq.iter().enumerate() {
        let z = r.logits();
        out.push((bits(&z), r.route()));
        let logp = z[y] - qlm_block::maths::logsumexp(&z);
        history.push(scored(t).then(|| (r.route(), logp.to_bits())));
        r.append(y);
    }
    out.push((bits(&r.logits()), r.route()));
    (out, history)
}

#[test]
fn routes_and_logits_equal_the_array_reference() {
    for (name, m) in models() {
        for policy in [Policy::Threshold, matched(&m)] {
            for seq in sentences(m.v) {
                let g = trace(&m, &seq, &policy);
                assert_eq!(reference(&m, &seq, &policy), g, "{name}");
                assert_eq!(g, trace(&m, &seq, &policy), "deterministic");
            }
        }
    }
}

fn argmax(z: &[f64]) -> usize {
    (0..z.len())
        .max_by(|&a, &b| z[a].total_cmp(&z[b]).then(b.cmp(&a)))
        .unwrap()
}

/// Greedy generation: each token, its log-probability's bits and the readout input's.
type Greedy = Vec<(usize, u64, Vec<u64>)>;

fn greedy(m: &Model, steps: usize, prompt: &[usize]) -> Greedy {
    let limits = StoryLimits {
        max_tokens: steps + prompt.len(),
    };
    let mut s = StorySession::new(m, Policy::Threshold, limits).unwrap();
    for &y in prompt {
        s.push_unscored(y).unwrap();
    }
    (0..steps)
        .map(|_| {
            let y = argmax(&s.next_log_probs());
            let x = bits(&s.readout_input());
            (y, s.push(y).unwrap().to_bits(), x)
        })
        .collect()
}

fn greedy_reference(m: &Model, steps: usize, prompt: &[usize]) -> Greedy {
    let mut r = ArrayReader::new(m, Policy::Threshold);
    prompt.iter().for_each(|&y| r.push(y));
    (0..steps)
        .map(|_| {
            let (lp, x) = (r.log_probs(), bits(&r.state()));
            let y = argmax(&lp);
            r.push(y);
            (y, lp[y].to_bits(), x)
        })
        .collect()
}

#[test]
fn greedy_generation_is_identical_for_200_steps() {
    for (name, m) in models() {
        let prompt = &bench_data::sentence(5, m.v, 1)[..5];
        let a = greedy_reference(&m, 200, prompt);
        assert_eq!(a, greedy(&m, 200, prompt), "{name}");
    }
}

#[test]
fn story_sessions_equal_the_reference_across_sentences() {
    for (name, m) in models() {
        let story: Vec<usize> = sentences(m.v).concat();
        let limits = StoryLimits {
            max_tokens: story.len(),
        };
        let mut a = ArrayReader::new(&m, Policy::Threshold);
        let mut g = StorySession::new(&m, Policy::Threshold, limits).unwrap();
        for &y in &story {
            let lp = a.log_probs();
            assert_eq!(bits(&lp), bits(&g.next_log_probs()), "{name}");
            assert_eq!(lp[y].to_bits(), g.push(y).unwrap().to_bits());
            a.push(y);
        }
        // every token (END included) is a token node; one sentence node per sentence and one
        {
            let tg = g.token_graph().graph();
            let tg = tg.borrow();
            assert_eq!(tg.token_nodes().len(), story.len());
            check_unresolved(&tg, story.len());
            assert_eq!(tg.nodes_of(NodeKind::Sentence).len(), 6);
        }
        // the story's limit bounds it; reset begins a new graph
        assert!(g.push(1).is_err());
        g.reset().unwrap();
        let fresh = ArrayReader::new(&m, Policy::Threshold);
        assert_eq!(bits(&fresh.log_probs()), bits(&g.next_log_probs()));
    }
}

/// The session's token list is a derived index of its sentence's Token nodes: at every step of every model's
/// sentences it equals the walk over the nodes and the tokens pushed. Transferring the graph consumes the session
/// and preserves every Token node.
#[test]
fn the_token_list_is_the_token_nodes_at_every_step() {
    for (name, m) in models() {
        for s in sentences(m.v) {
            let mut g = Session::new(&m, Policy::Threshold, 64).unwrap();
            for (t, &tok) in s.iter().enumerate() {
                assert_eq!(g.tokens(), g.token_graph().sentence_tokens(), "{name}");
                assert_eq!(g.tokens(), s[..t], "{name}");
                g.push_unscored(tok);
            }
            assert_eq!(g.tokens().len(), s.len());
            assert_eq!(g.into_token_graph().sentence_tokens(), s);
        }
    }
}

#[path = "cases/token_sequence.rs"]
mod token_sequence;

#[test]
fn sentence_constructor_binds_graph_and_preserves_state_at_the_exact_limit() {
    let m = bench_data::model(Sizes::SMALL, false, 21);
    for limit in [0, 1, 8] {
        let mut s = Session::new(&m, Policy::Threshold, limit).unwrap();
        let mut reference = ArrayReader::new(&m, Policy::Threshold);
        for i in 0..limit {
            let z = reference.logits();
            assert_eq!(s.next_logits(), (z.clone(), reference.route()));
            assert_eq!(s.try_push(i), Ok(z[i] - qlm_block::maths::logsumexp(&z)));
            reference.append(i);
        }
        let row = s.next_logits();
        let tokens = s.tokens();
        let history = s.history().to_vec();
        assert!(s.try_push(2).is_err());
        assert!(s.try_push_unscored(2).is_err());
        assert_eq!(s.next_logits(), row);
        assert_eq!(s.history(), history);
        assert_eq!(s.into_token_graph().sentence_tokens(), tokens);
    }
}

#[test]
fn batch_modes_keep_prefix_causality_and_match_the_array_reference() {
    for (name, m) in models() {
        for seq in sentences(m.v) {
            for policy in [Policy::Threshold, matched(&m)] {
                let mut oracle = ArrayReader::new(&m, policy.clone());
                let tr = m.try_run(&seq, &policy).unwrap();
                for (t, &tok) in seq.iter().enumerate() {
                    let (z, r) = (oracle.logits(), oracle.route());
                    assert_eq!(
                        bits(&z),
                        bits(&tr.z[t * m.v1()..(t + 1) * m.v1()]),
                        "{name} {t}"
                    );
                    assert_eq!(r, tr.routes[t]);
                    assert_eq!(
                        (z[tok] - qlm_block::maths::logsumexp(&z)).to_bits(),
                        tr.logp[t].to_bits()
                    );
                    oracle.append(tok);
                }
                let supplied = Policy::Explicit(tr.routes.clone());
                for mode in [Mode::Fast, Mode::Inspect, Mode::Full] {
                    let cold = m.try_execute(&seq, &supplied, mode).unwrap();
                    assert_eq!(bits(&cold.logp), bits(&tr.logp));
                }
                let mut edited = seq.clone();
                edited[3] = (edited[3] + 1) % m.v;
                let rerun = m.try_run(&edited, &supplied).unwrap();
                assert_eq!(bits(&tr.z[..4 * m.v1()]), bits(&rerun.z[..4 * m.v1()]));
                assert_eq!(
                    bits(&tr.logp),
                    bits(&m.try_run(&seq, &policy).unwrap().logp)
                );
            }
        }
    }
}

/// A sentence's END is refused before it is written when the open sentence has no room for the order edge out of
/// it: the check before the END counts that edge, as cycle::begin_sentence does, so nothing is written.
#[test]
fn an_end_is_refused_when_the_next_sentence_could_not_be_ordered() {
    let m = bench_data::model(Sizes::SMALL, false, 3);
    let tg = TokenGraph::new(&m, 8).unwrap();
    tg.check_token_then_sentence().unwrap();
    let g = tg.graph();
    {
        let mut g = g.borrow_mut();
        let open = g.open_sentence().unwrap().unwrap();
        let r = g.types.id("test.fill");
        while g.add_edge(open, r, open, 1.0).is_ok() {}
    }
    let before = (g.borrow().len(), g.borrow().dense_values(), tg.len());
    assert_eq!(
        tg.check_token_then_sentence(),
        Err(StateError::Budget("max_edges"))
    );
    assert_eq!(
        (g.borrow().len(), g.borrow().dense_values(), tg.len()),
        before
    );
}

/// A session owning its model (over `Arc<Model>`) predicts as one borrowing it, bit for bit.
#[test]
fn a_session_owning_its_model_matches_a_borrowing_one() {
    let m = bench_data::model(Sizes::SMALL, false, 21);
    let seq = bench_data::sentence(12, Sizes::SMALL.v, 5);
    let shared = std::sync::Arc::new(m.clone());
    let mut a = Session::new(&m, Policy::Threshold, seq.len()).unwrap();
    let mut b = Session::new(shared.clone(), Policy::Threshold, seq.len()).unwrap();
    for &tok in &seq {
        let (za, ra) = a.next_logits();
        let (zb, rb) = b.next_logits();
        assert_eq!((bits(&za), ra), (bits(&zb), rb));
        assert_eq!(a.push(tok).to_bits(), b.push(tok).to_bits());
    }
    assert_eq!(a.total_logp(), b.total_logp());
    assert!(std::ptr::eq(b.model(), &*shared));
}
