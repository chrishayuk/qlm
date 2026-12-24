//! Token prediction over the working graph ([`qlm_block::token_graph`]):
//! - token nodes are written with their positions and addressing rows, within budget, and a
//!   refused write changes nothing;
//! - the attention [`Address`] scores equal [`Addressing::scores`] and the candidates of
//!   [`Model::candidates_with`] bit for bit (and the content term equals `DenseBilinear`'s);
//! - routes and logits are equal on both read paths, for every attention configuration and
//!   policy, sessions and story sessions; greedy generation is identical for 200 steps; the
//!   graph path is deterministic;
//! - on the published checkpoints in `$QLM_HOME` (or `~/.cache/qlm`), when present, the same.

mod common;

use common::roles::with_roles;
use common::{memory, PARAMS};
use qlm_block::bench_data::{self, Sizes};
use qlm_block::token_graph::{KEY, POSITION};
use qlm_block::*;
use qlm_wgraph::{Address, DenseBilinear, Matrix, NodeKind, StateError};

fn bits(x: &[f64]) -> Vec<u64> {
    x.iter().map(|v| v.to_bits()).collect()
}

fn check_unresolved(g: &qlm_wgraph::Graph, expected: usize) {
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

fn graph_path(n: usize) -> ReadPath {
    ReadPath::Graph { max_tokens: n }
}

/// The synthetic model under several attention configurations (and with query-dependent band
/// offsets, memory and role blocks).
fn models() -> Vec<(String, Model)> {
    let base = bench_data::model(Sizes::SMALL, false, 21);
    let mut out = vec![("legacy".to_string(), base.clone())];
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
    out.push((
        "roles".into(),
        with_roles(false, &[RoleKind::Occurrence, RoleKind::Attended], 4),
    ));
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
fn token_nodes_carry_their_positions_and_rows() {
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
    let pos = g.types.get(POSITION).unwrap();
    assert_eq!(key, tg.key());
    assert_eq!(g.token_nodes().len(), seq.len() + 1);
    check_unresolved(&g, seq.len() + 1);
    for (n, want) in [(s0, NodeKind::Sentence), (s1, NodeKind::Sentence)] {
        assert_eq!(g.kind(n), Some(want));
        assert_eq!(g.dense(n, key).unwrap(), m.address.vector(m.start()));
    }
    for (i, &n) in g.token_nodes().iter().enumerate() {
        let (tok, p) = if i < seq.len() {
            (seq[i], i)
        } else {
            (seq[0], 0)
        };
        assert_eq!(g.kind(n), Some(NodeKind::Token));
        assert_eq!(g.token(n), Some(tok as i64));
        assert_eq!(g.dense(n, key).unwrap(), m.address.vector(tok));
        assert_eq!(g.attr(n, pos), Some(&qlm_alu::Value::int(p as u64)));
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
    let mut s = Session::on_path(&m, Policy::Threshold, graph_path(2)).unwrap();
    s.push(5);
    s.push_unscored(6);
    let before = s.token_graph().unwrap().graph_ref().mutation_revision();
    let (z, r) = s.next_logits();
    assert_eq!(s.try_push(7), Err(StateError::Budget("max_tokens")));
    assert_eq!(
        s.try_push_unscored(7),
        Err(StateError::Budget("max_tokens"))
    );
    assert_eq!(&s.tokens()[..], &[5, 6]);
    {
        let tg = s.token_graph().unwrap().graph_ref();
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
        let tg = s.token_graph().unwrap().graph_ref();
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
                let mut g = g.borrow_mut();
                // earlier words only: Addressing::scores, every earlier word in position order
                let words = m.graph_attention(&tg, &m.relevance, Candidates::default());
                let got = words.scored(&g, from).unwrap();
                assert_eq!(
                    bits(&got.iter().map(|x| x.1).collect::<Vec<_>>()),
                    bits(&m.scores(&seq, t, &m.relevance)),
                    "{name} t {t}"
                );
                // with the configured candidates: Model::candidates_with, node for node
                let at = m.graph_attention(&tg, &m.relevance, m.attention.candidates);
                let got: Vec<(usize, u64)> = (at.scored(&g, from).unwrap().iter())
                    .map(|&(n, s)| (tg.position_of(&g, n), s.to_bits()))
                    .collect();
                let want: Vec<(usize, u64)> = (m
                    .candidates_with(&seq, t, &m.relevance, &m.attention)
                    .iter())
                .map(|&(n, s)| (n, s.to_bits()))
                .collect();
                assert_eq!(got, want, "{name} t {t}");
                // the Address contract: the same scores, highest first, ties by node id
                let mut sorted = at.scored(&g, from).unwrap();
                sorted.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                assert_eq!(at.address(&mut g, from).unwrap(), sorted);
                drop(g);
                tg.push(&m, seq[t]).unwrap();
            }
        }
    }
}

#[test]
fn the_content_term_is_dense_bilinear_with_an_identity_key_map() {
    for (_, m) in models() {
        let q1 = m.address.q1;
        let seq = bench_data::sentence(9, m.v, 8);
        let mut tg = TokenGraph::new(&m, 64).unwrap();
        for &y in &seq[..8] {
            tg.push(&m, y).unwrap();
        }
        let g = tg.graph();
        let g = g.borrow();
        let qmap = Matrix::new(q1, q1, m.relevance.m.clone()).unwrap();
        let eye: Vec<f64> = (0..q1 * q1)
            .map(|i| if i / q1 == i % q1 { 1.0 } else { 0.0 })
            .collect();
        let kmap = Matrix::new(q1, q1, eye).unwrap();
        let db = DenseBilinear {
            q: tg.key(),
            k: tg.key(),
            qmap: &qmap,
            kmap: &kmap,
            bias: None,
            causal: true,
        };
        let from = tg.query();
        let content: std::collections::HashMap<usize, f64> =
            db.scores(&g, from).unwrap().into_iter().collect();
        let zero = Relevance {
            m: m.relevance.m.clone(),
            bb: [0.0; 4],
            qb: None,
        };
        let at = m.graph_attention(&tg, &zero, Candidates::default());
        for (n, s) in at.scored(&g, from).unwrap() {
            // bb = 0 and no qb: the score is the content term plus 0.0 twice
            assert_eq!(s.to_bits(), (content[&n] + 0.0 + 0.0).to_bits());
        }
    }
}

/// Every position's route and logits, and the scored history, on one read path.
type Trace = (Vec<(Vec<u64>, Route)>, Vec<Option<(Route, u64)>>);

fn trace(m: &Model, seq: &[usize], policy: &Policy, path: ReadPath) -> Trace {
    let mut s = Session::on_path(m, policy.clone(), path).unwrap();
    let mut out = Vec::new();
    for (t, &y) in seq.iter().enumerate() {
        let (z, r) = s.next_logits();
        out.push((bits(&z), r));
        if t % 3 == 2 {
            s.push_unscored(y);
        } else {
            s.push(y);
        }
    }
    let (z, r) = s.next_logits();
    out.push((bits(&z), r));
    let h = (s.history().iter())
        .map(|h| h.as_ref().map(|(r, lp)| (r.clone(), lp.to_bits())))
        .collect();
    (out, h)
}

#[test]
fn routes_and_logits_are_equal_on_both_paths() {
    for (name, m) in models() {
        for policy in [Policy::Threshold, matched(&m)] {
            for seq in sentences(m.v) {
                let a = trace(&m, &seq, &policy, ReadPath::Array);
                let g = trace(&m, &seq, &policy, graph_path(64));
                assert_eq!(a, g, "{name}");
                assert_eq!(g, trace(&m, &seq, &policy, graph_path(64)), "deterministic");
            }
        }
    }
}

/// A second-pass model whose primary read and further head both add a contextual value: every position reads
/// earlier first-pass states.
fn context_model() -> Model {
    let base = bench_data::model(Sizes::SMALL, false, 21);
    let mut s = 7;
    let mut r = |n: usize| -> Vec<f64> { (0..n).map(|_| 0.5 * bench_data::lcg(&mut s)).collect() };
    let (rows, d) = (base.embed.rows(), base.d());
    let mut m = base.clone().with_values(Embeddings::dense(d, r(rows * d)));
    let din = m.first_pass_width();
    let mut relevance = m.relevance.clone();
    relevance.bb[1] += 3.0;
    m.context = Some(qlm_block::heads::ContextValue::new(din, d, r(din * d)).unwrap());
    m.heads = vec![Head {
        relevance,
        attention: AttentionConfig {
            candidates: Candidates::default(),
            selection: Selection::All,
            weighting: Weighting::Softmax { temp: 1.0 },
        },
        values: Embeddings::dense(d, r(rows * d)),
        context: Some(qlm_block::heads::ContextValue::new(din, d, r(din * d)).unwrap()),
    }];
    assert!(m.second_pass());
    m
}

/// The first-pass states a contextual value reads are rows on the token graph's nodes (position p's on its query
/// node: the sentence node, then the token before it), written as each token is taken, and read from there: the
/// routes, logits and losses equal the array path's bit for bit.
#[test]
fn first_pass_states_are_rows_on_their_nodes_and_read_from_there() {
    let m = context_model();
    for seq in sentences(m.v) {
        let a = trace(&m, &seq, &Policy::Threshold, ReadPath::Array);
        assert_eq!(a, trace(&m, &seq, &Policy::Threshold, graph_path(64)));
    }
    let seq = &sentences(m.v)[0];
    let mut s = Session::on_path(&m, Policy::Threshold, graph_path(64)).unwrap();
    for &y in seq {
        s.push(y);
    }
    let tg = s.token_graph().unwrap();
    let g = tg.graph();
    let g = g.borrow();
    let first = g.types.get(qlm_block::token_graph::FIRST).unwrap();
    let toks = g.token_nodes();
    assert_eq!(toks.len(), seq.len());
    // position 0's on the sentence node, position p's on token p - 1: every token but the last carries one
    let nodes: Vec<_> = std::iter::once(tg.sentence())
        .chain(toks[..toks.len() - 1].iter().copied())
        .collect();
    for n in nodes {
        assert_eq!(
            g.dense(n, first).map(|r| r.len()),
            Some(m.first_pass_width()),
            "node {n}"
        );
    }
    assert!(g.dense(*toks.last().unwrap(), first).is_none());
    // a model that keeps no first-pass states writes none
    let plain = bench_data::model(Sizes::SMALL, false, 21);
    assert!(!plain.second_pass());
    let mut s = Session::on_path(&plain, Policy::Threshold, graph_path(64)).unwrap();
    s.push(seq[0]);
    let g = s.token_graph().unwrap().graph();
    assert!(g
        .borrow()
        .types
        .get(qlm_block::token_graph::FIRST)
        .is_none());
}

#[test]
fn second_pass_models_are_equal_on_both_paths() {
    // further heads still address the token array; the primary route is the graph's
    let m = {
        let base = bench_data::model(Sizes::SMALL, false, 21);
        let mut s = 5;
        let mut r =
            |n: usize| -> Vec<f64> { (0..n).map(|_| 0.5 * bench_data::lcg(&mut s)).collect() };
        let (rows, d) = (base.embed.rows(), base.d());
        let mut m = base.clone().with_values(Embeddings::dense(d, r(rows * d)));
        let mut relevance = m.relevance.clone();
        relevance.bb[1] += 3.0;
        m.heads = vec![Head {
            relevance,
            attention: AttentionConfig {
                candidates: Candidates::default(),
                selection: Selection::All,
                weighting: Weighting::Softmax { temp: 1.0 },
            },
            values: Embeddings::dense(d, r(rows * d)),
            context: None,
        }];
        m
    };
    for seq in sentences(m.v) {
        let a = trace(&m, &seq, &Policy::Threshold, ReadPath::Array);
        assert_eq!(a, trace(&m, &seq, &Policy::Threshold, graph_path(64)));
    }
}

fn argmax(z: &[f64]) -> usize {
    (0..z.len())
        .max_by(|&a, &b| z[a].total_cmp(&z[b]).then(b.cmp(&a)))
        .unwrap()
}

/// Greedy generation in a story session: the tokens and the bits of every log-probability
/// (with every step's readout input checked against the array path by [`greedy_inputs`]).
fn greedy(m: &Model, path: ReadPath, steps: usize, prompt: &[usize]) -> Vec<(usize, u64)> {
    greedy_inputs(m, path, steps, prompt).0
}

/// [`greedy`], and the bits of every generated step's readout input.
type Greedy = (Vec<(usize, u64)>, Vec<Vec<u64>>);

fn greedy_inputs(m: &Model, path: ReadPath, steps: usize, prompt: &[usize]) -> Greedy {
    let limits = StoryLimits {
        max_tokens: steps + prompt.len(),
    };
    let mut s = StorySession::on_path(m, Policy::Threshold, limits, path).unwrap();
    for &y in prompt {
        s.push_unscored(y).unwrap();
    }
    (0..steps)
        .map(|_| {
            let y = argmax(&s.next_log_probs());
            let x = bits(&s.readout_input());
            ((y, s.push(y).unwrap().to_bits()), x)
        })
        .unzip()
}

#[test]
fn greedy_generation_is_identical_for_200_steps() {
    for (name, mut m) in models() {
        m.story = Some(memory(m.v1(), PARAMS, 9));
        let prompt = &bench_data::sentence(5, m.v, 1)[..5];
        let a = greedy(&m, ReadPath::Array, 200, prompt);
        let g = greedy(&m, graph_path(205), 200, prompt);
        assert_eq!(a, g, "{name}");
    }
}

#[test]
fn story_sessions_are_equal_on_both_paths_across_sentences() {
    for (name, mut m) in models() {
        m.story = Some(memory(m.v1(), PARAMS, 9));
        let story: Vec<usize> = sentences(m.v).concat();
        let limits = StoryLimits {
            max_tokens: story.len(),
        };
        let mut a = StorySession::on_path(&m, Policy::Threshold, limits, ReadPath::Array).unwrap();
        let mut g =
            StorySession::on_path(&m, Policy::Threshold, limits, graph_path(story.len())).unwrap();
        for &y in &story {
            assert_eq!(
                bits(&a.next_log_probs()),
                bits(&g.next_log_probs()),
                "{name}"
            );
            assert_eq!(a.push(y).unwrap().to_bits(), g.push(y).unwrap().to_bits());
        }
        // every token (END included) is a token node; one sentence node per sentence and one
        let tg = g.token_graph_ref().unwrap().graph();
        let tg = tg.borrow();
        assert_eq!(tg.token_nodes().len(), story.len());
        check_unresolved(&tg, story.len());
        assert_eq!(tg.nodes_of(NodeKind::Sentence).len(), 6);
        // the story's limit bounds both; reset begins a new graph
        assert!(a.push(1).is_err() && g.push(1).is_err());
        g.reset().unwrap();
        a.reset().unwrap();
        assert_eq!(bits(&a.next_log_probs()), bits(&g.next_log_probs()));
    }
    let m = bench_data::model(Sizes::SMALL, false, 21);
    let limits = StoryLimits { max_tokens: 10 };
    assert!(StorySession::on_path(&m, Policy::Threshold, limits, graph_path(9)).is_err());
}

/// The published checkpoints, when cached (`$QLM_HOME` or `~/.cache/qlm`): both paths agree on
/// every position of a few sentences, and greedy generation agrees for 200 steps.
#[test]
fn published_checkpoints_are_equal_on_both_paths() {
    let home = std::env::var("QLM_HOME")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| {
            std::path::PathBuf::from(std::env::var("HOME").unwrap_or_default()).join(".cache/qlm")
        });
    let mut checked = 0;
    for name in ["bc", "fr"] {
        let dir = home.join(name);
        if !dir.join("manifest.json").exists() {
            eprintln!("{} not cached: skipped", dir.display());
            continue;
        }
        let m = Model::load(dir.to_str().unwrap()).unwrap();
        for seq in sentences(m.v) {
            for policy in [Policy::Threshold, matched(&m)] {
                let a = trace(&m, &seq, &policy, ReadPath::Array);
                assert_eq!(a, trace(&m, &seq, &policy, graph_path(64)), "{name}");
            }
        }
        let prompt = &bench_data::sentence(4, m.v, 3)[..4];
        let (a, xa) = greedy_inputs(&m, ReadPath::Array, 200, prompt);
        let (g, xg) = greedy_inputs(&m, graph_path(204), 200, prompt);
        assert_eq!(a, g, "{name}");
        assert_eq!(xa, xg, "{name}: readout inputs");
        let ends = a.iter().filter(|x| x.0 == m.end()).count();
        eprintln!("{name}: 200 greedy tokens and readout inputs identical ({ends} sentence ends)");
        composed_paths_agree(&m, name, &a);
        checked += 1;
    }
    eprintln!("published checkpoints checked: {checked}");
}

/// A composed session over `m` whose one stage is the exact-context memory (synthetic counts), now a step of the
/// cycle that reads its context from the document graph's Token nodes, through the document `doc`: every
/// distribution and pushed log-probability bit for bit against the mixture applied by hand to the base model on
/// the ARRAY path, with the context kept in a plain list (an independent reference: no graph, no cycle).
fn composed_paths_agree(m: &Model, name: &str, doc: &[(usize, u64)]) {
    use qlm_block::compose::*;
    let v1 = m.v1();
    let toks: Vec<u32> = (0..5000u32)
        .map(|i| (i * 7919 + i / 3) % v1 as u32)
        .collect();
    let cfg = ExactConfig {
        order: 3,
        discount: 0.75,
        floor: 0.01,
    };
    let end = m.end() as u32;
    let (k_base, w, floor) = (0.7, 0.3, 1e-30);
    let config = ComposeConfig {
        end,
        unk: None,
        stages: vec![StageConfig::Exact(ExactMixConfig {
            k_base,
            w,
            floor,
            prefix: vec![end],
        })],
        spell: None,
        top: vec![],
    };
    let mem = std::sync::Arc::new(ExactMemory::build(&toks, v1, cfg).unwrap());
    let data = ComposeData {
        exact: Some(mem.clone()),
        ..Default::default()
    };
    let c = Composition::new(config, data, v1).unwrap();
    let n = doc.len();
    let mut g = c.session(m, Policy::Threshold, n).unwrap();
    let limits = StoryLimits { max_tokens: n };
    let mut a = StorySession::on_path(m, Policy::Threshold, limits, ReadPath::Array).unwrap();
    let mut history = vec![end];
    for &(y, _) in doc {
        let context = &history[history.len().saturating_sub(2)..];
        let by_hand = qlm_block::mix::log_linear(
            &a.next_log_probs(),
            &mem.dist(context).unwrap(),
            k_base,
            w,
            floor,
        )
        .unwrap();
        assert_eq!(bits(&by_hand), bits(&g.next_log_probs().unwrap()), "{name}");
        let y = y as u32;
        assert_eq!(by_hand[y as usize].to_bits(), g.push(y).unwrap().to_bits());
        a.push(y as usize).unwrap();
        history.push(y);
    }
    assert_eq!(g.document().graph().token_nodes().len(), n);
    assert_eq!(g.document().tokens(), history[1..]);
    eprintln!("{name}: the exact step on the cycle equals the by-hand mixture for {n} tokens");
}

/// The role blocks' filters are rows on the Token nodes (an occurrence block's prediction and posterior after the
/// node's token; an attended block keeps none), and the session reads them from there: its role state equals the
/// array path's after every token.
#[test]
fn role_filters_are_rows_on_token_nodes() {
    let m = with_roles(false, &[RoleKind::Occurrence, RoleKind::Attended], 4);
    let k = m.roles[0].states();
    let seq = &sentences(m.v)[0];
    let mut a = Session::on_path(&m, Policy::Threshold, ReadPath::Array).unwrap();
    let mut s = Session::on_path(&m, Policy::Threshold, graph_path(64)).unwrap();
    let state =
        |s: &Session<&Model>| -> Vec<Vec<u64>> { s.role_state().iter().map(|r| bits(r)).collect() };
    assert_eq!(state(&a), state(&s));
    for &y in seq {
        a.push(y);
        s.push(y);
        assert_eq!(state(&a), state(&s));
    }
    let g = s.token_graph().unwrap().graph();
    let g = g.borrow();
    let occ = g
        .types
        .get(&format!("{}0", qlm_block::token_graph::ROLE))
        .unwrap();
    assert!(g
        .types
        .get(&format!("{}1", qlm_block::token_graph::ROLE))
        .is_none());
    for &n in g.token_nodes() {
        assert_eq!(g.dense(n, occ).map(|r| r.len()), Some(2 * k));
    }
    // the sentence node carries none: a sentence starts from the model's start filters
    assert!(g.dense(s.token_graph().unwrap().sentence(), occ).is_none());
}

/// The session's token list on the graph path is a derived index of its sentence's Token nodes: at every step of
/// every model's sentences it equals the walk over the nodes (and the array path's list), and it borrows rather
/// than rebuilding. Transferring the graph consumes the session and preserves every Token node.
#[test]
fn the_graph_paths_token_list_is_the_token_nodes_at_every_step() {
    for (name, m) in models() {
        for s in sentences(m.v) {
            let mut a =
                Session::on_path(&m, Policy::Threshold, qlm_block::ReadPath::Array).unwrap();
            let mut g = Session::on_path(&m, Policy::Threshold, graph_path(64)).unwrap();
            for &t in &s {
                let walked = g.token_graph().unwrap().sentence_tokens();
                let got = g.tokens();
                assert!(matches!(got, std::borrow::Cow::Borrowed(_)), "{name}");
                assert_eq!(&got[..], &walked[..], "{name}");
                assert_eq!(&got[..], &a.tokens()[..], "{name}");
                a.push_unscored(t);
                g.push_unscored(t);
            }
            assert_eq!(g.tokens().len(), s.len());
            let tg = g.into_token_graph().unwrap();
            assert_eq!(tg.sentence_tokens(), s);
            assert_eq!(tg.sentence_tokens(), a.tokens().as_ref(), "{name}");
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
        assert_eq!(s.read_path(), graph_path(limit));
        let mut reference = Session::on_path(&m, Policy::Threshold, ReadPath::Array).unwrap();
        for i in 0..limit {
            assert_eq!(s.next_logits(), reference.next_logits());
            assert_eq!(s.try_push(i), reference.try_push(i));
        }
        let row = s.next_logits();
        let tokens = s.tokens().into_owned();
        let history = s.history().to_vec();
        assert!(s.try_push(2).is_err());
        assert!(s.try_push_unscored(2).is_err());
        assert_eq!(s.next_logits(), row);
        assert_eq!(s.history(), history);
        assert_eq!(s.into_token_graph().unwrap().sentence_tokens(), tokens);
    }
}

#[test]
fn batch_modes_keep_prefix_causality_and_match_the_frozen_array_reader() {
    let mut cases = models();
    cases.push(("context".into(), context_model()));
    for (name, m) in cases {
        for seq in sentences(m.v) {
            for policy in [Policy::Threshold, matched(&m)] {
                let mut oracle = Session::on_path(&m, policy.clone(), ReadPath::Array).unwrap();
                let tr = m.try_run(&seq, &policy).unwrap();
                for (t, &tok) in seq.iter().enumerate() {
                    let (z, r) = oracle.next_logits();
                    assert_eq!(
                        bits(&z),
                        bits(&tr.z[t * m.v1()..(t + 1) * m.v1()]),
                        "{name} {t}"
                    );
                    assert_eq!(r, tr.routes[t]);
                    assert_eq!(oracle.push(tok).to_bits(), tr.logp[t].to_bits());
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
