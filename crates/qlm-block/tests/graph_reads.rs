//! Graph-addressed value reads and one graph per document ([`qlm_block::token_graph`]):
//! - Token and Sentence nodes carry the value rows the reads sum (the value table's, the
//!   embedding's where first-pass states read it, each further head's), START's on sentence
//!   nodes;
//! - a session's reads (primary, first-pass, further heads with their graph-addressed routes)
//!   take those rows from the graph and equal the array path bit for bit: log-probabilities,
//!   readout inputs and 200 greedy tokens, on a model with every read (value table, a further
//!   head, a contextual value, role blocks, the story read, the interaction block, story memory)
//!   and with sparse tables;
//! - tokens are never written inside an open region, and a story on a document's graph refuses
//!   a token the graph has no room for, with nothing changed.

mod common;

use common::roles::with_roles;
use common::{memory, PARAMS};
use qlm_block::bench_data::{self, lcg, Sizes};
use qlm_block::story::StoryError;
use qlm_block::token_graph::{self, EMBED, HEAD_VALUE, VALUE};
use qlm_block::*;
use qlm_wgraph::{NodeKind, StateBudgets, StateError};

fn bits(x: &[f64]) -> Vec<u64> {
    x.iter().map(|v| v.to_bits()).collect()
}

fn rand(n: usize, scale: f64, seed: u64) -> Vec<f64> {
    let mut s = seed;
    (0..n).map(|_| scale * lcg(&mut s)).collect()
}

/// A model with every read: role blocks, a value table, a contextual value, a further head, the
/// story read, the interaction block and story memory.
fn every_read() -> Model {
    let mut m = with_roles(false, &[RoleKind::Occurrence, RoleKind::Attended], 4);
    let (rows, d) = (m.embed.rows(), m.d());
    m = m.with_values(Embeddings::dense(d, rand(rows * d, 0.5, 5)));
    let din = m.first_pass_width();
    m.context = Some(ContextValue::new(din, d, rand(din * d, 0.2, 6)).unwrap());
    let mut relevance = m.relevance.clone();
    relevance.bb[1] += 3.0;
    m.heads = vec![Head {
        relevance,
        attention: AttentionConfig {
            candidates: Candidates {
                self_node: true,
                start: true,
                window: Some(4),
            },
            selection: Selection::All,
            weighting: Weighting::Softmax { temp: 0.8 },
        },
        values: Embeddings::dense(d, rand(rows * d, 0.5, 7)),
        context: None,
    }];
    let read = StoryRead::new(StoryReadParts {
        window: 2,
        d,
        din,
        rank: 2,
        values: rand(rows * d, 0.5, 8),
        q: rand(din * 2, 0.6, 9),
        k: rand(d * 2, 0.6, 10),
        distance: None,
    })
    .unwrap();
    m = m.with_story_read(Some(read)).unwrap();
    let w = m.width();
    let block = Interaction::new(InteractionParts {
        din: w,
        rank: 3,
        dout: 2 * d,
        at: 0,
        mu: rand(w, 0.3, 11),
        sd: rand(w, 0.4, 12).iter().map(|x| 0.6 + x.abs()).collect(),
        p: rand(w * 3, 0.4, 13),
        r: rand(w * 3, 0.4, 14),
        o: rand(3 * 2 * d, 0.4, 15),
    })
    .unwrap();
    m = m.with_interaction(Some(block)).unwrap();
    m.story = Some(memory(m.v1(), PARAMS, 9));
    m
}

/// The same model with every table in sparse storage.
fn sparse(m: &Model) -> Model {
    let mut s = m.clone();
    s.embed = s.embed.to_sparse();
    s.values = s.values.as_ref().map(Embeddings::to_sparse);
    s.heads
        .iter_mut()
        .for_each(|h| h.values = h.values.to_sparse());
    s
}

fn models() -> Vec<(&'static str, Model)> {
    let m = every_read();
    let mut softmax = bench_data::model(Sizes::SMALL, false, 21);
    softmax.attention = AttentionConfig {
        candidates: Candidates {
            self_node: true,
            start: true,
            window: None,
        },
        selection: Selection::All,
        weighting: Weighting::Softmax { temp: 0.7 },
    };
    vec![
        ("softmax with self and START", softmax),
        ("sparse", sparse(&m)),
        ("every read", m),
    ]
}

#[test]
fn nodes_carry_the_rows_the_reads_sum() {
    let m = every_read();
    let mut tg = TokenGraph::new(&m, 8).unwrap();
    let seq = bench_data::sentence(4, m.v, 2);
    for &y in &seq {
        tg.push(&m, y).unwrap();
    }
    let g = tg.graph();
    let g = g.borrow();
    let ty = |n: &str| g.types.get(n).unwrap();
    let (value, embed, head) = (ty(VALUE), ty(EMBED), ty(&format!("{HEAD_VALUE}0")));
    assert_eq!(value, tg.value());
    let s = tg.sentence();
    let start = m.start();
    assert_eq!(g.dense(s, value).unwrap(), m.value_table().row(start));
    assert_eq!(g.dense(s, embed).unwrap(), m.embed.row(start));
    assert_eq!(g.dense(s, head).unwrap(), m.heads[0].values.row(start));
    for (&n, &y) in g.token_nodes().iter().zip(&seq) {
        assert_eq!(g.dense(n, value).unwrap(), m.value_table().row(y));
        assert_eq!(g.dense(n, embed).unwrap(), m.embed.row(y));
        assert_eq!(g.dense(n, head).unwrap(), m.heads[0].values.row(y));
    }
    // a second-pass model's nodes also carry their first-pass state (written by the session as each token is
    // taken, so not by these bare pushes)
    let w = token_graph::row_width(&m);
    assert!(m.second_pass());
    // and an occurrence role block's filter (its prediction and posterior) on each token node, also written by
    // the session
    let roles: usize = (m.roles.iter())
        .filter(|r| r.kind == RoleKind::Occurrence && r.hmm.is_some())
        .map(|r| 2 * r.states())
        .sum();
    assert_eq!(w, m.address.q1 + 3 * m.d() + m.first_pass_width() + roles);
    assert_eq!(
        g.dense_values(),
        (seq.len() + 1) * (w - m.first_pass_width() - roles)
    );
    // route positions name the sentence's nodes; START is the sentence node
    assert_eq!(tg.node_at(&g, START_NODE), Ok(s));
    assert_eq!(tg.node_at(&g, 2), Ok(g.token_nodes()[2]));
    assert!(tg.node_at(&g, seq.len()).is_err());
    // a model reading only its embedding carries no embedding or head rows
    let plain = bench_data::model(Sizes::SMALL, false, 21);
    let tg = TokenGraph::new(&plain, 2).unwrap();
    let g = tg.graph();
    assert!(g.borrow().types.get(EMBED).is_none());
    assert_eq!(token_graph::row_width(&plain), plain.address.q1 + plain.d());
}

fn argmax(z: &[f64]) -> usize {
    (0..z.len())
        .max_by(|&a, &b| z[a].total_cmp(&z[b]).then(b.cmp(&a)))
        .unwrap()
}

/// A story session's every step: the bits of the log-probabilities, the readout input and the
/// pushed token's log-probability, prompted then greedy for `steps` tokens.
fn run(
    m: &Model,
    path: ReadPath,
    prompt: &[usize],
    steps: usize,
) -> Vec<(Vec<u64>, Vec<u64>, usize, u64)> {
    let limits = StoryLimits {
        max_tokens: prompt.len() + steps,
    };
    let mut s = StorySession::on_path(m, Policy::Threshold, limits, path).unwrap();
    let mut out = Vec::new();
    for i in 0..prompt.len() + steps {
        let lp = s.next_log_probs();
        let y = prompt.get(i).copied().unwrap_or_else(|| argmax(&lp));
        let x = s.readout_input();
        assert_eq!(bits(&m.readout.logits(&x, 1)), bits(&s.base_logits()));
        out.push((bits(&lp), bits(&x), y, s.push(y).unwrap().to_bits()));
    }
    out
}

#[test]
fn reads_from_the_graph_equal_the_array_reads_for_200_greedy_tokens() {
    for (name, m) in models() {
        let mut prompt = bench_data::sentence(5, m.v, 1);
        *prompt.last_mut().unwrap() = m.end();
        prompt.extend(&bench_data::sentence(4, m.v, 7)[..3]);
        let n = prompt.len() + 200;
        let a = run(&m, ReadPath::Array, &prompt, 200);
        let g = run(&m, ReadPath::Graph { max_tokens: n }, &prompt, 200);
        assert_eq!(a, g, "{name}");
        let ends = a.iter().filter(|x| x.2 == m.end()).count();
        assert!(ends >= 1, "{name}: across a sentence end ({ends})");
    }
}

#[test]
fn sentence_sessions_read_from_the_graph_equal_the_array() {
    for (name, m) in models() {
        for seq in [
            bench_data::sentence(9, m.v, 3),
            bench_data::sentence(4, m.v, 4),
        ] {
            let mut a = Session::on_path(&m, Policy::Threshold, ReadPath::Array).unwrap();
            let mut g = Session::on_path(&m, Policy::Threshold, ReadPath::Graph { max_tokens: 16 })
                .unwrap();
            for (t, &y) in seq.iter().enumerate() {
                let (za, ra) = a.next_logits();
                let (zg, rg) = g.next_logits();
                assert_eq!((bits(&za), ra), (bits(&zg), rg), "{name}");
                assert_eq!(bits(&a.next_state()), bits(&g.next_state()), "{name}");
                if t % 2 == 0 {
                    assert_eq!(a.push(y).to_bits(), g.push(y).to_bits());
                } else {
                    a.push_unscored(y);
                    g.push_unscored(y);
                }
            }
        }
    }
}

#[test]
fn tokens_are_never_written_inside_an_open_region() {
    let m = bench_data::model(Sizes::SMALL, false, 3);
    let w = token_graph::row_width(&m);
    let extra = StateBudgets {
        max_nodes: 4,
        max_edges: 2,
        max_dense_values: 0,
    };
    let graph = token_graph::model_graph(
        &m,
        token_graph::add_budgets(token_graph::budgets(4, w), extra),
    );
    let mut tg = TokenGraph::on(&m, graph.clone(), 4).unwrap();
    tg.push(&m, 1).unwrap();
    let region = graph.borrow_mut().open_region(extra).unwrap();
    let before = (
        graph.borrow().len(),
        graph.borrow().dense_values(),
        tg.len(),
    );
    let open = StateError::Malformed("a token or sentence written while a region is open");
    assert_eq!(tg.check_token(), Err(open.clone()));
    assert_eq!(tg.push(&m, 2), Err(open.clone()));
    assert_eq!(tg.begin_sentence(&m), Err(open.clone()));
    assert_eq!(
        (
            graph.borrow().len(),
            graph.borrow().dense_values(),
            tg.len()
        ),
        before
    );
    graph.borrow_mut().discard_region(&region).unwrap();
    tg.push(&m, 2).unwrap();
    assert_eq!(tg.tokens(), 2);

    // a story on the graph refuses (nothing changes) while a region is open
    let graph = token_graph::model_graph(
        &m,
        token_graph::add_budgets(token_graph::budgets(4, w), extra),
    );
    let limits = StoryLimits { max_tokens: 4 };
    let mut s = StorySession::on_graph(&m, Policy::Threshold, limits, graph.clone()).unwrap();
    s.push(1).unwrap();
    let region = graph.borrow_mut().open_region(extra).unwrap();
    let lp = s.next_log_probs();
    assert!(matches!(s.push(2), Err(StoryError::Graph(_))));
    assert!(matches!(
        s.push_unscored(m.end()),
        Err(StoryError::Graph(_))
    ));
    assert_eq!((s.state().tokens(), s.history().len()), (1, 1));
    graph.borrow_mut().discard_region(&region).unwrap();
    assert_eq!(bits(&s.next_log_probs()), bits(&lp));
    s.push(2).unwrap();
}

#[test]
fn a_story_on_a_document_graph_refuses_what_the_graph_cannot_hold() {
    let m = bench_data::model(Sizes::SMALL, false, 3);
    let w = token_graph::row_width(&m);
    // room for the sentence nodes of 6 tokens, taken by another mechanism's nodes but one
    let graph = token_graph::model_graph(&m, token_graph::budgets(6, w));
    let limits = StoryLimits { max_tokens: 6 };
    let mut s = StorySession::on_graph(&m, Policy::Threshold, limits, graph.clone()).unwrap();
    let other = qlm_wgraph::Provenance {
        mode: qlm_wgraph::Mode::Observed,
        by: None,
        op: "test.other".into(),
    };
    for _ in 0..6 {
        graph
            .borrow_mut()
            .add_node(NodeKind::Entity, other.clone())
            .unwrap();
    }
    s.push(1).unwrap();
    // END needs a new Sentence node: the graph has no node left
    let nodes = graph.borrow().len();
    assert_eq!(
        s.push(m.end()),
        Err(StoryError::Graph(format!(
            "{:?}",
            StateError::Budget("max_nodes")
        )))
    );
    assert_eq!(graph.borrow().len(), nodes);
    assert_eq!(s.state().tokens(), 1);
    // a word still fits; the story's own limit is reported as before
    for y in 2..7 {
        s.push(y).unwrap();
    }
    assert_eq!(s.push(7), Err(StoryError::Full { max_tokens: 6 }));
    assert!(s.reset().is_err());
    // a graph without room for the first sentence is refused at the start
    let full = token_graph::model_graph(&m, token_graph::budgets(0, w));
    full.borrow_mut().add_node(NodeKind::Entity, other).unwrap();
    assert!(StorySession::on_graph(&m, Policy::Threshold, limits, full).is_err());
}

#[path = "dependencies/graph_reads.rs"]
mod dependencies;
