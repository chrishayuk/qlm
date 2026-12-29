//! Admission of a story's sentences to its readers (engine requirement 14):
//! - under any policy one session equals, bit for bit, the reference it replaces: one session
//!   holding the sentences the story read admits, whose logits a second, holding the memory's,
//!   corrects, both rebuilt at every sentence and both given the sentence in progress;
//! - admitting everything is the session without a policy; on both read paths;
//! - origins are recorded on the graph's nodes, a continued prompt is not an observed sentence,
//!   and inspected story candidates are the admitted sentences' nodes;
//! - a token without its origin is refused under a policy, and a refusal changes nothing.

mod common;

use common::{memory, PARAMS};
use qlm_block::bench_data::{self, lcg};
use qlm_block::state::Mode;
use qlm_block::story::{Admission, Admit};
use qlm_block::*;
use Mode::{Observed, Statistical};

const LIMITS: StoryLimits = StoryLimits { max_tokens: 400 };

fn rand(n: usize, scale: f64, seed: u64) -> Vec<f64> {
    let mut s = seed;
    (0..n).map(|_| scale * lcg(&mut s)).collect()
}

/// A model with a distance-aware story read over two sentences, story memory and an opening term.
fn model() -> Model {
    let m = bench_data::model(bench_data::Sizes::SMALL, false, 21);
    let (rows, d, din, window, rank) = (m.embed.rows(), m.d(), m.first_pass_width(), 2, 2);
    let read = StoryRead::new(StoryReadParts {
        window,
        d,
        din,
        rank,
        values: rand(rows * d, 0.5, 3),
        q: rand(din * rank, 0.6, 4),
        k: rand(d * rank, 0.6, 5),
        distance: Some(DistanceParts {
            value_maps: rand(window * d * d, 0.4, 6),
            query_bias: rand(din * window, 0.5, 7),
            bias: rand(window, 0.8, 8),
        }),
    });
    let mut m = m.with_story_read(Some(read.unwrap())).unwrap();
    let opening = Opening {
        weight: 0.7,
        delta: rand(m.v1(), 0.5, 10),
        source: "synthetic".into(),
    };
    let mem = memory(m.v1(), PARAMS, 7);
    m.story = Some(mem.with_opening(Some(opening)).unwrap());
    m
}

/// Sentences (END last) of few words, so that counts and "previous sentence" terms act, with
/// their origins; one sentence is END alone.
fn story(m: &Model) -> Vec<(Vec<usize>, Mode)> {
    let modes = [
        Observed,
        Observed,
        Statistical,
        Statistical,
        Observed,
        Statistical,
        Statistical,
        Statistical,
    ];
    let mut out: Vec<(Vec<usize>, Mode)> = (modes.iter().enumerate())
        .map(|(i, &mode)| {
            let s = bench_data::sentence(4 + i % 3, 7.min(m.v), 50 + i as u64);
            let mut s: Vec<usize> = s.iter().map(|t| t % 7.min(m.v)).collect();
            s.push(m.end());
            (s, mode)
        })
        .collect();
    out[3].0 = vec![m.end()];
    out
}

fn rules(r: &[(Mode, Admit)]) -> Option<Admission> {
    Some(Admission::new(r.to_vec()).unwrap())
}

fn policies() -> Vec<StoryAdmission> {
    let prompt = || rules(&[(Observed, Admit::All)]);
    let last = |n| rules(&[(Observed, Admit::All), (Statistical, Admit::Last(n))]);
    vec![
        // D, A and P of the generation experiments
        StoryAdmission {
            story_read: last(1),
            memory: prompt(),
        },
        StoryAdmission {
            story_read: None,
            memory: prompt(),
        },
        StoryAdmission {
            story_read: prompt(),
            memory: prompt(),
        },
        // the memory forgets sentences it once admitted
        StoryAdmission {
            story_read: last(2),
            memory: last(1),
        },
        StoryAdmission {
            story_read: rules(&[(Statistical, Admit::All)]),
            memory: rules(&[(Observed, Admit::Last(1)), (Statistical, Admit::Last(2))]),
        },
        // nothing admitted
        StoryAdmission {
            story_read: rules(&[]),
            memory: rules(&[]),
        },
    ]
}

fn plain(m: &Model) -> StorySession<&Model> {
    StorySession::new(m, Policy::Threshold, LIMITS).unwrap()
}

/// A plain session holding the admitted ones of the completed sentences `done`.
fn holding<'a>(
    m: &'a Model,
    done: &[(Vec<usize>, Mode)],
    a: &Option<Admission>,
) -> StorySession<&'a Model> {
    let modes: Vec<Mode> = done.iter().map(|s| s.1).collect();
    let keep = match a {
        None => (0..done.len()).collect(),
        Some(a) => a.eligible(&modes),
    };
    let mut s = plain(m);
    for i in keep {
        done[i].0.iter().for_each(|&t| s.push_unscored(t).unwrap());
    }
    s
}

#[test]
fn one_session_equals_the_two_session_reference() {
    let m = model();
    let story = story(&m);
    for (k, policy) in policies().into_iter().enumerate() {
        for path in [ReadPath::Array, ReadPath::Graph { max_tokens: 400 }] {
            let s = StorySession::on_path(&m, Policy::Threshold, LIMITS, path).unwrap();
            let mut s = s.with_admission(policy.clone());
            let (mut free, mut differs) = (plain(&m), false);
            // twice: the second story after a reset
            for _ in 0..2 {
                for (i, (toks, mode)) in story.iter().enumerate() {
                    let mut read = holding(&m, &story[..i], &policy.story_read);
                    let mut mem = holding(&m, &story[..i], &policy.memory);
                    for (j, &t) in toks.iter().enumerate() {
                        let what = format!("policy {k}, {path:?}, sentence {i}, position {j}");
                        let want = mem.log_probs_from(read.base_logits()).unwrap();
                        assert_eq!(s.base_logits(), read.base_logits(), "{what}");
                        assert_eq!(s.next_log_probs(), want, "{what}");
                        differs |= want != free.next_log_probs();
                        if j % 2 == 0 {
                            assert_eq!(s.push_from(t, *mode).unwrap(), want[t], "{what}");
                        } else {
                            s.push_unscored_from(t, *mode).unwrap();
                        }
                        read.push_unscored(t).unwrap();
                        mem.push_unscored(t).unwrap();
                        free.push_unscored(t).unwrap();
                    }
                }
                assert_eq!(s.state(), free.state(), "the story itself is whole");
                s.reset().unwrap();
                free.reset().unwrap();
            }
            assert!(differs, "policy {k} changes something (not vacuous)");
        }
    }
}

#[test]
fn admitting_everything_is_the_session_without_a_policy() {
    let m = model();
    let all = || Some(Admission::all());
    for policy in [
        StoryAdmission::default(),
        StoryAdmission {
            story_read: all(),
            memory: all(),
        },
    ] {
        let (mut a, mut b) = (plain(&m).with_admission(policy), plain(&m));
        for (toks, mode) in story(&m) {
            for t in toks {
                assert_eq!(a.next_log_probs(), b.next_log_probs());
                assert_eq!(a.inspect(), b.inspect());
                assert_eq!(a.push_from(t, mode).unwrap(), b.push(t).unwrap());
            }
        }
    }
}

#[test]
fn origins_are_recorded_and_decide_a_mixed_sentence() {
    let m = model();
    let end = m.end();
    let policy = policies().remove(2);
    let mut s = plain(&m).with_admission(policy);
    // an observed sentence, then a prompt the model finished, then the current one
    for (t, o) in [
        (1, Observed),
        (2, Observed),
        (end, Observed),
        (3, Observed),
        (4, Statistical),
        (end, Observed),
        (5, Observed),
    ] {
        s.push_unscored_from(t, o).unwrap();
    }
    assert_eq!(s.memory_state().story_words(), &[1, 2]);
    let i = s.inspect();
    let tg = s.token_graph_ref().unwrap();
    let g = tg.graph();
    let g = g.borrow();
    let story = i.addressed.iter().find(|a| a.source == ReadSource::Story);
    let nodes: Vec<_> = (story.unwrap().candidates.iter())
        .map(|c| (c.token, c.node.unwrap()))
        .collect();
    let toks = g.token_nodes();
    assert_eq!(nodes, vec![(1, toks[0]), (2, toks[1])]);
    let modes: Vec<Mode> = (toks.iter())
        .map(|&n| g.provenance(n).unwrap().mode)
        .collect();
    assert_eq!(modes[4], Statistical);
    assert_eq!(modes.iter().filter(|&&x| x == Observed).count(), 6);
    // Sentence nodes: the first is observed, the continued prompt is not
    let sentence = |t: usize| g.provenance(toks[t] - 1).unwrap().mode;
    assert_eq!((sentence(0), sentence(3)), (Observed, Statistical));
}

/// A Sentence node never says observed once one of its tokens was not, policy or none, from the
/// moment that token is taken; nor is it called observed on the word of some of its tokens.
#[test]
fn a_sentence_node_records_the_mode_of_the_sentence_so_far() {
    let m = model();
    let end = m.end();
    let now = |s: &StorySession<&Model>| {
        let tg = s.token_graph_ref().unwrap();
        let g = tg.graph();
        let p = g.borrow().provenance(tg.sentence()).unwrap().clone();
        (p.mode, p.op)
    };
    let pushed = "story.push".to_string();
    for policy in [None, Some(policies().remove(0))] {
        let mut s = plain(&m);
        if let Some(p) = policy {
            s = s.with_admission(p);
        }
        for _ in 0..2 {
            s.push_from(1, Observed).unwrap();
            assert_eq!(now(&s), (Observed, pushed.clone()));
            s.push_from(2, Statistical).unwrap();
            assert_eq!(now(&s), (Statistical, pushed.clone()));
            let done = s.token_graph_ref().unwrap().sentence();
            s.push_unscored_from(end, Observed).unwrap();
            let g = s.token_graph_ref().unwrap().graph();
            assert_eq!(g.borrow().provenance(done).unwrap().mode, Statistical);
            // the next sentence starts afresh, and so does the next story
            assert_eq!(now(&s).0, Observed);
            s.push_from(3, Observed).unwrap();
            assert_eq!(now(&s), (Observed, pushed.clone()));
            s.reset().unwrap();
        }
    }
    let mut s = plain(&m);
    s.push(1).unwrap();
    s.push_from(2, Observed).unwrap();
    assert_eq!(now(&s), (Observed, "block.sentence".into()), "no claim");
    s.push_from(3, Statistical).unwrap();
    s.push(4).unwrap();
    assert_eq!(now(&s), (Statistical, pushed), "still not observed");
}

#[test]
fn a_token_without_its_origin_is_refused_and_changes_nothing() {
    let m = model();
    let mut s = plain(&m).with_admission(policies().remove(0));
    s.push_from(1, Observed).unwrap();
    let before = s.next_log_probs();
    assert!(s.push(2).is_err());
    assert!(s.push_unscored(2).is_err());
    assert!(s.push_from(m.end() + 1, Observed).is_err());
    assert_eq!((s.state().tokens(), s.history().len()), (1, 1));
    assert_eq!(s.next_log_probs(), before);
    // without a policy an origin is only recorded
    let (mut a, mut b) = (plain(&m), plain(&m));
    for t in [1, 2, m.end(), 3] {
        assert_eq!(a.push_from(t, Statistical).unwrap(), b.push(t).unwrap());
    }
    assert_eq!(a.next_log_probs(), b.next_log_probs());
}

/// An intervention is not a token origin: a story token pushed with origin Intervention is refused, unchanged.
#[test]
fn a_token_with_origin_intervention_is_refused_and_changes_nothing() {
    let m = model();
    for mut s in [plain(&m), plain(&m).with_admission(policies().remove(0))] {
        s.push_from(1, Observed).unwrap();
        let before = s.next_log_probs();
        for e in [
            s.push_from(2, Mode::Intervention).unwrap_err(),
            s.push_unscored_from(2, Mode::Intervention).unwrap_err(),
        ] {
            assert!(
                e.to_string()
                    .contains(qlm_block::readout::rows::NOT_A_TOKEN_ORIGIN),
                "{e}"
            );
        }
        assert_eq!((s.state().tokens(), s.history().len()), (1, 1));
        assert_eq!(s.next_log_probs(), before);
    }
}

#[test]
fn a_session_records_what_produced_its_results() {
    let m = model();
    let policy = StoryAdmission {
        story_read: Some(
            Admission::new(vec![(Observed, Admit::All), (Statistical, Admit::Last(1))]).unwrap(),
        ),
        memory: None,
    };
    assert_eq!(
        StoryAdmission::from_json(&policy.to_json()).unwrap(),
        policy
    );
    for bad in [
        "[]",
        r#"{"x": null}"#,
        r#"{"memory": {"observed": true}}"#,
        r#"{"memory": {"seen": 1}}"#,
    ] {
        let bad: serde_json::Value = serde_json::from_str(bad).unwrap();
        assert!(StoryAdmission::from_json(&bad).is_err(), "{bad}");
    }
    let r = plain(&m).record();
    assert_eq!(
        (&r["admission"], &r["model_id"]),
        (&"off".into(), &m.id.clone().into())
    );
    assert!(r["derivation"].is_null() && r["engine_revision"].is_string());
    assert_eq!(r["routes"], "model");
    let matched = Policy::Matched(m.relevance.clone());
    let given = StorySession::new(&m, matched, StoryLimits { max_tokens: 8 }).unwrap();
    assert_eq!(given.record()["routes"], "untracked");
    let r = plain(&m).with_admission(policy).record();
    let want =
        serde_json::json!({"story_read": {"observed": "all", "statistical": 1}, "memory": null});
    assert_eq!(r["admission"], want);
}

#[test]
fn every_part_of_the_story_readers_counts_towards_a_changed_models_id() {
    let m = model();
    let changed = |f: &dyn Fn(&mut Model)| {
        let mut c = m.clone();
        f(&mut c);
        c.derived_from(&m)
    };
    let parts = |m: &Model| m.story_read.as_ref().unwrap().parts().clone();
    let read = |f: &dyn Fn(&mut StoryReadParts)| {
        changed(&|c| {
            let mut p = parts(c);
            f(&mut p);
            c.story_read = Some(StoryRead::new(p).unwrap());
        })
    };
    let made = [
        changed(&|c| c.story_read = None),
        read(&|p| p.values[0] += 1.0),
        read(&|p| p.q[0] += 1.0),
        read(&|p| p.k[0] += 1.0),
        read(&|p| p.distance.as_mut().unwrap().value_maps[0] += 1.0),
        read(&|p| p.distance.as_mut().unwrap().query_bias[0] += 1.0),
        read(&|p| p.distance.as_mut().unwrap().bias[0] += 1.0),
        read(&|p| p.distance = None),
        changed(&|c| c.story = c.story.as_ref().map(|s| s.with_opening(None).unwrap())),
        changed(&|c| {
            let s = c.story.as_ref().unwrap();
            let p = StoryParams {
                trigger: s.params.trigger + 1.0,
                ..s.params
            };
            c.story = Some(s.with_params(p).unwrap());
        }),
    ];
    let mut ids: Vec<&String> = made.iter().map(|c| &c.id).chain([&m.id]).collect();
    ids.sort();
    ids.dedup();
    assert_eq!(ids.len(), made.len() + 1);
    assert_eq!(read(&|_| ()).id, m.id);
}

/// On the graph path what a story keeps beside its graph is an index of it: after every push (and a reset, and
/// a refused token) the counts, the admitted memory, the sentence terms and the story read's candidates rebuilt
/// from the Token and Sentence nodes equal the session's ([`StorySession::check_indexes`]).
#[test]
fn a_storys_counts_and_memory_are_indexes_of_its_graph() {
    let m = model();
    let story = story(&m);
    let mut policies: Vec<Option<StoryAdmission>> = policies().into_iter().map(Some).collect();
    policies.push(None);
    for policy in policies {
        let s = StorySession::on_path(
            &m,
            Policy::Threshold,
            LIMITS,
            ReadPath::Graph { max_tokens: 400 },
        );
        let mut s = match &policy {
            Some(p) => s.unwrap().with_admission(p.clone()),
            None => s.unwrap(),
        };
        s.check_indexes().unwrap();
        for _ in 0..2 {
            for (toks, mode) in &story {
                for &t in toks {
                    s.push_unscored_from(t, *mode).unwrap();
                    s.check_indexes()
                        .unwrap_or_else(|e| panic!("{policy:?}: {e}"));
                }
            }
            assert!(s.push_unscored_from(m.end() + 1, Mode::Observed).is_err());
            s.check_indexes().unwrap();
            s.reset().unwrap();
            s.check_indexes().unwrap();
        }
    }
}
