//! The gated copy read ([`qlm_block::copy_read`]) as a distribution step at the end of a composed session's
//! order: what it reads and keeps is on the document's graph, and nothing else.
//! - the session's distribution equals the read's arithmetic applied to what the graph holds (Token words,
//!   origins and address rows, the newest Token's running evidences) and the two distributions of the position;
//! - every accepted word is settled exactly once: one running row per Token; a gate row and one edge to the word
//!   read when the gate opened, neither when it did not;
//! - reading a position twice changes nothing; no region stays open; a refused push changes nothing;
//! - inside a spelled word the step is silent and writes nothing; the word is settled once, when it ends, as the
//!   unknown word, with the read made at its start;
//! - the step round-trips through a checkpoint with its content id.

#[path = "flat_copy.rs"]
mod flat_copy;
#[path = "replay_reads.rs"]
mod replay_reads;
use super::*;
use qlm_block::copy_read::{self, CopyParams, CopyRead};
use qlm_block::cycle::Operator;
use qlm_block::state::Mode;

/// Model data over `m`, from a fixed arithmetic sequence; the gate's bias is `bias`.
fn params(m: &Model, bias: f64) -> CopyParams {
    let (state, k, a) = (m.width(), 3, 2);
    let mut x = 7u64;
    let mut r = |n: usize| -> Vec<f64> {
        (0..n)
            .map(|_| {
                x = x
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((x >> 33) % 2001) as f64 / 1000.0 - 1.0
            })
            .collect()
    };
    CopyParams {
        words: m.v1(),
        unknown: UNK,
        sources: vec![Mode::Observed],
        state,
        mean: r(state),
        projection: r(state * k),
        k,
        address: r(2 * k * a),
        a,
        feature_mean: r(6),
        feature_scale: vec![1.5; 6],
        gate: [vec![bias], r(6).iter().map(|w| w / 8.0).collect()].concat(),
        logit_clip: 30.0,
        threshold: 0.5,
        rates: vec![0.5, 0.9],
        delta_clip: 10.0,
        copy_floor: 1e-4,
        entropy_floor: -700.0,
        tiny: 1e-300,
        max_words: 200,
        state_row: "block.x".into(),
        evidence_row: "prediction/below".into(),
        label: "copy".into(),
        fitted_under: qlm_block::copy_read::COPY_READ_SEMANTICS.into(),
    }
}

/// The name of the distribution below the open vocabulary: what the stack's last stage makes.
fn below(m: &Arc<Model>) -> String {
    match config(m).stages.last() {
        Some(s) => Composition::stage_output(s.kind()),
        None => qlm_block::compose::STEPS_BASE.to_string(),
    }
}

fn composition(m: &Arc<Model>, p: CopyParams) -> Composition {
    let d = ComposeData {
        order: qlm_block::compose::order_of(
            config(m).stages.len(),
            [(
                None,
                PlacedStep {
                    rows: true,
                    // the distribution below the open vocabulary: every stage of the stack applied
                    reads: vec![(below(m), "prediction/below".into())],
                    name: "copy".into(),
                    from: "prediction/complete".into(),
                    to: "prediction/copy".into(),
                    op: StepOperator::CopyRead(Arc::new(CopyRead::new(Arc::new(p)).unwrap())),
                },
            )],
        )
        .unwrap(),
        ..data(m)
    };
    Composition::new(config(m), d, m.v1()).unwrap()
}

fn session(c: &Composition, m: &Arc<Model>) -> ComposedSession<Arc<Model>> {
    c.session_with(m.clone(), Policy::Threshold, 200, Some(Box::new(Flat)))
        .unwrap()
}

/// What the graph holds for the read: the history, the address rows, the newest Token's running evidences.
fn held(
    s: &ComposedSession<Arc<Model>>,
) -> (qlm_block::evidence_read::History, Vec<Vec<f64>>, Vec<f64>) {
    let g = s.document().graph();
    let row = |n, name: &str| (g.types.get(name)).and_then(|t| g.dense(n, t).map(<[f64]>::to_vec));
    let nodes = g.token_nodes();
    let q = (nodes.iter())
        .map(|&n| row(n, "copy.address").unwrap_or_default())
        .collect();
    let running = (nodes.last())
        .and_then(|&n| row(n, "copy.running"))
        .unwrap_or(vec![0.0; 2]);
    let h = qlm_block::evidence_read::history(&g, u32::MAX).unwrap();
    (h, q, running)
}

/// Each Token's lexical form, as the session's read tells words apart.
fn forms(s: &ComposedSession<Arc<Model>>) -> Vec<Option<qlm_block::state::NodeId>> {
    let g = s.document().graph();
    (g.token_nodes().iter())
        .map(|&n| qlm_block::lexical::form_of(&g, n).ok())
        .collect()
}

/// The words pushed (a repeating pattern, the unknown word among them) and their origins.
fn pushes(m: &Model) -> Vec<(u32, Mode)> {
    let end = m.end() as u32;
    let w = [
        20, 5, 7, UNK, 20, 5, 7, 9, end, 20, 5, 7, 20, 5, 22, 20, 5, 7,
    ];
    (w.iter().enumerate())
        .map(|(i, &t)| {
            (
                t,
                if i < 12 {
                    Mode::Observed
                } else {
                    Mode::Statistical
                },
            )
        })
        .collect()
}

#[test]
fn the_copy_read_at_the_end_reads_and_settles_on_the_graph() {
    let m = model();
    let plain_c = Composition::new(config(&m), data(&m), m.v1()).unwrap();
    for (bias, opens) in [(6.0, true), (-6.0, false)] {
        let p = params(&m, bias);
        let (mut s, mut plain) = (
            session(&composition(&m, p.clone()), &m),
            session(&plain_c, &m),
        );
        let (mut acted, mut read_any) = (0, 0);
        for (i, (t, origin)) in pushes(&m).into_iter().enumerate() {
            let lp = s.next_log_probs().unwrap();
            let (nodes, values) = {
                let g = s.document().graph();
                assert_eq!(g.open_regions(), 0);
                (g.len(), g.dense_values())
            };
            // a second read of the position: the same bits, and the graph as it was
            assert_eq!(s.next_log_probs().unwrap(), lp);
            {
                let g = s.document().graph();
                assert_eq!(
                    (g.len(), g.dense_values(), g.open_regions()),
                    (nodes, values, 0)
                );
            }
            let (incoming, base) = (
                plain.next_log_probs().unwrap(),
                plain.base_log_probs().unwrap(),
            );
            let (h, q, running) = held(&s);
            let reading = flat_copy::read(&p, &h, &forms(&s), &q, &base, &running).unwrap();
            assert_eq!(
                lp,
                copy_read::mix(&p, reading.as_ref(), &incoming).unwrap(),
                "position {i}"
            );
            let open = reading.as_ref().is_some_and(|r| r.gate > p.threshold);
            assert_eq!(
                lp != incoming,
                open,
                "the step changes the distribution exactly when the gate opens"
            );
            read_any += reading.is_some() as usize;
            acted += open as usize;
            let want = copy_read::settle(&p, reading.as_ref(), t, &base, &running).unwrap();
            s.push_from(t, origin).unwrap();
            plain.push_from(t, origin).unwrap();
            // settled once, on the new Token; a gate row and one edge exactly when the gate opened
            let g = s.document().graph();
            let nodes = g.token_nodes();
            let ty = |name: &str| g.types.get(name);
            let newest = *nodes.last().unwrap();
            assert_eq!(nodes.len(), i + 1);
            assert_eq!(
                g.dense(newest, ty("copy.running").unwrap()).unwrap(),
                &want[..]
            );
            let carrying = |name: &str| ty(name).map_or(0, |t| g.dense_nodes(t).len());
            assert_eq!(carrying("copy.running"), i + 1);
            assert_eq!(carrying("copy.gate"), acted);
            let edges = ty("copy.read").map_or(Vec::new(), |r| g.edges(newest, r));
            match (open, reading) {
                (true, Some(r)) => {
                    let (place, weight) = r.best();
                    assert_eq!(edges.len(), 1);
                    assert_eq!((edges[0].dst, edges[0].weight), (nodes[place + 1], weight));
                    let gate = g.dense(newest, ty("copy.gate").unwrap()).unwrap();
                    assert_eq!(gate, &[r.gate]);
                }
                _ => assert!(edges.is_empty()),
            }
            assert_eq!(g.open_regions(), 0);
        }
        assert!(read_any > 4, "the history offers places to copy from");
        assert_eq!(acted > 0, opens);
    }
}

#[test]
fn a_refused_push_leaves_the_graph_and_the_prediction_as_they_were() {
    let m = model();
    let mut s = session(&composition(&m, params(&m, 6.0)), &m);
    for (t, origin) in pushes(&m).into_iter().take(8) {
        s.push_from(t, origin).unwrap();
    }
    let lp = s.next_log_probs().unwrap();
    let before = {
        let g = s.document().graph();
        (g.len(), g.dense_values(), g.token_nodes().len())
    };
    // a word without its origin, and an id outside the vocabulary
    assert!(s.push_unscored(5).is_err());
    assert!(s.push_from(s.n_vocab() as u32 + 7, Mode::Observed).is_err());
    let g = s.document().graph();
    assert_eq!((g.len(), g.dense_values(), g.token_nodes().len()), before);
    assert_eq!(g.open_regions(), 0);
    drop(g);
    assert_eq!(s.next_log_probs().unwrap(), lp);
}

#[test]
fn a_copy_step_round_trips_through_a_checkpoint() {
    use qlm_block::sections::{StepPlace, StepRead};
    let m = model();
    let p = params(&m, 6.0);
    let c = composition(&m, p.clone());
    let (_t, path) = write(&c, &m, "copy-step");
    let ck = Checkpoint::open(&path).unwrap();
    let s = Sections::from_checkpoint(&ck).unwrap();
    assert_eq!(s.steps[0].after, StepPlace::End);
    assert_eq!(
        s.steps[0].reads,
        vec![(StepPlace::Stage(St::Slots), "prediction/below".to_string())]
    );
    assert_eq!(
        s.steps[0].read,
        StepRead::Copy(std::sync::Arc::new(p.clone()))
    );
    assert_eq!(s, c.to_sections(&vocab(&m), "sentences/1").unwrap());
    // a kept distribution must be one below the open vocabulary
    let mut bad = s.clone();
    bad.steps[0].reads[0].0 = StepPlace::End;
    assert!(bad.check().is_err());
    let r = Composition::from_sections(s, &ck.vocab).unwrap();
    let back = qlm_block::compose::steps_of(&r.data().order)
        .next()
        .unwrap();
    let StepOperator::CopyRead(back) = &back.op else {
        panic!("a copy read came back as another operator")
    };
    assert_eq!(
        back.content(),
        CopyRead::new(Arc::new(p)).unwrap().content()
    );
    let (mut a, mut b) = (session(&c, &m), session(&r, &m));
    for (t, origin) in pushes(&m) {
        assert_eq!(a.next_log_probs().unwrap(), b.next_log_probs().unwrap());
        a.push_from(t, origin).unwrap();
        b.push_from(t, origin).unwrap();
    }
}

#[test]
fn a_spelled_word_is_silent_inside_and_settled_once_at_its_end() {
    let m = model();
    let p = params(&m, 6.0);
    let c = composition(&m, p.clone());
    let plain_c = Composition::new(config(&m), data(&m), m.v1()).unwrap();
    let (mut s, mut plain) = (session(&c, &m), session(&plain_c, &m));
    for (t, origin) in pushes(&m).into_iter().take(12) {
        s.push_from(t, origin).unwrap();
        plain.push_from(t, origin).unwrap();
    }
    // the read at the word's start, from what the graph holds
    let below = s.position_row("prediction/below").unwrap().unwrap();
    assert_eq!(below, plain.base_log_probs().unwrap());
    assert_eq!(s.position_row("no such row").unwrap(), None);
    s.next_log_probs().unwrap();
    let (h, q, running) = held(&s);
    let reading = flat_copy::read(&p, &h, &forms(&s), &q, &below, &running).unwrap();
    assert!(reading.as_ref().is_some_and(|r| r.gate > p.threshold));
    let want = copy_read::settle(&p, reading.as_ref(), UNK, &below, &running).unwrap();
    let counts = |s: &ComposedSession<Arc<Model>>| {
        let g = s.document().graph();
        let n = |name: &str| g.types.get(name).map_or(0, |t| g.dense_nodes(t).len());
        (
            g.token_nodes().len(),
            n("copy.running"),
            n("copy.gate"),
            g.len(),
        )
    };
    let before = counts(&s);
    // a generated spelled word: inside it the step is silent and nothing of the copy's is written
    let v = s.spell().unwrap().vocab().clone();
    let ch = |x: char| v.first_char_id() + v.symbol(x).unwrap() as u32;
    for (i, t) in [v.spell_id(), ch('1'), ch('2')].into_iter().enumerate() {
        s.push_from(t, Mode::Statistical).unwrap();
        plain.push_from(t, Mode::Statistical).unwrap();
        assert!(s.spelling());
        assert_eq!(s.next_log_probs().unwrap(), plain.next_log_probs().unwrap());
        // the graph grows only by the word being spelled: its Goal and one node per symbol, in its region
        let now = counts(&s);
        assert_eq!((now.0, now.1, now.2), (before.0, before.1, before.2));
        assert_eq!(now.3, before.3 + 1 + i);
    }
    s.push_from(v.eow_id(), Mode::Statistical).unwrap();
    plain.push_from(v.eow_id(), Mode::Statistical).unwrap();
    assert!(!s.spelling());
    // settled once, as the unknown word, with the read made at the word's start; the gate had opened
    let after = counts(&s);
    assert_eq!(
        (after.0, after.1, after.2),
        (before.0 + 1, before.1 + 1, before.2 + 1)
    );
    let g = s.document().graph();
    let newest = *g.token_nodes().last().unwrap();
    let running_t = g.types.get("copy.running").unwrap();
    assert_eq!(g.dense(newest, running_t).unwrap(), &want[..]);
    assert_eq!(g.edges(newest, g.types.get("copy.read").unwrap()).len(), 1);
    drop(g);
    // the generated word is never a place to copy from: the next read still agrees with the graph
    let lp = s.next_log_probs().unwrap();
    let (h, q, running) = held(&s);
    let below = s.position_row("prediction/below").unwrap().unwrap();
    let reading = flat_copy::read(&p, &h, &forms(&s), &q, &below, &running).unwrap();
    let incoming = plain.next_log_probs().unwrap();
    assert_eq!(lp, copy_read::mix(&p, reading.as_ref(), &incoming).unwrap());
    let last = h.uses.len() - 1;
    assert!(reading.is_none_or(|r| r.places.iter().all(|&j| j + 1 != last)));
}

/// A spelled word pushed with no read in between (a prompt) on a composition that carries the copy read: the
/// copy read's rows are written on the newest Token when the word ends, after the word's own region has gone.
/// The document is then exactly the one a session that read at every id holds.
#[test]
fn a_spelled_word_pushed_without_reads_settles_the_copy_read() {
    let m = model();
    let c = composition(&m, params(&m, 6.0));
    let (mut read, mut pushed) = (session(&c, &m), session(&c, &m));
    let v = read.spell().unwrap().vocab().clone();
    let ch = |x: char| v.first_char_id() + v.symbol(x).unwrap() as u32;
    let mut ids: Vec<(u32, Mode)> = pushes(&m).into_iter().take(12).collect();
    for word in [['1', '2'], ['2', '1'], ['1', '2']] {
        ids.push((v.spell_id(), Mode::Observed));
        ids.extend(word.map(|x| (ch(x), Mode::Observed)));
        ids.push((v.eow_id(), Mode::Observed));
        ids.extend(pushes(&m).into_iter().skip(3).take(2));
    }
    for &(t, origin) in &ids {
        read.next_log_probs().unwrap();
        read.push_from(t, origin).unwrap();
        pushed.push_unscored_from(t, origin).unwrap();
    }
    assert_eq!(pushed.remembered().unwrap(), read.remembered().unwrap());
    assert_eq!(
        pushed
            .remembered()
            .unwrap()
            .iter()
            .map(|r| r.1)
            .sum::<usize>(),
        3
    );
    let rows = |s: &ComposedSession<Arc<Model>>| {
        let g = s.document().graph();
        let t = g.types.get("copy.running").unwrap();
        (g.token_nodes().iter())
            .map(|&n| {
                g.dense(n, t)
                    .map(|r| r.iter().map(|x| x.to_bits()).collect::<Vec<_>>())
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(rows(&pushed), rows(&read));
    let bits = |x: Vec<f64>| x.iter().map(|y| y.to_bits()).collect::<Vec<_>>();
    assert_eq!(
        bits(pushed.next_log_probs().unwrap()),
        bits(read.next_log_probs().unwrap())
    );
}

/// The step allowance is the caller's: the standard one by default, reported by the session. A smaller one refuses
/// the copy step before it writes (the step's declared bound grows with the document); a larger one gives every
/// distribution bit for bit as the standard one does. So the allowance moves only the refusal threshold.
#[test]
fn the_step_allowance_moves_only_the_refusal_threshold() {
    use qlm_block::compose::StepAllowance;
    let m = model();
    let c = composition(&m, params(&m, 6.0));
    let run = |a: Option<StepAllowance>| -> Result<Vec<Vec<u64>>, String> {
        let s = session(&c, &m);
        assert_eq!(s.allowance(), StepAllowance::STANDARD);
        let mut s = match a {
            Some(a) => s.with_allowance(a),
            None => s,
        };
        let mut out = Vec::new();
        for (t, origin) in pushes(&m) {
            out.push(s.next_log_probs()?.iter().map(|x| x.to_bits()).collect());
            s.push_from(t, origin)?;
        }
        Ok(out)
    };
    let standard = run(None).unwrap();
    let larger = StepAllowance {
        held_per_token: 1000,
        held_per_row_value: 100,
        held_per_width: 100,
        nodes_per_token: 30,
        nodes_per_token_in_word: 20,
    };
    assert_eq!(run(Some(larger)).unwrap(), standard);
    let none = StepAllowance {
        held_per_token: 0,
        held_per_row_value: 0,
        held_per_width: 0,
        ..StepAllowance::STANDARD
    };
    let e = run(Some(none)).unwrap_err();
    assert!(
        e.contains("would read") && e.contains("the session allows"),
        "{e}"
    );
}

/// A Token edit in a composition with a copy read gives what a session given the edited text from the start gives:
/// the copy read's projection, address, running and gate rows on the Tokens are computed again from the edited word
/// by the reconstruction, so the next distribution and the whole graph (but the edit's own mark) are a fresh
/// session's, bit for bit. The shape of POST's story 73103, the one story S1 left different.
#[test]
fn a_token_edit_under_the_copy_read_equals_a_fresh_session() {
    use qlm_block::compose::edit_request::GraphEditRequest;
    use qlm_block::compose::graph_edit::NODE_MARK;
    let m = model();
    let c = composition(&m, params(&m, 0.0));
    let run = |words: &[(u32, Mode)]| {
        let mut s = session(&c, &m);
        for &(t, mode) in words {
            s.next_log_probs().unwrap();
            s.push_unscored_from(t, mode).unwrap();
        }
        s
    };
    let words = pushes(&m);
    let mut edited = run(&words);
    // word 6 is no read's operand
    let (at, new) = (6, 22);
    let node = edited.document().graph().token_nodes()[at];
    assert_ne!(words[at].0, new);
    edited
        .apply_graph_edit(GraphEditRequest::TokenSet { node, token: new })
        .unwrap();
    let mut fresh_words = words.clone();
    fresh_words[at].0 = new;
    let mut fresh = run(&fresh_words);
    let bits = |s: &mut ComposedSession<Arc<Model>>| -> Vec<u64> {
        (s.next_log_probs().unwrap().iter())
            .map(|x| x.to_bits())
            .collect()
    };
    let (eg, fg) = (edited.document().graph(), fresh.document().graph());
    assert_eq!(eg.first_difference(&fg, &|n| n == NODE_MARK), None);
    drop((eg, fg));
    assert_eq!(bits(&mut edited), bits(&mut fresh));
}

mod reconstruction {
    //! S1b's properties on the copy-read composition (which also commits numeric Results): a session is its own
    //! reconstruction; a refused reconstruction changes nothing (faults injected at the first, a middle and the last
    //! transition, and at adoption); the log keeps the original push and the edit; an authoritative node's id held
    //! from before an edit that moves it resolves to the same node, a derived one is refused.
    use super::*;
    use qlm_block::compose::edit_request::{GraphEditError, GraphEditRequest};
    use qlm_block::compose::reconstruct::{LoggedEdit, ReconstructError, Transition};

    type Session = ComposedSession<Arc<Model>>;

    fn run(c: &Composition, m: &Arc<Model>, words: &[(u32, Mode)]) -> Session {
        let mut s = session(c, m);
        for &(t, mode) in words {
            s.next_log_probs().unwrap();
            s.push_unscored_from(t, mode).unwrap();
        }
        s
    }

    /// Everything a refused edit must leave: the whole graph (compared with an untouched twin), the record, the
    /// log's length and the read's held state.
    fn unchanged(s: &Session, twin: &Session) {
        let (g, t) = (s.document().graph(), twin.document().graph());
        assert_eq!(g.first_difference(&t, &|_| false), None);
        drop((g, t));
        assert_eq!(s.record().to_string(), twin.record().to_string());
        assert_eq!(s.transitions().count(), twin.transitions().count());
        assert_eq!(held(s), held(twin));
    }

    /// Every type the session's graph holds (node features, attributes, edge relations, dense rows) is in exactly one
    /// category: authoritative or derived. One in neither is a store with hidden authority (a finding).
    #[test]
    fn every_type_on_the_graph_is_authoritative_or_derived() {
        use qlm_block::compose::reconstruct::category;
        let m = model();
        let c = composition(&m, params(&m, 0.0));
        let mut s = run(&c, &m, &pushes(&m));
        s.next_log_probs().unwrap();
        let declared = s.derived_types();
        let g = s.document().graph();
        let unclassified: Vec<String> = (0..g.types.len())
            .map(|t| g.types.name(t as _).to_string())
            .filter(|n| category(n, &declared).is_none())
            .collect();
        assert_eq!(unclassified, Vec::<String>::new());
    }

    #[test]
    fn a_session_is_its_own_reconstruction() {
        let m = model();
        let c = composition(&m, params(&m, 0.0));
        let mut s = run(&c, &m, &pushes(&m));
        assert_eq!(s.replay_difference(), Ok(None));
        s.next_log_probs().unwrap();
        assert_eq!(s.replay_difference(), Ok(None), "with an open read");
    }

    #[test]
    fn a_failed_reconstruction_changes_nothing() {
        let m = model();
        let c = composition(&m, params(&m, 0.0));
        let words = pushes(&m);
        let twin = run(&c, &m, &words);
        let mut s = run(&c, &m, &words);
        let node = s.document().graph().token_nodes()[6];
        // the pending edit is transition `last`; `last + 1` is after the whole replay, before its result is checked
        let last = s.transitions().count();
        for at in [0, last / 2, last, last + 1] {
            s.inject_reconstruction_fault(Some(at));
            assert_eq!(
                s.apply_graph_edit(GraphEditRequest::TokenSet { node, token: 22 }),
                Err(GraphEditError::Reconstruct(ReconstructError::Injected {
                    at
                })),
                "fault at {at}"
            );
            unchanged(&s, &twin);
        }
        s.inject_reconstruction_fault(None);
        s.apply_graph_edit(GraphEditRequest::TokenSet { node, token: 22 })
            .unwrap();
    }

    #[test]
    fn the_log_keeps_the_original_push_and_the_edit() {
        let m = model();
        let c = composition(&m, params(&m, 0.0));
        let words = pushes(&m);
        let mut s = run(&c, &m, &words);
        let node = s.document().graph().token_nodes()[6];
        s.apply_graph_edit(GraphEditRequest::TokenSet { node, token: 22 })
            .unwrap();
        let pushes: Vec<_> = (s.transitions())
            .filter_map(|t| match t {
                Transition::Push { id, token, .. } => Some((*id, *token)),
                _ => None,
            })
            .collect();
        assert_eq!(
            pushes[6],
            (words[6].0, Some(6)),
            "the push as committed: the original word"
        );
        match s.transitions().last() {
            Some(Transition::Intervention {
                edit: LoggedEdit::TokenSet { token, old, word },
                ..
            }) => assert_eq!((*token, *old, *word), (6, words[6].0, 22)),
            other => panic!("not the edit: {other:?}"),
        }
        assert_eq!(s.document().graph().token(node), Some(22));
        assert_eq!(
            s.replay_difference(),
            Ok(None),
            "the edited session is its own reconstruction"
        );
    }

    /// Word 7's edit takes one derived node fewer before the Result committed at Token 9, so every node from there
    /// moves down one id (Token 11: 1635 to 1634). Ids are read in the epoch they were taken in: a Token's id of an
    /// earlier epoch resolves to the same Token through every reconstruction since; an id taken now needs no epoch
    /// (a fresh id that collides with an earlier epoch's id is accepted); an expired Result's (derived) id of an
    /// earlier epoch is refused; an epoch not reached is refused.
    #[test]
    fn ids_resolve_in_the_epoch_they_were_taken_in() {
        use qlm_block::compose::reconstruct::Epoch;
        use qlm_block::state::NodeKind;
        let m = model();
        let c = composition(&m, params(&m, 0.0));
        // the stories' words, closed by END, then a word: Tokens after the moved Result are in a completed sentence
        let mut words = pushes(&m);
        words.extend([(m.end() as u32, Mode::Statistical), (20, Mode::Statistical)]);
        let mut s = run(&c, &m, &words);
        let word = |s: &Session, i: usize| {
            let g = s.document().graph();
            g.token(g.token_nodes()[i])
        };
        let (eleventh, seventh_word, eleventh_word) =
            (11, word(&s, 7).unwrap(), word(&s, 11).unwrap());
        assert_eq!(s.epoch(), Epoch(0));
        let (held_token, held_derived) = {
            let g = s.document().graph();
            let tokens = g.token_nodes().to_vec();
            let derived = (tokens[9]..g.len())
                .find(|&n| {
                    g.kind(n) == Some(NodeKind::Result)
                        && !qlm_block::compose::reconstruct::is_committed(&g, n)
                })
                .unwrap();
            (tokens[eleventh], derived)
        };
        let token_at = |s: &Session, i: usize| s.document().graph().token_nodes()[i];
        // epoch 1: the ids from Token 9 on move down one
        s.apply_graph_edit(GraphEditRequest::TokenSet {
            node: token_at(&s, 7),
            token: 22,
        })
        .unwrap();
        assert_eq!(s.epoch(), Epoch(1));
        let taken_in_1 = token_at(&s, eleventh);
        assert_ne!(taken_in_1, held_token, "the edit moved the Token's id");
        // an epoch-0 id resolves to the same Token (epoch 2)
        s.apply_graph_edit(
            GraphEditRequest::TokenSet {
                node: held_token,
                token: 22,
            }
            .at(Epoch(0)),
        )
        .unwrap();
        assert_eq!(
            word(&s, eleventh),
            Some(22),
            "the epoch-0 id edited the same Token"
        );
        // epoch 3: word 7 restored (its id taken now), the ids move back up
        let now = s.epoch();
        s.apply_graph_edit(
            GraphEditRequest::TokenSet {
                node: token_at(&s, 7),
                token: seventh_word as u32,
            }
            .at(now),
        )
        .unwrap();
        assert_eq!(s.epoch(), Epoch(3));
        assert_eq!(token_at(&s, eleventh), held_token, "the ids moved back");
        // the id taken in epoch 1 still names Token 11, through two reconstructions since (epoch 4)
        s.apply_graph_edit(
            GraphEditRequest::TokenSet {
                node: taken_in_1,
                token: eleventh_word as u32,
            }
            .at(Epoch(1)),
        )
        .unwrap();
        assert_eq!(word(&s, eleventh), Some(eleventh_word));
        assert_eq!(
            word(&s, eleventh - 1),
            word(&run(&c, &m, &words), eleventh - 1)
        );
        // a derived id of epoch 0 is stale; an epoch not reached is unknown
        let stale = GraphEditRequest::MentionValue {
            mention: held_derived,
            value: "1".parse().unwrap(),
        };
        assert_eq!(
            s.apply_graph_edit(stale.clone().at(Epoch(0))),
            Err(GraphEditError::StaleNodeId {
                node: held_derived,
                epoch: Epoch(0)
            })
        );
        assert_eq!(
            s.apply_graph_edit(stale.at(Epoch(9))),
            Err(GraphEditError::UnknownEpoch { epoch: Epoch(9) })
        );
        // a bare id once the session has adopted a reconstruction is refused (it could name whatever holds that
        // number now); the same id stamped with the current epoch is read as it is
        let fresh = token_at(&s, eleventh);
        let bare = GraphEditRequest::TokenSet {
            node: fresh,
            token: 22,
        };
        assert_eq!(
            s.apply_graph_edit(bare.clone()),
            Err(GraphEditError::UnstampedId {
                node: fresh,
                epoch: Epoch(4)
            })
        );
        s.apply_graph_edit(bare.at(s.epoch())).unwrap();
        assert_eq!(word(&s, eleventh), Some(22));
    }
}

#[test]
fn distinct_unfamiliar_forms_keep_all_occurrences_on_the_live_graph() {
    use qlm_block::spell::{TextLayer, SENTENCES_1};
    let m = model();
    let c = composition(&m, params(&m, 6.0));
    let mut s = session(&c, &m);
    let mut base = vocab(&m);
    base[UNK as usize] = "<unk>".into();
    let text = TextLayer::open(base, s.spell().unwrap().vocab().clone(), SENTENCES_1).unwrap();
    for id in text.encode("123 124 123").unwrap() {
        s.push_from(id, Mode::Observed).unwrap();
    }
    {
        let g = s.document().graph();
        let nodes = g.token_sequence().unwrap();
        assert_eq!(nodes.len(), 3);
        assert_ne!(nodes[0], nodes[2]);
        let spell = s.spell().unwrap();
        let forms: Vec<_> = nodes
            .iter()
            .map(|&n| spell.token_word(&g, n).unwrap().unwrap())
            .collect();
        assert_eq!(forms, ["123", "124", "123"]);
    }
    assert_eq!(s.replay_difference().unwrap(), None);
}

// C3-C6, C8. Only place 1 has an observed successor. The final pair
// repeats its two forms. Changing position 3 cannot affect a match.
#[test]
fn copy_match_depends_on_the_addressed_pair_and_replays() {
    use qlm_block::compose::edit_request::GraphEditRequest as Edit;

    let m = model();
    let mut p = params(&m, 1.);
    p.gate[4] = 1.;
    let c = composition(&m, p.clone());
    let build = |c: &Composition, reverse: Option<&qlm_block::state::Graph>| {
        let mut s = session(c, &m);
        if let Some(source) = reverse {
            // Allocate the very same Forms in reverse before any Token.
            // The ordinary lexical writer then links each use.
            let mut g = s.document().graph_mut();
            for n in source
                .nodes_of(qlm_block::state::NodeKind::Form)
                .into_iter()
                .rev()
            {
                let node = g
                    .add_node(
                        qlm_block::state::NodeKind::Form,
                        source.provenance(n).unwrap().clone(),
                    )
                    .unwrap();
                g.set_model_ref(node, source.model_ref(n).unwrap()).unwrap();
                if let Some(text) = source.surface(n) {
                    g.set_surface(node, text).unwrap();
                }
            }
        }
        for (i, t) in [20, 5, 7, 9, 20, 5].into_iter().enumerate() {
            s.next_log_probs().unwrap();
            s.push_unscored_from(
                t,
                if i < 3 {
                    Mode::Observed
                } else {
                    Mode::Statistical
                },
            )
            .unwrap();
        }
        s
    };
    let mut plain = build(
        &Composition::new(config(&m), data(&m), m.v1()).unwrap(),
        None,
    );
    let input = plain.next_log_probs().unwrap();
    let base = plain.base_log_probs().unwrap();
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let inspect = |s: &mut ComposedSession<Arc<Model>>| {
        let row = bits(&s.next_log_probs().unwrap());
        let (h, q, running) = held(s);
        let read = |f: &[Option<usize>]| {
            flat_copy::read(&p, &h, f, &q, &base, &running)
                .unwrap()
                .unwrap()
        };
        let f = forms(s);
        let r = read(&f);
        let permuted: Vec<_> = f.iter().map(|x| x.map(|n| usize::MAX - n)).collect();
        assert_eq!(read(&permuted), r);

        assert_eq!(row, bits(&copy_read::mix(&p, Some(&r), &input).unwrap()));
        let g = s.document().graph();
        let path = || {
            g.occurrences(qlm_block::lexical::FORM, p.words, p.max_words)
                .unwrap()
        };
        for depth in [2, 8, 2] {
            // Inspection may demand a deeper projection only on a separate
            // graph, leaving the live session and its replay log untouched.
            let mut inspection;
            let run = if depth == 8 {
                inspection = (*g).clone();
                inspection
                    .prepare_runs(
                        qlm_block::lexical::FORM,
                        qlm_block::state::runs::Demand {
                            width: p.words,
                            input_width: p.words,
                            limit: p.max_words,
                            depth,
                        },
                    )
                    .unwrap();
                inspection
                    .occurrences(qlm_block::lexical::FORM, p.words, p.max_words)
                    .unwrap()
                    .runs(depth)
                    .unwrap()
            } else {
                path().runs(depth).unwrap()
            };
            if depth == 2 {
                assert!(run.stored());
                let anchor = run.anchor().unwrap();
                let rel = g.types.get(qlm_block::state::runs::MATCH).unwrap();
                assert_eq!(g.edges(anchor, rel).len(), f.len());
            }
            for &j in &r.places {
                assert_eq!(
                    run.at(j + 1).unwrap().1.forms,
                    flat_copy::matched_forms(&f, j + 1, depth).unwrap()
                );
            }
        }
        (r, row)
    };
    let mut s = build(&c, None);
    let t = s.document().graph().token_sequence().unwrap();
    let link = |i: usize, attached| Edit::FormLink {
        token: t[i],
        attached,
    };
    let before = inspect(&mut s);
    let mut reversed = build(&c, Some(&s.document().graph()));
    assert_ne!(forms(&reversed), forms(&s));
    assert_eq!(inspect(&mut reversed), before);
    // Start the same copy prediction with depth eight already present
    // and unrelated facts in place. Do not reuse a cached prediction.
    let mut cold = build(&c, None);
    {
        let mut g = cold.document().graph_mut();
        let unrelated = g.types.id("test.irrelevant");
        let a = qlm_block::lexical::form_of(&g, t[2]).unwrap();
        let b = qlm_block::lexical::form_of(&g, t[3]).unwrap();
        g.add_edge(t[2], unrelated, a, 1.).unwrap();
        g.add_edge(a, unrelated, b, 1.).unwrap();
        g.set_attr(t[2], unrelated, qlm_alu::Value::int(7)).unwrap();
        g.prepare_runs(
            qlm_block::lexical::FORM,
            qlm_block::state::runs::Demand {
                width: p.words,
                input_width: p.words,
                limit: p.max_words,
                depth: 8,
            },
        )
        .unwrap();
    }
    assert_eq!(inspect(&mut cold), before);
    assert_eq!(before.0.places, [1]);
    assert_eq!(before.0.features[3], before.0.weights[0]);
    assert!(before.0.features[3] > 0.);
    s.apply_graph_edit(link(0, false)).unwrap();
    let after = inspect(&mut s);
    assert_eq!(after.0.features[3], 0.);
    assert_eq!(bits(&after.0.features[..3]), bits(&before.0.features[..3]));
    assert!(after.0.gate < before.0.gate);
    assert_ne!(before.1, after.1);
    assert_eq!(s.replay_difference().unwrap(), None);
    s.apply_graph_edit(link(0, true)).unwrap();
    assert_eq!(inspect(&mut s), before);
    let mut twin = build(&c, None);
    assert_eq!(inspect(&mut twin), before);
    assert_eq!(
        s.document()
            .graph()
            // The intervention marker is log provenance even after undo.
            .first_difference(&twin.document().graph(), &|name| name
                == qlm_block::compose::graph_edit::NODE_MARK),
        None
    );
    assert_eq!(s.replay_difference().unwrap(), None);
    s.apply_graph_edit(link(3, false)).unwrap();
    assert_eq!(inspect(&mut s), before);
    s.apply_graph_edit(Edit::ControlEdge {
        from: t[3],
        to: t[0],
    })
    .unwrap();
    assert_eq!(inspect(&mut s), before);
    assert_eq!(s.replay_difference().unwrap(), None);
}

#[test]
fn authority_copy_evidence_has_exactly_one_declared_source() {
    use qlm_block::sections::StepPlace;
    let m = model();
    let source = composition(&m, params(&m, 6.0));
    let section = source.to_sections(&vocab(&m), "sentences/1").unwrap();
    let mut accepted = vec![];
    for change in [
        "absent",
        "ambiguous",
        "shadow",
        "unused",
        "wrong",
        "feature",
    ] {
        let mut edited = section.clone();
        let step = &mut edited.steps[0];
        match change {
            "absent" => step.reads.clear(),
            "feature" => {
                step.reads.clear();
                let qlm_block::sections::StepRead::Copy(p) = &mut step.read else {
                    unreachable!()
                };
                Arc::make_mut(p).evidence_row = "block.x".into();
            }
            "ambiguous" => step.reads.push((StepPlace::Base, step.reads[0].1.clone())),
            "shadow" => step.reads.push((StepPlace::Base, step.from.clone())),
            "unused" => step.reads.push((StepPlace::Base, "unused".into())),
            _ => step.reads[0].1 = "wrong".into(),
        }
        assert!(
            edited.check().is_err(),
            "{change} should refuse before writing"
        );
        if Composition::from_sections(edited, &vocab(&m)).is_ok() {
            accepted.push(change);
        }
    }
    assert!(accepted.is_empty(), "ignored dependencies {accepted:?}");
}

#[test]
fn authority_repoint_only_the_copy_input_and_replay_the_effect() {
    use qlm_block::sections::StepPlace;
    let m = model();
    let original = composition(&m, params(&m, 6.0));
    let mut section = original.to_sections(&vocab(&m), "sentences/1").unwrap();
    let run = |section: Sections| {
        let c = Composition::from_sections(section, &vocab(&m)).unwrap();
        let mut s = session(&c, &m);
        let mut observations = vec![];
        for (t, origin) in pushes(&m) {
            let source = s.position_row("prediction/below").unwrap().unwrap();
            let lp = s.next_log_probs().unwrap();
            s.push_from(t, origin).unwrap();
            observations.push((source, lp, held(&s).2));
        }
        observations
    };
    let baseline = run(section.clone());
    let old = std::mem::replace(&mut section.steps[0].reads[0].0, StepPlace::Base);
    let edited = run(section.clone());
    let changes = (0..3)
        .map(|i| {
            baseline
                .iter()
                .zip(&edited)
                .filter(|(x, y)| match i {
                    0 => x.0 != y.0,
                    1 => x.1 != y.1,
                    _ => x.2 != y.2,
                })
                .count()
        })
        .collect::<Vec<_>>();
    eprintln!(
        "copy intervention over {} positions (source, prediction, running) {changes:?}",
        baseline.len()
    );
    assert_eq!(changes, [18, 15, 15]);
    assert_eq!(edited, run(section.clone()));
    section.steps[0].reads[0].0 = old;
    assert_eq!(baseline, run(section));
}

#[test]
fn section_import_refuses_cross_step_conflicts_and_shadowed_inputs() {
    use qlm_block::sections::StepPlace;
    let m = model();
    let source = composition(&m, params(&m, 6.0));
    let mut section = source.to_sections(&vocab(&m), "sentences/1").unwrap();
    let mut second = section.steps[0].clone();
    second.name = "second".into();
    second.from = section.steps[0].to.clone();
    second.to = "prediction/second".into();
    section.steps.push(second);
    section.check().unwrap();
    // Both local declarations still exactly satisfy the operator's input.
    let mut conflict = section.clone();
    assert_ne!(conflict.steps[1].reads[0].0, StepPlace::Base);
    conflict.steps[1].reads[0].0 = StepPlace::Base;
    let reason = conflict.check().unwrap_err().to_string();
    assert!(reason.contains("ambiguous distribution input"), "{reason}");
    for output in [false, true] {
        let mut shadow = section.clone();
        let alias = shadow.steps[0].reads[0].1.clone();
        if output {
            shadow.steps[1].to = alias;
        } else {
            shadow.steps[0].from = alias;
        }
        let reason = shadow.check().unwrap_err().to_string();
        assert!(
            reason.contains("retained input shadows chain row"),
            "{reason}"
        );
    }
}

#[test]
fn an_earlier_unit_can_read_the_same_row_retained_for_a_later_unit() {
    use qlm_block::sections::{StepPlace, StepRead};
    let m = model();
    let source = composition(&m, params(&m, 6.0));
    let mut section = source.to_sections(&vocab(&m), "sentences/1").unwrap();
    let mut earlier = section.steps[0].clone();
    earlier.name = "earlier".into();
    earlier.after = earlier.reads[0].0;
    assert_ne!(earlier.after, StepPlace::Base);
    earlier.from = earlier.reads[0].1.clone();
    earlier.to = "prediction/earlier".into();
    earlier.reads = vec![(StepPlace::Base, "prediction/independent".into())];
    let StepRead::Copy(p) = &mut earlier.read else {
        unreachable!()
    };
    Arc::make_mut(p).evidence_row = earlier.reads[0].1.clone();
    section.steps.insert(0, earlier);
    section.check().unwrap();
    section.steps[1].reads[0].0 = StepPlace::Base;
    assert!(section
        .check()
        .unwrap_err()
        .to_string()
        .contains("shadows chain row"));
}
