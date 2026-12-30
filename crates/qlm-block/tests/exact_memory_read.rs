//! An exact memory over the live document: what it is mixed with, which Tokens it read, and an acquired read above it.
use qlm_block::{
    exact::{ExactConfig, ExactMemory},
    mix::ExactMix,
    saved::{
        self,
        provenance::{Record, BASE},
        EntryPoint, Made, Maker,
    },
    sections::{CompositionStage, Mixture, Sections},
    *,
};
use serde_json::json;
use std::sync::Arc;

mod common;

fn vocab(m: &Model) -> Vec<String> {
    (0..m.v).map(|i| format!("w{i}")).collect()
}

/// An exact memory over the model's outcomes, mixed log-linearly with the base model. Its history starts at END.
fn exact_sections(m: &Model) -> Sections {
    let v1 = m.v1();
    let toks: Vec<u32> = (0..600u32).map(|i| (i * 7 + i / 3) % v1 as u32).collect();
    let config = ExactConfig {
        order: 3,
        discount: 0.75,
        floor: 0.01,
    };
    Sections {
        exact: Some(Arc::new(ExactMemory::build(&toks, v1, config).unwrap())),
        mixture: Some(Mixture {
            exact: Some(ExactMix::LogLinear {
                k_base: 0.65,
                w: 0.35,
                floor: 1e-30,
            }),
            mask_terms: vec![],
        }),
        composition: vec![CompositionStage::ExactMemory],
        exact_prefix: vec![m.v as u32],
        ..Default::default()
    }
}

/// Probe the fit objective on the exact rows offered by the live graph.
/// No optimiser, private history or second implementation of the readout.
#[test]
fn graph_readout_loss_agrees_with_the_live_base_across_sentence_boundaries() {
    let m = common::with_fresh_readout(false, 17);
    let c = Composition::from_sections(exact_sections(&m), &vocab(&m)).unwrap();
    let docs = [vec![1, 1, m.end(), 1, 2, m.end()], vec![1, 2, m.end()]];
    for doc in docs {
        let mut live = c.session(&m, Policy::Threshold, doc.len()).unwrap();
        let mut observed = Vec::new();
        for t in doc {
            let base = live.base();
            let x = base.readout_input();
            let (loss, _) = readout::linear::nll_grad(&x, &[t], m.width(), &m.readout.w, m.v1());
            assert!((loss + base.next_log_probs()[t]).abs() < 1e-12);
            let (lp, report) = live.next_with_evidence().unwrap();
            assert_eq!(report.tokens, observed);
            assert!(report.uncovered_steps.is_empty());
            assert!(report.covered.iter().any(|f| f.name() == "exact"));
            for read in &report.reads {
                read.check().unwrap();
            }
            // the memory's evidence names the Tokens it read
            let exact = (report.decisions.iter()).find(|r| r.family.name() == "exact");
            let named: Vec<_> = (exact.unwrap().terms["nodes"].as_array().unwrap().iter())
                .map(|n| n.as_u64().unwrap() as usize)
                .collect();
            assert!(observed
                .iter()
                .map(|o| o.0)
                .collect::<Vec<_>>()
                .ends_with(&named));
            assert_eq!(named.is_empty(), observed.is_empty());
            assert_eq!(lp[t].to_bits(), live.push(t as u32).unwrap().to_bits());
            let graph = live.document().graph();
            let node = *graph.token_nodes().last().unwrap();
            assert_eq!(graph.token(node), Some(t as i64));
            observed.push((node, t as u32));
        }
    }
}

/// The evidence names the Tokens the memory read. Editing one of them changes that read; editing another does not.
#[test]
fn only_an_edit_of_a_named_token_changes_the_exact_memorys_read() {
    use qlm_block::compose::edit_request::GraphEditRequest;
    let m = common::with_fresh_readout(false, 19);
    let c = Composition::from_sections(exact_sections(&m), &vocab(&m)).unwrap();
    let end = m.end() as u32;
    let mut live = c.session(&m, Policy::Threshold, 8).unwrap();
    // the evidence's nodes as Token positions: a node id is valid only in its epoch (a word edit can move the ids
    // of later Tokens), so each is read in the graph of the report's epoch, and must be a Token there
    let exact = |live: &mut ComposedSession<&Model>| {
        let (_, report) = live.next_with_evidence().unwrap();
        assert_eq!(report.epoch, live.epoch().0 as usize, "the report's epoch");
        let mut found = (report.decisions.into_iter()).filter(|r| r.family.name() == "exact");
        let terms = found.next().unwrap().terms;
        assert!(found.next().is_none());
        let tokens = live.document().graph().token_nodes().to_vec();
        let at = |n: &serde_json::Value| {
            let n = n.as_u64().unwrap() as usize;
            (tokens.iter().position(|&t| t == n)).expect("the memory names a Token")
        };
        (
            json!(terms["nodes"]
                .as_array()
                .unwrap()
                .iter()
                .map(at)
                .collect::<Vec<_>>()),
            terms["context"].clone(),
            terms["memory"].clone(),
        )
    };
    // the two words the memory counted before END, with different words after it
    let (seen, other) = (32, 33);
    // a new document: no Token yet, so the context is the prefix
    let (nodes, context, _) = exact(&mut live);
    assert_eq!((nodes, context), (json!([]), json!([end])));
    for t in [1, 1, seen, end] {
        live.push(t).unwrap();
    }
    // the Tokens' ids, taken in epoch 0
    let at = live.document().graph().token_nodes().to_vec();
    let taken = live.epoch();
    // the context crosses the end of the sentence
    let before = exact(&mut live);
    assert_eq!(before.0, json!([2, 3]));
    assert_eq!(before.1, json!([seen, end]));
    let set = |node, token| GraphEditRequest::TokenSet { node, token };
    live.apply_graph_edit(set(at[0], 2)).unwrap();
    assert_eq!(exact(&mut live), before, "a Token the memory did not read");
    // an id is read in the epoch it was taken in, which carries it to the same Token
    live.apply_graph_edit(set(at[2], other).at(taken)).unwrap();
    let after = exact(&mut live);
    assert_eq!(after.0, before.0, "the same occurrences");
    assert_eq!(after.1, json!([other, end]));
    assert_ne!(after.2, before.2);
    live.apply_graph_edit(set(at[2], seen).at(taken)).unwrap();
    assert_eq!(exact(&mut live), before, "undone");
}

#[test]
fn acquired_read_composes_with_live_exact_mix_and_reloads() {
    use qlm_block::fit::occurrence::{fit_on, Limits};
    let m = common::with_fresh_readout(false, 15);
    let mut words = vocab(&m);
    words.splice(0..4, ["amber", "blue", "green", "."].map(String::from));
    let upstream = exact_sections(&m);
    let limits = Limits {
        documents: 2,
        tokens: 12,
        paths: 256,
        trials: 100000,
        rules: 8,
        positions: 24,
        symbols: 40,
    };
    let doc = "amber blue amber blue. amber blue amber blue amber blue";
    let fit = fit_on(&m, &words, &upstream, doc, limits, &|| false, &mut |_| true).unwrap();
    assert!(!fit.read.policy.rules.is_empty());
    let mut joint = upstream.clone();
    joint.occurrences = Some(fit.read.clone().into());
    joint.composition.push(CompositionStage::Occurrences);
    let mut reversed = joint.clone();
    reversed.composition.reverse();
    assert!(reversed.check().is_err());
    let nobody = Record::of(&json!({"writer": "a test", "sources": []})).unwrap();
    let parts = saved::parts(&joint).into_iter().chain([BASE]);
    let made = Made {
        model: m.clone(),
        sections: joint.clone(),
        words: words.clone(),
        records: parts.map(|p| (p.to_string(), nobody.clone())).collect(),
        population: [0; 32],
        label: None,
        earlier: vec![],
    };
    let dir = std::env::temp_dir().join(format!("qlm-exact-acquired-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let by = Maker {
        by: EntryPoint::AcquireCommand,
        engine: [0; 32],
        created: "2026-12-30T00:00:00Z",
    };
    let at = made.save(&dir.join("joint"), by).unwrap();
    let opened = saved::open(&dir.join("joint"), at).unwrap();
    std::fs::remove_dir_all(dir).unwrap();
    let (back, loaded) = (opened.model, opened.sections);
    let layer = TextLayer::for_sections(words.clone(), &loaded).unwrap();
    let ids = layer.encode_document(doc).unwrap();
    assert_eq!(ids.len(), limits.tokens + 1);
    assert_eq!(ids.iter().filter(|&&y| y == layer.end()).count(), 2);
    let allowance = loaded.occurrences.as_ref().unwrap().allowance();
    let score = |parts: Sections| {
        let c = Composition::from_sections(parts, &words).unwrap();
        let mut s = c
            .session(&back, Policy::Threshold, limits.tokens)
            .unwrap()
            .with_allowance(allowance);
        let mut loss = 0.;
        let mut rows = Vec::new();
        for (i, &y) in ids.iter().enumerate() {
            let row = s.next_log_probs().unwrap();
            loss -= row[y as usize] / std::f64::consts::LN_2;
            rows.push(row);
            if i + 1 < ids.len() {
                s.push_unscored_from(y, qlm_block::state::Mode::Observed)
                    .unwrap();
            }
        }
        assert!(s.replay_difference().unwrap().is_none());
        (loss, rows)
    };
    // Only the learned successor is redirected. The exact context and the
    // base model stay fixed. Replay must recover each intermediate state.
    use qlm_block::compose::edit_request::GraphEditRequest as Edit;
    use qlm_block::occurrence::Change;
    let c = Composition::from_sections(loaded.clone(), &words).unwrap();
    let mut session = c
        .session(&back, Policy::Threshold, limits.tokens)
        .unwrap()
        .with_allowance(allowance);
    for t in layer.encode("amber blue green amber").unwrap() {
        session
            .push_unscored_from(t, qlm_block::state::Mode::Observed)
            .unwrap();
    }
    let order = session.document().graph().token_sequence().unwrap();
    let change = |old, new| Edit::OccurrenceLinks {
        distance: 1,
        changes: vec![Change {
            source: order[0],
            old: Some(old),
            new: Some(new),
        }],
    };
    let original = session.next_log_probs().unwrap();
    session
        .apply_graph_edit(Edit::ControlEdge {
            from: order[3],
            to: order[0],
        })
        .unwrap();
    assert_eq!(original, session.next_log_probs().unwrap());
    session
        .apply_graph_edit(change(order[1], order[2]))
        .unwrap();
    let redirected = session.next_log_probs().unwrap();
    assert!(redirected[1] < original[1] && redirected[2] > original[2]);
    assert!(session.replay_difference().unwrap().is_none());
    session
        .apply_graph_edit(change(order[2], order[1]))
        .unwrap();
    assert_eq!(
        original.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        session
            .next_log_probs()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );
    assert!(session.replay_difference().unwrap().is_none());
    let (loss, rows) = score(loaded);
    assert_eq!(loss.to_bits(), fit.winner.loss.to_bits());
    assert_eq!(rows, score(joint.clone()).1);
    let only_exact = score(upstream).1;
    joint.exact = None;
    joint.mixture = None;
    joint.exact_prefix.clear();
    joint.composition.remove(0);
    let only_occurrences = score(joint).1;
    assert!(rows
        .iter()
        .enumerate()
        .any(|(i, row)| row != &only_exact[i] && row != &only_occurrences[i]));
}
