//! The native composition (qlm_block::compose) over a synthetic model:
//! - contracts: the empty stack is the story session, each stage is its mechanism in order, the
//!   open vocabulary's push mapping and the spelled word handed to the stages, the
//!   configuration's JSON form;
//! - errors and limits.
//!
//! Parity with the references: compose_parity.rs.

use qlm_block::bench_data;
use qlm_block::compose::*;
use qlm_block::spell::SpellParams;
use qlm_block::*;
use std::sync::Arc;

/// One Entity per word, created at its first mention: the identity policy these tests declare (C3, S2a).
const IDENTITY: qlm_block::compose::IdentityPolicy = qlm_block::compose::IdentityPolicy {
    lexical: 1.0,
    introduced: 1.0,
    introduced_beside: 0.0,
    max_candidates: 1,
    max_assignments: 1,
};

const UNK: u32 = 3;

fn model() -> Arc<Model> {
    Arc::new(bench_data::model(bench_data::Sizes::SMALL, false, 21))
}

fn doc(m: &Model, seed: u64) -> Vec<u32> {
    (0..4)
        .flat_map(|k| {
            let mut s = bench_data::sentence(3 + k % 3, m.v, seed + k as u64);
            s.push(m.end());
            s
        })
        .map(|t| t as u32)
        .collect()
}

fn exact(m: &Model) -> Arc<ExactMemory> {
    let toks: Vec<u32> = (0..30).flat_map(|k| doc(m, 100 + k)).collect();
    let cfg = ExactConfig {
        order: 3,
        discount: 0.75,
        floor: 0.01,
    };
    Arc::new(ExactMemory::build(&toks, m.v1(), cfg).unwrap())
}

fn ngram() -> CharNgram {
    let words: Vec<(Vec<u16>, f64)> = ["ab", "abc", "ba", "cab", "bb"]
        .iter()
        .map(|w| (w.bytes().map(|b| (b - b'a') as u16).collect(), 1.0))
        .collect();
    CharNgram::count(&words, 3, 5).unwrap()
}

fn spell_cfg() -> SpellStageConfig {
    SpellStageConfig {
        symbols: vec!['a', 'b', 'c', '?'],
        fallback: 3,
        params: SpellParams {
            lam: 0.9,
            half: 1e9,
            beta: 5.0,
            max_len: 6,
        },
        max_words: None,
    }
}

fn exact_cfg(end: u32) -> ExactMixConfig {
    ExactMixConfig {
        k_base: 0.7,
        w: 0.3,
        floor: 1e-30,
        prefix: vec![end],
    }
}

fn evidence_cfg() -> MaskEvidenceConfig {
    MaskEvidenceConfig {
        g_new: -1.5,
        g_old: 0.4,
        after_segments: 1,
    }
}

fn config(m: &Model, stages: Vec<StageConfig>, spell: bool) -> ComposeConfig {
    ComposeConfig {
        end: m.end() as u32,
        unk: spell.then_some(UNK),
        stages,
        spell: spell.then(spell_cfg),
        top: vec![],
    }
}

fn mask(m: &Model) -> Arc<Vec<bool>> {
    Arc::new((0..m.v1()).map(|i| i % 4 == 1).collect())
}

fn full(m: &Model) -> Composition {
    let cfg = config(
        m,
        vec![
            StageConfig::Exact(exact_cfg(m.end() as u32)),
            StageConfig::Evidence(evidence_cfg()),
        ],
        true,
    );
    let data = ComposeData {
        exact: Some(exact(m)),
        evidence_mask: Some(mask(m)),
        slots: None,
        char_ngram: Some(Arc::new(ngram())),
        ..Default::default()
    };
    Composition::new(cfg, data, m.v1()).unwrap()
}

#[test]
fn the_empty_stack_is_the_story_session() {
    let m = model();
    let c = Composition::new(config(&m, vec![], false), ComposeData::default(), m.v1()).unwrap();
    let mut s = c.session(m.clone(), Policy::Threshold, 200).unwrap();
    let mut r = StorySession::new(
        m.clone(),
        Policy::Threshold,
        StoryLimits { max_tokens: 200 },
    )
    .unwrap();
    assert_eq!(s.n_vocab(), m.v1());
    assert!(s.stage_kinds().is_empty());
    for t in doc(&m, 7) {
        assert_eq!(s.next_log_probs().unwrap(), r.next_log_probs());
        assert_eq!(s.push(t).unwrap(), r.push(t as usize).unwrap());
    }
}

#[test]
fn each_stage_is_its_mechanism_in_order() {
    let m = model();
    let c = full(&m);
    let end = m.end() as u32;
    let mut s = c.session(m.clone(), Policy::Threshold, 200).unwrap();
    assert_eq!(
        s.stage_kinds(),
        vec!["exact_log_linear", "mask_evidence", "spell"]
    );
    let mut r = StorySession::new(
        m.clone(),
        Policy::Threshold,
        StoryLimits { max_tokens: 200 },
    )
    .unwrap();
    let mem = exact(&m);
    let ev = MaskEvidence::new(evidence_cfg(), mask(&m), end).unwrap();
    let mut d = doc_state();
    let mut hist = vec![end];
    for t in doc(&m, 9) {
        let mixed = mix::log_linear(
            &r.next_log_probs(),
            &mem.dist(&hist).unwrap(),
            0.7,
            0.3,
            1e-30,
        )
        .unwrap();
        let want = ev.apply_to(&d.graph(), &mixed).unwrap();
        let got = s.next_log_probs().unwrap();
        // word mode: the base distribution, the unknown token's mass moved to SPELL
        assert_eq!(got.len(), m.v1() + 2 + 4);
        assert_eq!(got[m.v1()], want[UNK as usize]);
        assert_eq!(got[UNK as usize], f64::NEG_INFINITY);
        for i in (0..m.v1()).filter(|&i| i != UNK as usize) {
            assert_eq!(got[i], want[i]);
        }
        s.push_unscored(t).unwrap();
        r.push_unscored(t as usize).unwrap();
        d.push(t).unwrap();
        hist.push(t);
    }
}

/// A step that changes nothing and records the word each accepted Token is settled with.
struct Recorder(std::sync::Mutex<Vec<u32>>);

impl qlm_block::cycle::Operator for Recorder {
    fn content(&self) -> qlm_program::capability::Id {
        qlm_program::template::ContentHasher::new("test/recorder").finish()
    }
    fn apply(
        &self,
        _: &qlm_block::state::Graph,
        _: usize,
        _: usize,
        row: &[f64],
    ) -> Result<qlm_block::cycle::Output, String> {
        Ok(qlm_block::cycle::Output {
            row: row.to_vec(),
            work: 0,
            counted: Default::default(),
        })
    }
    fn work(&self) -> u64 {
        1
    }
    fn physical(&self, _: &qlm_block::state::Graph) -> qlm_block::cycle::Physical {
        Default::default()
    }
    fn settle(
        &self,
        _: &qlm_block::state::Graph,
        _: usize,
        word: u32,
    ) -> Result<Option<qlm_block::cycle::Settlement>, String> {
        self.0.lock().unwrap().push(word);
        Ok(None)
    }
    fn token_room(&self) -> (usize, usize) {
        (0, 1)
    }
}

fn step(op: Arc<dyn qlm_block::cycle::Operator + Send + Sync>) -> PlacedStep {
    PlacedStep {
        rows: false,
        reads: Vec::new(),
        name: "operator".into(),
        from: "prediction/operator/below".into(),
        to: "prediction/operator".into(),
        op: StepOperator::Other(op),
    }
}

#[test]
fn spelled_words_reach_the_base_as_unknown_with_their_spelling() {
    let m = model();
    let c = full(&m);
    let v = c.vocab().unwrap().clone();
    let log = Arc::new(Recorder(Default::default()));
    let data = ComposeData {
        char_ngram: Some(Arc::new(ngram())),
        order: order_of(0, [(Some(0), step(log.clone()))]).unwrap(),
        ..Default::default()
    };
    let c = Composition::new(config(&m, vec![], true), data, m.v1()).unwrap();
    let mut s = c
        .session_with(m.clone(), Policy::Threshold, 100, None)
        .unwrap();
    let mut ids = vec![5u32];
    ids.extend(v.spell("cab").unwrap());
    ids.push(7);
    ids.extend(v.spell("cab").unwrap());
    let mut total = 0.0;
    for &t in &ids {
        let lp = s.next_log_probs().unwrap();
        assert!((lp.iter().map(|x| x.exp()).sum::<f64>() - 1.0).abs() < 1e-9);
        total += s.push(t).unwrap();
    }
    assert!(total.is_finite());
    assert!(!s.spelling());
    assert_eq!(s.base().state().tokens(), 4);
    // each word is settled once, a spelled word as the unknown word at its end; the same words are the
    // document graph's Token nodes
    assert_eq!(*log.0.lock().unwrap(), vec![5, UNK, 7, UNK]);
    assert_eq!(s.document().tokens(), vec![5, UNK, 7, UNK]);
    // the unknown token pushed directly is a word like any other
    s.push_unscored(UNK).unwrap();
    assert_eq!(log.0.lock().unwrap().last(), Some(&UNK));
    // every type the spelled words wrote is authoritative or derived
    assert_eq!(s.unclassified_types(), Vec::<String>::new());
    // and mid-word: the open region's types too
    s.push_unscored(v.spell_id()).unwrap();
    s.push_unscored(v.first_char_id()).unwrap();
    assert_eq!(s.unclassified_types(), Vec::<String>::new());
}

/// A step whose transition at each pushed id is a fixed list of writes on the word's Token.
struct Writes(Vec<qlm_block::cycle::GraphWrite>);

impl qlm_block::cycle::Operator for Writes {
    fn content(&self) -> qlm_program::capability::Id {
        qlm_program::template::ContentHasher::new("test/writes").finish()
    }
    fn apply(
        &self,
        _: &qlm_block::state::Graph,
        _: usize,
        _: usize,
        row: &[f64],
    ) -> Result<qlm_block::cycle::Output, String> {
        Ok(qlm_block::cycle::Output {
            row: row.to_vec(),
            work: 0,
            counted: Default::default(),
        })
    }
    fn work(&self) -> u64 {
        0
    }
    fn physical(&self, _: &qlm_block::state::Graph) -> qlm_block::cycle::Physical {
        Default::default()
    }
    fn advance(
        &self,
        _: &qlm_block::state::Graph,
        _: u32,
        _: &[f64],
        _: &mut qlm_block::cycle::AdvanceAt<'_>,
    ) -> Result<qlm_block::cycle::Advance, String> {
        Ok(qlm_block::cycle::Advance {
            word_rows: Vec::new(),
            settlement: Some(qlm_block::cycle::Settlement {
                rows: vec![("test/row".into(), vec![1.0])],
                writes: self.0.clone(),
            }),
        })
    }
}

/// A push's settlements are one list, applied once: when a later step's write is refused, an earlier step's writes
/// and rows are not on the graph either, and the session is as it was before the id.
#[test]
fn a_refused_settlement_writes_nothing_of_the_push() {
    use qlm_block::cycle::{GraphWrite, Place};
    let m = model();
    let mark = GraphWrite::Attr {
        at: Place::Token,
        name: "test/mark".into(),
        value: qlm_alu::Value::Bool(true),
    };
    let dangling = GraphWrite::Edge {
        from: Place::Token,
        relation: "test/link".into(),
        to: Place::Node(usize::MAX / 2),
        weight: 1.0,
    };
    let data = ComposeData {
        char_ngram: Some(Arc::new(ngram())),
        order: order_of(
            0,
            [
                (Some(0), step(Arc::new(Writes(vec![mark])))),
                (Some(0), step(Arc::new(Writes(vec![dangling])))),
            ],
        )
        .unwrap(),
        ..Default::default()
    };
    let c = Composition::new(config(&m, vec![], true), data, m.v1()).unwrap();
    let mut s = c
        .session_with(m.clone(), Policy::Threshold, 100, None)
        .unwrap();
    let before = (
        s.pushed(),
        s.document().graph().len(),
        s.document().tokens(),
    );
    assert!(s.push_unscored(5).is_err());
    assert_eq!(
        (
            s.pushed(),
            s.document().graph().len(),
            s.document().tokens()
        ),
        before
    );
    let g = s.document().graph();
    assert!(g
        .types
        .get("test/mark")
        .is_none_or(|t| (g.token_nodes().iter()).all(|&n| g.attr(n, t).is_none())));
    assert!(g
        .types
        .get("test/row")
        .is_none_or(|t| (g.token_nodes().iter()).all(|&n| g.dense(n, t).is_none())));
}

/// A step with a word-start read (it changes no distribution).
struct WordStartReader;

impl qlm_block::cycle::Operator for WordStartReader {
    fn content(&self) -> qlm_program::capability::Id {
        qlm_program::template::ContentHasher::new("test/word-start-reader").finish()
    }
    fn apply(
        &self,
        _: &qlm_block::state::Graph,
        _: usize,
        _: usize,
        row: &[f64],
    ) -> Result<qlm_block::cycle::Output, String> {
        Ok(qlm_block::cycle::Output {
            row: row.to_vec(),
            work: 0,
            counted: Default::default(),
        })
    }
    fn work(&self) -> u64 {
        0
    }
    fn physical(&self, _: &qlm_block::state::Graph) -> qlm_block::cycle::Physical {
        Default::default()
    }
    fn reads_word_start(&self) -> bool {
        true
    }
    fn read(
        &self,
        _: &mut qlm_block::state::Graph,
        _: &mut qlm_block::compose::StepReads<'_>,
    ) -> Result<bool, String> {
        Ok(true)
    }
}

/// A step that is not the numeric read but declares a word-start read is refused, typed, when the session is
/// built, wherever it is placed where the session makes no reads (below the open vocabulary, or on the complete
/// distribution): it is never silently left unread.
#[test]
fn a_word_start_read_outside_the_read_place_is_refused_at_build() {
    let m = model();
    // below the open vocabulary the step is the order's first; on the complete distribution it follows the open
    // vocabulary's step
    for (place, at) in [(Some(0), 0), (None, 1)] {
        let data = ComposeData {
            char_ngram: Some(Arc::new(ngram())),
            order: order_of(0, [(place, step(Arc::new(WordStartReader)))]).unwrap(),
            ..Default::default()
        };
        let c = Composition::new(config(&m, vec![], true), data, m.v1()).unwrap();
        let e = c
            .session_with(m.clone(), Policy::Threshold, 100, None)
            .err()
            .expect("refused");
        assert!(
            e.contains(&format!("step 'operator' (at {at}) has a word-start read")),
            "{place:?}: {e}"
        );
    }
}

/// A step that changes no distribution and, by its transition at each pushed id, marks the word's Token with its
/// word and the Token before it as followed; its room is refused once `refuse_at` Tokens are on the graph.
struct Advancer {
    refuse_at: usize,
}

const ADVANCED: &str = "test/advanced";
const FOLLOWED: &str = "test/followed";

impl qlm_block::cycle::Operator for Advancer {
    fn content(&self) -> qlm_program::capability::Id {
        qlm_program::template::ContentHasher::new("test/advancer").finish()
    }
    fn apply(
        &self,
        _: &qlm_block::state::Graph,
        _: usize,
        _: usize,
        row: &[f64],
    ) -> Result<qlm_block::cycle::Output, String> {
        Ok(qlm_block::cycle::Output {
            row: row.to_vec(),
            work: 0,
            counted: Default::default(),
        })
    }
    fn work(&self) -> u64 {
        1
    }
    fn physical(&self, _: &qlm_block::state::Graph) -> qlm_block::cycle::Physical {
        Default::default()
    }
    fn derived_types(&self) -> Vec<String> {
        vec![ADVANCED.into(), FOLLOWED.into()]
    }
    fn room(&self, g: &qlm_block::state::Graph) -> Result<(), String> {
        match g.token_nodes().len() >= self.refuse_at {
            true => Err("the advancer has no room".into()),
            false => Ok(()),
        }
    }
    fn advance(
        &self,
        g: &qlm_block::state::Graph,
        word: u32,
        _: &[f64],
        _: &mut qlm_block::cycle::AdvanceAt<'_>,
    ) -> Result<qlm_block::cycle::Advance, String> {
        use qlm_block::cycle::{GraphWrite, Place};
        let mut writes = vec![GraphWrite::Attr {
            at: Place::Token,
            name: ADVANCED.into(),
            value: qlm_alu::Value::int(word as i64),
        }];
        if !g.token_nodes().is_empty() {
            writes.push(GraphWrite::Attr {
                at: Place::Earlier(1),
                name: FOLLOWED.into(),
                value: qlm_alu::Value::Bool(true),
            });
        }
        Ok(qlm_block::cycle::Advance {
            word_rows: Vec::new(),
            settlement: Some(qlm_block::cycle::Settlement {
                rows: Vec::new(),
                writes,
            }),
        })
    }
}

/// The push lifecycle is the same for any operator, not only the engine's named kinds: each pushed id's transition
/// ([`qlm_block::cycle::Operator::advance`]) is data the session writes on the word's Token through the one write
/// routine; a step's refused room refuses the id with nothing changed.
#[test]
fn any_steps_transition_is_written_on_the_words_token() {
    let m = model();
    let data = ComposeData {
        char_ngram: Some(Arc::new(ngram())),
        order: order_of(0, [(Some(0), step(Arc::new(Advancer { refuse_at: 3 })))]).unwrap(),
        ..Default::default()
    };
    let c = Composition::new(config(&m, vec![], true), data, m.v1()).unwrap();
    let mut s = c
        .session_with(m.clone(), Policy::Threshold, 100, None)
        .unwrap();
    for t in [5u32, 7, 9] {
        s.push_unscored(t).unwrap();
    }
    {
        let g = s.document().graph();
        let (adv, fol) = (
            g.types.get(ADVANCED).unwrap(),
            g.types.get(FOLLOWED).unwrap(),
        );
        let tokens = g.token_nodes();
        let words: Vec<_> = (tokens.iter()).map(|&n| g.attr(n, adv).cloned()).collect();
        assert_eq!(
            words,
            [5, 7, 9].map(|w| Some(qlm_alu::Value::int(w))).to_vec()
        );
        let followed: Vec<bool> = (tokens.iter()).map(|&n| g.attr(n, fol).is_some()).collect();
        assert_eq!(followed, [true, true, false]);
    }
    // the written list is what the session reports for the last word, by node id
    let last = s.document().graph().token_nodes()[2];
    assert!(s
        .last_writes()
        .attrs
        .iter()
        .any(|a| a.0 == last && a.1 == ADVANCED));
    // three Tokens: the step has no room, so the next id is refused and nothing changes
    let before = (
        s.pushed(),
        s.document().graph().len(),
        s.document().tokens(),
    );
    let e = s.push_unscored(11).unwrap_err();
    assert!(e.contains("no room"), "{e}");
    assert_eq!(
        (
            s.pushed(),
            s.document().graph().len(),
            s.document().tokens()
        ),
        before
    );
}

#[test]
fn refused_ids_change_nothing_and_the_limit_holds() {
    let m = model();
    let c = full(&m);
    let v = c.vocab().unwrap().clone();
    let mut s = c.session(m.clone(), Policy::Threshold, 3).unwrap();
    let before = s.next_log_probs().unwrap();
    assert!(s.push_unscored(v.len() as u32).is_err());
    assert!(s.push_unscored(v.eow_id()).is_err()); // EOW outside a word
    assert!(s.push_unscored(v.first_char_id()).is_err()); // a character outside a word
    assert_eq!(s.pushed(), 0);
    assert_eq!(s.next_log_probs().unwrap(), before);
    s.push_unscored(v.spell_id()).unwrap();
    assert!(s.push_unscored(5).is_err()); // a base token inside a word
    assert!(s.push_unscored(v.eow_id()).is_err()); // an empty word
    s.push_unscored(v.first_char_id()).unwrap();
    s.push_unscored(v.eow_id()).unwrap();
    let e = s.push_unscored(5).unwrap_err();
    assert!(e.contains("limited to 3"), "{e}");
}

#[test]
fn mask_evidence_waits_for_the_first_segment() {
    let mask = Arc::new(vec![false, true, true, false]);
    let cfg = MaskEvidenceConfig {
        g_new: 1.0,
        g_old: -2.0,
        after_segments: 1,
    };
    let e = MaskEvidence::new(cfg.clone(), mask.clone(), 3).unwrap();
    let mut d = doc_state();
    let lp = vec![(0.25f64).ln(); 4];
    d.push(1).unwrap();
    assert!(!e.active(&d.graph()).unwrap());
    assert_eq!(e.apply_to(&d.graph(), &lp).unwrap(), lp);
    d.push(3).unwrap();
    assert!(e.active(&d.graph()).unwrap());
    let out = e.apply_to(&d.graph(), &lp).unwrap();
    // token 1 seen (-2), token 2 unseen (+1), others unchanged; then normalised
    let z = 2.0 + (-2f64).exp() + 1f64.exp();
    let want = [1.0 / z, (-2f64).exp() / z, 1f64.exp() / z, 1.0 / z];
    for (a, b) in out.iter().zip(want) {
        assert!((a.exp() - b).abs() < 1e-15);
    }
    assert!(e.apply_to(&d.graph(), &[0.0; 3]).is_err());
    // a word outside the mask's vocabulary on a Token node is refused
    d.push(4).unwrap();
    assert!(e.apply_to(&d.graph(), &lp).is_err());
    let bad = MaskEvidenceConfig {
        g_new: f64::NAN,
        ..evidence_cfg()
    };
    assert!(MaskEvidence::new(bad, Arc::new(vec![true; 4]), 3).is_err());
    assert!(MaskEvidence::new(evidence_cfg(), Arc::new(vec![true; 3]), 3).is_err());
    let two = MaskEvidenceConfig {
        after_segments: 2,
        ..cfg.clone()
    };
    assert!(MaskEvidence::new(two, mask.clone(), 3).is_err());
    // one term: the stage's configuration and the mixture section's MaskTerm convert both ways
    let t = mask_term(&cfg, mask.to_vec(), 3).unwrap();
    assert_eq!(t.after_end, Some(3));
    assert_eq!(evidence_config(&t, 3).unwrap(), cfg);
    assert!(evidence_config(&t, 2).is_err());
    let always = MaskEvidence::new(
        MaskEvidenceConfig {
            after_segments: 0,
            ..cfg
        },
        mask,
        3,
    )
    .unwrap();
    assert!(always.active(&doc_state().graph()).unwrap());
}

#[test]
fn the_configuration_reads_back_exactly() {
    let m = model();
    let mut cfg = full(&m).config().clone();
    cfg.stages.push(StageConfig::Slots(SlotStageConfig {
        recency: 0.5,
        rho: 0.1 + 0.2,
        carry: true,
        consume: false,
        rules: SlotRulesConfig {
            max_versions: 4,
            identity: IDENTITY,
            topic: true,
            pronouns: vec![1, 2],
            label: Some(5),
            question: None,
        },
    }));
    let j = cfg.to_json();
    assert_eq!(j["stages"][0]["floor"], "1e-30");
    assert_eq!(j["stages"][2]["rho"], "0.30000000000000004");
    assert_eq!(ComposeConfig::from_json(&j).unwrap(), cfg);
    // numbers are accepted for floats too
    let mut k = j.clone();
    k["stages"][0]["w"] = serde_json::json!(0.3);
    assert_eq!(ComposeConfig::from_json(&k).unwrap(), cfg);
    for (path, bad) in [
        ("version", serde_json::json!(2)),
        ("end", serde_json::json!(UNK)),
        ("stages", serde_json::json!([{"kind": "nope"}])),
        (
            "stages",
            serde_json::json!([j["stages"][0].clone(), j["stages"][0].clone()]),
        ),
    ] {
        let mut k = j.clone();
        k[path] = bad;
        assert!(ComposeConfig::from_json(&k).is_err(), "{path}");
    }
    let mut k = j.clone();
    k["stages"][0].as_object_mut().unwrap().remove("w");
    assert!(ComposeConfig::from_json(&k).is_err());
}

#[test]
fn the_composition_refuses_inconsistent_data() {
    let m = model();
    let good = full(&m);
    let (cfg, data) = (good.config().clone(), good.data().clone());
    let v1 = m.v1();
    // a configured stage without data, data without a stage
    let mut d = data.clone();
    d.evidence_mask = None;
    assert!(Composition::new(cfg.clone(), d, v1).is_err());
    let mut d = data.clone();
    d.slots = Some(SlotData {
        slots: SlotConfig {
            slot_of: vec![0; v1],
            value: vec![true; v1],
            addressable: vec![false; v1],
            recency: 0.0,
            rho: 0.0,
            carry: false,
            consume: false,
        },
        tables: Arc::new(
            ReadTables {
                context: 2,
                a: 0.1,
                b: 4.0,
                n_classes: 1,
                ..Default::default()
            }
            .resolve()
            .unwrap(),
        ),
    });
    assert!(Composition::new(cfg.clone(), d, v1).is_err());
    let mut d = data.clone();
    d.char_ngram = None;
    assert!(Composition::new(cfg.clone(), d, v1).is_err());
    // vocabularies
    let mut d = data.clone();
    d.evidence_mask = Some(Arc::new(vec![false; v1 - 1]));
    assert!(Composition::new(cfg.clone(), d, v1).is_err());
    assert!(Composition::new(cfg.clone(), data.clone(), v1 + 1).is_err());
    let mut c = cfg.clone();
    c.unk = Some(v1 as u32);
    assert!(Composition::new(c, data.clone(), v1).is_err());
    // the unknown token is named exactly when the open vocabulary is
    let mut c = cfg.clone();
    c.unk = None;
    assert_eq!(
        Composition::new(c.clone(), data.clone(), v1)
            .err()
            .as_deref(),
        Some(UNK_WITHOUT_SPELL_MISSING)
    );
    c.unk = Some(UNK);
    c.spell = None;
    assert_eq!(c.check().err().as_deref(), Some(UNK_WITHOUT_SPELL));
    let mut c = cfg.clone();
    c.spell.as_mut().unwrap().params.lam = 1.5;
    assert!(Composition::new(c, data.clone(), v1).is_err());
    // a model of another vocabulary
    let other = Arc::new(bench_data::model(
        bench_data::Sizes {
            v: 39,
            ..bench_data::Sizes::SMALL
        },
        false,
        3,
    ));
    assert!(good.session(other, Policy::Threshold, 10).is_err());
}

fn doc_state() -> Document {
    Document::new(qlm_block::state::StateBudgets {
        max_nodes: 64,
        max_edges: 64,
        max_dense_values: 0,
    })
}

/// Repeated queries and direct pushes agree at every prefix, including partial words.
#[test]
fn spelling_is_on_the_replayable_document() {
    let m = model();
    let c = full(&m);
    let v = c.vocab().unwrap().clone();
    let mut s = c.session(m.clone(), Policy::Threshold, 100).unwrap();
    let mut r = c.session(m.clone(), Policy::Threshold, 100).unwrap();
    let mut ids = vec![5u32];
    for w in ["cab", "ab", "cab", "cabbac", "ab"] {
        ids.extend(v.spell(w).unwrap());
        ids.push(7);
    }
    let nodes = |s: &ComposedSession<Arc<Model>>| s.document().graph().len();
    let (mut words, mut in_word, mut at_spell) = (0, 0, 0);
    for &t in &ids {
        let want = r.next_log_probs().unwrap();
        assert_eq!(s.next_log_probs().unwrap(), want);
        let got = s.next_log_probs().unwrap();
        assert_eq!(got.len(), v.len());
        let bits = |x: &[f64]| x.iter().map(|y| y.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&got), bits(&want), "before id {t}");
        s.push_unscored(t).unwrap();
        r.push(t).unwrap();
        assert_eq!(s.replay_difference().unwrap(), None);
        // the word being spelled is a Goal and one node per symbol, in an open region; when it ends they go
        if t == v.spell_id() {
            (in_word, at_spell) = (0, nodes(&s));
            assert_eq!(s.document().graph().open_regions(), 1);
        } else if s.spelling() {
            in_word += 1;
            assert_eq!(nodes(&s), at_spell + in_word);
        } else {
            assert_eq!(s.document().graph().open_regions(), 0);
            words += usize::from(t == v.eow_id());
        }
    }
    assert_eq!(words, 5);
    assert_eq!(s.remembered().unwrap(), r.remembered().unwrap());
    assert_eq!(
        s.remembered().unwrap(),
        vec![("cab".into(), 2), ("ab".into(), 2), ("cabbac".into(), 1)]
    );
    // the memory is rows on the spelled words' Token nodes: the symbols, their number and the key
    let g = s.document().graph();
    let row = |n, name: &str| {
        g.types
            .get(name)
            .and_then(|t| g.dense(n, t).map(<[f64]>::to_vec))
    };
    let spelled: Vec<_> = (g.token_nodes().iter())
        .filter_map(|&n| row(n, SPELL_LENGTH).map(|l| (n, l[0] as usize)))
        .collect();
    assert_eq!(
        spelled.iter().map(|x| x.1).collect::<Vec<_>>(),
        [3, 2, 3, 6, 2]
    );
    for &(n, len) in &spelled {
        assert_eq!(g.token(n).map(|t| t as u32), Some(UNK));
        assert_eq!(row(n, &spell_word(len)).unwrap().len(), len);
        let key = row(n, SPELL_KEY).unwrap();
        assert_eq!(key.len(), v.base);
        // an f32 held exactly
        assert!(key
            .iter()
            .all(|&x| (x as f32) as f64 == x && (0.0..=1.0).contains(&x)));
    }
    assert_eq!(row(spelled[0].0, &spell_word(3)).unwrap(), [2.0, 0.0, 1.0]);
    // nothing of a word in progress outlives it
    assert!(g
        .types
        .get(SPELL_QUERY)
        .is_none_or(|t| g.dense_nodes(t).is_empty()));
}

/// A word that is begun and never finished leaves only its open region; SPELL waits for a caller's region.
#[test]
fn a_spelled_word_is_written_in_its_own_region() {
    let m = model();
    let c = full(&m);
    let v = c.vocab().unwrap().clone();
    let mut s = c.session(m.clone(), Policy::Threshold, 100).unwrap();
    s.push_unscored(5).unwrap();
    let budgets = qlm_block::state::StateBudgets {
        max_nodes: 1,
        max_edges: 1,
        max_dense_values: 1,
    };
    let held = s.document().graph_mut().open_region(budgets).unwrap();
    let before = s.document().graph().len();
    let e = s.push_unscored(v.spell_id()).unwrap_err();
    assert!(e.contains("region"), "{e}");
    assert_eq!((s.spelling(), s.document().graph().len()), (false, before));
    s.document().graph_mut().discard_region(&held).unwrap();
    for t in [v.spell_id(), v.first_char_id()] {
        s.push_unscored(t).unwrap();
    }
    let g = s.document().graph();
    let goal = s.spell().unwrap().open(&g).unwrap();
    assert_eq!(g.kind(goal), Some(qlm_block::state::NodeKind::Goal));
    assert_eq!(s.spell().unwrap().text(&g, goal).unwrap(), "a");
    assert_eq!((g.open_regions(), g.len()), (1, before + 2));
    assert_eq!(g.token_nodes().len(), 1);
}

/// A declared budget of spelled words refuses the SPELL that would pass it, by name, and changes nothing; the
/// configuration and the checkpoint section carry it only when declared.
#[test]
fn the_declared_budget_of_spelled_words_refuses_spell_by_name() {
    let m = model();
    let mut cfg = config(&m, vec![], true);
    let plain = cfg.to_json();
    assert!(!plain.to_string().contains("max_words"));
    cfg.spell.as_mut().unwrap().max_words = Some(1);
    assert_eq!(ComposeConfig::from_json(&cfg.to_json()).unwrap(), cfg);
    let d = ComposeData {
        char_ngram: Some(Arc::new(ngram())),
        ..Default::default()
    };
    let c = Composition::new(cfg, d, m.v1()).unwrap();
    let v = c.vocab().unwrap().clone();
    let mut s = c.session(m.clone(), Policy::Threshold, 50).unwrap();
    for t in v.spell("ab").unwrap() {
        s.push_unscored(t).unwrap();
    }
    let state = |s: &mut ComposedSession<Arc<Model>>| {
        let nodes = s.document().graph().len();
        (s.pushed(), nodes, s.next_log_probs().unwrap())
    };
    let before = state(&mut s);
    let e = s.push_unscored(v.spell_id()).unwrap_err();
    assert!(e.contains("budget of 1 spelled words is spent"), "{e}");
    assert!(!s.spelling() && !s.broken());
    assert_eq!(state(&mut s), before);
    // other words go on
    s.push_unscored(5).unwrap();
}

/// Engine requirement 34, `unattested_after_prev`: a readout term filtered to the ids never attested after the
/// previous pushed token reads the composition's own exact memory (bound into the base story session, not
/// copied). At every position of a document, across sentence ends: the filtered model's base logits are, bit for
/// bit, the unfiltered term's where the id is unattested after the previous token and the plain model's where it
/// is attested (everywhere at the start, where there is no previous token). The attested set is the order-2 rows
/// by a direct scan. Without a composition's exact memory the filter is refused: a bare story session and batch
/// scoring of token ids.
#[test]
fn a_term_filtered_to_unattested_ids_reads_the_compositions_exact_memory() {
    use qlm_block::readout::rows::{ReadoutRows, RowPart, RowTable, RowTerm, Target};
    let base = model();
    let v1 = base.v1();
    let table = RowTable {
        name: "e".into(),
        rows: v1,
        width: 2,
        data: (0..v1 * 2).map(|i| (i as f64 * 0.37).sin()).collect(),
    };
    let w: Vec<f64> = (0..2 * v1).map(|i| (i as f64 * 0.11).cos()).collect();
    let rows_k = |target, exclude_recent| {
        let term = RowTerm {
            parts: vec![RowPart::Lookup {
                table: 0,
                offset: 1,
            }],
            w: w.clone(),
            target,
            exclude_recent,
        };
        ReadoutRows::new(base.end(), vec![table.clone()], vec![term], v1).unwrap()
    };
    let rows = |target| rows_k(target, 0);
    let with = |r: Option<ReadoutRows>| Arc::new((*base).clone().with_readout_rows(r).unwrap());
    let (filtered, open, plain) = (
        with(Some(rows(Target::UnattestedAfterPrev))),
        with(Some(rows(Target::All))),
        with(None),
    );
    let c = full(&base);
    let ex = exact(&base);
    // the attested set is the order-2 rows with a count, by a direct scan; everything at the start
    let o2 = &ex.tables()[1];
    for prev in 0..v1 {
        let mut want = vec![false; v1];
        for i in 0..o2.len() {
            if o2.ctx[i] == prev as u64 && o2.count[i] > 0 {
                want[o2.next[i] as usize] = true;
            }
        }
        assert_eq!(ex.attested_after(Some(prev), v1), want, "after {prev}");
    }
    assert_eq!(ex.attested_after(None, v1), vec![true; v1]);
    let mut a = c.session(filtered.clone(), Policy::Threshold, 64).unwrap();
    let mut o = c.session(open.clone(), Policy::Threshold, 64).unwrap();
    let mut p = c.session(plain.clone(), Policy::Threshold, 64).unwrap();
    let (mut prev, mut acted, mut kept) = (None, 0, 0);
    for &t in &doc(&base, 7) {
        let (za, zo, zp) = (
            a.base().base_logits(),
            o.base().base_logits(),
            p.base().base_logits(),
        );
        let att = ex.attested_after(prev, v1);
        for k in 0..v1 {
            let want = if att[k] { zp[k] } else { zo[k] };
            assert_eq!(za[k].to_bits(), want.to_bits(), "id {k} after {prev:?}");
        }
        acted += att.iter().filter(|&&x| !x).count();
        kept += att.iter().filter(|&&x| x).count();
        a.push(t).unwrap();
        o.push(t).unwrap();
        p.push(t).unwrap();
        prev = Some(t as usize);
    }
    assert!(
        acted > 0 && kept > 0,
        "both sides exercised: {acted} {kept}"
    );
    // refused without a composition's exact memory
    let limits = StoryLimits { max_tokens: 64 };
    assert!(StorySession::new(filtered.clone(), Policy::Threshold, limits).is_err());
    let story = vec![vec![1, 2, base.end()]];
    assert!(score_story(&filtered, &story, &Policy::Threshold, limits).is_err());
    // the other filters' sessions are unaffected by the binding
    assert!(StorySession::new(open.clone(), Policy::Threshold, limits).is_ok());
}

/// The recency brake (requirement 34, `exclude_recent`): a term adds nothing at the last k pushed ids (END
/// included, no reset at sentence ends; all pushed while fewer), composed by AND with its target filter. In
/// composed sessions with `unattested_after_prev`, at every position the base logits are, bit for bit, the
/// unfiltered term's where the id is unattested and not among the last 3, else the plain model's. A term with the
/// brake alone runs on a bare story session and in batch scoring, which agree at every position.
#[test]
fn a_term_excluding_recent_ids_adds_nothing_at_the_last_k_pushed() {
    use qlm_block::readout::rows::{ReadoutRows, RowPart, RowTable, RowTerm, Target};
    let base = model();
    let v1 = base.v1();
    let table = RowTable {
        name: "e".into(),
        rows: v1,
        width: 2,
        data: (0..v1 * 2).map(|i| (i as f64 * 0.29).sin()).collect(),
    };
    let w: Vec<f64> = (0..2 * v1).map(|i| (i as f64 * 0.13).cos()).collect();
    let rows = |target, exclude_recent| {
        let term = RowTerm {
            parts: vec![RowPart::Lookup {
                table: 0,
                offset: 1,
            }],
            w: w.clone(),
            target,
            exclude_recent,
        };
        ReadoutRows::new(base.end(), vec![table.clone()], vec![term], v1).unwrap()
    };
    let with = |r: Option<ReadoutRows>| Arc::new((*base).clone().with_readout_rows(r).unwrap());
    let (braked, open, plain) = (
        with(Some(rows(Target::UnattestedAfterPrev, 3))),
        with(Some(rows(Target::All, 0))),
        with(None),
    );
    let c = full(&base);
    let ex = exact(&base);
    let mut a = c.session(braked.clone(), Policy::Threshold, 64).unwrap();
    let mut o = c.session(open.clone(), Policy::Threshold, 64).unwrap();
    let mut p = c.session(plain.clone(), Policy::Threshold, 64).unwrap();
    let mut pushed: Vec<usize> = Vec::new();
    let (mut braked_ids, mut acted) = (0, 0);
    for &t in &doc(&base, 9) {
        let (za, zo, zp) = (
            a.base().base_logits(),
            o.base().base_logits(),
            p.base().base_logits(),
        );
        let att = ex.attested_after(pushed.last().copied(), v1);
        let recent: Vec<usize> = pushed.iter().rev().take(3).copied().collect();
        for k in 0..v1 {
            let acts = !att[k] && !recent.contains(&k);
            braked_ids += usize::from(!att[k] && recent.contains(&k));
            acted += usize::from(acts);
            let want = if acts { zo[k] } else { zp[k] };
            assert_eq!(za[k].to_bits(), want.to_bits(), "id {k} after {recent:?}");
        }
        a.push(t).unwrap();
        o.push(t).unwrap();
        p.push(t).unwrap();
        pushed.push(t as usize);
    }
    assert!(
        braked_ids > 0 && acted > 0,
        "both sides exercised: {braked_ids} {acted}"
    );
    // the brake alone: the bare story session against batch scoring, and against the direct reference
    let only = with(Some(rows(Target::All, 2)));
    let limits = StoryLimits { max_tokens: 64 };
    // sentence() ends in END already: one more would be a sentence of its own, which batch scoring refuses
    let story: Vec<Vec<usize>> = (0..3)
        .map(|k| bench_data::sentence(4 + k, base.v, 40 + k as u64))
        .collect();
    let batch = score_story(&only, &story, &Policy::Threshold, limits).unwrap();
    let mut s = StorySession::new(only.clone(), Policy::Threshold, limits).unwrap();
    let mut r = StorySession::new(open.clone(), Policy::Threshold, limits).unwrap();
    let mut q = StorySession::new(plain.clone(), Policy::Threshold, limits).unwrap();
    let (mut i, mut hist) = (0, Vec::<usize>::new());
    for sent in &story {
        for &y in sent {
            let (zs, zr, zq) = (s.base_logits(), r.base_logits(), q.base_logits());
            let recent: Vec<usize> = hist.iter().rev().take(2).copied().collect();
            for k in 0..v1 {
                let want = if recent.contains(&k) { zq[k] } else { zr[k] };
                assert_eq!(zs[k].to_bits(), want.to_bits(), "id {k} after {recent:?}");
            }
            let lp = s.push(y).unwrap();
            assert!(
                (lp - batch[i]).abs() < 1e-9,
                "position {i}: {lp} {}",
                batch[i]
            );
            r.push(y).unwrap();
            q.push(y).unwrap();
            hist.push(y);
            i += 1;
        }
    }
    assert_eq!(i, batch.len());
}

#[test]
fn composed_eow_refusal_preserves_the_word_and_retries_exactly() {
    let m = model();
    let c = full(&m);
    let v = c.vocab().unwrap();
    for queried in [false, true] {
        for edge in [false, true] {
            let prepare = || {
                let mut s = c.session(m.clone(), Policy::Threshold, 12).unwrap();
                s.push_unscored(5).unwrap();
                if queried {
                    s.next_log_probs().unwrap();
                }
                s.push_unscored(v.spell_id()).unwrap();
                s.push_unscored(v.first_char_id()).unwrap();
                s
            };
            let (mut s, mut twin) = (prepare(), prepare());
            let limits = s.document().graph().state_budgets().unwrap();
            let mut short = limits;
            if edge {
                short.max_edges = 0;
            } else {
                short.max_dense_values = v.base + 1;
            }
            s.document().graph_mut().set_state_budgets(short);
            let before = s.document().graph().clone();
            let record = s.record();
            for scored in [false, true] {
                let err = if scored {
                    s.push(v.eow_id()).unwrap_err()
                } else {
                    s.push_unscored(v.eow_id()).unwrap_err()
                };
                assert!(
                    err.contains(if edge {
                        "max_edges"
                    } else {
                        "max_dense_values"
                    }),
                    "{err}"
                );
                assert_eq!(s.record(), record);
                let g = s.document().graph();
                assert_eq!(before.first_difference(&g, &|_| false), None);
                assert_eq!(g.mutation_revision(), before.mutation_revision());
                assert!(s.spelling());
            }
            s.document().graph_mut().set_state_budgets(limits);
            assert_eq!(s.push(v.eow_id()).unwrap(), twin.push(v.eow_id()).unwrap());
            assert_eq!(s.remembered().unwrap(), [("a".into(), 1)]);
            assert_eq!(s.next_log_probs().unwrap(), twin.next_log_probs().unwrap());
            assert_eq!(
                s.document()
                    .graph()
                    .first_difference(&twin.document().graph(), &|_| false),
                None
            );
            assert_eq!(s.replay_difference().unwrap(), None);
        }
    }
}

#[test]
fn spelling_modes_copy_and_extended_id_limit() {
    let m = model();
    let c = full(&m);
    let v = c.vocab().unwrap();
    let mut s = c.session(m, Policy::Threshold, 10).unwrap();
    let a = v.first_char_id();
    let end = v.eow_id();
    assert!(s.push(a).is_err());
    let base = s.base_log_probs().unwrap();
    let row = s.next_log_probs().unwrap();
    assert_eq!(row[v.spell_id() as usize], base[UNK as usize]);
    assert_eq!(row[UNK as usize], f64::NEG_INFINITY);
    s.push_unscored(v.spell_id()).unwrap();
    assert!(s.push(end).is_err());
    assert!(s.push(0).is_err());
    let first = s.next_log_probs().unwrap();
    assert_eq!(first[end as usize], f64::NEG_INFINITY);
    assert!((first.iter().map(|x| x.exp()).sum::<f64>() - 1.).abs() < 1e-12);
    for _ in 0..6 {
        s.push_unscored(a).unwrap();
    }
    assert_eq!(s.next_log_probs().unwrap()[end as usize], 0.);
    s.push_unscored(end).unwrap();
    assert_eq!(s.document().tokens(), [UNK]);
    s.push_unscored(v.spell_id()).unwrap();
    assert!(s.next_log_probs().unwrap()[a as usize] > first[a as usize]);
    s.push_unscored(a).unwrap();
    let row = s.next_log_probs().unwrap();
    assert_eq!(s.push(end).unwrap_err(), "the session is limited to 10 ids");
    assert!(s.spelling());
    assert_eq!(s.remembered().unwrap(), [("aaaaaa".into(), 1)]);
    assert_eq!(s.next_log_probs().unwrap(), row);
    assert_eq!(s.replay_difference().unwrap(), None);
}

/// Generated by this sequence against 345a495e. Hash the complete
/// little-endian f64 rows, input IDs and post-push spelling flags.
/// Includes repeated words, partial prefixes, closure and a sentence cut.
#[test]
fn composed_spelling_matches_frozen_main_rows() {
    use sha2::{Digest, Sha256};
    let m = model();
    let c = full(&m);
    let v = c.vocab().unwrap().clone();
    let mut ids = vec![5u32];
    for w in ["cab", "ab", "cab", "cabbac", "ab"] {
        ids.extend(v.spell(w).unwrap());
        ids.push(7);
    }
    ids.push(m.end() as u32);
    ids.extend(v.spell("cab").unwrap());
    for scored in [false, true] {
        let mut s = c.session(m.clone(), Policy::Threshold, 100).unwrap();
        let mut h = Sha256::new();
        for &t in &ids {
            h.update(t.to_le_bytes());
            for x in s.next_log_probs().unwrap() {
                h.update(x.to_le_bytes());
            }
            if scored {
                s.push(t).unwrap();
            } else {
                s.push_unscored(t).unwrap();
            }
            h.update([s.spelling() as u8]);
        }
        for x in s.next_log_probs().unwrap() {
            h.update(x.to_le_bytes());
        }
        assert_eq!(
            format!("{:x}", h.finalize()),
            "d0020eaad21032adad3d2efb2bfab57048bcd1b1a66f3b8401540c52b9c595ee"
        );
    }
}

#[test]
fn authority_the_declared_stage_order_changes_the_computation() {
    let m = model();
    let original = full(&m);
    let mut cfg = original.config().clone();
    let run = |cfg: &ComposeConfig| {
        let cfg = ComposeConfig::from_json(&cfg.to_json()).unwrap();
        let c = Composition::new(cfg, original.data().clone(), m.v1()).unwrap();
        let mut s = c.session(m.clone(), Policy::Threshold, 200).unwrap();
        doc(&m, 9)
            .into_iter()
            .map(|t| {
                let row = s.next_log_probs().unwrap();
                s.push_unscored(t).unwrap();
                row
            })
            .collect::<Vec<_>>()
    };
    let baseline = run(&cfg);
    cfg.stages.swap(0, 1);
    let reversed = run(&cfg);
    let changed = baseline
        .iter()
        .zip(&reversed)
        .filter(|(a, b)| a != b)
        .count();
    eprintln!(
        "reordered stages changed {changed}/{} distributions",
        baseline.len()
    );
    assert_eq!(changed, 19);
    assert_eq!(run(&cfg), reversed);
    cfg.stages.swap(0, 1);
    assert_eq!(run(&cfg), baseline);
}

#[path = "dependencies/composition.rs"]
mod dependencies;
