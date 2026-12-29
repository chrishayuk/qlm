//! The computation reads above the open vocabulary (compose::NumericStep) in a composition over
//! a synthetic model whose vocabulary carries a few words as data:
//! - the numeral tokeniser (against the reference regex's outputs) and the question span;
//! - contracts: no read without records (the stack below unchanged), the value read's exact
//!   mixture, a spelled value, the word stream and the post-answer end mixture;
//! - the configuration's JSON form, errors and limits.
//!
//! Parity with the research reads (v6/numread.py, v6/boolread.py) on the frozen candidate was measured at revision
//! 4e8b2ec7, the last whose engine loads that candidate.

use qlm_alu::{AluOp, Value};
use qlm_block::DerivationPolicy;
mod common;

use qlm_block::bench_data;
use qlm_block::compose::*;
use qlm_block::quantity::NumeralTokens;
use qlm_block::spell::SpellParams;
use qlm_block::*;
use std::ops::Range;
use std::sync::Arc;

const UNK: u32 = 3;
const W: [(u32, &str); 12] = [
    (10, "question"),
    (11, ":"),
    (12, "3"),
    (13, "4"),
    (14, "and"),
    (15, "?"),
    (16, "answer"),
    (17, "7"),
    (18, "-"),
    (19, "how"),
    (20, "many"),
    (21, "4?5!"),
];
const DIGITS: &str = "0123456789";

fn id(w: &str) -> u32 {
    W.iter().find(|x| x.1 == w).unwrap().0
}

fn model() -> Arc<Model> {
    Arc::new(bench_data::model(bench_data::Sizes::SMALL, false, 21))
}

fn words(m: &Model) -> Vec<String> {
    let mut w: Vec<String> = (0..m.v1()).map(|i| format!("x{i}")).collect();
    for (i, s) in W {
        w[i as usize] = s.to_string();
    }
    w
}

fn tokens() -> NumeralTokens {
    NumeralTokens {
        prefixes: vec!["$".into()],
        group_sep: Some(','),
        group_len: 3,
        decimal_sep: Some('.'),
    }
}

fn numeric_cfg(post_n: f64) -> NumericReadConfig {
    let cap: Value = "1000000000".parse().unwrap();
    NumericReadConfig {
        derive: DeriveConfig {
            ops: vec![AluOp::Add, AluOp::Sub, AluOp::Mul, AluOp::Div],
            depth: 1,
            beam: 20,
            max_abs: Some(cap.clone()),
            bound_from: 2,
            capabilities: Vec::new(),
            max_expansions: 100_000,
            max_work: 1 << 40,
        },
        result_bits: 4096,
        work_bits: 1 << 16,
        expression: Expression {
            max_abs: cap,
            max_places: 0,
        },
        min_lam: 0.1,
        post_n,
        sign: "-".into(),
        tokens: tokens(),
        question: QuestionSpan {
            delimiters: [".", "?", "!", ":", "\n"].map(String::from).to_vec(),
            mark: "?".into(),
        },
        value_key: QuestionKey {
            question_words: 2,
            empty_as_none: false,
        },
        bool_key: QuestionKey {
            question_words: 1,
            empty_as_none: true,
        },
        end_word: "\n".into(),
        max_offered: None,
    }
}

fn lexicon() -> QuantityLexicon {
    QuantityLexicon {
        max_chars: 40,
        sentence_end: [".", "?", "!"].map(String::from).into(),
        question_end: ["?".to_string()].into(),
        frame_labels: ["question".to_string()].into(),
        label_sep: ":".into(),
        frame_window: 200,
        ..Default::default()
    }
}

/// A gate with no counts: λ = a / (a + b) = 0.25 everywhere.
fn gate(w: &[String]) -> Arc<CountedGate> {
    let p = GateParams {
        a: 1.0,
        b: 3.0,
        s: 2.0,
        width: 4,
        coarse_len: 2,
        min_lam: 0.1,
    };
    Arc::new(CountedGate::from_counts(w, std::iter::empty(), p).unwrap())
}

fn ngram() -> CharNgram {
    let words: Vec<(Vec<u16>, f64)> = ["12", "3", "45", "100"]
        .iter()
        .map(|w| (w.bytes().map(|b| (b - b'0') as u16).collect(), 1.0))
        .collect();
    CharNgram::count(&words, 3, DIGITS.len() + 2).unwrap()
}

fn config(m: &Model, top: Vec<TopStageConfig>) -> ComposeConfig {
    let mut symbols: Vec<char> = DIGITS.chars().collect();
    symbols.push('?');
    ComposeConfig {
        end: m.end() as u32,
        unk: Some(UNK),
        stages: vec![StageConfig::Evidence(MaskEvidenceConfig {
            g_new: -1.5,
            g_old: 0.4,
            after_segments: 1,
        })],
        spell: Some(SpellStageConfig {
            symbols,
            fallback: 10,
            params: SpellParams {
                lam: 0.9,
                half: 1e9,
                beta: 5.0,
                max_len: 6,
            },
            max_words: None,
        }),
        top,
    }
}

fn data(m: &Model, numeric: bool) -> ComposeData {
    let w = words(m);
    ComposeData {
        evidence_mask: Some(Arc::new((0..m.v1()).map(|i| i % 4 == 1).collect())),
        char_ngram: Some(Arc::new(ngram())),
        numeric: numeric.then(|| NumericData {
            address: None,
            lexicon: Arc::new(lexicon()),
            end_prior: qlm_block::compose::EndPrior::new(1., 3.).unwrap(),
            value_gate: gate(&w),
            boolean: None,
        }),
        words: numeric.then(|| Arc::new(w)),
        ..Default::default()
    }
}

/// Scores every derivation 0 (P(value) by counting derivations).
struct Flat {
    begun: usize,
}
impl ReadPolicy for Flat {
    /// Stateful (it counts its reads): its initial state is a count of none.
    fn initial(&self) -> Box<dyn ReadPolicy> {
        Box::new(Flat { begun: 0 })
    }
    fn begin(&mut self, _: &str) -> Result<(), String> {
        self.begun += 1;
        Ok(())
    }
}

impl DerivationPolicy for Flat {
    fn identity(&self) -> qlm_block::PolicyIdentity {
        qlm_block::PolicyIdentity::Caller
    }
    fn score(
        &mut self,
        _: &QuantityState,
        _: &[Derivation],
        new: Range<usize>,
    ) -> Result<Vec<f64>, qlm_block::PolicyError> {
        Ok(vec![0.0; new.len()])
    }
}

fn pair(
    post_n: f64,
) -> (
    ComposedSession<Arc<Model>>,
    ComposedSession<Arc<Model>>,
    Arc<Model>,
) {
    let m = model();
    let top = Composition::new(
        config(&m, vec![TopStageConfig::Numeric(numeric_cfg(post_n))]),
        data(&m, true),
        m.v1(),
    )
    .unwrap();
    let below = Composition::new(config(&m, vec![]), data(&m, false), m.v1()).unwrap();
    let pol = Box::new(Flat { begun: 0 });
    (
        top.session_with(m.clone(), Policy::Threshold, 64, Some(pol))
            .unwrap(),
        below.session(m.clone(), Policy::Threshold, 64).unwrap(),
        m,
    )
}

fn push_both(a: &mut ComposedSession<Arc<Model>>, b: &mut ComposedSession<Arc<Model>>, t: u32) {
    a.push_unscored(t).unwrap();
    b.push_unscored(t).unwrap();
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-12 * a.abs().max(b.abs()).max(1e-300)
}

#[test]
fn numerals_split_as_the_reference_regex() {
    // python: re.findall(r"\$?\d+(?:,\d{3})*(?:\.\d+)?|[a-z]+|[^\sa-z\d]", s.lower())
    let got = tokens().split("$1,234.5 Apples, 3.x and 12,34 $ $$7 1,2345 é½ 5.");
    let want = [
        "$1,234.5", "apples", ",", "3", ".", "x", "and", "12", ",", "34", "$", "$", "$7", "1,234",
        "5", "é", "½", "5", ".",
    ];
    assert_eq!(got, want);
    assert!(tokens().split("   ").is_empty());
    let bare = NumeralTokens {
        prefixes: vec![],
        group_sep: None,
        group_len: 0,
        decimal_sep: None,
    };
    assert_eq!(bare.split("$1,234.5"), ["$", "1", ",", "234", ".", "5"]);
}

#[test]
fn the_question_span_is_the_latest_question() {
    let q = numeric_cfg(0.0).question;
    let w: Vec<String> = ["a", ".", "how", "many", "?", "\n", "is", "it", "?", "yes"]
        .map(String::from)
        .to_vec();
    assert_eq!(q.find(&w), Some((6, 8)));
    assert_eq!(q.words(&w), ["is", "it"]);
    assert_eq!(q.qtype(&w, 2).unwrap(), ["is", "it"]);
    assert_eq!(q.qtype(&w[..5], 3).unwrap(), ["how", "many", "?"]);
    assert_eq!(q.qtype(&w[..4], 2), None);
    // the type runs on past the mark (as the reference's slice): never empty
    let bare: Vec<String> = [".", "?"].map(String::from).to_vec();
    assert_eq!(q.qtype(&bare, 2).unwrap(), ["?"]);
    assert!(q.words(&bare).is_empty());
}

#[test]
fn without_records_the_stack_below_is_unchanged() {
    let (mut a, mut b, _) = pair(0.0);
    assert_eq!(a.stage_kinds(), ["mask_evidence", "spell", "numeric_read"]);
    for t in [id("how"), id("many"), id("and"), id("?")] {
        assert_eq!(a.next_log_probs().unwrap(), b.next_log_probs().unwrap());
        push_both(&mut a, &mut b, t);
    }
    assert_eq!(a.words().unwrap(), ["how", "many", "and", "?"]);
}

#[test]
fn the_value_read_is_an_exact_mixture() {
    let (mut a, mut b, m) = pair(0.0);
    for t in ["question", ":", "3", "and", "4", "?"].map(id) {
        push_both(&mut a, &mut b, t);
    }
    push_both(&mut a, &mut b, m.end() as u32);
    for t in ["answer", ":"].map(id) {
        push_both(&mut a, &mut b, t);
    }
    let (p, q) = (a.next_log_probs().unwrap(), b.next_log_probs().unwrap());
    let total: f64 = p.iter().map(|x| x.exp()).sum();
    assert!((total - 1.0).abs() < 1e-12);
    // values said: 3, 4, 7, 12, 1, -1 (4/3 and 3/4 are not integers): flat over 12 derivations
    // (3, 4; 3+4, 4+3, 3-4, 4-3, 3*4, 4*3, and the two divisions not said)
    let spell = m.v1() as u32;
    let said = [id("3"), id("4"), id("7"), id("-"), spell];
    for t in 0..m.v1() as u32 {
        if !said.contains(&t) {
            assert!(
                close(p[t as usize].exp(), 0.75 * q[t as usize].exp()),
                "token {t}"
            );
        }
    }
    for t in said {
        assert!(
            p[t as usize].exp() > 0.75 * q[t as usize].exp() + 0.01,
            "token {t}"
        );
    }
    // a spelled value: SPELL 1 2 EOW; inside it the read's posterior favours its digits
    a.push_unscored(spell).unwrap();
    b.push_unscored(spell).unwrap();
    let c0 = spell + 2;
    let one = c0 + 1;
    let (p, q) = (a.next_log_probs().unwrap(), b.next_log_probs().unwrap());
    assert!(p[one as usize] > q[one as usize]);
    push_both(&mut a, &mut b, one);
    let (p, q) = (a.next_log_probs().unwrap(), b.next_log_probs().unwrap());
    assert!(p[(c0 + 2) as usize] > q[(c0 + 2) as usize]);
    push_both(&mut a, &mut b, c0 + 2);
    push_both(&mut a, &mut b, spell + 1);
    assert_eq!(a.words().unwrap().last().unwrap(), "12");
    assert_eq!(a.words().unwrap()[6], "\n");
}

#[test]
fn after_an_answer_the_line_ends() {
    let (mut a, mut b, m) = pair(100.0);
    for t in ["question", ":", "3", "and", "4", "?", "answer", ":"].map(id) {
        a.next_log_probs().unwrap();
        push_both(&mut a, &mut b, t);
    }
    a.next_log_probs().unwrap();
    push_both(&mut a, &mut b, id("7"));
    // END: μ = (post_n + a) / (post_n + a + b), then the value read (λ = 0.25 here) mixes in again
    let p = a.next_log_probs().unwrap();
    let mu = 101.0 / 104.0;
    assert!(p[m.end()].exp() >= 0.75 * mu, "{}", p[m.end()].exp());
    // a word the read did not offer does not end the line
    let (mut a, mut b, m) = pair(100.0);
    for t in ["question", ":", "3", "and", "4", "?", "answer", ":", "how"].map(id) {
        a.next_log_probs().unwrap();
        push_both(&mut a, &mut b, t);
    }
    let p = a.next_log_probs().unwrap();
    assert!(p[m.end()].exp() < 0.75 * mu);
}

#[test]
fn an_emitted_value_has_its_trace() {
    let prompt = ["question", ":", "3", "and", "4", "?"];
    let run = |tail: &dyn Fn(&mut ComposedSession<Arc<Model>>, u32)| {
        let (mut a, _, m) = pair(0.0);
        for t in prompt.map(id) {
            a.push_unscored(t).unwrap();
        }
        a.push_unscored(m.end() as u32).unwrap();
        for t in ["answer", ":"].map(id) {
            a.push_unscored(t).unwrap();
        }
        tail(&mut a, m.v1() as u32);
        a
    };
    let scored = |s: &mut ComposedSession<Arc<Model>>, t: u32| {
        s.next_log_probs().unwrap();
        s.push(t).unwrap();
    };
    // a value word: 7 = 3 + 4 = 4 + 3, two of ten derivations under the flat policy
    let a = run(&|s, _| scored(s, id("7")));
    let t = a.traces();
    assert_eq!(t.len(), 1);
    let t = t[0];
    assert_eq!((t.position, t.value.as_str(), t.lam), (9, "7", 0.25));
    assert_eq!(t.read.frame, "3 and 4 ?");
    assert_eq!(t.read.state.records.len(), 2);
    assert_eq!(t.read.derivations.items.len(), 10);
    assert_eq!(t.support.len(), 2);
    assert!((t.p_value() - 2.0 / 10.0).abs() < 1e-12);
    assert!(t.posterior.iter().any(|(v, _)| v == "7"));
    let top = t.top().unwrap();
    assert_eq!(top.expression(), "3 + 4");
    // what was emitted and the read's most probable derivation are different accounts: all ten tie
    // here, and the first is the number 3
    let value = |i: Option<usize>| t.read.derivations.items[i.unwrap()].value.to_string();
    assert_eq!(value(t.emitted()), "7");
    assert_eq!(
        (t.most_probable(), value(t.most_probable())),
        (Some(0), "3".into())
    );
    match &top {
        Node::Apply {
            op, level, args, ..
        } => {
            assert_eq!((op.alu(), *level, args.len()), (Some(AluOp::Add), 1, 2));
            assert!(matches!(
                args[0],
                Node::Record {
                    index: 0,
                    sentence: 0,
                    ..
                }
            ));
        }
        n => panic!("{n:?}"),
    }
    // a spelled value: 12 = 3 * 4
    let a = run(&|s, spell| {
        let c0 = spell + 2;
        for t in [spell, c0 + 1, c0 + 2, spell + 1] {
            scored(s, t)
        }
    });
    let t = a.traces();
    assert_eq!((t.len(), t[0].value.as_str()), (1, "12"));
    assert_eq!(t[0].top().unwrap().expression(), "3 * 4");
    // the sign and its magnitude: -1 = 3 - 4
    let a = run(&|s, spell| {
        let c0 = spell + 2;
        for t in [id("-"), spell, c0 + 1, spell + 1] {
            scored(s, t)
        }
    });
    let t = a.traces();
    assert_eq!((t.len(), t[0].value.as_str(), t[0].position), (1, "-1", 9));
    assert_eq!(t[0].top().unwrap().expression(), "3 - 4");
    // a word the read did not offer, and values pushed as a prompt, leave no trace
    let a = run(&|s, _| scored(s, id("how")));
    assert!(a.traces().is_empty());
}

#[test]
fn the_configuration_round_trips_and_is_checked() {
    let m = model();
    let cfg = config(&m, vec![TopStageConfig::Numeric(numeric_cfg(8716.0))]);
    let j = cfg.to_json();
    assert_eq!(ComposeConfig::from_json(&j).unwrap(), cfg);
    let mut bad = j.clone();
    bad["top"][0]["ops"] = serde_json::json!(["ADD", "POW?"]);
    assert!(ComposeConfig::from_json(&bad).is_err());
    let mut bad = j.clone();
    bad["top"][0].as_object_mut().unwrap().remove("sign");
    assert!(ComposeConfig::from_json(&bad).unwrap_err().contains("sign"));
    let mut bad = j.clone();
    bad["top"][0]["kind"] = serde_json::json!("nope");
    assert!(ComposeConfig::from_json(&bad).is_err());
    let mut bad = j.clone();
    bad["top"][0]["min_lam"] = serde_json::json!("-1");
    assert!(ComposeConfig::from_json(&bad).is_err());
    let mut bad = j.clone();
    bad["top"][0]["group_sep"] = serde_json::json!(",,");
    assert!(ComposeConfig::from_json(&bad).is_err());
    let mut no_spell = cfg.clone();
    no_spell.spell = None;
    assert!(ComposeConfig::from_json(&no_spell.to_json()).is_err());
    let mut two = cfg.clone();
    two.top.push(two.top[0].clone());
    assert!(ComposeConfig::from_json(&two.to_json()).is_err());
}

#[test]
fn errors_and_limits() {
    let m = model();
    let top = || config(&m, vec![TopStageConfig::Numeric(numeric_cfg(0.0))]);
    // data missing or unexpected
    assert!(Composition::new(top(), data(&m, false), m.v1()).is_err());
    assert!(Composition::new(config(&m, vec![]), data(&m, true), m.v1()).is_err());
    let mut d = data(&m, true);
    d.words = Some(Arc::new(vec!["a".into(); 3]));
    assert!(Composition::new(top(), d, m.v1()).is_err());
    // the Boolean read needs a slot memory below it
    let mut d = data(&m, true);
    let w = words(&m);
    let n = d.numeric.as_mut().unwrap();
    n.boolean = Some(BooleanData {
        gate: gate(&w),
        comparison: Arc::new(
            Comparison::new(vec![1.0; m.v1()], 1, false, vec![true; m.v1()], 0.4).unwrap(),
        ),
        table: Arc::new(AnswerTable::new(Default::default(), 0.5).unwrap()),
    });
    assert!(Composition::new(top(), d, m.v1()).is_err());
    // the policy: needed by a numeric read, refused without one
    let c = Composition::new(top(), data(&m, true), m.v1()).unwrap();
    assert!(c.session(m.clone(), Policy::Threshold, 8).is_err());
    let below = Composition::new(config(&m, vec![]), data(&m, false), m.v1()).unwrap();
    let pol = Box::new(Flat { begun: 0 });
    assert!(below
        .session_with(m.clone(), Policy::Threshold, 8, Some(pol))
        .is_err());
    // a policy error surfaces at the read
    struct Fails;
    impl ReadPolicy for Fails {
        fn initial(&self) -> Box<dyn ReadPolicy> {
            Box::new(Fails)
        }
        fn begin(&mut self, _: &str) -> Result<(), String> {
            Err("policy says no".into())
        }
    }

    impl DerivationPolicy for Fails {
        fn identity(&self) -> qlm_block::PolicyIdentity {
            qlm_block::PolicyIdentity::Caller
        }
        fn score(
            &mut self,
            _: &QuantityState,
            _: &[Derivation],
            _: Range<usize>,
        ) -> Result<Vec<f64>, qlm_block::PolicyError> {
            unreachable!()
        }
    }
    let mut s = c
        .session_with(m.clone(), Policy::Threshold, 8, Some(Box::new(Fails)))
        .unwrap();
    // (the read of a word start is made when the next id is pushed, if it was not asked for before: the error
    // surfaces there, the id is refused and the session is not broken)
    for t in ["question", ":", "3"].map(id) {
        s.push_unscored(t).unwrap();
    }
    assert!(s.next_log_probs().unwrap_err().contains("policy says no"));
    assert!(s
        .push_unscored(id("?"))
        .unwrap_err()
        .contains("policy says no"));
    assert!(!s.broken());
    // the session limit holds with the stage on top
    let mut s = c
        .session_with(
            m.clone(),
            Policy::Threshold,
            2,
            Some(Box::new(Flat { begun: 0 })),
        )
        .unwrap();
    s.push(id("how")).unwrap();
    s.push(id("many")).unwrap();
    assert!(s.push(id("and")).is_err());
    assert_eq!(s.words().unwrap(), ["how", "many"]);
}

#[test]
fn prompt_pushes_equal_scored_pushes() {
    // pushes without a prior next_log_probs skip the stack's distribution unless the read needs
    // it (SPELL, the sign word, a spelled value): the states after either way agree
    let (mut a, _, m) = pair(100.0);
    let (mut b, _, _) = pair(100.0);
    let spell = m.v1() as u32;
    let c0 = spell + 2;
    let mut doc: Vec<u32> = ["question", ":", "3", "and", "4", "?"].map(id).to_vec();
    doc.push(m.end() as u32);
    doc.extend(["answer", ":"].map(id));
    doc.extend([spell, c0 + 1, c0 + 2, spell + 1, m.end() as u32]);
    doc.extend(["answer", ":", "-"].map(id));
    doc.extend([spell, c0 + 1, spell + 1, id("how")]);
    for &t in &doc {
        a.push(t).unwrap();
        b.push_unscored(t).unwrap();
        assert_eq!(a.next_log_probs().unwrap(), b.next_log_probs().unwrap());
    }
    let mut c = pair(100.0).0;
    for &t in &doc {
        c.push_unscored(t).unwrap();
    }
    assert_eq!(a.next_log_probs().unwrap(), c.next_log_probs().unwrap());
    assert_eq!(a.words().unwrap(), c.words().unwrap());
}

/// The value read runs in a region of the document's working graph. While its offer is active the Goal reaches
/// every derivation. Commitment is deferred: once the word it could be said as is pushed, nothing is selected or
/// committed; the said Token holds every Result that produced its value (and what they were derived from), the
/// other Results stay as expired nodes (not rejected), and no region is left open.
#[test]
fn after_its_word_a_read_links_only_the_results_its_saying_holds() {
    let (mut a, _, m) = pair(0.0);
    for t in ["question", ":", "3", "and", "4", "?"].map(id) {
        a.push_unscored(t).unwrap();
    }
    a.push_unscored(m.end() as u32).unwrap();
    for t in ["answer", ":"].map(id) {
        a.push_unscored(t).unwrap();
    }
    a.next_log_probs().unwrap();
    a.push(id("7")).unwrap();
    let t = a.traces()[0].clone();
    let g = a.document().graph();
    assert_eq!(g.open_regions(), 0);
    let goals = g.nodes_of(qlm_block::state::NodeKind::Goal);
    assert!(!goals.is_empty());
    assert_eq!(t.read.goal, goals.last().copied());
    let ty = |n: &str| g.types.get(n).unwrap();
    let is = |n, a: &str| {
        (g.types.get(a)).is_some_and(|t| g.attr(n, t) == Some(&qlm_alu::Value::Bool(true)))
    };
    // deferred commitment: the read asked for nothing and committed nothing
    for &goal in &goals {
        assert!(g.edges(goal, ty("asked")).is_empty());
    }
    // the said 7 holds every Result that produced it (3 + 4 and 4 + 3), each derived from two Quantities
    let token = *g.token_nodes().last().unwrap();
    let held: Vec<_> = g
        .edges(token, ty("expresses"))
        .iter()
        .map(|e| e.dst)
        .collect();
    assert_eq!(held.len(), 2);
    for &r in &held {
        assert_eq!(g.kind(r), Some(qlm_block::state::NodeKind::Result));
        assert_eq!(
            g.provenance(r).unwrap().mode,
            qlm_block::state::Mode::Supplied
        );
        assert_eq!(g.attr(r, ty("value")), Some(&qlm_alu::Value::Int(7.into())));
        let ops: Vec<_> = g
            .edges(r, ty("derived_from"))
            .iter()
            .map(|e| e.dst)
            .collect();
        assert_eq!(ops.len(), 2);
        for o in ops {
            assert_eq!(g.kind(o), Some(qlm_block::state::NodeKind::Quantity));
        }
    }
    // every Result is held by a saying or expired with its offer: never both, none committed, none rejected,
    // and no offer is active once its word is pushed
    let results = g.nodes_of(qlm_block::state::NodeKind::Result);
    assert!(results.len() > goals.len());
    let expressed = |r| !g.incoming(r, ty("expresses")).is_empty();
    for &r in &results {
        assert!(expressed(r) != is(r, "status/expired"), "{r:?}");
        assert!(!is(r, "status/committed"));
        assert!(!is(r, "rejected"));
    }
    let offer = g.types.get(NUMERIC_OFFER).unwrap();
    assert!(g
        .token_nodes()
        .iter()
        .all(|&n| g.edges(n, offer).is_empty()));
    // V1: no edge of any Goal reaches an expired Result
    for &goal in &goals {
        assert!(g
            .outgoing(goal)
            .as_slice()
            .iter()
            .all(|e| !is(e.dst, "status/expired")));
    }
    // the retained items: the two records and both derivations of 7
    let mut want = vec![0, 1];
    want.extend(t.support.iter().copied());
    want.sort();
    assert_eq!(
        t.read.retained.iter().map(|r| r.0).collect::<Vec<_>>(),
        want
    );
}

/// A read's graph account reports what the read left in the working graph, read from it alone: the Goal, the
/// Results its saying holds (uncommitted: commitment is deferred) with their `derived_from` edges to the Quantity records it consumed (with their values), and the
/// Token node that said the value in response to the Goal, expressing that Result.
#[test]
fn a_reads_graph_account_is_what_it_left_in_the_working_graph() {
    let (mut a, _, m) = pair(0.0);
    for t in ["question", ":", "3", "and", "4", "?"].map(id) {
        a.push_unscored(t).unwrap();
    }
    a.push_unscored(m.end() as u32).unwrap();
    for t in ["answer", ":"].map(id) {
        a.push_unscored(t).unwrap();
    }
    a.next_log_probs().unwrap();
    a.push(id("7")).unwrap();
    let t = a.traces()[0].clone();
    let g = a.document().graph();
    let acc = t.graph_account(&g);
    assert_eq!(acc["goal"], serde_json::json!(t.read.goal.unwrap()));
    // deferred commitment: the account lists both Results the saying holds (3 + 4 and 4 + 3), none committed
    let results = acc["results"].as_array().unwrap();
    assert_eq!(results.len(), 2, "{acc}");
    assert_eq!(
        results
            .iter()
            .map(|r| r["derivation"].clone())
            .collect::<Vec<_>>(),
        t.support
            .iter()
            .map(|&i| serde_json::json!(i))
            .collect::<Vec<_>>()
    );
    for r in results {
        assert_eq!(
            (
                r["committed"].clone(),
                r["expired"].clone(),
                r["rejected"].clone()
            ),
            (false.into(), false.into(), false.into())
        );
        let mut values: Vec<_> = (r["derived_from"].as_array().unwrap().iter())
            .map(|x| (x["kind"].clone(), x["value"].clone()))
            .collect();
        values.sort_by_key(|v| v.1.to_string());
        assert_eq!(
            values,
            vec![
                (serde_json::json!("quantity"), serde_json::json!(3)),
                (serde_json::json!("quantity"), serde_json::json!(4))
            ]
        );
    }
    let r = &results[0];
    let said = acc["said"].as_array().unwrap();
    assert_eq!(said.len(), 1, "{acc}");
    let s = &said[0];
    let last = *g.token_nodes().last().unwrap();
    assert_eq!(s["token"], serde_json::json!(last));
    assert_eq!(s["value"], "7");
    assert_eq!(s["length"], 1);
    assert_eq!(s["responds_to"], acc["goal"]);
    assert!(s["expresses"]
        .as_array()
        .unwrap()
        .iter()
        .any(|e| e["node"] == r["node"]));
    // a trace without a Goal reports none
    let mut none = t.clone();
    none.read = std::sync::Arc::new(ReadRecord {
        goal: None,
        ..(*t.read).clone()
    });
    assert_eq!(
        none.graph_account(&g),
        serde_json::json!({"goal": null, "results": [], "said": []})
    );
}

/// The read of a word start is written on the document's Token nodes, so it is refused, by name, while the
/// caller holds a region open on that graph: nothing is written, the policy is not called, and only the
/// caller's region is open afterwards.
#[test]
fn a_read_is_refused_while_the_caller_holds_a_region() {
    let (mut a, _, m) = pair(0.0);
    for t in ["question", ":", "3", "and", "4", "?"].map(id) {
        a.push_unscored(t).unwrap();
    }
    a.push_unscored(m.end() as u32).unwrap();
    for t in ["answer", ":"].map(id) {
        a.push_unscored(t).unwrap();
    }
    let outer = a
        .document()
        .graph_mut()
        .open_region(qlm_block::state::StateBudgets {
            max_nodes: 100,
            max_edges: 100,
            max_dense_values: 100,
        })
        .unwrap();
    let (len, reads) = (a.document().graph().len(), a.numeric_reads());
    let err = a.next_log_probs().unwrap_err();
    assert!(err.contains("while a region is open"), "{err}");
    assert_eq!(a.numeric_reads(), reads);
    {
        let mut g = a.document().graph_mut();
        assert_eq!(g.open_regions(), 1, "only the caller's region is open");
        assert_eq!(g.len(), len);
        g.discard_region(&outer).unwrap();
    }
    // and the read is made once the region is closed
    a.next_log_probs().unwrap();
    assert_eq!(a.numeric_reads(), reads + 1);
}

#[test]
fn a_composition_with_its_own_scorer_needs_no_policy() {
    use qlm_block::quantity::scorer::{ScorerData, ScorerParams, TemplateScorer, Templates};
    let m = model();
    let templates: Templates =
        serde_json::from_str(include_str!("fixtures/read_scorer/templates.json")).unwrap();
    let some = |n: usize| {
        (0..n)
            .map(|i| ((i * 37 + 11) % 101) as f64 / 101.0 - 0.5)
            .collect()
    };
    let vocab = words(&m)[..m.v1() - 1].to_vec();
    let params = ScorerParams {
        theta: some(templates.buckets as usize),
        dense: some(templates.dense.len() * 2),
        dim: 2,
        word_classes: vec![1; vocab.len()],
        word_vectors: some(vocab.len() * 2),
    };
    let scorer = Arc::new(
        ScorerData::new(
            qlm_block::PolicyIdentity::Caller,
            templates,
            params,
            &vocab,
            [],
        )
        .unwrap(),
    );
    let cfg = config(&m, vec![TopStageConfig::Numeric(numeric_cfg(0.0))]);
    let without = Composition::new(cfg.clone(), data(&m, true), m.v1()).unwrap();
    assert!(matches!(
        without.try_session(m.clone(), Policy::Threshold, 64),
        Err(qlm_block::compose::NumericConfigError::MissingDerivationPolicy)
    ));
    let e = without.session(m.clone(), Policy::Threshold, 64).err();
    assert!(e.unwrap().contains("needs a derivation policy"));
    let d = ComposeData {
        scorer: Some(scorer.clone()),
        ..data(&m, true)
    };
    let own = Composition::new(cfg, d, m.v1()).unwrap();
    let mut a = own.session(m.clone(), Policy::Threshold, 64).unwrap();
    let given = |c: &Composition, p: Box<dyn ReadPolicy>| {
        (c.session_with(m.clone(), Policy::Threshold, 64, Some(p))).unwrap()
    };
    let mut b = given(&without, Box::new(TemplateScorer::new(scorer)));
    // a given policy still comes before the composition's own
    let mut flat = given(&own, Box::new(Flat { begun: 0 }));
    // the record says whose policy it is: a caller's has no identity, whatever it computes
    let policies = [&a, &b, &flat].map(|s| s.record()["read_policy"].clone());
    assert_eq!(policies, ["composition", "untracked", "untracked"]);
    assert_eq!(a.record()["composition"], "untracked");
    let named = own
        .clone()
        .of_checkpoint("c1")
        .session(m.clone(), Policy::Threshold, 8);
    assert_eq!(named.unwrap().record()["composition"], "c1");
    let no_read = Composition::new(config(&m, vec![]), data(&m, false), m.v1()).unwrap();
    let r = no_read
        .session(m.clone(), Policy::Threshold, 8)
        .unwrap()
        .record();
    assert_eq!(r["read_policy"], "none");
    let mut differs = false;
    for t in ["question", ":", "3", "and", "4", "?", "answer", ":"].map(id) {
        let p = a.next_log_probs().unwrap();
        assert_eq!(p, b.next_log_probs().unwrap());
        differs |= p != flat.next_log_probs().unwrap();
        push_both(&mut a, &mut b, t);
        flat.push_unscored(t).unwrap();
    }
    let p = a.next_log_probs().unwrap();
    assert_eq!(p, b.next_log_probs().unwrap());
    differs |= p != flat.next_log_probs().unwrap();
    assert!(differs, "the scorer's weights have an effect");
}

#[path = "cases/row_evidence.rs"]
mod row_evidence;

/// What the document graph holds after a read, against what was emitted. Commitment is deferred: before any word
/// is emitted the offer is active (the Goal reaches every derivation) and has asked for nothing; what survives the
/// offer is what a saying holds. Saying 7 holds both 7s; saying 3 (a record read as it stands, not a Result)
/// holds no Result; a word that says no value ends the offer and holds nothing, so every Result expires.
#[test]
fn what_a_read_keeps_is_what_its_saying_holds() {
    let ask = || {
        let (mut a, _, m) = pair(0.0);
        for t in ["question", ":", "3", "and", "4", "?"].map(id) {
            a.push_unscored(t).unwrap();
        }
        a.push_unscored(m.end() as u32).unwrap();
        for t in ["answer", ":"].map(id) {
            a.push_unscored(t).unwrap();
        }
        a.next_log_probs().unwrap();
        a
    };
    let kept = |a: &ComposedSession<Arc<Model>>| -> Vec<String> {
        let g = a.document().graph();
        let (value, candidate) = (
            g.types.get("value").unwrap(),
            g.types.get("candidate").unwrap(),
        );
        (g.nodes_of(qlm_block::state::NodeKind::Goal).last().iter())
            .flat_map(|&&goal| g.edges(goal, candidate))
            .map(|e| match g.attr(e.dst, value) {
                Some(qlm_alu::Value::Int(i)) => i.to_string(),
                other => format!("{other:?}"),
            })
            .collect()
    };
    // the Results the last read's Goal asked for: none, ever (deferred commitment)
    let asked = |a: &ComposedSession<Arc<Model>>| {
        let g = a.document().graph();
        let goal = *g.nodes_of(qlm_block::state::NodeKind::Goal).last().unwrap();
        g.edges(goal, g.types.get("asked").unwrap()).len()
    };
    // the values of the Results the newest Token holds
    let held = |a: &ComposedSession<Arc<Model>>| -> Vec<String> {
        let g = a.document().graph();
        let (value, expresses) = (
            g.types.get("value").unwrap(),
            g.types.get("expresses").unwrap(),
        );
        (g.edges(*g.token_nodes().last().unwrap(), expresses).iter())
            .map(|e| g.attr(e.dst, value).unwrap().to_string())
            .collect()
    };
    // before anything is emitted the offer is active: the Goal reaches every derivation (two records, eight
    // results), and has asked for none
    let a = ask();
    assert_eq!(kept(&a).len(), 10);
    assert_eq!(asked(&a), 0);
    assert!(a.traces().is_empty());

    // 7 is said: its two derivations are held; the offer has ended, so the Goal keeps no edge
    let mut a = ask();
    a.push(id("7")).unwrap();
    assert_eq!(held(&a), ["7", "7"]);
    assert!(kept(&a).is_empty());
    assert_eq!(asked(&a), 0);

    // another offered value is emitted: the trace says 3, and the graph holds no Result for it (3 is a record)
    let mut a = ask();
    a.push(id("3")).unwrap();
    let t = a.traces()[0].clone();
    assert_eq!(t.value, "3");
    let emitted = &t.read.derivations.items[t.emitted().unwrap()];
    assert_eq!(emitted.value.to_string(), "3");
    assert!(held(&a).is_empty());
    assert!(kept(&a).is_empty());
    assert_eq!(asked(&a), 0);

    // no value is emitted: no trace; the word ends the offer, and with no saying to hold them every Result expires
    let mut a = ask();
    a.push(id("and")).unwrap();
    assert!(a.traces().is_empty());
    assert!(held(&a).is_empty());
    assert!(kept(&a).is_empty());
    assert_eq!(asked(&a), 0);
}

/// What the graph holds after a value is said (the question's read offers 7 and 12, each derived twice): the
/// Goal, the Token node of the said value, and the edges out of each, by relation name.
fn said_on_graph(
    word: &str,
) -> (
    qlm_alu::Value,
    Vec<(String, f64, Option<qlm_alu::Value>)>,
    Vec<(String, usize)>,
    (usize, usize),
    Vec<(bool, bool, bool)>,
) {
    let (mut a, _, m) = pair(0.0);
    for t in ["question", ":", "3", "and", "4", "?"].map(id) {
        a.push_unscored(t).unwrap();
    }
    a.push_unscored(m.end() as u32).unwrap();
    for t in ["answer", ":"].map(id) {
        a.push_unscored(t).unwrap();
    }
    a.next_log_probs().unwrap();
    match W.iter().find(|x| x.1 == word) {
        Some(w) => drop(a.push(w.0).unwrap()),
        None => {
            // not a word of the vocabulary: spelled out (SPELL, its digits, end of word), one Token node
            let spell = m.v1() as u32;
            a.push(spell).unwrap();
            for c in word.chars() {
                a.push(spell + 2 + c.to_digit(10).unwrap()).unwrap();
            }
            a.push(spell + 1).unwrap();
        }
    }
    let g = a.document().graph();
    let ty = |n: &str| g.types.get(n).unwrap();
    let goal = a.traces()[0].read.goal.unwrap();
    let token = *g.token_nodes().last().unwrap();
    assert_eq!(
        g.attr(token, ty("length")),
        Some(&qlm_alu::Value::Int(1.into()))
    );
    let is = |n, a: &str| {
        (g.types.get(a)).is_some_and(|t| g.attr(n, t) == Some(&qlm_alu::Value::Bool(true)))
    };
    // deferred commitment: no read committed or rejected a Result (committed, rejected counts on the graph)
    let results = g.nodes_of(qlm_block::state::NodeKind::Result);
    let status = (
        results
            .iter()
            .filter(|&&r| is(r, "status/committed"))
            .count(),
        results.iter().filter(|&&r| is(r, "rejected")).count(),
    );
    // The final occurrence also has exactly one structural membership and at most one lexical form (none where the
    // composition has no vocabulary to resolve a spelled word with).
    let sentence = g.sentence_of(token).unwrap();
    let membership = ty(qlm_block::state::sequence::IN_SENTENCE);
    let form = qlm_block::lexical::form_of(&g, token).ok();
    let out = (g.outgoing(token).as_slice().iter())
        .filter(|e| {
            if g.types.name(e.rel) == qlm_block::lexical::FORM {
                assert_eq!((Some(e.dst), e.weight), (form, 1.0));
                return false;
            }
            if e.rel == membership {
                assert_eq!((e.dst, e.weight), (sentence, 1.0));
                return false;
            }
            true
        })
        .map(|e| {
            let rel = ["responds_to", "expresses"]
                .into_iter()
                .find(|r| ty(r) == e.rel)
                .expect("a saying writes only these relations");
            if rel == "responds_to" {
                assert_eq!(e.dst, goal);
            } else {
                // an `expresses` edge reaches a Result that produced the said value, whatever its status
                assert_eq!(g.kind(e.dst), Some(qlm_block::state::NodeKind::Result));
                assert_eq!(g.attr(e.dst, ty("value")), g.attr(token, ty("said_value")));
            }
            (
                rel.to_string(),
                e.weight,
                g.attr(e.dst, ty("value")).cloned(),
            )
        })
        .collect();
    let goal_out = ["candidate", "asked"]
        .map(|r| (r.to_string(), g.edges(goal, ty(r)).len()))
        .to_vec();
    // each expressed Result's status after the saying: (committed, expired, rejected)
    let expressed = (g.edges(token, ty("expresses")).iter())
        .map(|e| {
            (
                is(e.dst, "status/committed"),
                is(e.dst, "status/expired"),
                is(e.dst, "rejected"),
            )
        })
        .collect();
    (
        g.attr(token, ty("said_value")).unwrap().clone(),
        out,
        goal_out,
        status,
        expressed,
    )
}

/// Saying the most probable value. The read derived 7 twice (3 + 4 and 4 + 3) and, commitment being deferred,
/// selected and committed neither. The said Token responds to the Goal and expresses both Results that produced 7,
/// each weighted by its own derivation's probability in the read; the saying holds them, so neither expires when
/// the offer ends (and neither is committed or rejected). Once the offer has ended the Goal keeps no edge: what
/// survives is reached from the saying. The weights are the derivations' own: nothing is added up or raised.
#[test]
fn a_said_value_expresses_every_result_that_produced_it() {
    let (said, out, goal_out, status, expressed) = said_on_graph("7");
    assert_eq!(said, qlm_alu::Value::Int(7.into()));
    assert_eq!(status, (0, 0));
    assert_eq!(
        goal_out,
        [("candidate".to_string(), 0), ("asked".to_string(), 0)]
    );
    assert_eq!(out.len(), 3);
    assert_eq!(out[0].0, "responds_to");
    for o in &out[1..] {
        assert_eq!(
            (o.0.as_str(), &o.2),
            ("expresses", &Some(qlm_alu::Value::Int(7.into())))
        );
        assert!(
            o.1 > 0.0 && o.1 < 1.0,
            "the derivation's probability, not a certainty"
        );
    }
    // both are held by the saying: neither committed nor expired, nor rejected
    assert_eq!(expressed, [(false, false, false); 2]);
}

/// Saying another value the read offered (12, spelled out). The read derived 12 twice (3 × 4 and 4 × 3): the said
/// Token responds to the Goal and expresses both, and holds them exactly as a saying of 7 would hold 7's (no value
/// is privileged by an earlier selection). Saying commits nothing; the 7s, which nothing says, expire with the
/// offer; nothing is created to stand for the said value.
#[test]
fn a_said_value_other_than_the_most_probable_holds_its_results() {
    let (said, out, goal_out, status, expressed) = said_on_graph("12");
    assert_eq!(said, qlm_alu::Value::Int(12.into()));
    assert_eq!(status, (0, 0));
    assert_eq!(
        goal_out,
        [("candidate".to_string(), 0), ("asked".to_string(), 0)]
    );
    assert_eq!(out.len(), 3);
    assert_eq!(out[0].0, "responds_to");
    assert!(out[1..]
        .iter()
        .all(|o| o.0 == "expresses" && o.2 == Some(qlm_alu::Value::Int(12.into()))));
    assert_eq!(expressed, [(false, false, false); 2]);
}

/// Saying a value that is one of the question's own records. The record (a Quantity, level 0, no operation)
/// carries the said value, but it is not a Result: the saying is recorded and responds to the Goal, expresses
/// nothing, holds nothing (every Result expires with the offer), and the push is not refused.
#[test]
fn a_said_value_that_is_a_record_of_the_question_expresses_no_result() {
    let (said, out, goal_out, status, expressed) = said_on_graph("3");
    assert!(expressed.is_empty());
    assert_eq!(said, qlm_alu::Value::Int(3.into()));
    assert_eq!(status, (0, 0));
    assert_eq!(
        goal_out,
        [("candidate".to_string(), 0), ("asked".to_string(), 0)]
    );
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].0, "responds_to");
}

/// A distribution step placed in the composition's order runs there, on the cycle, from the graph: its result
/// equals the read computed directly from the document's Token nodes and the block's rows; nothing of a position
/// is left on the graph; an origin the read has no weights for, and a word with none, are refused with nothing
/// changed.
#[test]
fn a_placed_evidence_read_runs_at_its_place_from_the_graph() {
    use qlm_block::compose::{PlacedStep, StepOperator};
    use qlm_block::evidence_read::{evidence, history, mix, state, EvidenceRead};
    use qlm_block::state::{Mode, NodeKind};
    let m = model();
    let p = common::evidence::read_params(&m, false);
    let read = EvidenceRead::new(Arc::new(p.clone())).unwrap();
    let step = || PlacedStep {
        rows: true,
        reads: Vec::new(),
        name: "read".into(),
        from: "prediction/below".into(),
        to: "prediction/read".into(),
        op: StepOperator::EvidenceRead(Arc::new(read.clone())),
    };
    let stages = config(&m, vec![]).stages.len();
    let with = |after: Option<usize>| {
        let d = ComposeData {
            order: qlm_block::compose::order_of(stages, after.map(|a| (Some(a), step())))?,
            ..data(&m, false)
        };
        Composition::new(config(&m, vec![]), d, m.v1())
    };
    // placed beyond the stages: refused when the composition is made
    assert!(with(Some(stages + 1)).is_err());
    let mut a = (with(Some(stages)).unwrap())
        .session(m.clone(), Policy::Threshold, 64)
        .unwrap();
    let mut b = (with(None).unwrap())
        .session(m.clone(), Policy::Threshold, 64)
        .unwrap();
    let end = m.end() as u32;
    let doc = [3, 5, 3, end, 5, 3, 7, 3, end, 5, 3];
    let results =
        |s: &ComposedSession<Arc<Model>>| s.document().graph().nodes_of(NodeKind::Result).len();
    for (i, &tok) in doc.iter().enumerate() {
        // the read computed directly: the document's Token nodes, and the block's rows on a scratch node
        let below = b.base_log_probs().unwrap();
        let h = history(&a.document().graph(), p.end).unwrap();
        assert_eq!(h.uses.len(), i);
        let mut scratch = qlm_block::state::Graph::new();
        scratch.set_state_budgets(qlm_block::state::StateBudgets {
            max_nodes: 1,
            max_edges: 0,
            max_dense_values: m.width(),
        });
        let prov = qlm_block::state::Provenance {
            mode: Mode::Statistical,
            by: None,
            op: "position".into(),
        };
        let pos = scratch.add_node(NodeKind::Result, prov).unwrap();
        let x = scratch.declare_dense("block.x", m.width()).unwrap();
        scratch.set_dense(pos, x, &b.base().inspect().x).unwrap();
        let st = state(&p, &scratch, pos).unwrap();
        let want = mix(&p, &below, evidence(&p, &h, &st).unwrap()).unwrap();
        assert_ne!(
            want, below,
            "position {i}: the read changes the distribution"
        );
        assert_eq!(a.base_log_probs().unwrap(), want, "position {i}");
        // the position's nodes and rows are gone, and no region is open
        assert_eq!(results(&a), 0);
        assert_eq!(a.document().graph().open_regions(), 0);
        let origin = if i < 4 {
            Mode::Observed
        } else {
            Mode::Statistical
        };
        // refused before anything changes: no origin, and an origin without weights
        let before = (a.pushed(), a.base_log_probs().unwrap());
        assert!(a.push_unscored(tok).unwrap_err().contains("origin"));
        assert!(a
            .push_unscored_from(tok, Mode::Supplied)
            .unwrap_err()
            .contains("supplied"));
        assert_eq!((a.pushed(), a.base_log_probs().unwrap()), before);
        assert!(!a.broken());
        a.push_unscored_from(tok, origin).unwrap();
        b.push_unscored_from(tok, origin).unwrap();
    }
    // logical and physical cost, kept apart, over the two steps of the order (the mask term, itself a step of
    // the cycle, and the placed read): one application each per position at most its declared work; the read
    // traverses every Token node and the position, the mask term every Token node
    let c = a.step_costs();
    let n = doc.len() as u64;
    assert_eq!(c.applications, 2 * n);
    let mask_work = 2 * m.v1() as u64;
    assert!(c.work > 0 && c.work <= n * (qlm_block::cycle::Operator::work(&read) + mask_work));
    assert_eq!(c.nodes_read_bound, (0..n).map(|i| 2 * i + 1).sum::<u64>());
    assert!(c.held_bound_peak > 0);
    // the session without the placed read ran the mask term alone
    let cb = b.step_costs();
    assert_eq!(cb.applications, n);
    assert_eq!(cb.nodes_read_bound, (0..n).sum::<u64>());
}

/// A spelled-out word and a placed read: inside the spelling no step runs (the spelling's own distribution is
/// returned); when the word closes it is one Token node, the unknown word, with the origin its ids were pushed
/// with; the read then sees it once.
#[test]
fn a_spelled_word_reaches_a_placed_read_once_as_the_unknown_word() {
    use qlm_block::compose::{PlacedStep, StepOperator};
    use qlm_block::evidence_read::{history, EvidenceRead};
    use qlm_block::state::Mode;
    let m = model();
    let p = common::evidence::read_params(&m, false);
    let read = EvidenceRead::new(Arc::new(p.clone())).unwrap();
    let stages = config(&m, vec![]).stages.len();
    let d = ComposeData {
        order: qlm_block::compose::order_of(
            stages,
            [(
                Some(stages),
                PlacedStep {
                    rows: true,
                    reads: Vec::new(),
                    name: "read".into(),
                    from: "prediction/below".into(),
                    to: "prediction/read".into(),
                    op: StepOperator::EvidenceRead(Arc::new(read)),
                },
            )],
        )
        .unwrap(),
        ..data(&m, false)
    };
    let mut a = (Composition::new(config(&m, vec![]), d, m.v1()).unwrap())
        .session(m.clone(), Policy::Threshold, 64)
        .unwrap();
    let spell = m.v1() as u32;
    let uses =
        |a: &ComposedSession<Arc<Model>>| history(&a.document().graph(), p.end).unwrap().uses;
    for t in [6, 5] {
        a.next_log_probs().unwrap();
        a.push_from(t, Mode::Observed).unwrap();
    }
    a.next_log_probs().unwrap();
    let report = a.evidence(a.pushed()).unwrap().to_json();
    let gaps = report["uncovered_steps"].as_array().unwrap();
    for family in ["mask_evidence", "spell"] {
        assert!(gaps
            .iter()
            .any(|r| r["family"] == family && r["policy_id"].is_string()));
    }
    let before = a.step_costs().applications;
    assert_eq!(before, 9); // the mask term, the placed read and the spelling step, at three positions
                           // SPELL, two symbols, end of word: only the spelling step runs inside the word, and no Token node is added
                           // until it closes
    for (i, t) in [spell, spell + 2 + 4, spell + 2 + 7]
        .into_iter()
        .enumerate()
    {
        a.push_from(t, Mode::Statistical).unwrap();
        assert!(a.spelling());
        let (_, live) = a.next_with_evidence().unwrap();
        assert_eq!(a.evidence(a.pushed()).unwrap(), live);
        assert_eq!(live.uncovered_steps.len(), 1);
        assert_eq!(live.uncovered_steps[0].family.name(), "spell");
        assert_eq!(a.step_costs().applications, before + 1 + i as u64);
        assert_eq!(uses(&a).len(), 2);
    }
    a.push_from(spell + 1, Mode::Statistical).unwrap();
    assert!(!a.spelling());
    let u = uses(&a);
    assert_eq!(u.len(), 3);
    assert_eq!(
        (u[2].word, u[2].origin, u[2].count),
        (UNK, Mode::Statistical, 1)
    );
    a.next_log_probs().unwrap();
    assert_eq!(a.step_costs().applications, before + 3 + 3);
}

#[path = "cases/numeric_offer.rs"]
mod offer;

#[path = "cases/numeric_identity.rs"]
mod identity;

#[path = "cases/graph_edit.rs"]
mod graph_edit;

#[path = "cases/d2_reuse.rs"]
mod d2_reuse;

#[path = "cases/token_edit.rs"]
mod token_edit;

#[path = "cases/control_edit.rs"]
mod control_edit;

#[path = "cases/trace_reads.rs"]
mod trace_reads;

/// The rows for fitting (INVOKE-001 §2) are the session's own reads: at every word start the row's v1
/// log-probability is the one an independent session gives the same id, with the derivations run where the gate
/// opens or at every word start (a read below min_lam enters no mixture); below the reads it is the stack's own
/// distribution; and where the value read applies, today's distribution at the target is exactly
/// (1 − λ)·p_lang + λ·l.
#[test]
fn invoke_rows_are_the_sessions_own_reads() {
    let (_, _, m) = pair(0.0);
    let ids: Vec<u32> = (["question", ":", "3", "and", "4", "?"].map(id).into_iter())
        .chain([m.end() as u32])
        .chain(["answer", ":", "7"].map(id))
        .collect();
    for every in [false, true] {
        let (mut a, mut below, _) = pair(0.0);
        let (mut c, _, _) = pair(0.0);
        let cfg = InvokeRowsConfig {
            top_k: 3,
            every,
            positions: RowPositions::All,
            classes: None,
            evidence: None,
        };
        let rows = a.invoke_rows(&ids, &cfg).unwrap();
        assert_eq!(rows.len(), ids.len(), "one row per word start");
        for (t, &y) in ids.iter().enumerate() {
            let r = &rows[t];
            assert_eq!((r.t, r.y, r.word), (t, y, t));
            let p_lang = below.next_log_probs().unwrap()[y as usize];
            assert!(
                close(r.log_p_lang, p_lang),
                "every {every} t {t}: below the reads"
            );
            below.push_unscored(y).unwrap();
            assert_eq!(
                r.log_p_v1,
                c.push(y).unwrap(),
                "every {every} t {t}: today's composition"
            );
        }
        let r = rows.last().unwrap();
        assert!(r.value.lam >= r.min_lam && r.value.count > 0 && !r.continues && !r.answered);
        assert!(r.value.top.len() <= 3 && r.value.l > 0.0);
        let mixed = ((1.0 - r.value.lam) * r.log_p_lang.exp() + r.value.lam * r.value.l).ln();
        assert!(close(mixed, r.log_p_v1), "{mixed} {}", r.log_p_v1);
        assert_eq!(r.features["R"], 2);
        assert_eq!(r.features["K"], "word");
        assert_eq!(r.features["w1"], ":");
        assert!(r.features["Q"].as_u64().is_some_and(|q| q <= 2));
        assert_eq!(r.features["c1"], serde_json::Value::Null);
        let _ = r.to_json();
        // the read of each word start is made once, by the chain's read phase in next_log_probs (#190 review F3):
        // the rows' session counts the reads a session pushing the same ids counts, and logs them once each
        if !every {
            assert_eq!(a.numeric_reads(), c.numeric_reads(), "reads made");
            assert_eq!(a.reads().len(), c.reads().len(), "reads logged");
        }
    }
}

/// A read made by the chain's read phase is counted even when the chain then refuses on its limits (#190 review
/// F1): the read is written on the graph, so the session's count and log include it.
#[test]
fn a_read_written_before_the_chain_refuses_is_rolled_back() {
    // the numeric stage alone on the model: nothing below it is checked against the allowance
    let m = model();
    let c = Composition::new(
        config(&m, vec![TopStageConfig::Numeric(numeric_cfg(0.0))]),
        data(&m, true),
        m.v1(),
    )
    .unwrap();
    let session = |allowance| {
        let s = (c.session_with(
            m.clone(),
            Policy::Threshold,
            16,
            Some(Box::new(Flat { begun: 0 })),
        ))
        .unwrap();
        s.with_allowance(allowance)
    };
    let mut no_room = session(StepAllowance {
        held_per_width: 0,
        ..StepAllowance::STANDARD
    });
    let first = no_room.next_with_evidence().unwrap_err();
    assert!(matches!(
        first,
        qlm_block::compose::EvidenceRefusal::Reconstruction(_)
    ));
    assert_eq!(no_room.next_with_evidence().unwrap_err(), first);
    assert_eq!(no_room.transitions().count(), 0);
    assert!(!no_room.broken());
    let mut open = session(StepAllowance::STANDARD);
    // two values per distribution value: enough for the steps below (the open vocabulary's step holds two
    // distributions), not for the numeric step's chain, which refuses after its read phase
    let mut tight = session(StepAllowance {
        held_per_width: 2,
        ..StepAllowance::STANDARD
    });
    for t in ["question", ":", "3", "and", "4", "?"].map(id) {
        open.push_unscored(t).unwrap();
        tight.push_unscored(t).unwrap();
    }
    let (reads, logged) = (open.numeric_reads(), open.reads().len());
    open.next_log_probs().unwrap();
    assert!(open.numeric_reads() > reads, "the word start is read");
    let before = (
        tight.numeric_reads(),
        tight.reads().len(),
        tight.document().graph().len(),
    );
    let refused = tight.next_log_probs().unwrap_err();
    assert!(
        refused.contains("numeric_read"),
        "the numeric step's chain refuses: {refused}"
    );
    // the read was written before the chain refused: the read is rolled back with it (a request is atomic)
    assert_eq!(
        (
            tight.numeric_reads(),
            tight.reads().len(),
            tight.document().graph().len()
        ),
        before,
        "the refused read leaves nothing"
    );
    assert_eq!(tight.reads().len(), logged);
    assert!(!tight.broken());
    assert!(
        tight.next_log_probs().unwrap_err().contains("numeric_read"),
        "refused again, the same way"
    );
}

/// Rows can be asked for only where the target word is a number, or at chosen word starts; the class table, when
/// given, is reported for the previous words.
#[test]
fn invoke_rows_at_chosen_word_starts() {
    let (_, _, m) = pair(0.0);
    let ids: Vec<u32> = (["question", ":", "3", "and", "4", "?"].map(id).into_iter())
        .chain([m.end() as u32])
        .chain(["answer", ":", "7"].map(id))
        .collect();
    let classes: std::collections::HashMap<String, String> =
        [(":".to_string(), "SEP".to_string())].into();
    let (mut a, _, _) = pair(0.0);
    let cfg = InvokeRowsConfig {
        top_k: 1,
        every: true,
        positions: RowPositions::Numbers,
        classes: Some(classes),
        evidence: None,
    };
    let rows = a.invoke_rows(&ids, &cfg).unwrap();
    assert_eq!(
        rows.iter().map(|r| r.y).collect::<Vec<_>>(),
        ["3", "4", "7"].map(id).to_vec()
    );
    assert_eq!(rows[0].features["c1"], "SEP");
    assert_eq!(rows[1].features["c1"], "");
    let (mut a, _, _) = pair(0.0);
    let cfg = InvokeRowsConfig {
        top_k: 1,
        every: false,
        positions: RowPositions::Words(vec![9]),
        classes: None,
        evidence: None,
    };
    let rows = a.invoke_rows(&ids, &cfg).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].y, id("7"));
    // without computation reads: refused
    let (_, mut below, _) = pair(0.0);
    assert!(below
        .invoke_rows(&ids, &cfg)
        .unwrap_err()
        .to_string()
        .contains("no computation reads"));
}

/// Scores a derivation by its level and value: the largest derived value is selected.
struct Largest;
impl ReadPolicy for Largest {
    fn initial(&self) -> Box<dyn ReadPolicy> {
        Box::new(Largest)
    }
    fn begin(&mut self, _: &str) -> Result<(), String> {
        Ok(())
    }
}

impl DerivationPolicy for Largest {
    fn identity(&self) -> qlm_block::PolicyIdentity {
        qlm_block::PolicyIdentity::Caller
    }
    fn score(
        &mut self,
        _: &QuantityState,
        items: &[Derivation],
        new: Range<usize>,
    ) -> Result<Vec<f64>, qlm_block::PolicyError> {
        Ok((items[new].iter())
            .map(|d| match &d.value {
                Value::Int(i) => {
                    4.0 * d.level as f64 + num_traits::ToPrimitive::to_f64(i).unwrap_or(0.0) / 10.0
                }
                _ => -50.0,
            })
            .collect())
    }
}

/// A session over the numeric fixture with the policy `largest` or flat.
fn bound_session(largest: bool) -> (ComposedSession<Arc<Model>>, Arc<Model>) {
    let m = model();
    let top = Composition::new(
        config(&m, vec![TopStageConfig::Numeric(numeric_cfg(0.0))]),
        data(&m, true),
        m.v1(),
    )
    .unwrap();
    let pol: Box<dyn ReadPolicy> = if largest {
        Box::new(Largest)
    } else {
        Box::new(Flat { begun: 0 })
    };
    (
        top.session_with(m.clone(), Policy::Threshold, 128, Some(pol))
            .unwrap(),
        m,
    )
}

/// The newest read's first `n` records: (kind, value, committed, identities). Identities are the Results a mention
/// node stands for (its weighted `is` edges: several while its saying holds equal-valued alternatives, D2), with
/// their values; empty for a Result operand or a mention of stated text.
fn newest_records(
    s: &ComposedSession<Arc<Model>>,
    n: usize,
) -> Vec<(qlm_block::state::NodeKind, Value, bool, Vec<(Value, f64)>)> {
    let g = s.document().graph();
    let t = qlm_block::quantity::graph::QuantityTypes::lookup(&g).unwrap();
    let goal = *g.nodes_of(qlm_block::state::NodeKind::Goal).last().unwrap();
    let c = g.types.get("candidate").unwrap();
    (g.edges(goal, c).iter().take(n))
        .map(|e| {
            let committed = g.attr(e.dst, t.committed) == Some(&Value::Bool(true));
            // each identity's share of the evidence, through the one normaliser
            let ids = match qlm_block::cycle::identity::resolve(&g, e.dst).unwrap() {
                qlm_block::cycle::Resolution::Identified(shares) => (shares.into_iter())
                    .map(|(r, p)| (g.attr(r, t.value).unwrap().clone(), p))
                    .collect(),
                _ => vec![],
            };
            (
                g.kind(e.dst).unwrap(),
                g.attr(e.dst, t.value).unwrap().clone(),
                committed,
                ids,
            )
        })
        .collect()
}

/// Pushes `ids` (scoring each position), those at `produced` as the session's own output and the rest as stated
/// text, and returns the newest read's first `n` records.
fn pushed_records(
    ids: &[u32],
    produced: Range<usize>,
    largest: bool,
    n: usize,
) -> Vec<(qlm_block::state::NodeKind, Value, bool, Vec<(Value, f64)>)> {
    let (mut s, _) = bound_session(largest);
    for (i, &y) in ids.iter().enumerate() {
        s.next_log_probs().unwrap();
        let origin = match produced.contains(&i) {
            true => qlm_block::state::Mode::Statistical,
            false => qlm_block::state::Mode::Observed,
        };
        s.push_unscored_from(y, origin).unwrap();
    }
    s.next_log_probs().unwrap();
    newest_records(&s, n)
}

/// D2, structural sharing with distinct witnesses: a later read that consumes a said 7 whose saying holds two
/// Results (3 + 4 and 4 + 3) computes from the 7 once. Each of its derivations that uses the 7 is `derived_from`
/// the mention, and the mention's identity edges reach both earlier Results. Both stay held, neither is chosen,
/// and neither is lost to the later computation.
#[test]
fn a_later_read_computes_once_from_every_result_its_operand_may_be() {
    let (_, _, m) = pair(0.0);
    let end = m.end() as u32;
    let mut ids: Vec<u32> = ["question", ":", "3", "and", "4", "?"].map(id).to_vec();
    ids.push(end);
    ids.extend(["answer", ":", "7"].map(id));
    ids.push(end);
    ids.extend(["and", "4", "?"].map(id));
    ids.push(end);
    ids.extend(["answer", ":"].map(id));
    let seven = ids.iter().position(|&y| y == id("7")).unwrap();
    let (mut s, _) = bound_session(false);
    for (i, &y) in ids.iter().enumerate() {
        s.next_log_probs().unwrap();
        let origin = match i == seven {
            true => qlm_block::state::Mode::Statistical,
            false => qlm_block::state::Mode::Observed,
        };
        s.push_unscored_from(y, origin).unwrap();
    }
    s.next_log_probs().unwrap();
    let g = s.document().graph();
    let t = qlm_block::quantity::graph::QuantityTypes::lookup(&g).unwrap();
    let goal = *g.nodes_of(qlm_block::state::NodeKind::Goal).last().unwrap();
    let candidates: Vec<_> = g.edges(goal, t.candidate).iter().map(|e| e.dst).collect();
    // the operand standing for the said 7: a mention with two identity candidates, both held Results of 7
    let mention = *candidates
        .iter()
        .find(|&&n| qlm_block::cycle::identity::targets(&g, n).len() == 2)
        .expect("the said 7's mention is an operand");
    let witnesses = qlm_block::cycle::identity::targets(&g, mention);
    for &w in &witnesses {
        assert_eq!(g.attr(w, t.value), Some(&Value::Int(7.into())));
        assert!(qlm_block::cycle::selection::is_held(&g, w));
        assert!(w < mention, "an earlier read's Result");
    }
    // the later read's derivations that use the 7 consume the one mention node (computed once, not per witness)
    let users: Vec<_> = (candidates.iter().copied())
        .filter(|&r| g.kind(r) == Some(qlm_block::state::NodeKind::Result))
        .filter(|&r| g.edges(r, t.derived_from).iter().any(|e| e.dst == mention))
        .collect();
    assert!(!users.is_empty(), "a derivation from the said 7");
    for r in users {
        assert!(
            (g.edges(r, t.derived_from).iter()).all(|e| !witnesses.contains(&e.dst)),
            "never derived from one witness alone"
        );
    }
}

/// T3 (identity, replacing E7's match by value) under D2: a mention whose words the session produced is every Result
/// its saying holds (uncommitted: commitment is deferred). One held Result is the operand itself; here the saying
/// holds two equal-valued Results (3 + 4 and 4 + 3; 3 * 4 and 4 * 3), so the mention keeps a weighted identity edge
/// to each and stands for both, in digit form (a base word) and in spelled form. A mention that said nothing is a
/// Quantity with no identity, and so is one whose equal value was stated in the input text. The retired `bind_said_results` key of a frozen checkpoint is
/// accepted (a boolean) and ignored; it is never written; a non-boolean value and an unknown field are refused.
#[test]
fn a_mention_that_says_a_held_result_is_that_result() {
    use qlm_block::state::NodeKind::Quantity;
    let (_, _, m) = pair(0.0);
    let end = m.end() as u32;
    let spell = m.v1() as u32;
    let (c0, eow) = (spell + 2, spell + 1);
    let v = |i: i64| Value::Int(i.into());
    // digit form: read 1 (flat) commits 3 + 4 and "7" says it; read 2's frame holds 3, 4, the said 7, and 4
    let mut ids: Vec<u32> = ["question", ":", "3", "and", "4", "?"].map(id).to_vec();
    ids.push(end);
    ids.extend(["answer", ":", "7"].map(id));
    ids.push(end);
    ids.extend(["and", "4", "?"].map(id));
    ids.push(end);
    ids.extend(["answer", ":"].map(id));
    let seven = ids.iter().position(|&y| y == id("7")).unwrap();
    let on = pushed_records(&ids, seven..seven + 1, false, 4);
    assert_eq!(
        on.iter().map(|r| r.1.clone()).collect::<Vec<_>>(),
        [3, 4, 7, 4].map(v)
    );
    // D2: the said 7's saying holds two equal-valued Results (3 + 4 and 4 + 3, equally weighted); nothing chooses
    // between them, so the mention stands for both (its identity is unresolved) and is the operand itself
    assert_eq!(
        (on[2].0, on[2].2, on[2].3.clone()),
        (Quantity, false, vec![(v(7), 0.5), (v(7), 0.5)]),
        "the said 7 is the two Results read 1's saying holds"
    );
    for i in [0, 1, 3] {
        assert_eq!(
            (on[i].0, on[i].3.is_empty()),
            (Quantity, true),
            "record {i} said nothing: a Quantity with no identity"
        );
    }
    // equality is not identity: the same 7 stated in the input text (not the session's output) stays a Quantity
    let typed = pushed_records(&ids, 0..0, false, 4);
    assert_eq!(
        typed.iter().map(|r| r.1.clone()).collect::<Vec<_>>(),
        [3, 4, 7, 4].map(v)
    );
    assert!(
        typed.iter().all(|r| r.0 == Quantity && r.3.is_empty()),
        "a typed 7 equal to the offer is not its Result"
    );
    // spelled form: read 1 (largest) commits 3 * 4 and SPELL 1 2 EOW says it
    let mut ids: Vec<u32> = ["question", ":", "3", "and", "4", "?"].map(id).to_vec();
    ids.push(end);
    ids.extend(["answer", ":"].map(id));
    ids.extend([spell, c0 + 1, c0 + 2, eow]);
    ids.push(end);
    ids.extend(["and", "3", "?"].map(id));
    ids.push(end);
    ids.extend(["answer", ":"].map(id));
    let spelled = ids.iter().position(|&y| y == spell).unwrap();
    let on = pushed_records(&ids, spelled..spelled + 4, true, 4);
    assert_eq!(
        on.iter().map(|r| r.1.clone()).collect::<Vec<_>>(),
        [3, 4, 12, 3].map(v)
    );
    assert_eq!(
        (on[2].0, on[2].2, on[2].3.clone()),
        (Quantity, false, vec![(v(12), 0.5), (v(12), 0.5)]),
        "the spelled 12 is the two Results read 1's saying holds (3 * 4 and 4 * 3)"
    );
    for i in [0, 1, 3] {
        assert_eq!(
            (on[i].0, on[i].3.is_empty()),
            (Quantity, true),
            "record {i} said nothing: a Quantity with no identity"
        );
    }
    // mixed origin: the digits typed, only the end of the spelled word generated: not the session's 12
    let mixed = pushed_records(&ids, spelled + 3..spelled + 4, true, 4);
    assert_eq!(
        mixed.iter().map(|r| r.1.clone()).collect::<Vec<_>>(),
        [3, 4, 12, 3].map(v)
    );
    assert!(
        mixed.iter().all(|r| r.0 == Quantity && r.3.is_empty()),
        "a word only partly produced is not a Result"
    );
    // a checkpoint's numbers are read up to MAX_DIGITS decimal digits, and refused past it
    let mut j = numeric_cfg(0.0).to_json();
    let digits = qlm_block::execution_contracts::MAX_DIGITS;
    j["max_abs"] = "9".repeat(digits).into();
    assert!(NumericReadConfig::from_json(&j).is_ok());
    j["max_abs"] = "9".repeat(digits + 1).into();
    assert!(NumericReadConfig::from_json(&j).is_err());
    // the retired key: accepted and ignored when boolean, never written, refused otherwise
    let n = numeric_cfg(0.0);
    let mut j = n.to_json();
    assert!(j.get("bind_said_results").is_none());
    for b in [true, false] {
        j["bind_said_results"] = b.into();
        assert_eq!(NumericReadConfig::from_json(&j).unwrap(), n);
    }
    j["bind_said_results"] = 1.into();
    assert!(NumericReadConfig::from_json(&j)
        .unwrap_err()
        .contains("not a boolean"));
    let mut bad = n.to_json();
    bad["bind_said_result"] = true.into();
    assert!(NumericReadConfig::from_json(&bad)
        .unwrap_err()
        .contains("unknown field"));
}

#[path = "dependence/score.rs"]
mod score;
