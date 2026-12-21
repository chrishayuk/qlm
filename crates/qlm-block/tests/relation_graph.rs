//! The relation read on a composed session's graph: what it writes, what it reads, and what changes when an edge, a
//! value or a word does. The texts are invented, so no word brings a meaning with it.

use qlm_alu::{Alu, AluOp, Limits, Value};
use qlm_block::bench_data;
use qlm_block::compose::edit_request::{GraphEditError, GraphEditRequest};
use qlm_block::compose::*;
use qlm_block::invoke::Invocable;
use qlm_block::relation::*;
use qlm_block::*;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::Graph;
use std::sync::Arc;

type Session = ComposedSession<Arc<Model>>;

const WORDS: [&str; 10] = [
    "what", "is", "blick", "wug", "dax", "out", "of", "?", "tove", "mim",
];

fn model() -> Arc<Model> {
    Arc::new(bench_data::model(bench_data::Sizes::SMALL, false, 21))
}

/// The base words: [`WORDS`], then the numerals from 0.
fn vocabulary(m: &Model) -> Vec<String> {
    let numerals = (0..m.v - WORDS.len()).map(|n| n.to_string());
    WORDS
        .iter()
        .map(|w| w.to_string())
        .chain(numerals)
        .collect()
}

fn alu() -> Alu {
    Alu::new(Limits::bounded(64, 256))
}

fn caps() -> Vec<Invocable> {
    let set = qlm_block::quantity::supplied::set().unwrap();
    [AluOp::Add, AluOp::Sub]
        .iter()
        .map(|&o| set.get(o).unwrap().clone())
        .collect()
}

fn example(text: &str, answer: Option<i64>) -> Example {
    let words: Vec<String> = text.split(' ').map(String::from).collect();
    let quantities = (words.iter().enumerate())
        .filter_map(|(position, w)| {
            Some(Quantity {
                sentence: 0,
                position,
                value: numeral(w)?,
            })
        })
        .collect();
    Example {
        sentences: vec![words],
        quantities,
        goal: 0,
        answer: answer.map(Value::int),
    }
}

fn table(linking: Linking) -> RelationTable {
    let mut rows = vec![];
    for (a, b) in [(9, 4), (13, 8), (7, 2), (15, 11), (12, 5), (6, 1)] {
        rows.push(example(&format!("what is {a} blick {b} ?"), Some(a + b)));
        rows.push(example(&format!("what is {a} wug {b} ?"), Some(a - b)));
        rows.push(example(&format!("dax {b} out of {a} ?"), Some(a - b)));
        rows.push(example(&format!("tove {a} mim {b}"), None));
    }
    let config = LinkConfig {
        steps: 2,
        goal_origin: GoalOrigin::SentenceEnd,
        linking,
    };
    let bounds = FitBounds {
        iterations: 30,
        smoothing: 0.05,
        ridge: 0.1,
        max_quantities: 3,
    };
    fit_relations(&rows, &caps(), &alu(), config, bounds)
        .unwrap()
        .0
}

const OFFER: Offer = Offer {
    threshold: 0.6,
    max_quantities: 4,
    max_work: 1 << 40,
};

struct World {
    model: Arc<Model>,
    words: Vec<String>,
    table: RelationTable,
    step: Arc<RelationStep>,
}

impl World {
    fn new(linking: Linking) -> World {
        let model = model();
        let words = vocabulary(&model);
        let table = table(linking);
        let named = Words::new(words.clone(), model.end() as u32);
        let step = RelationStep::new(table.clone(), named, caps(), alu(), OFFER).unwrap();
        World {
            model,
            words,
            table,
            step: Arc::new(step),
        }
    }
    fn id(&self, w: &str) -> u32 {
        match w {
            "END" => self.model.end() as u32,
            _ => self.words.iter().position(|x| x == w).unwrap() as u32,
        }
    }
    fn session(&self, with_read: bool) -> Session {
        let step = PlacedStep {
            rows: false,
            reads: vec![],
            name: "relation".into(),
            from: "prediction/relation/below".into(),
            to: "prediction/relation".into(),
            op: StepOperator::Other(self.step.clone()),
        };
        let data = ComposeData {
            order: match with_read {
                true => order_of(0, [(Some(0), step)]).unwrap(),
                false => vec![],
            },
            ..Default::default()
        };
        let config = ComposeConfig {
            end: self.model.end() as u32,
            unk: None,
            stages: vec![],
            spell: None,
            top: vec![],
        };
        let c = Composition::new(config, data, self.model.v1()).unwrap();
        c.session(self.model.clone(), Policy::Threshold, 60)
            .unwrap()
    }
    fn say(&self, text: &str) -> Session {
        let mut s = self.session(true);
        self.push(&mut s, text);
        s
    }
    fn push(&self, s: &mut Session, text: &str) {
        for w in text.split(' ') {
            s.push_unscored(self.id(w)).unwrap();
        }
    }
    fn read(&self, g: &Graph) -> RelationRead {
        self.step.read(g).unwrap()
    }
    fn answer(&self, s: &Session) -> Result<i64, Silent> {
        let r = self.read(&s.document().graph()).offer;
        r.map(|(v, _, _)| v.to_string().parse().unwrap())
    }
}

fn both() -> [World; 2] {
    [Linking::OneWord, Linking::EachWord].map(World::new)
}

/// (from, relation, to, weight) of every role edge, the nodes by Token order: a word's Token index, or its mention's.
fn role_edges(g: &Graph) -> Vec<(usize, &'static str, usize, u64)> {
    let tokens = g.token_nodes();
    let mentions = g.types.get(MENTIONS);
    let index = |n: NodeId| {
        let owner = tokens.iter().position(|&t| t == n);
        owner.unwrap_or_else(|| {
            let t = g.incoming(n, mentions.unwrap())[0];
            tokens.iter().position(|&x| x == t).unwrap()
        })
    };
    let mut out = vec![];
    for n in 0..g.len() {
        for name in [BEFORE, AFTER] {
            for e in g.types.get(name).map_or(vec![], |r| g.edges(n, r).to_vec()) {
                out.push((index(n), name, index(e.dst), e.weight.to_bits()));
            }
        }
    }
    out.sort();
    out
}

#[test]
fn the_read_of_the_edges_is_the_array_read() {
    for w in both() {
        for text in ["what is 9 blick 4 ?", "dax 3 out of 17 ?", "tove 5 mim 6"] {
            let s = w.say(text);
            let got = w.read(&s.document().graph());
            let e = example(text, None);
            let links: Vec<_> = (e.quantities.iter())
                .map(|q| links_of(&w.table, &e, 0, Anchor::Quantity(q.position)))
                .collect();
            let values: Vec<Value> = e.quantities.iter().map(|q| q.value.clone()).collect();
            let goal = links_of(&w.table, &e, 0, Anchor::Goal);
            let want = readings(&w.table, &goal, &links, &values, &caps(), &alu());
            assert_eq!(got.readings.len(), want.len());
            for r in &want {
                let same = |x: &&Reading| (x.choice, &x.binding) == (r.choice, &r.binding);
                let x = got.readings.iter().find(same).unwrap();
                assert!((x.prob - r.prob).abs() < 1e-9, "{text}: {x:?} {r:?}");
            }
        }
    }
}

#[test]
fn the_answer_of_new_operands_gets_the_probability() {
    for w in both() {
        let mut s = w.say("what is 14 blick 3 ?");
        let mut plain = w.session(false);
        w.push(&mut plain, "what is 14 blick 3 ?");
        let below = plain.next_log_probs().unwrap();
        let lp = s.next_log_probs().unwrap();
        let (value, id, p) = w.read(&s.document().graph()).offer.unwrap();
        assert_eq!((value, id), (Value::int(17), w.id("17")));
        assert!((lp.iter().map(|x| x.exp()).sum::<f64>() - 1.0).abs() < 1e-9);
        let want = (1.0 - p) * below[id as usize].exp() + p;
        assert!((lp[id as usize].exp() - want).abs() < 1e-12);
    }
}

#[test]
fn a_text_that_asks_nothing_leaves_the_distribution_bit_identical() {
    for w in both() {
        let text = "tove 14 mim 3";
        let (mut s, mut plain) = (w.say(text), w.session(false));
        w.push(&mut plain, text);
        assert_eq!(w.answer(&s), Err(Silent::AsksNothing));
        assert_eq!(s.next_log_probs().unwrap(), plain.next_log_probs().unwrap());
        // without the step nothing of it is on the graph
        let g = plain.document().graph();
        assert!([BEFORE, AFTER, MENTIONS]
            .iter()
            .all(|r| g.types.get(r).is_none()));
    }
}

/// Order is what an edge says: exchanging the two operands' edges exchanges them in the program. Rewriting the same
/// edges as they were changes nothing.
#[test]
fn exchanging_the_role_edges_exchanges_the_operands() {
    use qlm_block::cycle::{apply_writes, GraphWrite, Place};
    for w in both() {
        let s = w.say("dax 3 out of 17 ?");
        assert_eq!(w.answer(&s), Ok(14));
        let live = s.document().graph().clone();
        let mentions = w.read(&live).observed.mentions;
        let edit = |to: [NodeId; 2]| {
            let mut g = live.clone();
            let mut writes = vec![];
            let edge = |from, relation: &str, to, weight| GraphWrite::Edge {
                from: Place::Node(from),
                relation: relation.into(),
                to: Place::Node(to),
                weight,
            };
            let moved = |m: NodeId| match mentions.iter().position(|&x| x == m) {
                Some(i) => to[i],
                None => m,
            };
            for (name, sources) in [
                (BEFORE, mentions.clone()),
                (AFTER, live.token_nodes().to_vec()),
            ] {
                let rel = live.types.get(name).unwrap();
                for &n in sources.iter().filter(|&&n| !live.edges(n, rel).is_empty()) {
                    writes.push(GraphWrite::RemoveEdges {
                        from: Place::Node(n),
                        relation: name.into(),
                    });
                }
                for &n in &sources {
                    for e in live.edges(n, rel) {
                        writes.push(edge(moved(n), name, moved(e.dst), e.weight));
                    }
                }
            }
            apply_writes(&mut g, None, &writes).unwrap();
            w.read(&g).readings[0].answer.clone()
        };
        assert_eq!(
            edit([mentions[1], mentions[0]]),
            Some(Value::int(-14)),
            "exchanged"
        );
        assert_eq!(
            edit([mentions[0], mentions[1]]),
            Some(Value::int(14)),
            "the sham"
        );
    }
}

/// A quantity edited after later words linked to it keeps those links, and the answer follows its value.
#[test]
fn an_edited_quantity_changes_the_answer_and_keeps_its_links() {
    for w in both() {
        let mut s = w.say("dax 3 out of 17 ?");
        let mention = w.read(&s.document().graph()).observed.mentions[0];
        let before = w.read(&s.document().graph()).observed.links;
        let value = Value::int(5);
        s.apply_graph_edit(GraphEditRequest::MentionValue { mention, value })
            .unwrap();
        assert_eq!(w.read(&s.document().graph()).observed.links, before);
        assert_eq!(w.answer(&s), Ok(12));
        assert_eq!(s.replay_difference().unwrap(), None);
    }
}

/// The program follows the cue word's Token, and a matched edit of another word leaves the answer.
#[test]
fn editing_the_cue_word_changes_the_program_and_editing_another_does_not() {
    for w in both() {
        let edited = |at: usize, to: &str| {
            let mut s = w.say("what is 9 blick 4 ? END");
            let node = s.document().graph().token_nodes()[at];
            let token = w.id(to);
            s.apply_graph_edit(GraphEditRequest::TokenSet { node, token })
                .unwrap();
            w.answer(&s)
        };
        assert_eq!(w.answer(&w.say("what is 9 blick 4 ? END")), Ok(13));
        assert_eq!(edited(3, "wug"), Ok(5));
        assert_eq!(edited(0, "is"), Ok(13), "the sham");
    }
}

/// A word edit replays the document, so every role edge of the sentence is as if it had been written that way, also
/// between Tokens the edit did not touch.
#[test]
fn a_word_edit_rewrites_the_role_edges_of_the_whole_sentence() {
    for w in both() {
        let mut s = w.say("dax tove 3 mim blick 9 ? END what");
        let node = s.document().graph().token_nodes()[4];
        let was = role_edges(&s.document().graph());
        let token = w.id("6");
        s.apply_graph_edit(GraphEditRequest::TokenSet { node, token })
            .unwrap();
        let fresh = w.say("dax tove 3 mim 6 9 ? END what");
        let now = role_edges(&s.document().graph());
        assert_eq!(now, role_edges(&fresh.document().graph()));
        // "?" and 3: neither was edited, and a quantity stands between them in another way than before
        let link = |edges: &[(usize, &str, usize, u64)]| {
            (edges.iter().find(|e| (e.0, e.1, e.2) == (6, AFTER, 2)))
                .unwrap()
                .3
        };
        assert_eq!(link(&was), link(&now), "9 stood between them already");
        let link = |edges: &[(usize, &str, usize, u64)]| {
            (edges.iter().find(|e| (e.0, e.1, e.2) == (5, BEFORE, 3)))
                .unwrap()
                .3
        };
        assert_ne!(link(&was), link(&now), "6 now stands between mim and 9");
        assert_eq!(s.replay_difference().unwrap(), None);
        // the other way is refused: a word that says a quantity is not edited away
        let node = s.document().graph().token_nodes()[4];
        let token = w.id("blick");
        let epoch = s.epoch();
        let refused = s.apply_graph_edit(GraphEditRequest::TokenSet { node, token }.at(epoch));
        assert!(
            matches!(refused, Err(GraphEditError::MentionsQuantity { .. })),
            "{refused:?}"
        );
    }
}

#[test]
fn the_graph_is_the_same_whether_or_not_it_is_read_and_on_replay() {
    for w in both() {
        let text = "what is 9 blick 4 ? END 13 END dax 2 out of 8";
        let quiet = w.say(text);
        let mut read = w.session(true);
        for t in text.split(' ') {
            read.next_log_probs().unwrap();
            read.push_unscored(w.id(t)).unwrap();
        }
        let (a, b) = (
            quiet.document().graph().clone(),
            read.document().graph().clone(),
        );
        assert_eq!(a.first_difference(&b, &|_| false), None);
        assert_eq!(quiet.replay_difference().unwrap(), None);
        assert_eq!(quiet.unclassified_types(), Vec::<String>::new());
        // every edge leaves the later of its two ends
        assert_eq!(
            role_edges(&a).len(),
            4 * 2 + 3 * 2,
            "each quantity to each word of its sentence"
        );
        assert!(role_edges(&a).iter().all(|e| e.0 > e.2));
        // sentences do not link to each other
        assert!(role_edges(&a).iter().all(|e| (e.0 < 7) == (e.2 < 7)));
    }
}

#[test]
fn an_unknown_cue_is_ambiguous_or_silent_and_bounds_are_kept() {
    let w = World::new(Linking::OneWord);
    let s = w.say("what is 1 blick 2 wug 3 mim 4 dax 5");
    assert_eq!(w.answer(&s), Err(Silent::TooMany { found: 5, limit: 4 }));
    assert_eq!(
        w.read(&w.session(true).document().graph()).offer,
        Err(Silent::NoText)
    );
    let make = |offer| {
        let words = Words::new(w.words.clone(), w.model.end() as u32);
        RelationStep::new(w.table.clone(), words, caps(), alu(), offer)
    };
    for bad in [0.5, 1.1, f64::NAN] {
        assert!(make(Offer {
            threshold: bad,
            ..OFFER
        })
        .is_err());
    }
    assert!(make(Offer {
        max_quantities: 0,
        ..OFFER
    })
    .is_err());
    let tight = make(Offer {
        max_work: 1,
        ..OFFER
    })
    .unwrap();
    let s = w.say("what is 9 blick 4 ?");
    let offer = tight.read(&s.document().graph()).unwrap().offer;
    assert!(
        matches!(offer, Err(Silent::Work { limit: 1, .. })),
        "{offer:?}"
    );
    // the answer is no word of the vocabulary
    let s = w.say("dax 9 out of 4 ?");
    assert_eq!(w.answer(&s), Err(Silent::Unsayable(Value::int(-5))));
}
