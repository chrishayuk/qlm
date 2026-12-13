//! The numeric read's offers on the working graph (contract: lifetime, expiry, lazy = eager, exactly once).
use super::*;
use std::cell::Cell;
use std::rc::Rc;

/// Scores every derivation 0 and counts its `begin` calls.
struct Counting(Rc<Cell<usize>>);
impl ReadPolicy for Counting {
    fn begin(&mut self, _: &str) -> Result<(), String> {
        self.0.set(self.0.get() + 1);
        Ok(())
    }
    fn score(
        &mut self,
        _: &QuantityState,
        _: &[Derivation],
        new: Range<usize>,
    ) -> Result<Vec<f64>, String> {
        Ok(vec![0.0; new.len()])
    }
}

fn session(
    max_offered: Option<usize>,
) -> (ComposedSession<Arc<Model>>, Rc<Cell<usize>>, Arc<Model>) {
    let m = model();
    let mut n = numeric_cfg(100.0);
    n.max_offered = max_offered;
    let c = Composition::new(
        config(&m, vec![TopStageConfig::Numeric(n)]),
        data(&m, true),
        m.v1(),
    )
    .unwrap();
    let count = Rc::new(Cell::new(0));
    let pol = Box::new(Counting(count.clone()));
    let s = c
        .session_with(m.clone(), Policy::Threshold, 64, Some(pol))
        .unwrap();
    (s, count, m)
}

/// Everything the graph holds that a reader can address by name: per node its kind, provenance, attributes and
/// one-value rows, and every edge by relation name.
fn dump(s: &ComposedSession<Arc<Model>>) -> Vec<String> {
    let g = s.document().graph();
    let attrs = [
        "value",
        "sentence",
        "position",
        "level",
        "status/committed",
        "status/expired",
        "rejected",
        "said_value",
        "length",
    ];
    let rows = [
        NUMERIC_READ,
        NUMERIC_CONTINUES,
        NUMERIC_ANSWERED,
        NUMERIC_POSTERIOR,
        NUMERIC_KEPT,
        SPELL_LENGTH,
    ];
    (0..g.len())
        .map(|n| {
            let a: Vec<String> = (attrs.iter())
                .filter_map(|x| Some(format!("{x}={:?}", g.attr(n, g.types.get(x)?)?)))
                .collect();
            let r: Vec<String> = (rows.iter())
                .filter_map(|x| Some(format!("{x}={:?}", g.dense(n, g.types.get(x)?)?)))
                .collect();
            let e: Vec<String> = (g.out_edges(n).iter())
                .map(|e| {
                    format!(
                        "{}->{:?}@{}",
                        g.types.name(e.rel),
                        e.dst,
                        e.weight.to_bits()
                    )
                })
                .collect();
            format!(
                "{n:?} {:?} {:?} {a:?} {r:?} {e:?}",
                g.kind(n),
                g.provenance(n).map(|p| (p.mode, &p.op))
            )
        })
        .collect()
}

fn documents(m: &Model) -> Vec<Vec<u32>> {
    let spell = m.v1() as u32;
    let (eow, d) = (spell + 1, |c: u32| spell + 2 + c);
    let head: Vec<u32> = ["question", ":", "3", "and", "4", "?"].map(id).to_vec();
    let ask = |tail: &[u32]| {
        let mut v = head.clone();
        v.push(m.end() as u32);
        v.extend(["answer", ":"].map(id));
        v.extend_from_slice(tail);
        v.push(id("how"));
        v.push(id("many"));
        v
    };
    vec![
        // a value word the read offers; a word it does not
        ask(&[id("7")]),
        ask(&[id("and")]),
        // a spelled value the read offers (12 = 3 * 4), one it does not, and a prefix that leaves its values
        ask(&[spell, d(1), d(2), eow]),
        ask(&[spell, d(4), d(5), eow]),
        ask(&[spell, d(1), d(0), d(0), eow]),
        // a signed value: the sign word, then the magnitude spelled (-1 = 3 - 4)
        ask(&[id("-"), spell, d(1), eow]),
        // the sign word, then a word that is no magnitude; the sign word twice
        ask(&[id("-"), id("and")]),
        ask(&[id("-"), id("-"), id("7")]),
        // two questions in one document
        [ask(&[id("7")]), ask(&[spell, d(1), d(2), eow])].concat(),
    ]
}

/// V2. A document pushed without reading and the same document read at every position hold the same graph, the
/// same traces and the same next distribution, and call the policy the same number of times; so does one read
/// three times at every position (exactly once per word start).
#[test]
fn lazy_and_eager_reads_leave_the_same_graph() {
    let m = model();
    for (k, doc) in documents(&m).iter().enumerate() {
        let (mut read, n_read, _) = session(None);
        let (mut pushed, n_pushed, _) = session(None);
        let (mut thrice, n_thrice, _) = session(None);
        for &t in doc {
            read.next_log_probs().unwrap();
            read.push_unscored(t).unwrap();
            pushed.push_unscored(t).unwrap();
            let a = thrice.next_log_probs().unwrap();
            thrice.next_log_probs().unwrap();
            let c = thrice.next_log_probs().unwrap();
            assert_eq!(bits(&a), bits(&c), "document {k}: a repeated read differs");
            thrice.push_unscored(t).unwrap();
        }
        assert_eq!(dump(&pushed), dump(&read), "document {k}");
        assert_eq!(dump(&thrice), dump(&read), "document {k}");
        assert_eq!(n_pushed.get(), n_read.get(), "document {k}");
        assert_eq!(n_thrice.get(), n_read.get(), "document {k}");
        assert_eq!(read.numeric_reads(), n_read.get());
        let said = |s: &ComposedSession<Arc<Model>>| {
            (s.traces().iter())
                .map(|t| {
                    (
                        t.position,
                        t.value.clone(),
                        t.lam.to_bits(),
                        t.support.clone(),
                    )
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(said(&pushed), said(&read), "document {k}");
        assert_eq!(pushed.words(), read.words());
        assert_eq!(
            bits(&pushed.next_log_probs().unwrap()),
            bits(&read.next_log_probs().unwrap()),
            "document {k}"
        );
        assert_eq!(read.document().graph().open_regions(), 0);
    }
}

fn bits(x: &[f64]) -> Vec<u64> {
    x.iter().map(|y| y.to_bits()).collect()
}

fn flag(s: &ComposedSession<Arc<Model>>, n: qlm_wgraph::basics::NodeId, a: &str) -> bool {
    let g = s.document().graph();
    (g.types.get(a)).is_some_and(|t| g.attr(n, t) == Some(&qlm_alu::Value::Bool(true)))
}

/// The offer's lifetime is the expression: it is active across the sign word and through the spelled magnitude,
/// and expires at the word's end. V1: no edge is left to an expired Result. V3: expiry is its own mark; nothing
/// is rejected, and the committed selection is untouched. The signed value has its trace and its saying.
#[test]
fn an_offer_lives_through_a_signed_spelled_value_and_then_expires() {
    let (mut s, _, m) = session(None);
    let spell = m.v1() as u32;
    for t in ["question", ":", "3", "and", "4", "?"].map(id) {
        s.push_unscored(t).unwrap();
    }
    s.push_unscored(m.end() as u32).unwrap();
    for t in ["answer", ":"].map(id) {
        s.push_unscored(t).unwrap();
    }
    s.next_log_probs().unwrap();
    let active = |s: &ComposedSession<Arc<Model>>| {
        let g = s.document().graph();
        let offer = g.types.get(NUMERIC_OFFER).unwrap();
        (g.token_nodes().iter().enumerate())
            .flat_map(|(i, &n)| g.edges(n, offer).into_iter().map(move |e| (i, e.dst)))
            .collect::<Vec<_>>()
    };
    let candidates = |s: &ComposedSession<Arc<Model>>, goal| {
        let g = s.document().graph();
        g.edges(goal, g.types.get("candidate").unwrap())
            .iter()
            .map(|e| e.dst)
            .collect::<Vec<_>>()
    };
    let at = s.words().len();
    let offers = active(&s);
    assert_eq!(offers.len(), 1);
    let (holder, goal) = offers[0];
    assert_eq!(holder, at - 1);
    let all = candidates(&s, goal);
    assert_eq!(all.len(), 10);
    // candidates: one committed selection, the rest neither committed, rejected nor expired
    let committed: Vec<_> = (all.iter().copied())
        .filter(|&n| flag(&s, n, "status/committed"))
        .collect();
    assert_eq!(committed.len(), 1);
    assert!(all
        .iter()
        .all(|&n| !flag(&s, n, "status/expired") && !flag(&s, n, "rejected")));
    // the sign word: the offer moves to its Token and stays whole
    s.push(id("-")).unwrap();
    assert_eq!(active(&s), [(at, goal)]);
    assert_eq!(candidates(&s, goal), all);
    {
        let g = s.document().graph();
        let n = g.token_nodes()[at];
        assert!(g
            .dense(n, g.types.get(NUMERIC_CONTINUES).unwrap())
            .is_some());
    }
    assert!(s.traces().is_empty());
    // the magnitude, spelled: still active inside the word
    s.push(spell).unwrap();
    s.push(spell + 2 + 1).unwrap();
    assert_eq!(active(&s), [(at, goal)]);
    assert_eq!(candidates(&s, goal), all);
    assert!(all.iter().all(|&n| !flag(&s, n, "status/expired")));
    s.push(spell + 1).unwrap();
    // the word ended: the value was said, and the offer expired
    let t = s.traces();
    assert_eq!((t.len(), t[0].position, t[0].value.as_str()), (1, at, "-1"));
    assert!(active(&s).is_empty());
    assert_eq!(candidates(&s, goal), committed);
    let g = s.document().graph();
    for &n in &all {
        if g.kind(n) != Some(qlm_wgraph::NodeKind::Result) {
            continue;
        }
        let (c, x) = (
            flag(&s, n, "status/committed"),
            flag(&s, n, "status/expired"),
        );
        assert!(c != x, "a Result is committed or expired, not both");
        assert!(!flag(&s, n, "rejected"), "expiry is not rejection");
        assert_eq!(c, committed.contains(&n));
    }
    for goal in g.nodes_of(qlm_wgraph::NodeKind::Goal) {
        assert!(g
            .out_edges(goal)
            .iter()
            .all(|e| !flag(&s, e.dst, "status/expired")));
    }
    // the saying spans the sign word and the magnitude, and responds to the read's Goal
    let first = g.token_nodes()[at];
    assert_eq!(
        g.attr(first, g.types.get("length").unwrap()),
        Some(&qlm_alu::Value::Int(2.into()))
    );
    assert_eq!(
        g.edges(first, g.types.get("responds_to").unwrap())[0].dst,
        goal
    );
}

/// A checkpoint-declared budget of offered nodes: the read that would pass it is refused by name, nothing is
/// written, no region is left open and the session goes on.
#[test]
fn the_declared_budget_of_offered_nodes_refuses_the_read_by_name() {
    let (mut s, _, _) = session(Some(4));
    for t in ["question", ":"].map(id) {
        s.push_unscored(t).unwrap();
    }
    // one record: the read keeps its Goal and the record (2 nodes)
    s.push_unscored(id("3")).unwrap();
    s.push_unscored(id("and")).unwrap();
    assert_eq!(offered_nodes(&s.document().graph()), 2);
    s.push_unscored(id("4")).unwrap();
    assert_eq!(offered_nodes(&s.document().graph()), 4);
    let before = dump(&s);
    // two records: 10 derivations
    let e = s.next_log_probs().unwrap_err();
    assert!(e.contains("budget of 4 offered nodes"), "{e}");
    let e = s.push_unscored(id("?")).unwrap_err();
    assert!(e.contains("budget of 4 offered nodes"), "{e}");
    assert_eq!(dump(&s), before);
    assert_eq!(s.document().graph().open_regions(), 0);
    assert!(!s.broken());
}
