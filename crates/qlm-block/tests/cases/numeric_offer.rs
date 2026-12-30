//! The numeric read's offers on the working graph (contract: lifetime, expiry, lazy = eager, exactly once).
use super::*;
use qlm_block::DerivationPolicy;
use std::cell::Cell;
use std::rc::Rc;

/// Scores every derivation 0 and counts its `begin` calls.
struct Counting(Rc<Cell<usize>>);
impl ReadPolicy for Counting {
    /// A new count (a reconstruction's begins are not this session's).
    fn initial(&self) -> Box<dyn ReadPolicy> {
        Box::new(Counting(Rc::new(Cell::new(0))))
    }
    fn begin(&mut self, _: &str) -> Result<(), String> {
        self.0.set(self.0.get() + 1);
        Ok(())
    }
}

impl DerivationPolicy for Counting {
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

/// Everything the graph holds: per node its kind and provenance, every attribute and every dense row of every
/// declared type (multi-value rows included: the spelled words', the slot memory's, any other step's), and
/// every edge by relation name with its weight's bits.
fn dump(s: &ComposedSession<Arc<Model>>) -> Vec<String> {
    let g = s.document().graph();
    let types: Vec<u16> = (0..g.types.len() as u16).collect();
    (0..g.len())
        .map(|n| {
            let a: Vec<String> = (types.iter())
                .filter_map(|&t| Some(format!("{}={:?}", g.types.name(t), g.attr(n, t)?)))
                .collect();
            let r: Vec<String> = (types.iter())
                .filter_map(|&t| {
                    let bits: Vec<u64> = g.dense(n, t)?.iter().map(|x| x.to_bits()).collect();
                    Some(format!("{}={bits:?}", g.types.name(t)))
                })
                .collect();
            let e: Vec<String> = (g.outgoing(n).as_slice().iter())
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
        assert_eq!(pushed.words().unwrap(), read.words().unwrap());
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

fn flag(s: &ComposedSession<Arc<Model>>, n: qlm_block::state::NodeId, a: &str) -> bool {
    let g = s.document().graph();
    (g.types.get(a)).is_some_and(|t| g.attr(n, t) == Some(&qlm_alu::Value::Bool(true)))
}

/// The offer's lifetime is the expression: it is active across the sign word and through the spelled magnitude,
/// and expires at the word's end. V1: no edge is left to an expired Result. V3: expiry is its own mark; nothing
/// is rejected or committed (commitment is deferred): the Results the signed saying expresses are held by it, the
/// rest expire. The signed value has its trace and its saying.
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
    let at = s.words().unwrap().len();
    let offers = active(&s);
    assert_eq!(offers.len(), 1);
    let (holder, goal) = offers[0];
    assert_eq!(holder, at - 1);
    let all = candidates(&s, goal);
    assert_eq!(all.len(), 10);
    // candidates: none committed (commitment is deferred), none rejected nor expired
    assert!(all.iter().all(|&n| !flag(&s, n, "status/committed")));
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
        let w = g.edges(n, g.types.get(NUMERIC_OFFER).unwrap())[0].weight;
        assert!(w > 0.0 && w < 1.0, "the continuation's posterior weight");
    }
    assert!(flag(
        &s,
        s.document().graph().token_nodes()[at],
        NUMERIC_CONTINUES
    ));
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
    assert!(
        candidates(&s, goal).is_empty(),
        "the ended offer keeps no edge"
    );
    let g = s.document().graph();
    let expresses = g.types.get("expresses").unwrap();
    for &n in &all {
        if g.kind(n) != Some(qlm_block::state::NodeKind::Result) {
            continue;
        }
        let (h, x) = (
            !g.incoming(n, expresses).is_empty(),
            flag(&s, n, "status/expired"),
        );
        assert!(
            h != x,
            "a Result is held by the saying or expired, not both"
        );
        assert!(!flag(&s, n, "status/committed"));
        assert!(!flag(&s, n, "rejected"), "expiry is not rejection");
    }
    for goal in g.nodes_of(qlm_block::state::NodeKind::Goal) {
        assert!(g
            .outgoing(goal)
            .as_slice()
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

/// A read holds its records while its offer is active, not only to the next push: across a sign word and a spelled
/// magnitude, an edit of a held mention is refused (typed: the offer's Goal) though the position is not read, while a
/// mention outside the read's frame stays editable; once the word ends and the offer expires, the same edit is
/// accepted.
#[test]
fn a_held_mention_is_editable_once_its_offer_expires() {
    use qlm_block::compose::edit_request::{GraphEditError, GraphEditRequest as R};
    use qlm_block::compose::graph_edit::{MentionEditError, OpenRead};
    let (mut s, _, m) = session(None);
    let (spell, end) = (m.v1() as u32, m.end() as u32);
    let earlier = ["question", ":", "7", "?"].map(id);
    let next = [":", "7"].map(id);
    let question = ["question", ":", "3", "and", "4", "?"].map(id);
    let doc = [
        &earlier[..],
        &[end, id("answer")],
        &next,
        &[end],
        &question,
        &[end, id("answer"), id(":")],
    ]
    .concat();
    for t in doc {
        s.next_log_probs().unwrap();
        s.push_unscored(t).unwrap();
    }
    s.next_log_probs().unwrap();
    s.push(id("-")).unwrap();
    // the sign word: the offer continues, and its position is not read
    let (mut held, mut free) = (Vec::new(), Vec::new());
    for x in s.mentions() {
        match s.apply_graph_edit(R::MentionValue {
            mention: x.node,
            value: "5".parse().unwrap(),
        }) {
            Err(GraphEditError::Mention(MentionEditError::Held(h))) => {
                assert!(matches!(h.by, OpenRead::Offer { .. }), "{h}");
                held.push(x.node);
            }
            Ok(()) => free.push(x.node),
            Err(e) => panic!("{e}"),
        }
    }
    assert!(!held.is_empty(), "the offer holds the question's mentions");
    assert!(
        !free.is_empty(),
        "an earlier frame's mention stays editable during the open read"
    );
    // the magnitude, spelled: still held inside the word
    let said = s.traces().len();
    s.push(spell).unwrap();
    s.push(spell + 2 + 1).unwrap();
    assert!(matches!(
        s.apply_graph_edit(R::MentionValue {
            mention: held[0],
            value: "5".parse().unwrap()
        }),
        Err(GraphEditError::Mention(MentionEditError::Held(_)))
    ));
    s.push(spell + 1).unwrap();
    // the word ended, the value was said, and the offer expired: the same edits are accepted
    assert_eq!(s.traces().len(), said + 1);
    for &x in &held {
        s.apply_graph_edit(R::MentionValue {
            mention: x,
            value: "5".parse().unwrap(),
        })
        .unwrap();
    }
    assert_eq!(s.graph_edits().len(), free.len() + held.len());
    s.next_log_probs().unwrap();
}

/// A budget that the model declares, of offered nodes: the read that would pass it is refused by name, nothing is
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

/// The ids of the spelled word of the third document. The room is not taken away at them: a spelled word's room
/// outside its region is asked once, at SPELL, by the open vocabulary's own contract (the base story session
/// cannot be asked while the word's region is open), so it is not this step's to refuse.
const INSIDE: fn(usize, usize) -> bool = |k, i| k == 2 && i < 4;

/// V4. No push is refused part-way by the read's state. The settlement writes attributes, edges and removals
/// only: no dense value outside a region. So, at every level of dense room from none upwards, a pushed id is
/// either refused with the graph exactly as it was (by the part of the push that needs the room: the base
/// model's Token rows, or the read's own mark) or accepted whole; the session is never broken, and the document
/// ends on the same graph as one never disturbed. And the edges a saying adds to a Token that already exists
/// are checked before the push changes anything.
#[test]
fn a_push_is_refused_whole_or_accepted_whole() {
    let m = model();
    let spell = m.v1() as u32;
    let prompt: Vec<u32> = ["question", ":", "3", "and", "4", "?"].map(id).to_vec();
    let lead = |s: &mut ComposedSession<Arc<Model>>| {
        for &t in &prompt {
            s.push_unscored(t).unwrap();
        }
        s.push_unscored(m.end() as u32).unwrap();
        for t in ["answer", ":"].map(id) {
            s.push_unscored(t).unwrap();
        }
    };
    // an answer word; the sign word and its magnitude; a spelled value
    let tails = [
        vec![id("7"), id("how")],
        vec![id("-"), id("7"), id("how")],
        vec![spell, spell + 2 + 1, spell + 2 + 2, spell + 1, id("how")],
    ];
    for (k, tail) in tails.iter().enumerate() {
        let (mut whole, _, _) = session(None);
        lead(&mut whole);
        for &t in tail {
            whole.push_unscored(t).unwrap();
        }
        let (mut s, _, _) = session(None);
        lead(&mut s);
        for (i, &t) in tail.iter().enumerate() {
            // the read of this word start is made first (a push makes it otherwise, and it stays made when
            // the id is then refused: checked below, without it)
            s.next_log_probs().unwrap();
            if INSIDE(k, i) {
                s.push_unscored(t).unwrap();
                continue;
            }
            let full = s.document().graph().state_budgets().unwrap();
            let used = s.document().graph().dense_values();
            let (mut free, mut refusals) = (0, 0);
            loop {
                let before = dump(&s);
                s.document()
                    .graph_mut()
                    .set_state_budgets(qlm_block::state::StateBudgets {
                        max_dense_values: used + free,
                        ..full
                    });
                let r = s.push_unscored(t);
                assert!(!s.broken(), "{k}/{i} with {free} free: {r:?}");
                match r {
                    Ok(()) => break,
                    Err(_) => assert_eq!(dump(&s), before, "{k}/{i} with {free} free"),
                }
                refusals += 1;
                free += 1;
                assert!(free < 100_000, "{k}/{i}: never accepted");
            }
            s.document().graph_mut().set_state_budgets(full);
            // (SPELL and the characters write inside the word's region: they need no room outside it)
            assert!(
                refusals > 0 || k == 2 || i > 0,
                "{k}/{i}: the room was never short"
            );
        }
        assert_eq!(dump(&s), dump(&whole), "document {k}");
        // pushed without reading: an id refused for room (the read of its word start included) changes nothing and
        // the session goes on. Each squeeze is tried on a copy of the document so far (the budgets a squeeze sets
        // are outside the session's log: the document itself is pushed under its own budgets), and the document
        // ends on the same graph
        let (mut s, _, _) = session(None);
        lead(&mut s);
        for (i, &t) in tail.iter().enumerate() {
            if !INSIDE(k, i) {
                let (mut copy, _, _) = session(None);
                lead(&mut copy);
                for &u in &tail[..i] {
                    copy.push_unscored(u).unwrap();
                }
                let full = copy.document().graph().state_budgets().unwrap();
                let used = copy.document().graph().dense_values();
                let mut free = 0;
                loop {
                    let before = dump(&copy);
                    let room = qlm_block::state::StateBudgets {
                        max_dense_values: used + free,
                        ..full
                    };
                    copy.document().graph_mut().set_state_budgets(room);
                    let r = copy.push_unscored(t);
                    assert!(!copy.broken(), "{k}/{i} with {free} free: {r:?}");
                    if r.is_ok() {
                        break;
                    }
                    assert_eq!(
                        dump(&copy),
                        before,
                        "{k}/{i} with {free} free: refused whole"
                    );
                    assert_eq!(copy.document().graph().open_regions(), 0);
                    free += 1;
                    assert!(free < 100_000, "{k}/{i}: never accepted");
                }
            }
            s.push_unscored(t).unwrap();
        }
        assert_eq!(
            dump(&s),
            dump(&whole),
            "document {k}, pushed without reading"
        );
    }
    // the read's own mark: refused at the read by name, nothing written, and made once the room is back
    let (mut s, calls, _) = session(None);
    lead(&mut s);
    let full = s.document().graph().state_budgets().unwrap();
    let (before, n) = (dump(&s), calls.get());
    let used = s.document().graph().dense_values();
    s.document()
        .graph_mut()
        .set_state_budgets(qlm_block::state::StateBudgets {
            max_dense_values: used,
            ..full
        });
    let e = s.next_log_probs().unwrap_err();
    assert!(e.contains("no room for the read's state"), "{e}");
    assert_eq!((dump(&s), calls.get()), (before, n));
    assert_eq!(s.document().graph().open_regions(), 0);
    s.document().graph_mut().set_state_budgets(full);
    s.next_log_probs().unwrap();
    assert_eq!(calls.get(), n + 1);
    // a saying's edges on the sign word's Token (it exists when the magnitude is pushed): short by one edge,
    // the magnitude is refused before anything changes
    s.push_unscored(id("-")).unwrap();
    let (before, n) = (dump(&s), calls.get());
    let edges = {
        let g = s.document().graph();
        g.outgoing(*g.token_nodes().last().unwrap())
            .as_slice()
            .len()
    };
    s.document()
        .graph_mut()
        .set_state_budgets(qlm_block::state::StateBudgets {
            max_edges: edges + 1,
            ..full
        });
    let e = s.push_unscored(id("7")).unwrap_err();
    assert!(e.contains("no room for the read's state"), "{e}");
    assert_eq!((dump(&s), calls.get()), (before, n));
    assert!(!s.broken());
    s.document().graph_mut().set_state_budgets(full);
    s.push_unscored(id("7")).unwrap();
}

/// No reader of committed quantity state returns an offered or an expired Result. The readers are the status
/// index (`with_attr` on `status/committed`) and a Goal's answer distribution after its offer ended
/// ([`qlm_block::quantity::graph::answer_values`]). While the offer is active the Goal's distribution is the
/// offer's (every candidate). Commitment is deferred, so the status index is empty and an ended offer answers
/// nothing: what survives is reached from a saying, never from committed state.
#[test]
fn no_reader_of_committed_state_returns_an_offered_or_expired_result() {
    use qlm_block::quantity::graph::{answer_values, QuantityTypes};
    let (mut s, _, m) = session(None);
    for t in ["question", ":", "3", "and", "4", "?"].map(id) {
        s.push_unscored(t).unwrap();
    }
    s.push_unscored(m.end() as u32).unwrap();
    for t in ["answer", ":"].map(id) {
        s.push_unscored(t).unwrap();
    }
    s.next_log_probs().unwrap();
    let check = |s: &ComposedSession<Arc<Model>>, active: bool| {
        let g = s.document().graph();
        let t = QuantityTypes::lookup(&g).unwrap();
        let committed = g.with_attr(t.committed, &qlm_alu::Value::Bool(true));
        assert!(
            committed.is_empty(),
            "commitment is deferred: nothing is committed"
        );
        let goals = g.nodes_of(qlm_block::state::NodeKind::Goal);
        let offered: Vec<_> = (goals.iter())
            .flat_map(|&goal| g.edges(goal, t.candidate))
            .map(|e| e.dst)
            .filter(|n| {
                g.kind(*n) == Some(qlm_block::state::NodeKind::Result) && !committed.contains(n)
            })
            .collect();
        assert_eq!(
            !offered.is_empty(),
            active,
            "uncommitted candidates only while an offer is active"
        );
        if !active {
            // every Goal answers with what it asked for alone: nothing, as it asks for nothing
            for &goal in &goals {
                let asked: Vec<_> = (g.edges(goal, t.asked).iter())
                    .filter_map(|e| g.attr(e.dst, t.value).cloned())
                    .collect();
                let answers: Vec<_> = (answer_values(&g, goal, &t).into_iter())
                    .map(|a| a.0)
                    .collect();
                assert_eq!(answers, asked);
            }
        }
        // an expired Result is reached by no edge of any node but what was derived from it, and the record of a
        // saying (`expresses`, from a Token): that is provenance, not an offer
        for n in 0..g.len() {
            for e in g.outgoing(n).as_slice() {
                let dst_expired = flag(s, e.dst, "status/expired");
                assert!(
                    !dst_expired
                        || e.rel == t.derived_from && flag(s, n, "status/expired")
                        || e.rel == t.expresses
                            && g.kind(n) == Some(qlm_block::state::NodeKind::Token)
                );
            }
        }
    };
    check(&s, true);
    s.push_unscored(id("7")).unwrap();
    check(&s, false);
    s.push_unscored(id("how")).unwrap();
    check(&s, false);

    // VINDEX's case, under deferred commitment: a saying expresses Results and holds them (-1, signed and
    // spelled). The word's end ends the offer but does not expire them; they are not committed state, and no
    // reader of committed state or of offers returns them.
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
    check(&s, true);
    for t in [id("-"), spell, spell + 2 + 1, spell + 1] {
        s.push(t).unwrap();
    }
    assert_eq!(s.traces().last().unwrap().value, "-1");
    check(&s, false);
    let g = s.document().graph();
    let t = QuantityTypes::lookup(&g).unwrap();
    let said = (g.token_nodes().iter().copied())
        .find(|&n| g.attr(n, t.said_value).is_some())
        .unwrap();
    let expressed: Vec<_> = g.edges(said, t.expresses).iter().map(|e| e.dst).collect();
    assert!(
        !expressed.is_empty(),
        "a saying expresses its supporting Results"
    );
    let committed = g.with_attr(t.committed, &qlm_alu::Value::Bool(true));
    let goals = g.nodes_of(qlm_block::state::NodeKind::Goal);
    let offer = g.types.get(NUMERIC_OFFER).unwrap();
    for &r in &expressed {
        assert!(
            !flag(&s, r, "status/expired"),
            "held by the saying, not expired"
        );
        assert!(!flag(&s, r, "rejected"), "expiry is not rejection");
        assert!(!committed.contains(&r), "not committed state");
        for &goal in &goals {
            assert!(
                !g.edges(goal, t.candidate).iter().any(|e| e.dst == r),
                "not offered"
            );
            assert!(!answer_values(&g, goal, &t)
                .iter()
                .any(|a| Some(&a.0) == g.attr(r, t.value)));
        }
    }
    assert!(
        (0..g.len()).all(|n| g.edges(n, offer).is_empty()),
        "no offer is active"
    );
}

/// Compare every position with the literal input, including an open spelling.
#[test]
fn only_completed_words_enter_the_stream() {
    let m = model();
    let spell = m.v1() as u32;
    let mut lead: Vec<u32> = ["question", ":", "3", "and", "4", "?"].map(id).to_vec();
    lead.push(m.end() as u32);
    lead.extend(["answer", ":"].map(id));
    let tails = [
        vec![id("7"), id("how")],
        vec![id("-"), id("7"), id("how")],
        vec![
            spell,
            spell + 2 + 1,
            spell + 2 + 2,
            spell + 1,
            id("how"),
            spell,
            spell + 2 + 3,
            spell + 1,
        ],
    ];
    for tail in &tails {
        for every in [1, 3] {
            let (mut s, _, _) = session(None);
            let mut expected = Vec::<String>::new();
            let mut open = String::new();
            for (i, &t) in lead.iter().chain(tail).enumerate() {
                if i % every == 0 {
                    s.next_log_probs().unwrap();
                    assert_eq!(s.words().unwrap(), expected);
                }
                s.push_unscored(t).unwrap();
                if t == m.end() as u32 {
                    expected.push("\n".into())
                } else if t < spell {
                    expected.push(W.iter().find(|x| x.0 == t).unwrap().1.into());
                } else if t == spell + 1 {
                    expected.push(std::mem::take(&mut open));
                } else if t > spell + 1 {
                    open.push(char::from(DIGITS.as_bytes()[(t - spell - 2) as usize]));
                }
                assert_eq!(s.words().unwrap(), expected);
                // a refused id changes nothing
                assert!(s.push_unscored(u32::MAX).is_err());
                assert_eq!(s.words().unwrap(), expected);
            }
        }
    }
}

#[test]
fn identical_local_revisions_cannot_cross_documents_or_hide_bad_symbols() {
    use qlm_block::cycle::Operator;
    let (mut a, _, m) = session(None);
    let (mut b, _, _) = session(None);
    for (s, first) in [(&mut a, "3"), (&mut b, "4")] {
        s.push_unscored(id(first)).unwrap();
        s.push_unscored(id("?")).unwrap();
    }
    let step = application(false);
    {
        let ga = a.document().graph();
        let gb = b.document().graph();
        assert_eq!(ga.token_nodes(), gb.token_nodes());
        for (g, w) in [(&ga, "3"), (&gb, "4"), (&ga, "3")] {
            assert_eq!(step.words(g).unwrap(), [w, "?"]);
        }
    }
    let start = m.v1() as u32;
    for t in [start, start + 5, start + 1] {
        a.push_unscored(t).unwrap();
    }
    let mut g = a.document().graph_mut();
    let last = *g.token_nodes().last().unwrap();
    let row = g.types.get(&spell_word(1)).unwrap();
    let len = g.types.get(SPELL_LENGTH).unwrap();
    for v in [0.5, -1., 11.] {
        g.set_dense(last, row, &[v]).unwrap();
        assert!(step.words(&g).is_err());
        assert!(step.apply(&g, 0, 0, &[]).unwrap_err().contains("spelling"));
    }
    g.set_dense(last, row, &[4.]).unwrap();
    assert_eq!(step.words(&g).unwrap(), ["3", "?", "4"]);
    for v in [0., 0.5, 2.] {
        g.set_dense(last, len, &[v]).unwrap();
        assert!(step.words(&g).is_err());
        assert!(step.apply(&g, 0, 0, &[]).unwrap_err().contains("spelling"));
    }
    g.set_dense(last, len, &[1.]).unwrap();
    assert_eq!(step.words(&g).unwrap(), ["3", "?", "4"]);
}

fn application(boolean: bool) -> NumericStep {
    let m = model();
    let cfg = config(&m, vec![TopStageConfig::Numeric(numeric_cfg(100.))]);
    let spell_cfg = cfg.spell.clone().unwrap();
    let c = Composition::new(cfg, data(&m, true), m.v1()).unwrap();
    let spell = Arc::new(
        SpellStep::new(
            c.vocab().unwrap().clone(),
            Arc::new(ngram()),
            spell_cfg.params,
            None,
        )
        .unwrap(),
    );
    let w = Arc::new(words(&m));
    let base = Arc::new(
        w.iter()
            .enumerate()
            .map(|(i, x)| (x.clone(), i as u32))
            .collect(),
    );
    let mut data = data(&m, true).numeric.unwrap();
    if boolean {
        data.boolean = Some(BooleanData {
            gate: gate(&w),
            comparison: Arc::new(
                Comparison::new(vec![1.0; m.v1()], 1, false, vec![true; m.v1()], 0.4).unwrap(),
            ),
            table: Arc::new(AnswerTable::new(Default::default(), 0.5).unwrap()),
        });
    }
    NumericStep::new(
        Arc::new(numeric_cfg(100.)),
        data,
        spell,
        base,
        w,
        m.end() as u32,
        boolean,
    )
    .unwrap()
}

#[test]
fn numeric_application_only_retains_requested_text() {
    use qlm_block::cycle::Operator;
    let m = model();
    let c = Composition::new(
        config(&m, vec![TopStageConfig::Numeric(numeric_cfg(100.))]),
        data(&m, true),
        m.v1(),
    )
    .unwrap();
    let mut s = c
        .session_with(
            m.clone(),
            Policy::Threshold,
            540,
            Some(Box::new(Counting(Rc::new(Cell::new(0))))),
        )
        .unwrap();
    let value = application(false);
    let boolean = application(true);
    let empty = value.physical(&s.document().graph());
    for _ in 0..512 {
        s.push_unscored(id("and")).unwrap();
    }
    let row = s.next_log_probs().unwrap();
    let g = s.document().graph();
    let count = g.token_nodes().len();
    assert_eq!(count, 512);
    let order = g.token_sequence().unwrap();
    assert_eq!(
        g.fold_tokens(None, |tail, n| *tail = Some(n)).unwrap(),
        order.last().copied()
    );
    let direct = value.apply(&g, 0, 0, &row).unwrap();
    assert_eq!(direct.counted, value.physical(&g));
    assert_eq!(direct.counted.held, empty.held);
    assert_eq!(direct.counted.nodes_read, 1026);
    let text = boolean.apply(&g, 0, 0, &row).unwrap();
    assert_eq!(text.counted, boolean.physical(&g));
    let bytes = count * (size_of::<usize>() + size_of::<String>() + "and".len());
    assert_eq!(
        text.counted.held,
        empty.held + bytes.div_ceil(size_of::<f64>()) as u64
    );
    assert_eq!(bits(&text.row), bits(&direct.row));
    drop(g);
    // A mark makes all 512 known words comparison inputs. The question
    // must borrow the stream, with no second projection of question IDs.
    s.push_unscored(id("?")).unwrap();
    let row = s.next_log_probs().unwrap();
    let g = s.document().graph();
    let marked = boolean.apply(&g, 0, 0, &row).unwrap();
    assert_eq!(marked.counted, boolean.physical(&g));
    let mark_bytes = size_of::<usize>() + size_of::<String>() + 1;
    assert_eq!(
        marked.counted.held,
        empty.held + (bytes + mark_bytes).div_ceil(size_of::<f64>()) as u64
    );
    assert_eq!(
        bits(&marked.row),
        bits(&value.apply(&g, 0, 0, &row).unwrap().row)
    );
    drop(g);
    let mut broken = s.document().graph_mut();
    let rel = broken
        .types
        .get(qlm_block::state::sequence::PRECEDES)
        .unwrap();
    broken.remove_edges(order[254], rel).unwrap();
    assert!(broken.fold_tokens(0, |n, _| *n += 1).is_err());
    for step in [value, boolean] {
        assert!(step
            .apply(&broken, 0, 0, &row)
            .unwrap_err()
            .contains("numeric Token order"));
    }
}
