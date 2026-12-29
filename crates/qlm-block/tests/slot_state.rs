//! The slot memory (qlm_block::slots):
//! - parity with the numpy reference (fixtures/slot_state.json, q-lm-arch v6/state.py run
//!   unchanged on synthetic data): every output distribution to 1e-12 and the final state equal,
//!   for the learned read (fitted λ; count-ratio λ with consumption and β) and the fixed boost;
//! - contracts: overwrite, reverse links, recency, successive reads, focus carry, consumption,
//!   the read's tables;
//! - errors and limits.

#[path = "common/slot_reference.rs"]
mod slot_reference;
use qlm_block::slots::{read::Key, Fact};
use qlm_block::{ReadTables, SlotConfig};
use serde_json::Value;
use slot_reference::SlotMemory;
use slot_reference::SlotReference;
use std::collections::{BTreeMap, HashMap};

/// The live versions each slot keeps: every write is a version, and the oldest unpinned one retires at the bound,
/// so the reference's overwrite reads the same at any positive bound.
const VERSIONS: u32 = 4;
/// One Entity per word, created at its first mention: the identity policy these tests declare (C3, S2a).
const IDENTITY: qlm_block::compose::IdentityPolicy = qlm_block::compose::IdentityPolicy {
    lexical: 1.0,
    introduced: 1.0,
    introduced_beside: 0.0,
    max_candidates: 1,
    max_assignments: 1,
};

fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/slot_state.json")).expect("fixture json")
}

fn u32s(v: &Value) -> Vec<u32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect()
}

fn bools(v: &Value) -> Vec<bool> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_bool().unwrap())
        .collect()
}

fn key(v: &Value) -> Key {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_i64().unwrap())
        .collect()
}

fn counts(v: &Value) -> BTreeMap<u32, f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|p| (p[0].as_u64().unwrap() as u32, p[1].as_f64().unwrap()))
        .collect()
}

fn keyed(v: &Value) -> HashMap<Key, f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|p| (key(&p[0]), p[1].as_f64().unwrap()))
        .collect()
}

fn tables(f: &Value, t: &Value, beta: f64) -> ReadTables {
    ReadTables {
        context: 2,
        gate: qlm_block::slots::Columns {
            n: keyed(&t["n"]),
            hit: keyed(&t["hit"]),
            lam: keyed(&t["lam"]),
        },
        a: f["lam_a"].as_f64().unwrap(),
        b: f["lam_b"].as_f64().unwrap(),
        classes: t["classes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| ((key(&c[0]), c[1].as_u64().map(|q| q as u32)), counts(&c[2])))
            .collect(),
        n_classes: f["n_classes"].as_u64().unwrap() as usize,
        post: t["post"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| (key(&p[0]), counts(&p[1])))
            .collect(),
        post_k: f["post_k"].as_f64().unwrap(),
        beta,
    }
}

fn base_lp(pos: usize, v: usize) -> Vec<f64> {
    let raw: Vec<f64> = (0..v)
        .map(|j| 3.0 * (0.37 * j as f64 + 0.1 * pos as f64).sin())
        .collect();
    let lz = qlm_block::maths::logsumexp(&raw);
    raw.iter().map(|x| x - lz).collect()
}

fn state_of(m: &SlotMemory) -> Vec<(u32, Vec<(u32, u32, u64)>)> {
    m.entries()
        .unwrap()
        .into_iter()
        .map(|(k, s)| (k, s.iter().map(|(&c, f)| (c, f.value, f.time)).collect()))
        .collect()
}

#[test]
fn sessions_match_the_reference() {
    let f = fixture();
    let v = f["vocab"].as_u64().unwrap() as usize;
    for (name, c) in f["configs"].as_object().unwrap() {
        let cfg = SlotConfig {
            slot_of: u32s(&f["slot_of"]),
            value: bools(&f["value"]),
            addressable: bools(&f["addressable"]),
            recency: c["recency"].as_f64().unwrap(),
            rho: c["rho"].as_f64().unwrap(),
            carry: c["carry"].as_bool().unwrap(),
            consume: c["consume"].as_bool().unwrap(),
        };
        let beta = c["beta"].as_f64().unwrap();
        let gamma = c["gamma"].as_f64().unwrap();
        let tab = (!c["tables"].is_null()).then(|| tables(&f, &c["tables"], beta));
        let mut worst = 0.0f64;
        for (d, run) in c["runs"].as_array().unwrap().iter().enumerate() {
            let end = f["end"].as_u64().unwrap() as u32;
            let mut s =
                SlotReference::new(cfg.clone(), tab.clone(), end, 10_000, (VERSIONS, IDENTITY))
                    .unwrap();
            for (pos, st) in run["steps"].as_array().unwrap().iter().enumerate() {
                let focus = u32s(&st["focus"]);
                let cond = st["cond"].as_u64().map(|q| q as u32);
                let lp = base_lp(pos, v);
                let out = if tab.is_some() {
                    s.next_log_probs(&lp, &focus, cond).unwrap()
                } else {
                    s.boost(&lp, &focus, gamma).unwrap()
                };
                let want: Vec<f64> = st["out"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_f64().unwrap())
                    .collect();
                for (a, b) in out.iter().zip(&want) {
                    worst = worst.max((a - b).abs());
                }
                let tok = st["tok"].as_u64().unwrap() as u32;
                s.push(tok, &focus).unwrap();
                if let Some(cm) = st.get("commit") {
                    let subject = cm["subject"].as_u64().map(|x| x as u32);
                    s.commit(subject, cm["write"].as_bool().unwrap(), &u32s(&cm["carry"]))
                        .unwrap();
                }
            }
            let want: Vec<(u32, Vec<(u32, u32, u64)>)> = run["state"]
                .as_array()
                .unwrap()
                .iter()
                .map(|e| {
                    let slots = e[1]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|x| {
                            (
                                x[0].as_u64().unwrap() as u32,
                                x[1].as_u64().unwrap() as u32,
                                x[2].as_u64().unwrap(),
                            )
                        })
                        .collect();
                    (e[0].as_u64().unwrap() as u32, slots)
                })
                .collect();
            assert_eq!(state_of(s.memory()), want, "{name}: state of document {d}");
        }
        assert!(worst < 1e-12, "{name}: max |diff| {worst}");
    }
}

// ---- contracts ----

fn cfg(n: usize) -> SlotConfig {
    SlotConfig {
        slot_of: (0..n as u32).map(|t| t % 3).collect(),
        value: vec![true; n],
        addressable: (0..n).map(|t| t < 3).collect(),
        recency: 0.0,
        rho: 0.0,
        carry: false,
        consume: false,
    }
}

#[test]
fn commit_overwrites_and_links_back() {
    let c = cfg(10);
    let mut m = SlotMemory::new(
        qlm_block::state::StateBudgets {
            max_nodes: 64,
            max_edges: 16,
            max_dense_values: 0,
        },
        VERSIONS,
        IDENTITY,
        c.declared(),
    );
    // subject 0; values 4 (slot 1), 1 (slot 1, addressable: linked back), 5 (slot 2)
    m.commit(0, &[0, 4, 1, 5], &c).unwrap();
    let s = m.slots(0).unwrap().unwrap();
    assert_eq!(
        s[&1],
        Fact { value: 1, time: 1 },
        "the later value of slot 1 wins"
    );
    assert_eq!(s[&2].value, 5);
    assert_eq!(m.slots(1).unwrap().unwrap()[&0], Fact { value: 0, time: 1 });
    assert!(m.slots(4).unwrap().is_none(), "4 is not addressable");
    m.commit(0, &[7], &c).unwrap();
    assert_eq!(
        m.slots(0).unwrap().unwrap()[&1],
        Fact { value: 7, time: 2 },
        "an update"
    );
    assert_eq!(m.time(), 2);
}

#[test]
fn recency_and_successive_reads() {
    let mut c = cfg(10);
    let mut m = SlotMemory::new(
        qlm_block::state::StateBudgets {
            max_nodes: 64,
            max_edges: 16,
            max_dense_values: 0,
        },
        VERSIONS,
        IDENTITY,
        c.declared(),
    );
    m.commit(0, &[4], &c).unwrap(); // 0: slot 1 <- 4 at t1
    m.commit(0, &[5], &c).unwrap(); // 0: slot 2 <- 5 at t2
    m.commit(1, &[6], &c).unwrap(); // 1: slot 0 <- 6 at t3
    assert_eq!(m.weights(&[0], &c, &[]), vec![(4, 1.0), (5, 1.0)]);
    c.recency = 0.5;
    assert_eq!(m.weights(&[0], &c, &[]), vec![(4, 0.5), (5, 1.0)]);
    // successive read: 0's value 1 is a key
    m.commit(0, &[1], &c).unwrap(); // 0: slot 1 <- 1 at t4; 1: slot 0 <- 0 at t4 (overwrites 6)
    c.rho = 0.5;
    c.recency = 0.0;
    let w: BTreeMap<u32, f64> = m.weights(&[0], &c, &[]).into_iter().collect();
    assert_eq!(w.get(&1), Some(&1.0));
    assert!(!w.contains_key(&0), "the focus is not its own value");
    // excluded values are dropped
    assert!(m.weights(&[0], &c, &[5]).iter().all(|&(v, _)| v != 5));
    assert!(m.weights(&[9], &c, &[]).is_empty());
}

fn tabs() -> ReadTables {
    ReadTables {
        context: 2,
        a: 0.1,
        b: 4.0,
        n_classes: 3,
        ..Default::default()
    }
}

#[test]
fn read_tables_lam_classes_post() {
    let mut t = tabs();
    let k: Key = vec![-1, 3];
    assert_eq!(t.key(&[3]), k);
    assert_eq!(t.key(&[1, 2, 3]), vec![2, 3]);
    assert!((t.lam(&k) - 0.1 / 4.1).abs() < 1e-15);
    t.n.insert(k.clone(), 10.0);
    t.hit.insert(k.clone(), 5.0);
    assert!((t.lam(&k) - 5.1 / 14.1).abs() < 1e-15);
    t.lam.insert(k.clone(), 0.9);
    assert_eq!(t.lam(&k), 0.9);
    t.classes
        .insert((k.clone(), None), BTreeMap::from([(1, 2.0)]));
    assert!(
        t.class_counts(&k, Some(7)).is_some(),
        "falls back to no condition"
    );
    // The production mixture assertions live with the compiled projection.
    let lp = vec![(0.25f64).ln(); 4];
    // post: one continuation with all the counts: mu = n / (n + k)
    t.post_k = 2.0;
    t.post.insert(k.clone(), BTreeMap::from([(3, 2.0)]));
    let p = t.post(&lp, &k).unwrap();
    let mu = 2.0 / 4.0;
    assert!((p[3].exp() - ((1.0 - mu) * 0.25 + mu)).abs() < 1e-12);
    assert_eq!(t.post(&lp, &vec![9, 9]).unwrap(), lp);
}

#[test]
fn session_carry_consume_and_read_key() {
    let mut c = cfg(10);
    c.carry = true;
    c.consume = true;
    let end = 9;
    let mut s = SlotReference::new(c, Some(tabs()), end, 100, (VERSIONS, IDENTITY)).unwrap();
    s.push(4, &[]).unwrap();
    s.push(end, &[]).unwrap();
    assert!(s.push(5, &[]).is_err(), "commit first");
    s.commit(Some(0), true, &[0]).unwrap();
    // the new span names no key: the carried focus (0) reads 4
    assert_eq!(s.weights(&[]), vec![(4, 1.0)]);
    s.push(4, &[]).unwrap();
    assert!(s.read_key().is_some(), "4 was a value read");
    assert!(s.weights(&[]).is_empty(), "consumed until the span ends");
    s.push(end, &[]).unwrap();
    s.commit(None, true, &[]).unwrap();
    assert!(s.weights(&[]).is_empty(), "carry of an empty focus");
    assert_eq!(
        s.weights(&[0]),
        vec![(4, 1.0)],
        "released at the span's end"
    );
    // a question writes nothing
    s.push(5, &[]).unwrap();
    s.push(end, &[]).unwrap();
    s.commit(Some(0), false, &[]).unwrap();
    assert_eq!(s.memory().time(), 1);
}

#[test]
fn boost_is_log_linear() {
    let c = cfg(4);
    let mut s = SlotReference::new(c, None, 3, 10, (VERSIONS, IDENTITY)).unwrap();
    s.push(1, &[]).unwrap();
    s.push(3, &[]).unwrap();
    s.commit(Some(0), true, &[]).unwrap();
    let lp = vec![(0.25f64).ln(); 4];
    let out = s.boost(&lp, &[0], 1.0).unwrap();
    let z = 3.0 + 1f64.exp();
    assert!((out[1] - (1f64.exp() / z).ln()).abs() < 1e-12);
    assert_eq!(s.boost(&lp, &[2], 1.0).unwrap(), lp);
    assert!(s.next_log_probs(&lp, &[0], None).is_err(), "no tables");
}

// ---- errors and limits ----

#[test]
fn errors_and_limits() {
    let mut c = cfg(5);
    c.value.pop();
    assert!(SlotReference::new(c, None, 4, 10, (VERSIONS, IDENTITY)).is_err());
    let mut c = cfg(5);
    c.recency = -1.0;
    assert!(SlotReference::new(c, None, 4, 10, (VERSIONS, IDENTITY)).is_err());
    assert!(
        SlotReference::new(cfg(5), None, 5, 10, (VERSIONS, IDENTITY)).is_err(),
        "end outside"
    );
    let mut t = tabs();
    t.n.insert(vec![1], 1.0);
    assert!(
        SlotReference::new(cfg(5), Some(t), 4, 10, (VERSIONS, IDENTITY)).is_err(),
        "key length"
    );
    let mut t = tabs();
    t.lam.insert(vec![1, 1], 1.5);
    assert!(
        SlotReference::new(cfg(5), Some(t), 4, 10, (VERSIONS, IDENTITY)).is_err(),
        "λ outside [0, 1]"
    );
    let t = ReadTables {
        a: 0.0,
        b: 0.0,
        ..tabs()
    };
    assert!(SlotReference::new(cfg(5), Some(t), 4, 10, (VERSIONS, IDENTITY)).is_err());
    let mut s = SlotReference::new(cfg(5), None, 4, 2, (VERSIONS, IDENTITY)).unwrap();
    assert!(s.push(7, &[]).is_err(), "token outside");
    s.push(1, &[]).unwrap();
    s.push(2, &[]).unwrap();
    assert!(s.push(3, &[]).is_err(), "budget");
    assert!(s.commit(None, true, &[]).is_err(), "no end token");
    assert!(SlotMemory::new(
        qlm_block::state::StateBudgets {
            max_nodes: 64,
            max_edges: 16,
            max_dense_values: 0,
        },
        VERSIONS,
        IDENTITY,
        cfg(5).declared()
    )
    .commit(9, &[1], &cfg(5))
    .is_err());
}

/// The memory lives in the working graph: keys and values are Entity nodes carrying their token,
/// slots are edges; and its writes are bounded by the graph's budgets.
#[test]
fn the_memory_is_entity_nodes_and_slot_edges() {
    use qlm_block::state::{NodeKind, StateBudgets};
    let c = cfg(5);
    let mut m = SlotMemory::new(
        StateBudgets {
            max_nodes: 64,
            max_edges: 16,
            max_dense_values: 0,
        },
        VERSIONS,
        IDENTITY,
        c.declared(),
    );
    m.commit(0, &[1, 2], &c).unwrap();
    let g = m.graph();
    let ents = g.nodes_of(NodeKind::Entity);
    assert!(ents.len() >= 2);
    let token = g.types.get("token").expect("token attribute");
    let subject = g
        .with_attr(token, &qlm_alu::Value::int(0))
        .first()
        .copied()
        .unwrap();
    assert!(!g.outgoing(subject).as_slice().is_empty());
    // Too few nodes for a subject and its values: the write is refused, not truncated.
    let mut small = SlotMemory::new(
        StateBudgets {
            max_nodes: 1,
            max_edges: 16,
            max_dense_values: 0,
        },
        VERSIONS,
        IDENTITY,
        c.declared(),
    );
    assert!(small.commit(0, &[1, 2], &c).is_err());
}

/// Apply a caller-driven transition to a document with unrelated Result
/// evidence. The composed session itself is covered by compose_sections.
#[test]
fn the_memory_shares_the_documents_graph() {
    use qlm_block::compose::Document;
    use qlm_block::state::{Mode, NodeKind, Provenance, StateBudgets};
    let doc = Document::new(StateBudgets {
        max_nodes: 64,
        max_edges: 16,
        max_dense_values: 0,
    });
    // another mechanism's state, written first
    let other = {
        let mut g = doc.graph_mut();
        let n = g
            .add_node(
                NodeKind::Result,
                Provenance {
                    mode: Mode::Supplied,
                    by: None,
                    op: "ADD".into(),
                },
            )
            .unwrap();
        let v = g.types.id("value");
        g.set_attr(n, v, qlm_alu::Value::int(7)).unwrap();
        let rel = g.types.id("derived_from");
        g.add_edge(n, rel, n, 1.0).unwrap();
        n
    };
    let end = 3;
    let mut s =
        SlotReference::on_graph(cfg(4), None, end, 10, (VERSIONS, IDENTITY), doc.shared()).unwrap();
    s.push(1, &[]).unwrap();
    s.push(end, &[]).unwrap();
    s.commit(Some(0), true, &[]).unwrap();
    let mut alone = SlotReference::new(cfg(4), None, end, 10, (VERSIONS, IDENTITY)).unwrap();
    alone.push(1, &[]).unwrap();
    alone.push(end, &[]).unwrap();
    alone.commit(Some(0), true, &[]).unwrap();
    // Both paths exercise SlotView. Pin the forward and reverse facts
    // independently so that a shared omission cannot pass by agreement.
    let expected = vec![(0, vec![(1, 1, 1)]), (1, vec![(0, 0, 1)])];
    for session in [&s, &alone] {
        assert_eq!(state_of(session.memory()), expected);
        assert_eq!(session.weights(&[0]), vec![(1, 1.)]);
    }
    assert_eq!(s.memory(), alone.memory());
    // and its entities are the document's nodes
    let g = doc.graph();
    assert_eq!(g.kind(other), Some(NodeKind::Result));
    assert!(g.nodes_of(NodeKind::Entity).len() >= 2);
    assert!(
        !s.memory().contains(7).unwrap(),
        "a Result node's value is not a slot key"
    );
}

/// A whole dump of a memory: its entries, its clock, and its graph's Entity nodes and edges.
/// The memory's state, clock, typed nodes (its Entities and slot versions, what `max_nodes` bounds) and their edges.
fn whole(m: &SlotMemory) -> (Vec<(u32, Vec<(u32, u32, u64)>)>, u64, usize, usize) {
    let g = m.graph();
    let typed: Vec<_> = (0..g.len()).filter(|&n| g.token(n).is_none()).collect();
    let edges = typed.iter().map(|&n| g.outgoing(n).as_slice().len()).sum();
    (state_of(m), m.time(), typed.len(), edges)
}

/// The version nodes on a memory's graph.
fn versions(m: &SlotMemory) -> usize {
    let g = m.graph();
    (0..g.len())
        .filter(|&n| qlm_block::slots::is_version(&g, n))
        .count()
}

/// A refused transition changes nothing: not the slots, their times, the clock or the graph. For
/// every budget, a transition either is refused with the state as before, or succeeds with the
/// state an unbounded memory reaches; the smallest budget that succeeds is exactly what the
/// result holds; and the transition after a refused one takes the next clock value.
#[test]
fn a_refused_commit_leaves_the_memory_as_it_was() {
    use qlm_block::state::StateBudgets;
    let c = cfg(10);
    let b = |max_nodes, max_edges| StateBudgets {
        max_nodes,
        max_edges,
        max_dense_values: 0,
    };
    // first: subject 0 gets 4 (slot 1) and 5 (slot 2). Second: subject 0 gets 7 (slot 1,
    // overwrite), 2 (slot 2, addressable: linked back), 6 (slot 0), 1 (slot 1, linked back).
    let (first, second): (&[u32], &[u32]) = (&[4, 5], &[7, 2, 6, 1]);
    let mut free = SlotMemory::new(b(64, 16), VERSIONS, IDENTITY, c.declared());
    free.commit(0, first, &c).unwrap();
    let before = whole(&free);
    free.commit(0, second, &c).unwrap();
    let after = whole(&free);
    let (nodes, edges_of_subject) = (after.2, 3);

    let run = |budgets| {
        let mut m = SlotMemory::new(budgets, VERSIONS, IDENTITY, c.declared());
        m.commit(0, first, &c).unwrap();
        assert_eq!(whole(&m), before);
        let r = m.commit(0, second, &c);
        (r.is_ok(), m)
    };
    // by nodes: refused before the first write, in the middle and at the last write of the span
    let mut refused = 0;
    for max_nodes in before.2..=nodes + 1 {
        let (ok, mut m) = run(b(max_nodes, 16));
        assert_eq!(ok, max_nodes >= nodes, "max_nodes {max_nodes}");
        assert_eq!(whole(&m), if ok { after.clone() } else { before.clone() });
        if !ok {
            refused += 1;
            // the next transition takes the next clock value, with no gap, once there is room for its one version
            let next = m.commit(0, &[4], &c);
            assert_eq!(next.is_ok(), max_nodes > before.2, "max_nodes {max_nodes}");
            if next.is_ok() {
                assert_eq!(m.time(), before.1 + 1);
                assert_eq!(m.slots(0).unwrap().unwrap()[&1], Fact { value: 4, time: 2 });
            }
        }
    }
    assert_eq!(refused, nodes - before.2, "every short budget refuses");
    // by edges: the subject holds slots 1 and 2 and needs slot 0 as well (a version with a predecessor holds three
    // edges too: its holder, value and predecessor)
    for max_edges in 2..=edges_of_subject {
        let (ok, m) = run(b(64, max_edges));
        assert_eq!(ok, max_edges >= edges_of_subject, "max_edges {max_edges}");
        assert_eq!(whole(&m), if ok { after.clone() } else { before.clone() });
    }
}

/// The shared conformance cases for refused commits (fixtures/slot_commit_refusals.jsonl, written by
/// fixtures/slot_commit_refusals.py: a Python model of the store's contract, independent of this
/// crate; the same file is read by the VINDEX side). The memory's state dump must equal the
/// file's byte for byte: before and after a refused commit, and after the commit that follows.
#[test]
fn the_shared_refusal_cases_agree_byte_for_byte() {
    fn dump(m: &SlotMemory) -> String {
        let entries: Vec<String> = state_of(m)
            .iter()
            .filter(|(_, s)| !s.is_empty())
            .map(|(k, s)| {
                let slots: Vec<String> =
                    (s.iter().map(|(c, v, t)| format!("[{c},{v},{t}]"))).collect();
                format!("[{k},[{}]]", slots.join(","))
            })
            .collect();
        format!(
            "{{\"clock\":{},\"entries\":[{}]}}",
            m.time(),
            entries.join(",")
        )
    }
    let text = |v: &Value| serde_json::to_string(v).unwrap();
    let flags = |v: &Value| -> Vec<bool> { u32s(v).iter().map(|&x| x == 1).collect() };
    let commit = |m: &mut SlotMemory, c: &Value, cfg: &SlotConfig| {
        m.commit(
            c["subject"].as_u64().unwrap() as u32,
            &u32s(&c["span"]),
            cfg,
        )
    };
    let mut cases = 0;
    for line in include_str!("fixtures/slot_commit_refusals.jsonl").lines() {
        let c: Value = serde_json::from_str(line).unwrap();
        let name = c["case"].as_str().unwrap();
        let cfg = SlotConfig {
            slot_of: u32s(&c["config"]["slot_of"]),
            value: flags(&c["config"]["value"]),
            addressable: flags(&c["config"]["addressable"]),
            recency: 0.0,
            rho: 0.0,
            carry: false,
            consume: false,
        };
        let commits = c["commits"].as_array().unwrap();
        // The file's store counts the tokens it holds (max_nodes) and the slots of a key (max_edges). The engine also
        // holds one version node per slot write, so its node budget is the file's plus the versions the commits
        // write (on an unbounded memory): the file's token budget stays the one that runs short.
        let free = qlm_block::state::StateBudgets {
            max_nodes: 1 << 20,
            max_edges: 1 << 20,
            max_dense_values: 0,
        };
        let mut unbounded = SlotMemory::new(free, VERSIONS, IDENTITY, cfg.declared());
        for x in commits
            .iter()
            .chain((!c["refused"].is_null()).then_some(&c["refused"]))
        {
            commit(&mut unbounded, x, &cfg).unwrap();
        }
        let fixture_edges = c["budget"]["max_edges"].as_u64().unwrap() as usize;
        let mut m = SlotMemory::new(
            qlm_block::state::StateBudgets {
                max_nodes: (c["budget"]["max_nodes"].as_u64().unwrap() as usize)
                    .saturating_add(versions(&unbounded)),
                max_edges: fixture_edges,
                max_dense_values: 0,
            },
            VERSIONS,
            IDENTITY,
            cfg.declared(),
        );
        let (last, earlier) = match c["refused"].is_null() {
            // the control: its last commit is the one that fits
            true => commits.split_last().map(|(l, e)| (Some(l), e)).unwrap(),
            false => (None, commits.as_slice()),
        };
        for x in earlier {
            commit(&mut m, x, &cfg).unwrap();
        }
        assert_eq!(dump(&m), text(&c["before"]), "{name}: before");
        match last {
            Some(x) => commit(&mut m, x, &cfg).unwrap(),
            None => assert!(commit(&mut m, &c["refused"], &cfg).is_err(), "{name}"),
        }
        assert_eq!(dump(&m), text(&c["after"]), "{name}: after");
        // The engine's edge budget is per node, and a version that supersedes another holds its holder, value and
        // predecessor: below that the next commit is refused too, by the same typed budget, and changes nothing.
        if fixture_edges < 3 {
            let e = commit(&mut m, &c["next"], &cfg).unwrap_err();
            assert_eq!(
                e,
                qlm_block::slots::SlotWriteError::Write(qlm_block::cycle::WriteRefusal::Budget(
                    "max_edges"
                )),
                "{name}"
            );
            assert_eq!(
                dump(&m),
                text(&c["after"]),
                "{name}: after the refused next commit"
            );
        } else {
            commit(&mut m, &c["next"], &cfg).unwrap();
            assert_eq!(
                dump(&m),
                text(&c["after_next"]),
                "{name}: after the next commit"
            );
        }
        cases += 1;
    }
    assert_eq!(cases, 5);
}

#[test]
fn unrepresentable_slot_names_refuse_before_session_construction() {
    let mut config = cfg(3);
    for class in [u32::from(u16::MAX), u32::MAX] {
        config.slot_of[1] = class;
        assert!(config.check().unwrap_err().contains("type names"));
    }
}

/// The largest class that fits still leaves the names that every slot graph writes.
#[test]
fn the_largest_slot_class_leaves_room_for_the_other_names() {
    let mut config = cfg(3);
    let fits = |c: &mut SlotConfig, class| {
        c.slot_of[1] = class;
        c.check().is_ok()
    };
    let largest = (0..=u32::from(u16::MAX))
        .rev()
        .find(|&class| fits(&mut config, class))
        .unwrap();
    assert_eq!(largest, u32::from(u16::MAX) - 8);
    assert!(!fits(&mut config, largest + 1));
}
