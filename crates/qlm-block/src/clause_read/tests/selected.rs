//! The composition (21 Dec 2026): the clause read writes its clauses and its choice, and the selected read reads
//! them.
use super::*;

pub(super) fn selected(beta: f64) -> crate::selected_read::SelectedRead {
    crate::selected_read::SelectedRead {
        contribution: None,
        version: crate::selected_read::VERSION,
        width: WIDTH,
        unknown: Some(UNKNOWN_ID),
        max_tokens: 16,
        selects: vec![SELECTS.into()],
        members: vec![MEMBER.into()],
        word: Weighted {
            evidence: crate::selected_read::Source::SelectionLogWeight,
            scale: 1.0,
            weight: beta,
        },
        rows: crate::lexical::closed_rows((0..END).map(|t| t.to_string()).collect()),
        slots: None,
    }
}

/// COMPOSE-005's conditions as supplied data: seven predicates in bit order and four strengths.
fn compose_005() -> crate::selected_read::Conditions {
    use crate::selected_read::{Predicate as P, Real};
    serde_json::from_value(
        json!({"origin": "supplied", "strengths": ["0.0", "0.5", "1.0", "2.0"],
        "predicates": [{"eligible_mass": {"at_least": "0.1"}}, {"near_best": {"factor": "5.0"}},
            "strongest_has_peak_weight", {"peak_above": {"weight": "0.5"}}, "weights_vary",
            {"at_most_words": {"count": 8}}, {"strongest_recent": {"tokens": 3}}]}),
    )
    .inspect(|c: &crate::selected_read::Conditions| {
        assert_eq!(
            c.predicates[0],
            P::EligibleMass {
                at_least: Real(0.1)
            }
        );
    })
    .unwrap()
}

/// The words of each Clause node, by its member edges in order.
fn clause_words(g: &Graph) -> Vec<Vec<u32>> {
    let member = g.types.get(MEMBER).unwrap();
    (g.nodes_of(crate::state::NodeKind::Clause).iter())
        .map(|&c| {
            (g.edges(c, member).iter())
                .map(|e| g.token(e.dst).unwrap() as u32)
                .collect()
        })
        .collect()
}

fn p_of(r: &ClauseRead, g: &Graph) -> Vec<f64> {
    (r.choose(&r.read(g).unwrap()).unwrap().iter())
        .map(|l| l.exp())
        .collect()
}

#[test]
fn the_read_writes_each_clause_once_and_its_choice_on_the_last_token() {
    let r = read(&[(Evidence::SharedOnce, 2.0)], 0.5);
    let d = document(&FACTS);
    assert!(r.write_selection(&mut d.graph_mut()).unwrap());
    assert!(
        !r.write_selection(&mut d.graph_mut()).unwrap(),
        "once per word start"
    );
    let g = d.graph();
    assert_eq!(
        clause_words(&g),
        [vec![ANN, HAS, CUP], vec![AND, BEN, HAS, HAT, STOP]]
    );
    let clauses = g.nodes_of(crate::state::NodeKind::Clause);
    for &c in &clauses {
        assert_eq!(
            g.provenance(c).unwrap().op,
            CUTS_SUPPLIED,
            "the cuts' origin"
        );
    }
    let last = *g.token_nodes().last().unwrap();
    let edges: Vec<(NodeId, u64)> = (g.edges(last, g.types.get(SELECTS).unwrap()).iter())
        .map(|e| (e.dst, e.weight.to_bits()))
        .collect();
    let p = p_of(&r, &g);
    let expected: Vec<(NodeId, u64)> = clauses
        .iter()
        .zip(&p)
        .map(|(&c, p)| (c, p.to_bits()))
        .collect();
    assert_eq!(
        edges, expected,
        "one edge per clause, weighted by p(clause)"
    );
    let made = g.attr(last, g.types.get(READ_MADE).unwrap());
    assert_eq!(made, Some(&qlm_alu::Value::int(2)));
    // the distribution is not changed
    let out = Operator::apply(&r, &g, last, last, &base()).unwrap();
    assert_eq!(bits(&out.row), bits(&base()));
}

#[test]
fn a_later_word_start_keeps_the_clauses_and_adds_those_of_the_next_sentence() {
    let r = read(&[(Evidence::SharedOnce, 2.0)], 0.5);
    let mut ids = FACTS.to_vec();
    let d = document(&ids);
    r.write_selection(&mut d.graph_mut()).unwrap();
    let before = d.graph().nodes_of(crate::state::NodeKind::Clause);
    ids.extend([HAT, END, ANN]);
    let d2 = document(&ids);
    // the same document, read at every word start from the one where the first was read
    let mut e = document(&FACTS);
    r.write_selection(&mut e.graph_mut()).unwrap();
    for &t in &ids[FACTS.len()..] {
        e.push(t).unwrap();
        let mut g = e.graph_mut();
        let token = g.current().unwrap();
        let limits = FormLimits::for_document(ids.len(), 16);
        write_occurrence(
            &mut g,
            token,
            &if t == END {
                LexicalIdentity::end()
            } else {
                LexicalIdentity::word(&t.to_string())
            },
            limits,
        )
        .unwrap();
        drop(g);
        r.write_selection(&mut e.graph_mut()).unwrap();
    }
    let g = e.graph();
    assert_eq!(
        g.nodes_of(crate::state::NodeKind::Clause)[..2],
        before[..],
        "kept, not written again"
    );
    assert_eq!(
        clause_words(&g),
        [
            vec![ANN, HAS, CUP],
            vec![AND, BEN, HAS, HAT, STOP],
            vec![BEN, HAS, HAT]
        ]
    );
    // the choice for the last word start is that of a document read there once
    r.write_selection(&mut d2.graph_mut()).unwrap();
    let last = |g: &Graph| *g.token_nodes().last().unwrap();
    let weights = |g: &Graph| -> Vec<u64> {
        (g.edges(last(g), g.types.get(SELECTS).unwrap()).iter())
            .map(|e| e.weight.to_bits())
            .collect()
    };
    assert_eq!(weights(&g), weights(&d2.graph()));
}

#[test]
fn the_selected_read_shares_each_word_one_clause_holds_by_that_clauses_weight() {
    let r = read(&[(Evidence::SharedOnce, 2.0)], 0.5);
    let d = document(&FACTS);
    r.write_selection(&mut d.graph_mut()).unwrap();
    let s = selected(0.5);
    let g = d.graph();
    let p = p_of(&r, &g);
    let found = s.found(&g).unwrap();
    let words: Vec<u32> = found.iter().map(|f| f.0).collect();
    // "has" stands in both clauses: no evidence of one, so it is left to the row
    assert_eq!(words, [ANN, BEN, CUP, HAT, AND, STOP]);
    for &(w, weight) in &found {
        let expected = match w {
            ANN | CUP => p[0],
            _ => p[1],
        };
        assert!(
            (weight - expected).abs() < 1e-15,
            "{w}: {weight} {expected}"
        );
    }
    let row = s.predict(&g, &base()).unwrap();
    for kept in [UNKNOWN_ID, END] {
        assert_eq!(
            row[kept as usize].to_bits(),
            base()[kept as usize].to_bits()
        );
    }
    let total = |row: &[f64]| -> f64 { words.iter().map(|&w| row[w as usize].exp()).sum() };
    assert!(
        (total(&row) - total(&base())).abs() < 1e-14,
        "the words' own total"
    );
    // clause-read/1's step 2 over the same clauses, from the read's own state, gives the same row
    let v1 = r.combine(&base(), &r.read(&g).unwrap()).unwrap();
    assert!((row.iter().zip(&v1)).all(|(a, b)| a == b || (a - b).abs() < 1e-12));
    // relative to "ann", "ben" gets (p1 / p0)^0.5 times its share of the row
    let ratio =
        (row[BEN as usize] - row[ANN as usize]) - (base()[BEN as usize] - base()[ANN as usize]);
    assert!((ratio - 0.5 * (p[1] / p[0]).ln()).abs() < 1e-12);
}

#[test]
fn without_edges_the_selected_read_keeps_the_row() {
    let d = document(&FACTS);
    let row = selected(0.5).predict(&d.graph(), &base()).unwrap();
    assert_eq!(bits(&row), bits(&base()));
    assert!(
        selected(0.5).predict(&d.graph(), &base()[1..]).is_err(),
        "width"
    );
}

/// The reader follows the graph: the same text with the edge pointed at the first clause alone finds that clause's
/// words, at weight one.
#[test]
fn the_selected_read_follows_the_edges_it_is_given() {
    let r = read(&[(Evidence::SharedOnce, 2.0)], 0.5);
    let d = document(&FACTS);
    r.write_selection(&mut d.graph_mut()).unwrap();
    {
        let mut g = d.graph_mut();
        let last = *g.token_nodes().last().unwrap();
        let sel = g.types.get(SELECTS).unwrap();
        let first = g.nodes_of(crate::state::NodeKind::Clause)[0];
        g.remove_edges(last, sel).unwrap();
        g.add_edge(last, sel, first, 1.0).unwrap();
    }
    let found = selected(0.5).found(&d.graph()).unwrap();
    // the first clause's words, "has" included: it is the only selected clause that holds it
    assert_eq!(found, vec![(ANN, 1.0), (CUP, 1.0), (HAS, 1.0)]);
    // the other clause's words keep the row's value: nothing is ruled out
    let row = selected(0.5).predict(&d.graph(), &base()).unwrap();
    assert_eq!(row[BEN as usize].to_bits(), base()[BEN as usize].to_bits());
    // one clause at one weight: its words share their total as the row does, so the row is unchanged
    assert!((row.iter().zip(base())).all(|(a, b)| (a - b).abs() < 1e-12));
}

#[test]
fn regulatory_veto_and_strength_share_the_frozen_read() {
    use crate::selected_read::{Contribution, Evidence as Policy};
    let c5 = compose_005();
    let r = read(&[(Evidence::SharedOnce, 2.)], 0.5);
    let d = document(&FACTS);
    r.write_selection(&mut d.graph_mut()).unwrap();
    let g = d.graph();
    let mut s = selected(0.5);
    let found = s.found(&g).unwrap();
    let mixed = s.predict(&g, &base()).unwrap();
    let k = s.condition(&c5.predicates, &g, &mixed, &found).unwrap();
    assert!(k < c5.cells());
    assert!(s.condition(&c5.predicates, &g, &[], &found).is_err());
    assert!(s
        .condition(&c5.predicates, &g, &mixed, &[(99, 1.)])
        .is_err());
    assert_eq!(s.condition(&c5.predicates, &g, &mixed, &[]).unwrap(), 0);
    // the slot fit needs the model's table, and reads the strongest word's row against the row's expectation
    use crate::selected_read::{Predicate, Real, SlotTable};
    let slot = [Predicate::SlotFit { below: Real(0.5) }];
    assert!(s.condition(&slot, &g, &mixed, &found).is_err());
    let embedding: Vec<f64> = (0..WIDTH).flat_map(|i| [1., i as f64]).collect();
    s.slots = Some(std::sync::Arc::new(
        SlotTable::new(&embedding, WIDTH, 2, WIDTH).unwrap(),
    ));
    let strongest = found[crate::selected_read::strongest(&mixed, &found).unwrap()].0;
    let fit = s.slot_fit(&mixed, strongest, &mut None).unwrap();
    assert_eq!(
        s.condition(&slot, &g, &mixed, &found).unwrap(),
        usize::from(fit < 0.5)
    );
    let above = [Predicate::SlotFit {
        below: Real(fit + 1e-9),
    }];
    assert_eq!(s.condition(&above, &g, &mixed, &found).unwrap(), 1);
    s.slots = None;
    let mut cells = vec![0; c5.cells()];
    for (i, weight) in c5.strengths.iter().map(|s| s.0).enumerate() {
        cells[k] = i as u8;
        let c = Contribution {
            evidence: Policy::Conditional {
                conditions: c5.clone(),
                cells: cells.clone(),
            },
            weight: 1.,
            scale: 1.,
        };
        assert!(c.settle(&mixed, &found).is_err());
        s.contribution = Some(c);
        let config = serde_json::to_value(&s).unwrap();
        assert_eq!(
            crate::selected_read::SelectedRead::header(&config)
                .unwrap()
                .contribution,
            s.contribution
        );
        let expected = Contribution {
            evidence: Policy::Additive,
            weight,
            scale: 1.,
        }
        .settle(&mixed, &found)
        .unwrap();
        assert_eq!(s.predict(&g, &base()).unwrap(), expected);
        let support = s.support(&g, 16).unwrap();
        assert_eq!(support.eligible(), found);
        let decision = support.decision(&base()).unwrap();
        assert_eq!(decision.strength, Some(weight));
        assert_eq!(bits(&decision.redistributed), bits(&mixed));
        assert_eq!(bits(&decision.output), bits(&expected));
    }
    // a code that names no strength, a table of the wrong size and conditions that are not valid are refused
    let refused = |conditions: crate::selected_read::Conditions, cells: Vec<u8>| {
        let mut t = s.clone();
        t.contribution = Some(Contribution {
            evidence: Policy::Conditional { conditions, cells },
            weight: 1.,
            scale: 1.,
        });
        t.check(WIDTH).is_err()
    };
    cells[0] = 4;
    assert!(refused(c5.clone(), cells));
    assert!(refused(c5.clone(), vec![0; c5.cells() - 1]));
    let mut no_zero = c5.clone();
    no_zero.strengths[0] = crate::selected_read::Real(0.5);
    assert!(refused(no_zero, vec![0; c5.cells()]));
    let mut none = c5.clone();
    none.predicates.clear();
    assert!(refused(none, vec![0]));
    let mut bad = c5.clone();
    bad.predicates[0] = crate::selected_read::Predicate::NearBest {
        factor: crate::selected_read::Real(0.),
    };
    assert!(refused(bad, vec![0; c5.cells()]));
}

#[test]
fn result_edges_can_supply_the_same_consumer_without_a_clause() {
    use crate::selected_read::{Contribution, SelectedRead};
    use crate::state::{Mode, NodeKind, Provenance};
    let d = document(&[2, 3, 5]);
    let mut read = selected(0.5);
    read.selects = vec!["source".into()];
    read.members = vec!["witness".into()];
    let mut old = serde_json::to_value(&read).unwrap();
    assert!(old.get("contribution").is_none());
    assert!(SelectedRead::header(&old).is_some());
    old["contribution"] = serde_json::Value::Null;
    assert!(SelectedRead::header(&old).is_none());
    read.contribution = Some(Contribution::additive(2.));
    let mut g = d.graph_mut();
    let tokens = g.token_nodes().to_vec();
    let result = g
        .add_node(
            NodeKind::Result,
            Provenance {
                mode: Mode::Statistical,
                by: None,
                op: "fixture".into(),
            },
        )
        .unwrap();
    let source = g.types.id("source");
    let witness = g.types.id("witness");
    g.add_edge(tokens[2], source, result, 1.).unwrap();
    for (i, id) in [2, 3].into_iter().enumerate() {
        g.add_edge(result, witness, tokens[i], 1.).unwrap();
        assert_eq!(read.found(&g).unwrap(), vec![(id, 1.)]);
        assert!(read.predict(&g, &base()).unwrap()[id as usize] > base()[id as usize]);
        g.remove_edges(result, witness).unwrap();
        assert_eq!(bits(&read.predict(&g, &base()).unwrap()), bits(&base()));
    }
}

/// The seven flags as they were written in Rust before the conditions became model data (#304 at 9b4cff30), kept here
/// only as the reference the supplied data must reproduce.
fn hard_coded(
    s: &crate::selected_read::SelectedRead,
    g: &Graph,
    base: &[f64],
    found: &[(u32, f64)],
) -> usize {
    let scores: Vec<_> = found.iter().map(|e| base[e.0 as usize]).collect();
    let Some(&index) = crate::address::top_k(&scores, 1, |_, _| true).first() else {
        return 0;
    };
    let (id, w) = found[index];
    let best = base.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mass = found.iter().map(|e| base[e.0 as usize].exp()).sum::<f64>();
    let peak = found.iter().map(|e| e.1).fold(0., f64::max);
    let ids = g.token_sequence().unwrap();
    let recent = (ids.iter().rev().take(3)).any(|&n| {
        let form = crate::lexical::form_of(g, n).ok();
        form.and_then(|f| s.rows.row(g, f)) == Some(id)
    });
    let flags = [
        mass >= 0.1,
        base[id as usize] >= best - 5f64.ln(),
        w == peak,
        peak > 0.5,
        found.iter().any(|e| e.1 != peak),
        found.len() <= 8,
        recent,
    ];
    (flags.iter().enumerate()).fold(0, |x, (i, &yes)| x | (usize::from(yes) << i))
}

/// COMPOSE-005's supplied conditions give the cell the hard-coded flags gave, over states that set each flag both ways.
#[test]
fn the_supplied_conditions_reproduce_the_hard_coded_flags() {
    let c5 = compose_005();
    let s = selected(0.5);
    let mut seen = std::collections::BTreeSet::new();
    for ids in [&[2u32, 3, 4, 5][..], &[2, 3, 5, 2], &[4, 4, 4, 2, 3], &[5]] {
        let d = document(ids);
        let g = d.graph();
        for scale in [0.05, 0.3, 1.0, 4.0] {
            let base: Vec<f64> = base().iter().map(|b| b * scale).collect();
            let candidates: [&[(u32, f64)]; 6] = [
                &[],
                &[(2, 1.)],
                &[(2, 0.4), (3, 0.4)],
                &[(1, 0.2), (2, 0.9), (4, 0.6)],
                &[(0, 0.7), (1, 0.7), (2, 0.1), (3, 0.3), (4, 2.0), (5, 0.5)],
                &[(3, 0.6), (5, 0.6)],
            ];
            for found in candidates {
                let k = s.condition(&c5.predicates, &g, &base, found).unwrap();
                assert_eq!(
                    k,
                    hard_coded(&s, &g, &base, found),
                    "{ids:?} {scale} {found:?}"
                );
                seen.insert(k);
            }
        }
    }
    // the states are not all one cell: several flags change between them
    assert!(seen.len() > 4, "{seen:?}");
}

/// The row index is a cache attached at load (`Sections::attach_rows`), not part of a policy, so `check` does not see
/// it; a read made without it refuses, typed, at the first form it would turn into an outcome.
#[test]
fn a_read_without_its_row_index_refuses_at_its_first_word() {
    let d = document(&FACTS);
    let r = read(&[(Evidence::SharedOnce, 2.)], 0.5);
    let mut bare = r.clone();
    bare.rows = Default::default();
    assert!(bare.check(WIDTH).is_ok());
    assert!(bare.write_selection(&mut d.graph_mut()).is_err());
    r.write_selection(&mut d.graph_mut()).unwrap();
    let g = d.graph();
    let mut s = selected(0.5);
    assert!(!s.found(&g).unwrap().is_empty());
    s.rows = Default::default();
    assert!(s.check(WIDTH).is_ok());
    assert!(s.found(&g).is_err());
}

/// The encoding of #304 before its conditions were model data (a bare 8 x 16 table) is not a policy: the loader refuses
/// it as an invalid selected policy, typed (`NativeRefusal::Unadmitted`), never by reading it some other way.
#[test]
fn the_old_conditional_encoding_is_not_a_policy() {
    let mut s = selected(0.5);
    s.contribution = Some(crate::selected_read::Contribution::additive(1.));
    let mut old = serde_json::to_value(&s).unwrap();
    assert!(crate::selected_read::SelectedRead::header(&old).is_some());
    let table = vec![vec![0u8; 16]; 8];
    old["contribution"]["evidence"] = json!({ "conditional": table });
    old["contribution"]["weight"] = json!("1.0");
    assert!(crate::selected_read::SelectedRead::header(&old).is_none());
}

#[test]
fn regulator_recency_uses_directed_order() {
    let d = document(&[2, 3, 4, 5]);
    let mut g = d.graph_mut();
    let s = selected(0.5);
    let c5 = compose_005();
    let recent = |g: &Graph| s.condition(&c5.predicates, g, &base(), &[(2, 1.)]).unwrap() & 64;
    assert_eq!(recent(&g), 0);
    let rel = g.types.get(crate::state::sequence::PRECEDES).unwrap();
    let ids = g.token_sequence().unwrap();
    g.remove_edges(ids[0], rel).unwrap();
    assert!(s
        .condition(&c5.predicates, &g, &base(), &[(2, 1.)])
        .is_err());
    g.add_edge(ids[3], rel, ids[0], 1.).unwrap();
    assert_eq!(recent(&g), 64);
}
