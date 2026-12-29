//! Graph edits of the slot memory through ComposedSession (set, move, clear): each changes the one slot it names, is
//! recorded and marks the edited Entity nodes; refused edits change nothing; with the text held constant, emptying
//! the memory changes the read; an edited session makes no fitting rows.
use super::*;
use qlm_alu::Value;
use qlm_block::compose::edit_request::{GraphEditError, GraphEditRequest as R};
use qlm_block::compose::edit_route::EditRouteError;
use qlm_block::compose::graph_edit::{keys, GraphEdit, NODE_MARK, PROVENANCE, RECORD_KEY};
use qlm_block::compose::slot_edit::{SlotEditError, SlotWord, NEW_NODE_IN_REGION};
use qlm_block::slots::Fact;

type Session = ComposedSession<Arc<Model>>;

fn session(c: &Composition, m: &Arc<Model>) -> Session {
    c.session_with(m.clone(), Policy::Threshold, 200, Some(Box::new(Flat)))
        .unwrap()
}

/// The first span of the slot tests' document: it writes slots.
fn first_span(m: &Model) -> Vec<u32> {
    vec![20, 5, 7, 22, 9, m.end() as u32]
}

fn entries(s: &Session) -> BTreeMap<u32, BTreeMap<u32, Fact>> {
    s.slot_entries().unwrap().unwrap().into_iter().collect()
}

/// Another slot value of `class` than `not` (the fixture's data: class w % 3, values odd).
fn other_value(m: &Model, class: u32, not: u32) -> u32 {
    let d = data(m).slots.unwrap().slots;
    (0..d.slot_of.len() as u32)
        .find(|&w| d.slot_of[w as usize] == class && d.value[w as usize] && w != not && w != UNK)
        .unwrap()
}

fn mark(s: &Session, word: u32) -> Option<Value> {
    let g = s.document().graph();
    let n = qlm_block::slots::SlotView::of(&g).referent(word).unwrap()?;
    g.attr(n, g.types.get(NODE_MARK)?).cloned()
}

#[test]
fn slot_edits_change_the_slot_they_name_and_are_recorded() {
    let m = model();
    let c = Composition::new(config(&m), data(&m), m.v1()).unwrap();
    let mut s = session(&c, &m);
    for w in first_span(&m) {
        s.push(w).unwrap();
    }
    let before = entries(&s);
    let (&key, slots) = before.iter().next().expect("the span wrote slots");
    let (&class, &fact) = slots.iter().next().unwrap();
    let clock = before
        .values()
        .flat_map(|x| x.values().map(|f| f.time))
        .max()
        .unwrap();
    // set: the new value at the memory's clock; the other slots unchanged
    let v = other_value(&m, class, fact.value);
    s.apply_graph_edit(R::SlotSet {
        key,
        class,
        value: v,
    })
    .unwrap();
    let after = entries(&s);
    assert_eq!(
        after[&key][&class],
        Fact {
            value: v,
            time: clock
        }
    );
    let rest = |e: &BTreeMap<u32, BTreeMap<u32, Fact>>| {
        let mut e = e.clone();
        e.get_mut(&key).unwrap().remove(&class);
        e
    };
    assert_eq!(rest(&after), rest(&before));
    // move: to an entity that has no such slot, keeping its time
    let to = (0..m.v1() as u32)
        .find(|w| *w != key && !before.get(w).is_some_and(|x| x.contains_key(&class)))
        .unwrap();
    s.apply_graph_edit(R::SlotMove {
        key,
        class,
        to_key: to,
    })
    .unwrap();
    let moved = entries(&s);
    assert!(!moved.get(&key).is_some_and(|x| x.contains_key(&class)));
    assert_eq!(
        moved[&to][&class],
        Fact {
            value: v,
            time: clock
        }
    );
    // clear
    s.apply_graph_edit(R::SlotClear { key: to, class }).unwrap();
    assert!(!entries(&s).get(&to).is_some_and(|x| x.contains_key(&class)));
    // recorded in order, and the edited Entity nodes carry the index of their latest edit
    let r = s.record();
    let kinds: Vec<_> = (r[RECORD_KEY].as_array().unwrap().iter())
        .map(|e| {
            (
                e[keys::KIND].as_str().unwrap().to_string(),
                e[keys::PROVENANCE].clone(),
            )
        })
        .collect();
    let want = [keys::SLOT_SET, keys::SLOT_MOVE, keys::SLOT_CLEAR]
        .map(|k| (k.to_string(), PROVENANCE.into()));
    assert_eq!(kinds, want);
    assert_eq!(r[RECORD_KEY][0][keys::OLD], fact.value);
    assert_eq!(r[RECORD_KEY][1][keys::REPLACED], serde_json::Value::Null);
    assert!(
        matches!(s.graph_edits()[0], GraphEdit::SlotSet { old: Some(o), new, .. } if o == fact.value && new == v)
    );
    assert_eq!(mark(&s, key), Some(Value::int(1)), "set, then moved from");
    assert_eq!(mark(&s, to), Some(Value::int(2)), "moved to, then cleared");
}

#[test]
fn refused_slot_edits_change_nothing() {
    let m = model();
    let c = Composition::new(config(&m), data(&m), m.v1()).unwrap();
    let mut s = session(&c, &m);
    for w in first_span(&m) {
        s.push(w).unwrap();
    }
    let before = entries(&s);
    let (&key, slots) = before.iter().next().unwrap();
    let (&class, &fact) = slots.iter().next().unwrap();
    let v1 = m.v1() as u32;
    let empty = (0..v1).find(|w| !before.contains_key(w)).unwrap();
    let d = data(&m).slots.unwrap().slots;
    let wrong_class = (0..v1).find(|&w| d.slot_of[w as usize] != class).unwrap();
    let classes = d.slot_of.iter().max().unwrap() + 1;
    let refused = |r: Result<(), GraphEditError>, want: &str| {
        let e = r.unwrap_err().to_string();
        assert!(e.contains(want), "{want}: {e}");
    };
    refused(
        s.apply_graph_edit(R::SlotSet {
            key: v1,
            class,
            value: fact.value,
        }),
        "outside the vocabulary",
    );
    refused(
        s.apply_graph_edit(R::SlotSet {
            key,
            class,
            value: v1,
        }),
        "outside the vocabulary",
    );
    refused(
        s.apply_graph_edit(R::SlotSet {
            key,
            class,
            value: wrong_class,
        }),
        "belongs to slot class",
    );
    refused(
        s.apply_graph_edit(R::SlotSet {
            key,
            class: classes,
            value: fact.value,
        }),
        "outside 0..",
    );
    refused(
        s.apply_graph_edit(R::SlotClear {
            key,
            class: classes,
        }),
        "outside 0..",
    );
    refused(
        s.apply_graph_edit(R::SlotMove {
            key,
            class: classes,
            to_key: empty,
        }),
        "outside 0..",
    );
    let own = (0..v1)
        .find(|&w| d.slot_of[w as usize] == class && w != key)
        .unwrap();
    refused(
        s.apply_graph_edit(R::SlotSet {
            key: own,
            class,
            value: own,
        }),
        "as its own value",
    );
    refused(
        s.apply_graph_edit(R::SlotMove {
            key,
            class,
            to_key: fact.value,
        }),
        "as its own value",
    );
    refused(
        s.apply_graph_edit(R::SlotMove {
            key,
            class,
            to_key: key,
        }),
        "to itself",
    );
    refused(
        s.apply_graph_edit(R::SlotMove {
            key,
            class,
            to_key: v1,
        }),
        "outside the vocabulary",
    );
    refused(
        s.apply_graph_edit(R::SlotMove {
            key: empty,
            class,
            to_key: key,
        }),
        "has no slot",
    );
    refused(
        s.apply_graph_edit(R::SlotClear { key: empty, class }),
        "has no slot",
    );
    refused(
        s.apply_graph_edit(R::SlotClear { key: v1, class }),
        "outside the vocabulary",
    );
    {
        let held = s.document().shared();
        let _read = held.borrow();
        refused(
            s.apply_graph_edit(R::SlotClear { key, class }),
            "during a push or a read",
        );
    }
    assert_eq!(entries(&s), before);
    assert!(s.graph_edits().is_empty() && s.record().get(RECORD_KEY).is_none());
    assert_eq!(mark(&s, key), None);
    // a stack without a slot read
    let (mut cfg, mut dt) = (config(&m), data(&m));
    cfg.stages.retain(|x| !matches!(x, StageConfig::Slots(_)));
    dt.slots = None;
    let c = Composition::new(cfg, dt, m.v1()).unwrap();
    let mut s = session(&c, &m);
    refused(
        s.apply_graph_edit(R::SlotClear { key, class }),
        "no slot read",
    );
}

/// The text held constant, the memory emptied between two spans: the read changes, and the session makes no fitting
/// rows.
#[test]
fn emptying_the_memory_changes_the_read() {
    let m = model();
    let c = Composition::new(config(&m), data(&m), m.v1()).unwrap();
    let (mut a, mut b) = (session(&c, &m), session(&c, &m));
    for w in first_span(&m) {
        a.push(w).unwrap();
        b.push(w).unwrap();
    }
    for (key, slots) in entries(&b) {
        for class in slots.keys() {
            b.apply_graph_edit(R::SlotClear { key, class: *class })
                .unwrap();
        }
    }
    assert!(entries(&b).is_empty());
    let (mut differ, rest) = (0, [20, 5, 7, 22]);
    for w in rest {
        let (p, q) = (a.next_log_probs().unwrap(), b.next_log_probs().unwrap());
        differ += usize::from(p != q);
        a.push(w).unwrap();
        b.push(w).unwrap();
    }
    assert!(differ > 0, "the slot read used the memory");
    assert_eq!(a.document().tokens(), b.document().tokens());
    let cfg = InvokeRowsConfig {
        top_k: 3,
        every: false,
        positions: RowPositions::All,
        classes: None,
        evidence: None,
    };
    let e = b.invoke_rows(&[5, 7], &cfg).unwrap_err();
    assert!(e.to_string().contains("graph edits"), "{e}");
}

/// The read and the session after the first span, with an edit applied between it and the next position.
fn edited(c: &Composition, m: &Arc<Model>, edit: impl FnOnce(&mut Session)) -> (Session, Vec<f64>) {
    let mut s = session(c, m);
    for w in first_span(m) {
        s.push(w).unwrap();
    }
    edit(&mut s);
    let p = s.next_log_probs().unwrap();
    (s, p)
}

/// Causal, per edit type, against the unedited control on the same text: setting a slot of the entity the read
/// addresses raises the new value and lowers the old; moving the fact away lowers it; a self-write (the value it holds,
/// at the time it holds it) leaves every bit of the read unchanged, so the edit's record and mark are inert.
#[test]
fn set_and_move_shift_the_read_toward_the_edit() {
    let m = model();
    let c = Composition::new(config(&m), data(&m), m.v1()).unwrap();
    let (control, base) = edited(&c, &m, |_| {});
    let mem = entries(&control);
    let (&key, slots) = mem.iter().next().unwrap();
    let mut tested = 0;
    for (&class, &fact) in slots {
        let (old, v) = (fact.value as usize, other_value(&m, class, fact.value));
        assert!(base[old].is_finite() && base[v as usize].is_finite());
        let (s, p) = edited(&c, &m, |s| {
            s.apply_graph_edit(R::SlotSet {
                key,
                class,
                value: v,
            })
            .unwrap()
        });
        assert_eq!(
            s.document().tokens(),
            control.document().tokens(),
            "the same text"
        );
        assert!(p[v as usize] > base[v as usize], "set: the new value rises");
        assert!(p[old] < base[old], "set: the old value falls");
        let to = (0..m.v1() as u32)
            .find(|w| *w != key && !mem.contains_key(w) && *w != fact.value)
            .unwrap();
        let (_, q) = edited(&c, &m, |s| {
            s.apply_graph_edit(R::SlotMove {
                key,
                class,
                to_key: to,
            })
            .unwrap()
        });
        assert!(
            q[old] < base[old],
            "move: the value leaves the entity's read"
        );
        let bits = |x: &[f64]| x.iter().map(|y| y.to_bits()).collect::<Vec<_>>();
        let (same, r) = edited(&c, &m, |s| {
            s.apply_graph_edit(R::SlotSet {
                key,
                class,
                value: fact.value,
            })
            .unwrap()
        });
        assert_eq!(bits(&r), bits(&base), "a self-write is bit-identical");
        assert_eq!(same.graph_edits().len(), 1, "and still recorded");
        tested += 1;
    }
    assert!(tested >= 2, "every slot of the addressed entity");
}

/// Read, edit, read again at the same position: the second read is the edited graph's (the one a session edited
/// before its first read makes), not the distribution the first read cached; a self-write read again gives back every
/// bit of the first read. Each distribution the session reports is checked: the stack's (`base_log_probs`) and the
/// top's (`next_log_probs`).
#[test]
fn a_read_after_an_edit_at_the_same_position_is_the_edited_read() {
    let m = model();
    let c = Composition::new(config(&m), data(&m), m.v1()).unwrap();
    let bits = |x: &[f64]| x.iter().map(|y| y.to_bits()).collect::<Vec<_>>();
    let (control, base) = edited(&c, &m, |_| {});
    let (key, slots) = entries(&control).into_iter().next().unwrap();
    let (&class, &fact) = slots.iter().next().unwrap();
    let v = other_value(&m, class, fact.value);
    let (mut want, p) = edited(&c, &m, |s| {
        s.apply_graph_edit(R::SlotSet {
            key,
            class,
            value: v,
        })
        .unwrap()
    });
    assert_ne!(bits(&p), bits(&base), "the edit changes the read");
    let want_stack = want.base_log_probs().unwrap();
    // read, then edit: the first read is the unedited one, the second the edited one
    let (mut s, first) = edited(&c, &m, |_| {});
    let first_stack = s.base_log_probs().unwrap();
    assert_eq!(bits(&first), bits(&base));
    s.apply_graph_edit(R::SlotSet {
        key,
        class,
        value: v,
    })
    .unwrap();
    assert_eq!(
        bits(&s.next_log_probs().unwrap()),
        bits(&p),
        "the read after the edit"
    );
    assert_eq!(bits(&s.base_log_probs().unwrap()), bits(&want_stack));
    assert_ne!(bits(&want_stack), bits(&first_stack));
    assert_eq!(
        s.graph_edits(),
        want.graph_edits(),
        "the same edit recorded"
    );
    // a self-write after a read: every bit of the read again, and the edit recorded
    let (mut same, first) = edited(&c, &m, |_| {});
    same.apply_graph_edit(R::SlotSet {
        key,
        class,
        value: fact.value,
    })
    .unwrap();
    assert_eq!(bits(&same.next_log_probs().unwrap()), bits(&first));
    assert_eq!(bits(&same.base_log_probs().unwrap()), bits(&first_stack));
    assert_eq!(same.graph_edits().len(), 1);
}

/// A move onto an entity that already holds the class replaces its value (recorded as `replaced`).
#[test]
fn a_move_onto_a_held_slot_replaces_it() {
    let m = model();
    let c = Composition::new(config(&m), data(&m), m.v1()).unwrap();
    let (mut s, _) = edited(&c, &m, |_| {});
    let mem = entries(&s);
    let (&key, slots) = mem.iter().next().unwrap();
    let (&class, &fact) = slots.iter().next().unwrap();
    let to = (0..m.v1() as u32)
        .find(|w| *w != key && !mem.contains_key(w) && *w != fact.value)
        .unwrap();
    let held = other_value(&m, class, fact.value);
    s.apply_graph_edit(R::SlotSet {
        key: to,
        class,
        value: held,
    })
    .unwrap();
    s.apply_graph_edit(R::SlotMove {
        key,
        class,
        to_key: to,
    })
    .unwrap();
    assert_eq!(entries(&s)[&to][&class].value, fact.value);
    assert!(
        matches!(s.graph_edits()[1], GraphEdit::SlotMove { replaced: Some(r), .. } if r == held)
    );
    assert_eq!(s.record()[RECORD_KEY][1][keys::REPLACED], held);
}

/// Past the graph's budgets an edit is refused and nothing changes: no slot, no log, no record key, no mark. A move
/// writes both slots or neither.
#[test]
fn an_edit_past_the_budgets_changes_nothing() {
    let m = model();
    let c = Composition::new(config(&m), data(&m), m.v1()).unwrap();
    let (mut s, _) = edited(&c, &m, |_| {});
    let before = entries(&s);
    let (&key, slots) = before.iter().next().unwrap();
    let (&class, &fact) = slots.iter().next().unwrap();
    let fresh = (0..m.v1() as u32)
        .find(|w| {
            *w != key
                && *w != fact.value
                && qlm_block::slots::SlotView::of(&s.document().graph())
                    .referent(*w)
                    .unwrap()
                    .is_none()
        })
        .unwrap();
    {
        let mut g = s.document().graph_mut();
        let b = g.state_budgets().unwrap();
        g.set_state_budgets(qlm_block::state::StateBudgets { max_nodes: 0, ..b });
    }
    let refused = |r: Result<(), GraphEditError>| {
        let e = r.unwrap_err().to_string();
        assert!(e.contains("Budget"), "{e}");
    };
    refused(s.apply_graph_edit(R::SlotMove {
        key,
        class,
        to_key: fresh,
    }));
    refused(s.apply_graph_edit(R::SlotSet {
        key: fresh,
        class,
        value: fact.value,
    }));
    let n_edges = s
        .document()
        .graph()
        .outgoing(
            qlm_block::slots::SlotView::of(&s.document().graph())
                .referent(key)
                .unwrap()
                .unwrap(),
        )
        .as_slice()
        .len();
    {
        let mut g = s.document().graph_mut();
        let b = g.state_budgets().unwrap();
        g.set_state_budgets(qlm_block::state::StateBudgets {
            max_nodes: usize::MAX,
            max_edges: n_edges,
            ..b
        });
    }
    let unused = (0..3).find(|k| !slots.contains_key(k)).unwrap();
    let v = other_value(&m, unused, fact.value);
    refused(s.apply_graph_edit(R::SlotSet {
        key,
        class: unused,
        value: v,
    }));
    assert_eq!(entries(&s), before);
    assert!(s.graph_edits().is_empty() && s.record().get(RECORD_KEY).is_none());
    assert_eq!(mark(&s, key), None);
    assert!(
        !s.broken(),
        "a refused move was undone: the session goes on"
    );
}

/// An edit that would add a node while a spelled word's region is open is refused (the node would be the region's,
/// released when the word ends, leaving a logged edit that no longer exists); after the word, the same edit is made.
#[test]
fn an_edit_adding_a_node_inside_an_open_region_is_refused() {
    let m = model();
    let c = Composition::new(config(&m), data(&m), m.v1()).unwrap();
    let (mut s, _) = edited(&c, &m, |_| {});
    let before = entries(&s);
    let (&key, slots) = before.iter().next().unwrap();
    let (&class, &fact) = slots.iter().next().unwrap();
    let fresh = (0..m.v1() as u32)
        .find(|w| {
            *w != key
                && *w != fact.value
                && qlm_block::slots::SlotView::of(&s.document().graph())
                    .referent(*w)
                    .unwrap()
                    .is_none()
        })
        .unwrap();
    let v = s.spell().unwrap().vocab().clone();
    let ch = |c: char| v.first_char_id() + v.symbol(c).unwrap() as u32;
    for t in [v.spell_id(), ch('1')] {
        s.next_log_probs().unwrap();
        s.push(t).unwrap();
    }
    assert!(
        s.document().graph().open_regions() > 0,
        "inside a spelled word"
    );
    // every slot edit adds a version node, a clear included
    for (named, edit) in [
        (
            fresh,
            R::SlotSet {
                key: fresh,
                class,
                value: fact.value,
            },
        ),
        (
            fresh,
            R::SlotMove {
                key,
                class,
                to_key: fresh,
            },
        ),
        (key, R::SlotClear { key, class }),
    ] {
        let e = s.apply_graph_edit(edit).unwrap_err();
        assert!(
            matches!(e, GraphEditError::Slot(SlotEditError::NewNodeInRegion { entity, .. }) if entity == named),
            "{e}"
        );
        assert!(e.to_string().contains(NEW_NODE_IN_REGION), "{e}");
    }
    assert_eq!(entries(&s), before);
    assert!(s.graph_edits().is_empty() && !s.broken());
    for t in [ch('2'), v.eow_id()] {
        s.next_log_probs().unwrap();
        s.push(t).unwrap();
    }
    assert_eq!(s.document().graph().open_regions(), 0, "the word ended");
    s.apply_graph_edit(R::SlotSet {
        key: fresh,
        class,
        value: fact.value,
    })
    .unwrap();
    assert_eq!(entries(&s)[&fresh][&class].value, fact.value);
    // the Entity the edit made is the experimenter's, not the text's or the model's
    let g = s.document().graph();
    let n = qlm_block::slots::SlotView::of(&g)
        .referent(fresh)
        .unwrap()
        .unwrap();
    assert_eq!(
        g.provenance(n).unwrap().mode,
        qlm_block::state::Mode::Intervention
    );
}

/// Nothing an intervention writes is counted as text: a token pushed with origin Intervention is refused, unchanged.
#[test]
fn a_token_with_origin_intervention_is_refused() {
    let m = model();
    let c = Composition::new(config(&m), data(&m), m.v1()).unwrap();
    let (mut s, _) = edited(&c, &m, |_| {});
    let before = s.document().tokens();
    let e = s
        .push_from(3, qlm_block::state::Mode::Intervention)
        .unwrap_err();
    assert!(
        e.contains(qlm_block::readout::rows::NOT_A_TOKEN_ORIGIN),
        "{e}"
    );
    assert_eq!(s.document().tokens(), before);
    let e = s
        .push_unscored_from(3, qlm_block::state::Mode::Intervention)
        .unwrap_err();
    assert!(
        e.contains(qlm_block::readout::rows::NOT_A_TOKEN_ORIGIN),
        "{e}"
    );
    s.push_from(3, qlm_block::state::Mode::Observed).unwrap();
}

/// The slot edits' records and refusals, byte for byte what `ComposedSession::set_slot`, `move_slot` and
/// `clear_slot` wrote and said before they moved onto `apply_graph_edit` (captured from those methods on 16 Dec 2026,
/// on this fixture), each refusal typed.
#[test]
fn the_slot_edits_records_and_refusals_are_those_of_the_methods_they_replaced() {
    const RECORD: &str = concat!(
        r#"[{"class":0,"key":7,"kind":"slot_set","new":15,"old":9,"provenance":"intervention"},"#,
        r#"{"class":0,"key":7,"kind":"slot_move","provenance":"intervention","replaced":null,"to_key":0,"value":15},"#,
        r#"{"class":0,"key":0,"kind":"slot_clear","old":15,"provenance":"intervention"}]"#
    );
    let m = model();
    let c = Composition::new(config(&m), data(&m), m.v1()).unwrap();
    // the capture's session: the first span pushed, no read after it
    let mut s = session(&c, &m);
    for w in first_span(&m) {
        s.push(w).unwrap();
    }
    let (key, class, value, v1) = (7, 0, 9, m.v1() as u32);
    assert_eq!(entries(&s)[&key][&class].value, value, "the fixture's slot");
    let (vocab, classes) = (v1 as usize, 3);
    use SlotEditError as S;
    let cases = [
        (
            R::SlotSet {
                key: v1,
                class,
                value,
            },
            S::OutsideVocabulary {
                word: SlotWord::Entity,
                id: v1,
                size: vocab,
            },
            "entity 41 outside the vocabulary 0..41",
        ),
        (
            R::SlotSet {
                key,
                class,
                value: v1,
            },
            S::OutsideVocabulary {
                word: SlotWord::Value,
                id: v1,
                size: vocab,
            },
            "value 41 outside the vocabulary 0..41",
        ),
        (
            R::SlotSet {
                key,
                class,
                value: 1,
            },
            S::OtherClass {
                value: 1,
                own: 1,
                class,
            },
            "value 1 belongs to slot class 1, not 0",
        ),
        (
            R::SlotSet {
                key,
                class: classes,
                value,
            },
            S::ClassOutside {
                class: classes,
                classes,
            },
            "slot class 3 outside 0..3",
        ),
        (
            R::SlotClear {
                key,
                class: classes,
            },
            S::ClassOutside {
                class: classes,
                classes,
            },
            "slot class 3 outside 0..3",
        ),
        (
            R::SlotMove {
                key,
                class: classes,
                to_key: 0,
            },
            S::ClassOutside {
                class: classes,
                classes,
            },
            "slot class 3 outside 0..3",
        ),
        (
            R::SlotSet {
                key: 0,
                class,
                value: 0,
            },
            S::OwnValue { entity: 0 },
            "entity 0 as its own value",
        ),
        (
            R::SlotMove {
                key,
                class,
                to_key: value,
            },
            S::OwnValue { entity: value },
            "entity 9 as its own value",
        ),
        (
            R::SlotMove {
                key,
                class,
                to_key: key,
            },
            S::MoveToItself { entity: key },
            "a move of entity 7's slot to itself",
        ),
        (
            R::SlotMove {
                key,
                class,
                to_key: v1,
            },
            S::OutsideVocabulary {
                word: SlotWord::Entity,
                id: v1,
                size: vocab,
            },
            "entity 41 outside the vocabulary 0..41",
        ),
        (
            R::SlotMove {
                key: 0,
                class,
                to_key: key,
            },
            S::EmptySlot { entity: 0, class },
            "entity 0 has no slot 0",
        ),
        (
            R::SlotClear { key: 0, class },
            S::EmptySlot { entity: 0, class },
            "entity 0 has no slot 0",
        ),
        (
            R::SlotClear { key: v1, class },
            S::OutsideVocabulary {
                word: SlotWord::Entity,
                id: v1,
                size: vocab,
            },
            "entity 41 outside the vocabulary 0..41",
        ),
    ];
    for (edit, want, text) in cases {
        let e = s.apply_graph_edit(edit.clone()).unwrap_err();
        assert_eq!(e, GraphEditError::Slot(want), "{edit:?}");
        assert_eq!(e.to_string(), text, "{edit:?}");
    }
    {
        let held = s.document().shared();
        let _read = held.borrow();
        let e = s.apply_graph_edit(R::SlotClear { key, class }).unwrap_err();
        assert_eq!(e, GraphEditError::Route(EditRouteError::GraphBorrowed));
        assert_eq!(e.to_string(), "a graph edit during a push or a read");
    }
    assert!(s.graph_edits().is_empty());
    s.apply_graph_edit(R::SlotSet {
        key,
        class,
        value: 15,
    })
    .unwrap();
    s.apply_graph_edit(R::SlotMove {
        key,
        class,
        to_key: 0,
    })
    .unwrap();
    s.apply_graph_edit(R::SlotClear { key: 0, class }).unwrap();
    let record = serde_json::to_string(&s.record()[RECORD_KEY]).unwrap();
    assert_eq!(record, RECORD);
    // the Entity the move created for key 0 (after the set's and the move's version nodes)
    let zero = qlm_block::slots::SlotView::of(&s.document().graph())
        .referent(0)
        .unwrap()
        .unwrap();
    assert_eq!(
        s.graph_edits(),
        [
            GraphEdit::SlotSet {
                key,
                class,
                old: Some(value),
                new: 15,
                node: 194
            },
            GraphEdit::SlotMove {
                key,
                to_key: 0,
                class,
                value: 15,
                replaced: None,
                nodes: [194, zero]
            },
            GraphEdit::SlotClear {
                key: 0,
                class,
                old: 15,
                node: zero
            },
        ]
    );
    // past the graph's budgets: the shared write routine's refusal, typed
    let (mut s, _) = edited(&c, &m, |_| {});
    {
        let mut g = s.document().graph_mut();
        let b = g.state_budgets().unwrap();
        g.set_state_budgets(qlm_block::state::StateBudgets { max_nodes: 0, ..b });
    }
    let fresh = (0..v1)
        .find(|w| {
            *w != key
                && *w != value
                && qlm_block::slots::SlotView::of(&s.document().graph())
                    .referent(*w)
                    .unwrap()
                    .is_none()
        })
        .unwrap();
    for edit in [
        R::SlotMove {
            key,
            class,
            to_key: fresh,
        },
        R::SlotSet {
            key: fresh,
            class,
            value,
        },
    ] {
        let e = s.apply_graph_edit(edit).unwrap_err();
        assert_eq!(
            e,
            GraphEditError::Slot(S::Write(qlm_block::cycle::WriteRefusal::Budget(
                "max_nodes"
            )))
        );
        assert_eq!(e.to_string(), "Budget(\"max_nodes\")");
    }
    // a stack without a slot read
    let (mut cfg, mut dt) = (config(&m), data(&m));
    cfg.stages.retain(|x| !matches!(x, StageConfig::Slots(_)));
    dt.slots = None;
    let c = Composition::new(cfg, dt, m.v1()).unwrap();
    let e = session(&c, &m)
        .apply_graph_edit(R::SlotClear { key, class })
        .unwrap_err();
    assert_eq!(e, GraphEditError::Slot(S::NoSlotRead));
    assert_eq!(e.to_string(), "the stack has no slot read");
}

/// Every type a slot session's graph holds (Entities, slot facts, the slot read's state) is authoritative or derived.
#[test]
fn every_type_on_a_slot_graph_is_authoritative_or_derived() {
    use qlm_block::compose::reconstruct::category;
    let m = model();
    let c = Composition::new(config(&m), data(&m), m.v1()).unwrap();
    let mut s = session(&c, &m);
    for w in first_span(&m) {
        s.push(w).unwrap();
    }
    s.next_log_probs().unwrap();
    let declared = s.derived_types();
    let g = s.document().graph();
    let unclassified: Vec<String> = (0..g.types.len())
        .map(|t| g.types.name(t as _).to_string())
        .filter(|n| category(n, &declared).is_none())
        .collect();
    assert_eq!(unclassified, Vec::<String>::new());
}

/// A slot transplant, then a Token edit of the fact sentence's value word: the fact the transplant replaced is
/// re-derived from the new word, so the transplant no longer finds what it replaced. Refused, typed
/// (ReconstructionConflict: target_changed), with the slot memory and the edit log unchanged.
#[test]
fn a_token_edit_under_a_slot_transplant_is_a_conflict() {
    use qlm_block::compose::reconstruct::ReconstructError;
    let m = model();
    let c = Composition::new(config(&m), data(&m), m.v1()).unwrap();
    let mut s = session(&c, &m);
    let span = first_span(&m);
    for &w in &span {
        s.push(w).unwrap();
    }
    let before = entries(&s);
    let (&key, slots) = before.iter().next().unwrap();
    let (&class, &fact) = slots.iter().next().unwrap();
    let v = other_value(&m, class, fact.value);
    s.apply_graph_edit(R::SlotSet {
        key,
        class,
        value: v,
    })
    .unwrap();
    s.push_unscored(20).unwrap();
    let (slots_before, edits_before) = (entries(&s), s.graph_edits().len());
    let value_word = span.iter().position(|&w| w == fact.value).unwrap();
    let node = s.document().graph().token_nodes()[value_word];
    match s.apply_graph_edit(R::TokenSet { node, token: 22 }) {
        Err(GraphEditError::Reconstruct(ReconstructError::TargetChanged { .. })) => {}
        other => panic!("not a conflict: {other:?}"),
    }
    assert_eq!(entries(&s), slots_before);
    assert_eq!(s.graph_edits().len(), edits_before);
}

/// A single stored relation moves between existing entities, with its
/// target, timestamp and the entire token stream fixed. Query the real
/// composed distribution before and after, including its cached path.
#[test]
fn a_relation_move_and_its_inverse_control_the_composed_read() {
    use qlm_block::reads::walk::{EdgeScore, Relations, Walk};
    use qlm_block::reads::Address;
    let m = model();
    let c = Composition::new(config(&m), data(&m), m.v1()).unwrap();
    let (mut s, initial) = edited(&c, &m, |_| {});
    let words = s.document().tokens();
    let original = entries(&s);
    let (&key, slots) = original.iter().next().unwrap();
    let (&class, &fact) = slots.iter().next().unwrap();
    let other = slots
        .values()
        .find(|f| f.value != fact.value && !original.contains_key(&f.value))
        .unwrap()
        .value;
    let address = |s: &Session, word| {
        let g = s.document().graph();
        let start = qlm_block::slots::SlotView::of(&g)
            .referent(word)
            .unwrap()
            .unwrap();
        let rel = g
            .types
            .get(&format!("{}{}", qlm_block::slots::SLOT_PREFIX, class))
            .unwrap();
        // through the slot's current version to the value it holds
        let value_of = g
            .types
            .get(qlm_block::slots::versions::names::VALUE_OF)
            .unwrap();
        Walk {
            starts: &[start],
            exclude: &[],
            second: None,
            relations: Relations::Only(&[rel]),
            through: Some(Relations::Only(&[value_of])),
            scoring: EdgeScore::Weight,
        }
        .scores(&g, start)
        .unwrap()
    };
    let old = address(&s, key);
    assert_eq!(old.len(), 1);
    assert!(address(&s, other).is_empty());
    let count = s.document().graph().len();
    s.apply_graph_edit(R::SlotMove {
        key,
        class,
        to_key: other,
    })
    .unwrap();
    // the move is one write list, a new version on each key: the key's holds nothing, the other's the value
    assert_eq!(s.document().graph().len(), count + 2);
    assert!(address(&s, key).is_empty());
    assert_eq!(address(&s, other), old);
    assert_eq!(s.document().tokens(), words);
    let moved = s.next_log_probs().unwrap();
    assert!(moved[fact.value as usize] < initial[fact.value as usize]);
    assert_eq!(entries(&s)[&other][&class], fact);
    s.apply_graph_edit(R::SlotMove {
        key: other,
        class,
        to_key: key,
    })
    .unwrap();
    assert_eq!(entries(&s), original);
    assert_eq!(s.document().tokens(), words);
    let restored = s.next_log_probs().unwrap();
    assert_eq!(initial.len(), restored.len());
    assert!(initial
        .iter()
        .zip(restored)
        .all(|(x, y)| x.to_bits() == y.to_bits()));
}

#[test]
fn span_versions_survive_checkpoint_and_keep_prior_edges() {
    use qlm_block::slots::SlotView;
    let m = model();
    let mut cfg = config(&m);
    let StageConfig::Slots(stage) = &mut cfg.stages[2] else {
        unreachable!()
    };
    stage.rules.max_versions = 2;
    assert_eq!(ComposeConfig::from_json(&cfg.to_json()).unwrap(), cfg);
    let c = Composition::new(cfg, data(&m), m.v1()).unwrap();
    let (_dir, path) = write(&c, &m, "span-history");
    let ck = Checkpoint::open(&path).unwrap();
    for limit in [json!(0), json!(null), json!(4294967296u64)] {
        let mut bad = ck.clone();
        bad.manifest["config"]["composition"]["slot_rules"]["max_versions"] = limit;
        assert!(Sections::from_checkpoint(&bad).is_err());
    }
    // a checkpoint whose slot rules do not declare the version budget is refused, naming the declaration
    let mut undeclared = ck.clone();
    (undeclared.manifest["config"]["composition"]["slot_rules"].as_object_mut())
        .unwrap()
        .remove("max_versions");
    let e = Sections::from_checkpoint(&undeclared)
        .unwrap_err()
        .to_string();
    assert!(e.contains(qlm_block::compose::MISSING_MAX_VERSIONS), "{e}");
    let mut bad = Sections::from_checkpoint(&ck).unwrap();
    bad.slot_rules.as_mut().unwrap().max_versions = 0;
    assert!(bad.check().is_err());
    let loaded =
        Composition::from_sections(Sections::from_checkpoint(&ck).unwrap(), &ck.vocab).unwrap();
    assert_eq!(c.config(), loaded.config());
    // the control keeps more versions: the reads see only each slot's current version, so they are equal
    let wider = Composition::new(config(&m), data(&m), m.v1()).unwrap();
    let mut s = session(&loaded, &m);
    let mut control = session(&wider, &m);
    let end = m.end() as u32;
    // Span 1 writes class 2 twice. Only the second value is committed.
    for t in [7, 5, 17, end, 27, 23, end, 7, 29, end] {
        assert_eq!(
            s.next_log_probs().unwrap(),
            control.next_log_probs().unwrap()
        );
        s.push(t).unwrap();
        control.push(t).unwrap();
    }
    {
        let g = s.document().graph();
        let v = SlotView::of(&g);
        for (key, at, target, revision) in
            [(7, 1, 17, 1), (7, 2, 17, 1), (7, 3, 29, 3), (27, 3, 23, 2)]
        {
            let found = v.binding_at(v.candidates(key)[0], 2, at).unwrap().unwrap();
            assert_eq!(found.target, v.candidates(target)[0]);
            assert_eq!(found.revision, revision);
        }
    }
    assert!(s.replay_difference().unwrap().is_none());
    // Change only the old occurrence. A fresh lookup must see the changed
    // dependency even though both current answers remain identical.
    let now = entries(&s);
    let node = s.document().graph().token_nodes()[2];
    for replacement in [5, 17] {
        s.apply_graph_edit(
            R::TokenSet {
                node,
                token: replacement,
            }
            .at(qlm_block::compose::reconstruct::Epoch(0)),
        )
        .unwrap();
        let after = entries(&s);
        assert_eq!(after[&7], now[&7]);
        assert_eq!(after[&27], now[&27]);
        // Only 17 is addressable, so its reverse write must track the edit.
        assert_eq!(after.contains_key(&17), replacement == 17);
        assert!(s.replay_difference().unwrap().is_none());
        let g = s.document().graph();
        let view = SlotView::of(&g);
        let source = view.candidates(7)[0];
        assert_eq!(
            view.binding_at(source, 2, 1).unwrap().unwrap().target,
            view.candidates(replacement)[0]
        );
    }
    for t in [7, 35] {
        s.push(t).unwrap();
    }
    s.push(end).unwrap();
    let g = s.document().graph();
    let view = SlotView::of(&g);
    let source = view.candidates(7)[0];
    let prior = view.candidates(17)[0];
    use qlm_block::slots::{RetirementReason, Visibility};
    assert_eq!(
        view.visibility_at(source, 2, 0).unwrap(),
        Visibility::Absent
    );
    assert_eq!(
        view.visibility_at(source, 2, 2).unwrap(),
        Visibility::Retired {
            source,
            class: 2,
            revision: 1,
            at_token: Some(*g.token_nodes().last().unwrap()),
            reason: RetirementReason::VersionBudget
        }
    );
    assert!(view.binding_at(source, 2, 1).is_err());
    assert_eq!(
        view.binding_at(source, 2, 3).unwrap().unwrap().target,
        view.candidates(29)[0]
    );
    assert_eq!(
        view.binding_at(prior, 1, 1).unwrap().unwrap().target,
        source
    );
    drop(g);
    assert!(s.replay_difference().unwrap().is_none());
    assert_eq!(entries(&s)[&7][&2].value, 35);
}

#[test]
fn span_versions_budget_is_part_of_the_operator_and_must_be_declared() {
    use qlm_block::cycle::Operator;
    let m = model();
    let mut cfg = config(&m);
    let d = data(&m).slots.unwrap();
    let StageConfig::Slots(stage) = &mut cfg.stages[2] else {
        unreachable!()
    };
    let step =
        |s: &SlotStageConfig| SlotStep::new(d.slots.clone(), d.tables.clone(), s, m.end() as u32);
    stage.rules.max_versions = 1;
    let one = step(stage).unwrap().content();
    stage.rules.max_versions = 2;
    assert_ne!(one, step(stage).unwrap().content());
    stage.rules.max_versions = 0;
    assert!(step(stage).is_err());
    assert!(ComposeConfig::from_json(&cfg.to_json()).is_err());
    // a slot stage that does not declare its budget is refused, naming the declaration (no default)
    let StageConfig::Slots(stage) = &mut cfg.stages[2] else {
        unreachable!()
    };
    stage.rules.max_versions = 2;
    let mut j = cfg.to_json();
    for st in j["stages"].as_array_mut().unwrap() {
        st.as_object_mut().unwrap().remove("max_versions");
    }
    let e = ComposeConfig::from_json(&j).unwrap_err().to_string();
    assert!(e.contains(qlm_block::compose::MISSING_MAX_VERSIONS), "{e}");
}

#[test]
fn span_versions_protect_dependencies_and_refuse_only_when_all_are_held() {
    use qlm_block::slots::{SlotView, SlotWriteError, Visibility};
    let m = model();
    let end = m.end() as u32;
    let mut cfg = config(&m);
    let StageConfig::Slots(stage) = &mut cfg.stages[2] else {
        unreachable!()
    };
    stage.rules.max_versions = 2;
    let d = data(&m).slots.unwrap();
    let step = SlotStep::new(d.slots, d.tables, stage, end).unwrap();
    let c = Composition::new(cfg, data(&m), m.v1()).unwrap();
    let mut s = session(&c, &m);
    // Read revision one in a query span, then write two new revisions.
    for t in [7, 5, end, 7, 5, 14, end, 7, 23, end, 7, 29, end] {
        s.push(t).unwrap();
    }
    {
        let g = s.document().graph();
        let view = SlotView::of(&g);
        let source = view.candidates(7)[0];
        assert_eq!(
            view.binding_at(source, 2, 1).unwrap().unwrap().target,
            view.candidates(5)[0]
        );
        assert!(matches!(
            view.visibility_at(source, 2, 2).unwrap(),
            Visibility::Retired { revision: 2, .. }
        ));
        assert_eq!(
            view.binding_at(source, 2, 3).unwrap().unwrap().target,
            view.candidates(29)[0]
        );
    }
    for t in [7, 29, 14, end, 7, 35] {
        s.push(t).unwrap();
    }
    let before = entries(&s);
    let words = s.document().tokens();
    assert!(matches!(
        step.checked_writes(&s.document().graph(), end),
        Err(SlotWriteError::AllVersionsRequired {
            class: 2,
            limit: 2,
            ..
        })
    ));
    assert!(s.push(end).unwrap_err().contains("version budget"));
    assert_eq!(entries(&s), before);
    assert_eq!(s.document().tokens(), words);
    assert!(!s.broken());
    assert!(s.replay_difference().unwrap().is_none());
}

#[test]
fn span_versions_two_hop_read_requires_both_directed_occurrences() {
    use qlm_block::slots::SlotView;
    let m = model();
    let end = m.end() as u32;
    let mut cfg = config(&m);
    let StageConfig::Slots(stage) = &mut cfg.stages[2] else {
        unreachable!()
    };
    stage.rules.max_versions = 1;
    stage.carry = false;
    let c = Composition::new(cfg, data(&m), m.v1()).unwrap();
    for key in [7, 17] {
        let mut s = session(&c, &m);
        for t in [7, 17, end, 17, 5, end, 7, 5, 14, end] {
            s.push(t).unwrap();
        }
        {
            let g = s.document().graph();
            let v = SlotView::of(&g);
            // the read's Token depends on the two versions it went through, by derived_from edges to them
            let token = g.token_nodes()[7];
            let derived = g
                .types
                .get(qlm_block::cycle::selection::names::DERIVED_FROM)
                .unwrap();
            let (state_of, revision) = (
                g.types.get("state_of").unwrap(),
                g.types.get("revision").unwrap(),
            );
            let pinned: Vec<_> = (g.edges(token, derived).iter())
                .filter(|e| qlm_block::slots::is_version(&g, e.dst))
                .map(|e| {
                    (
                        g.edges(e.dst, state_of)[0].dst,
                        g.attr(e.dst, revision).cloned(),
                    )
                })
                .collect();
            assert_eq!(pinned.len(), 2);
            for (src, rev) in [(7, 1), (17, 2)] {
                assert!(pinned.contains(&(v.candidates(src)[0], Some(Value::int(rev)))));
            }
        }
        s.push(key).unwrap();
        s.push(23).unwrap();
        assert!(s.push(end).unwrap_err().contains("every occurrence"));
        assert!(s.replay_difference().unwrap().is_none());
    }
}

#[test]
fn span_versions_charge_retirement_metadata_to_the_document_bound() {
    use qlm_block::slots::{RetirementReason, SlotView, Visibility};
    let m = model();
    let end = m.end() as u32;
    let mut cfg = config(&m);
    let StageConfig::Slots(stage) = &mut cfg.stages[2] else {
        unreachable!()
    };
    stage.rules.max_versions = 1;
    stage.carry = false;
    let c = Composition::new(cfg, data(&m), m.v1()).unwrap();
    let values = [5, 23, 5, 23, 5, 23];
    let cap = 3 * values.len();
    let mut s = c
        .session_with(m.clone(), Policy::Threshold, cap, Some(Box::new(Flat)))
        .unwrap();
    for value in values {
        for t in [7, value, end] {
            s.push(t).unwrap();
        }
    }
    let verify = |s: &Session| {
        let g = s.document().graph();
        let source = SlotView::of(&g).candidates(7)[0];
        // every version but the current one retired under the budget, each still a node on the graph
        let (state_of, retired) = (
            g.types.get("state_of").unwrap(),
            g.types.get("retired").unwrap(),
        );
        let budget = Value::int(RetirementReason::VersionBudget.code());
        let markers = (g.incoming(source, state_of).into_iter())
            .filter(|&n| g.attr(n, retired) == Some(&budget))
            .count();
        assert_eq!(markers, values.len() - 1);
        let value_of = g
            .types
            .get(qlm_block::slots::versions::names::VALUE_OF)
            .unwrap();
        let mut live = 0;
        for version in g.incoming(source, state_of) {
            let targets = g.edges(version, value_of);
            if g.attr(version, retired) == Some(&budget) {
                assert!(targets.is_empty());
            } else {
                assert_eq!(targets.len(), 1);
                live += 1;
            }
        }
        assert_eq!(live, 1);
        for i in 1..values.len() {
            assert_eq!(
                SlotView::of(&g).visibility_at(source, 2, i as u64).unwrap(),
                Visibility::Retired {
                    source,
                    class: 2,
                    revision: i as u64,
                    at_token: Some(g.token_nodes()[3 * i + 2]),
                    reason: RetirementReason::VersionBudget
                }
            );
        }
        // before the first binding nothing was bound: absent, not retired
        assert_eq!(
            SlotView::of(&g).visibility_at(source, 2, 0).unwrap(),
            Visibility::Absent
        );
        assert_eq!(SlotView::of(&g).binding_at(source, 2, 0).unwrap(), None);
        assert_eq!(g.token_nodes().len(), cap);
    };
    verify(&s);
    assert!(s.push(7).is_err());
    verify(&s);
    assert!(s.replay_difference().unwrap().is_none());
}

/// A session whose slot memory keeps two versions, after `words`.
fn bounded(words: &[u32]) -> Session {
    let m = model();
    let mut cfg = config(&m);
    let StageConfig::Slots(stage) = &mut cfg.stages[2] else {
        unreachable!()
    };
    stage.rules.max_versions = 2;
    let c = Composition::new(cfg, data(&m), m.v1()).unwrap();
    let mut s = session(&c, &m);
    for &t in words {
        s.push(t).unwrap();
    }
    s
}

/// Every slot edit that ends the version slot 2 of entity 7 holds, with what the slot holds after it.
fn ending() -> [(Vec<R>, Option<u32>); 4] {
    let set = R::SlotSet {
        key: 7,
        class: 2,
        value: 11,
    };
    let clear = R::SlotClear { key: 7, class: 2 };
    let moved = R::SlotMove {
        key: 7,
        class: 2,
        to_key: 27,
    };
    [
        (vec![set.clone()], Some(11)),
        (vec![clear.clone()], None),
        (vec![moved], None),
        (vec![set, clear], None),
    ]
}

/// The version slot 2 of entity 7 held at revision `at`.
fn version_of_seven(s: &Session, at: u64) -> usize {
    let g = s.document().graph();
    let view = qlm_block::slots::SlotView::of(&g);
    view.version_at(view.candidates(7)[0], 2, at)
        .unwrap()
        .unwrap()
}

/// The word slot 2 of entity 7 held as of revision 1.
fn first_value(s: &Session) -> usize {
    let g = s.document().graph();
    let view = qlm_block::slots::SlotView::of(&g);
    let source = view.candidates(7)[0];
    view.binding_at(source, 2, 1).unwrap().unwrap().target
}

/// The nodes that depend on version `v`.
fn readers(s: &Session, v: usize) -> Vec<usize> {
    let g = s.document().graph();
    let derived = g
        .types
        .get(qlm_block::cycle::selection::names::DERIVED_FROM)
        .unwrap();
    g.incoming(v, derived)
}

/// Three later spans that each write slot 2 of entity 7: past a bound of two live versions.
fn write_past_the_bound(s: &mut Session) {
    for value in [23, 29, 35] {
        for t in [7, value, model().end() as u32] {
            s.push(t).unwrap();
        }
    }
    assert_eq!(entries(s)[&7][&2].value, 35);
}

/// One lifecycle for every edit of a version an observation depends on (guardian finding G-2 at e324a565): the edit
/// succeeds, the version keeps its value as history, and each reader is no longer eligible, for a cause that names the
/// version. Later writes past the bound never retire it, and replay is equal.
#[test]
fn an_edit_of_a_read_version_leaves_it_as_history_and_its_readers_ineligible() {
    use qlm_block::cycle::selection::{ineligibility, is_eligible, Ineligible};
    use qlm_block::slots::{NotCurrentCause, RetirementReason, SlotView, Visibility};
    let end = model().end() as u32;
    for (edits, holds) in ending() {
        // the second span reads revision one of 7's slot 2: its Token depends on that version. The third moves the
        // clock on: an edit at a version's own tick shares its revision, and the old one is then read by its node
        let mut s = bounded(&[7, 5, end, 7, 5, 14, end, 27, 23, end]);
        let read = version_of_seven(&s, 1);
        let readers = readers(&s, read);
        assert!(!readers.is_empty());
        let old = first_value(&s);
        {
            let g = s.document().graph();
            assert!(readers.iter().all(|&r| is_eligible(&g, r) == Ok(true)));
        }
        for edit in edits {
            s.apply_graph_edit(edit).unwrap();
        }
        let held = |s: &Session| Some(entries(s).get(&7)?.get(&2)?.value);
        assert_eq!(held(&s), holds);
        {
            let g = s.document().graph();
            let superseded = Ineligible::Source {
                node: read,
                cause: NotCurrentCause::Superseded,
            };
            for &r in &readers {
                assert_eq!(ineligibility(&g, r), Ok(Some(superseded)));
            }
            // emptied by an intervention is not the same as never bound
            let view = SlotView::of(&g);
            let now = view
                .visibility_at(view.candidates(7)[0], 2, u64::MAX)
                .unwrap();
            match holds {
                Some(_) => assert!(matches!(now, Visibility::Live(_))),
                None => assert!(matches!(
                    now,
                    Visibility::Retired {
                        reason: RetirementReason::Intervention,
                        at_token: None,
                        ..
                    }
                )),
            }
        }
        assert_eq!(first_value(&s), old, "readable as of its revision");
        assert!(s.replay_difference().unwrap().is_none());
        write_past_the_bound(&mut s);
        assert_eq!(
            first_value(&s),
            old,
            "the span policy keeps a pinned version"
        );
        assert!(s.replay_difference().unwrap().is_none());
    }
}

/// The control: a version nothing depends on takes the same edits, and is the one the span policy retires at the
/// bound.
#[test]
fn an_edited_version_nothing_depends_on_retires_at_the_bound() {
    use qlm_block::slots::{RetirementReason, SlotView, Visibility};
    let end = model().end() as u32;
    for (edits, _) in ending() {
        let mut s = bounded(&[7, 5, end]);
        assert!(readers(&s, version_of_seven(&s, 1)).is_empty());
        for edit in edits {
            s.apply_graph_edit(edit).unwrap();
        }
        write_past_the_bound(&mut s);
        {
            let g = s.document().graph();
            let view = SlotView::of(&g);
            assert!(matches!(
                view.visibility_at(view.candidates(7)[0], 2, 2).unwrap(),
                Visibility::Retired {
                    revision: 2,
                    reason: RetirementReason::VersionBudget,
                    ..
                }
            ));
        }
        assert!(s.replay_difference().unwrap().is_none());
    }
}
