//! Graph edits of the slot memory through ComposedSession (set, move, clear): each changes the one slot it names, is
//! recorded and marks the edited Entity nodes; refused edits change nothing; with the text held constant, emptying
//! the memory changes the read; an edited session makes no fitting rows.
use super::*;
use qlm_alu::Value;
use qlm_block::compose::graph_edit::{keys, GraphEdit, NODE_MARK, PROVENANCE, RECORD_KEY};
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
    s.slot_entries().unwrap().into_iter().collect()
}

/// Another slot value of `class` than `not` (the fixture's data: class w % 3, values odd).
fn other_value(m: &Model, class: u32, not: u32) -> u32 {
    let d = data(m).slots.unwrap().slots;
    (0..d.slot_of.len() as u32)
        .find(|&w| d.slot_of[w as usize] == class && d.value[w as usize] && w != not)
        .unwrap()
}

fn mark(s: &Session, word: u32) -> Option<Value> {
    let g = s.document().graph();
    let n = qlm_block::cycle::entity(&g, word)?;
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
    s.set_slot(key, class, v).unwrap();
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
    s.move_slot(key, class, to).unwrap();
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
    s.clear_slot(to, class).unwrap();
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
    let not_value = (0..v1).find(|&w| !d.value[w as usize]).unwrap();
    let wrong_class = (0..v1)
        .find(|&w| d.value[w as usize] && d.slot_of[w as usize] != class)
        .unwrap();
    let refused = |r: Result<(), String>, want: &str| {
        let e = r.unwrap_err();
        assert!(e.contains(want), "{want}: {e}");
    };
    refused(s.set_slot(v1, class, fact.value), "outside the vocabulary");
    refused(s.set_slot(key, class, v1), "outside the vocabulary");
    refused(s.set_slot(key, class, not_value), "is not a slot value");
    refused(s.set_slot(key, class, wrong_class), "belongs to slot class");
    refused(s.move_slot(key, class, key), "to itself");
    refused(s.move_slot(key, class, v1), "outside the vocabulary");
    refused(s.move_slot(empty, class, key), "has no slot");
    refused(s.clear_slot(empty, class), "has no slot");
    refused(s.clear_slot(v1, class), "outside the vocabulary");
    {
        let held = s.document().shared();
        let _read = held.borrow();
        refused(s.clear_slot(key, class), "during a push or a read");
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
    refused(s.clear_slot(key, class), "no slot read");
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
            b.clear_slot(key, *class).unwrap();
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
    };
    let e = b.invoke_rows(&[5, 7], &cfg).unwrap_err();
    assert!(e.contains("graph edits"), "{e}");
}
