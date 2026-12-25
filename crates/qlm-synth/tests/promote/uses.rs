//! A shared calculation can still have distinct ordered uses.
use super::*;
use qlm_program::capability::{
    id,
    json::{operation_from_json, operation_json},
};

// Two producers feed two binary consumers, whose results feed the only sink.
// Each bit selects one producer for one operand. Reorder either independent pair
// in storage without changing the edges. The edit retargets only producer two.
fn graph(names: &[(String, Id)], mask: u8, swap: bool, reverse: bool, edit: bool) -> Template {
    let double = cap(names, "arithmetic.double");
    let add = cap(names, "arithmetic.add");
    let mul = cap(names, "arithmetic.multiply");
    let source = |bit: usize| {
        if (mask & (1 << bit) != 0) ^ swap {
            S1
        } else {
            S0
        }
    };
    let mut steps = vec![
        invoke(double, vec![Ref::Input(0)]),
        invoke(double, vec![Ref::Input(usize::from(edit))]),
        invoke(add, vec![source(0), source(1)]),
        invoke(mul, vec![source(2), source(3)]),
    ];
    if swap {
        steps.swap(0, 1);
    }
    let mut join = vec![
        Ref::Step { step: 2, output: 0 },
        Ref::Step { step: 3, output: 0 },
    ];
    if reverse {
        steps.swap(2, 3);
        join.reverse();
    }
    steps.push(invoke(add, join));
    Template { steps }
}

#[test]
fn physical_permutations_preserve_the_program_and_ordered_uses() {
    let (lib, names) = library();
    for edit in [false, true] {
        let mut programs = std::collections::BTreeSet::new();
        // Exclude the two dead-branch cases, which the compiler refuses.
        for mask in 1..15 {
            let build = |swap, reverse| {
                let t = graph(&names, mask, swap, reverse, edit);
                let loaded = Template::from_json(&t.to_json()).unwrap();
                assert_eq!(loaded, t);
                compile(&loaded, &[], &lib).unwrap()
            };
            let original = build(false, false);
            programs.insert(id(&original.operation).unwrap());
            for (swap, reverse) in [(true, false), (false, true), (true, true)] {
                let other = build(swap, reverse);
                assert_eq!(original.template, other.template);
                assert_eq!(original.composed_from, other.composed_from);
                assert_eq!(
                    id(&original.operation).unwrap(),
                    id(&other.operation).unwrap(),
                    "mask {mask}, edit {edit}"
                );
                assert_eq!(original.operation, other.operation);
            }
        }
        // Before the edit the two identical producers can trade places.
        // After the edit they depend on different inputs.
        assert_eq!(programs.len(), if edit { 14 } else { 7 });
    }
}

#[test]
fn a_consumer_rewire_survives_equal_producer_values_and_a_later_edit() {
    let (lib, names) = library();
    // Both inputs remain live. A final consumer adds the unchanged second input.
    let saved = |mask| {
        let mut t = graph(&names, mask, false, false, false);
        t.steps.push(invoke(
            cap(&names, "arithmetic.add"),
            vec![Ref::Step { step: 4, output: 0 }, Ref::Input(1)],
        ));
        serde_json::to_vec(&t.to_json()).unwrap()
    };
    let run = |t: &Template| {
        let c = compile(t, &[], &lib).unwrap();
        let op = operation_from_json(&operation_json(&c.operation).unwrap()).unwrap();
        assert_eq!(op, c.operation);
        let args = [Value::int(2), Value::int(3)];
        let v = call(&op, &args, &alu(), 65536, None, &mut Work::new(512)).unwrap();
        (c.template, id(&op).unwrap(), v)
    };
    let intervene = |bytes: &[u8]| {
        let mut t = Template::from_json(&serde_json::from_slice(bytes).unwrap()).unwrap();
        let before = run(&t);
        t.steps[1].operands[0] = Ref::Input(1);
        let after = run(&t);
        t.steps[1].operands[0] = Ref::Input(0);
        assert_eq!(run(&t), before);
        assert_eq!(serde_json::to_vec(&t.to_json()).unwrap(), bytes);
        (before, after)
    };
    // p+p+q*q+y vs p+q+p*q+y, with p=4, y=3 and q changing from 4 to 6.
    let (a, edited_a) = intervene(&saved(0b1100));
    let (b, edited_b) = intervene(&saved(0b1010));
    assert_eq!(a.0, b.0);
    assert_ne!(a.1, b.1);
    assert_eq!(a.2, [Value::int(27)]);
    assert_eq!(a.2, b.2);
    assert_ne!(edited_a.0, edited_b.0);
    assert_ne!(edited_a.1, edited_b.1);
    assert_eq!(edited_a.2, [Value::int(47)]);
    assert_eq!(edited_b.2, [Value::int(37)]);
}
