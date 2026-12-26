//! Supplied binding controls on the ordinary checked session. The two
//! declarations choose where to stop. The observations are identical.
use super::*;

#[test]
fn binding_remains_an_address_when_expression_changes() {
    let short = reissue(variant("one-control"));
    let long = reissue(variant("serial-control"));
    let mut baseline = None;
    // Alias, binding, expression of F, expression of G, expected expression.
    for (alias, binding, f, g, expected) in [
        ("B", "F", "A", "C", "A"),
        ("C", "F", "A", "C", "A"),
        ("B", "F", "C", "A", "C"),
        ("B", "F", "H", "C", "H"),
        ("B", "G", "A", "C", "C"),
        ("B", "F", "A", "H", "A"),
        ("B", "F", "A", "C", "A"),
    ] {
        let start = format!("{alias} holds D . A holds {alias} . final A holds");
        let mut histories = vec![];
        for (ck, answer, follow) in [(&short, binding, false), (&long, expected, true)] {
            let mut cold = None;
            for _ in 0..2 {
                let (mut s, t) = prepare(ck, 24);
                append(&mut s, &t, &start);
                let first = waits(&s);
                assert_eq!(first.demands.len(), 1);
                assert_eq!(
                    first.demands[0].occurrence,
                    s.document().graph().token_nodes()[2]
                );
                append(&mut s, &t, &format!("D {binding}"));
                let next = waits(&s);
                assert_eq!(next.demands.len(), usize::from(follow));
                let bound = receipts(&s);
                let producer = &bound["calls"][1]["attempts"][1];
                assert_eq!(producer["ordered_loads"], json!([first.demands[0].address]));
                let bound_node = s.document().graph().token_nodes()[12];
                assert_eq!(producer["output"]["node"], bound_node);
                let producer_id = producer["node"].as_u64().unwrap();
                if follow {
                    let demand = &next.demands[0];
                    assert_eq!(producer["output"]["node"], demand.occurrence);
                    assert_eq!(producer["node"], demand.producer);
                    assert_ne!(demand.address, first.demands[0].address);
                }
                let other = if binding == "F" { "G" } else { "F" };
                append(&mut s, &t, &format!("{alias} {other} F {f}"));
                assert_eq!(
                    waits(&s).demands.len(),
                    usize::from(follow && binding == "G")
                );
                append(&mut s, &t, &format!("G {g}"));
                assert!(waits(&s).demands.is_empty());
                let receipt = receipts(&s);
                let calls = receipt["calls"].as_array().unwrap();
                assert_eq!(calls.len(), if follow { 4 } else { 3 });
                let last = calls.last().unwrap();
                let result = &last["attempts"][0];
                let ids = t.encode(answer).unwrap();
                assert_eq!(ids.len(), 1);
                assert_eq!(result["output"]["integer"], ids[0].to_string());
                // Earlier A and C tokens can have the same spelling as
                // the expression. Follow the exact value occurrence.
                let (source, value) = if follow {
                    let read = calls[2]["attempts"].as_array().unwrap().last().unwrap();
                    assert_eq!(read["ordered_loads"], json!([next.demands[0].address]));
                    assert_eq!(read["uses"][0]["source"], producer_id);
                    let position = if binding == "F" { 16 } else { 18 };
                    let occurrence = s.document().graph().token_nodes()[position];
                    assert_eq!(read["output"]["node"], occurrence);
                    (read["node"].as_u64().unwrap(), occurrence)
                } else {
                    (producer_id, bound_node)
                };
                assert_eq!(result["ordered_loads"], json!([value]));
                assert_eq!(result["uses"], json!([{"source":source,"slot":0}]));
                let bits = scores(&mut s, ids[0] as usize);
                let history = (first, next, receipt, bits, s.step_costs());
                assert_eq!(&history, cold.get_or_insert(history.clone()));
            }
            histories.push(cold.unwrap());
        }
        if (alias, binding, f, g) == ("B", "F", "A", "C") {
            assert_eq!(&histories, baseline.get_or_insert(histories.clone()));
        }
    }
}

#[test]
fn an_unbound_expression_key_cannot_supply_the_pending_answer() {
    let ck = reissue(variant("serial-control"));
    let state = |s: &Session| {
        (
            s.record(),
            s.pushed(),
            waits(s),
            s.step_costs(),
            receipts(s),
        )
    };
    let (mut session, text) = opening(&ck, 24);
    append(&mut session, &text, "D F");
    assert_eq!(waits(&session).demands.len(), 1);
    let before = state(&session);
    let key = text.encode("G").unwrap();
    assert_eq!(key.len(), 1);
    let error = session.push_unscored_from(key[0], Observed).unwrap_err();
    assert_eq!(error.to_string(), "no eligible key");
    assert_eq!(state(&session), before);
    assert!(session.replay_difference().unwrap().is_none());
    append(&mut session, &text, "F A");
    let (mut clean, t) = opening(&ck, 24);
    append(&mut clean, &t, "D F F A");
    assert_eq!(state(&session), state(&clean));
    assert_eq!(scores(&mut session, 1), scores(&mut clean, 1));
}

// A consistent rename preserves the binding. Breaking just one end of
// the relationship must change which occurrence supplies the first key.
#[test]
fn a_partial_alias_rename_changes_the_address_before_expression() {
    let ck = reissue(variant("serial-control"));
    for (subject, index, expression) in [("B", 2, "A"), ("C", 6, "C")] {
        let (mut s, t) = prepare(&ck, 24);
        append(
            &mut s,
            &t,
            &format!("{subject} holds D . A holds B . final A holds"),
        );
        let pending = waits(&s);
        assert_eq!(pending.demands.len(), 1);
        assert_eq!(
            pending.demands[0].occurrence,
            s.document().graph().token_nodes()[index]
        );
        append(&mut s, &t, "D F B G F A G C");
        assert!(waits(&s).demands.is_empty());
        scores(&mut s, t.encode(expression).unwrap()[0] as usize);
    }
}
