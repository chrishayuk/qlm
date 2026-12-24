//! Guard the consuming session paths, including the original observation
//! behind a sign transfer. Only the test graph handle permits a raw edit.
use super::*;

fn signed_offer() -> ComposedSession<Arc<Model>> {
    let m = model();
    let (_, address) = compositions(&m);
    let mut s = address
        .session_with(m.clone(), Policy::Threshold, 64, Some(Box::new(Flat)))
        .unwrap();
    let mut prefix = document(&m);
    prefix[4] = id("7"); // 3 - 7 gives a negative value with a known magnitude token.
    for &t in &prefix[..9] {
        s.push(t).unwrap();
    }
    s.push(id("-")).unwrap();
    s
}

fn check_original(field: &str, bad: &[f64], error: &str) {
    let mut control = signed_offer();
    control.push(id("4")).unwrap();
    let expected = control.traces().last().copied().unwrap();
    assert_eq!(expected.value, "-4");
    let mut s = signed_offer();
    let replace = |s: &ComposedSession<Arc<Model>>, row: &[f64]| {
        let mut g = s.document().graph_mut();
        let n = g.token_nodes()[8];
        let ty = g.types.get(field).unwrap();
        let old = g.dense(n, ty).unwrap().to_vec();
        g.set_dense(n, ty, row).unwrap();
        old
    };
    let original = replace(&s, bad);
    // The active transfer is valid. Only settlement reaches back to the
    // pre-sign observation. A refusal here cannot be an earlier read error.
    s.next_log_probs().unwrap();
    let before = (
        s.pushed(),
        s.traces().len(),
        s.transitions().count(),
        s.step_costs(),
    );
    let refused = s.push_unscored(id("4")).unwrap_err();
    assert!(refused.contains(error), "{refused}");
    assert_eq!(
        before,
        (
            s.pushed(),
            s.traces().len(),
            s.transitions().count(),
            s.step_costs()
        )
    );
    assert!(!s.broken());
    replace(&s, &original);
    s.push(id("4")).unwrap();
    let actual = s.traces().last().copied().unwrap();
    assert_eq!(actual.value, expected.value);
    assert_eq!(actual.lam.to_bits(), expected.lam.to_bits());
    assert_eq!(actual.key, expected.key);
    assert!(s.replay_difference().unwrap().is_none());
}

#[test]
fn settlement_cannot_default_the_pre_sign_weight_to_zero() {
    check_original(NUMERIC_READ, &[-0.125], "recorded weight");
}

#[test]
fn settlement_cannot_discard_a_malformed_pre_sign_key() {
    check_original(NUMERIC_READ_KEY, &[0.5, 1.], "address key");
}

#[test]
fn read_target_refuses_invalid_weight_before_preparing_any_rows() {
    let m = model();
    let (_, c) = compositions(&m);
    let mut s = c
        .session_with(m, Policy::Threshold, 64, Some(Box::new(Flat)))
        .unwrap();
    s.push_unscored(id("3")).unwrap();
    {
        let mut g = s.document().graph_mut();
        let n = g.token_nodes()[0];
        let read = g.declare_dense(NUMERIC_READ, 1).unwrap();
        let key = g.declare_dense(NUMERIC_READ_KEY, 2).unwrap();
        g.set_dense(n, read, &[1.25]).unwrap();
        g.set_dense(n, key, &[-1., f64::from(id("3") + 1)]).unwrap();
    }
    let before = s.document().graph().clone();
    let costs = s.step_costs();
    let count = s.transitions().count();
    let err = s.next_log_probs().unwrap_err();
    assert!(err.contains("recorded weight"), "{err}");
    assert_eq!(
        s.document().graph().mutation_revision(),
        before.mutation_revision()
    );
    assert_eq!(
        s.document().graph().first_difference(&before, &|_| false),
        None
    );
    assert_eq!(s.step_costs(), costs);
    assert_eq!(s.transitions().count(), count);
}

#[test]
fn invocation_uses_the_recorded_key_even_when_the_text_suggests_another() {
    let m = model();
    let (_, c) = compositions(&m);
    let mut s = c
        .session_with(m, Policy::Threshold, 64, Some(Box::new(Flat)))
        .unwrap();
    s.push_unscored(id("3")).unwrap();
    s.next_log_probs().unwrap();
    {
        let mut g = s.document().graph_mut();
        let n = g.token_nodes()[0];
        let key = g.types.get(NUMERIC_READ_KEY).unwrap();
        assert_eq!(g.dense(n, key).unwrap(), [-1., f64::from(id("3") + 1)]);
        g.set_dense(n, key, &[-1., f64::from(id("4") + 1)]).unwrap();
    }
    let rows = s
        .invoke_rows(
            &[id("?")],
            &InvokeRowsConfig {
                top_k: 3,
                every: false,
                positions: RowPositions::All,
                classes: None,
                evidence: None,
            },
        )
        .unwrap();
    assert_eq!(rows.len(), 1);
    let json = rows[0].to_json();
    assert_eq!(json["features"]["w1"], "3");
    assert_eq!(
        json["features"]["key"],
        serde_json::json!([null, format!("c{}", id("4"))])
    );
}

/// The sign transfer is already in place. A valid intervention on the
/// earlier observation must be visible in settlement, without rewriting
/// the value or the supporting derivations of the observation.
fn substituted_trace(field: &str, row: &[f64]) {
    let mut control = signed_offer();
    control.push(id("4")).unwrap();
    let expected = control.traces().last().copied().unwrap();
    let mut changed = signed_offer();
    {
        let mut g = changed.document().graph_mut();
        let source = g.token_nodes()[8];
        let ty = g.types.get(field).unwrap();
        assert_ne!(g.dense(source, ty).unwrap(), row);
        g.set_dense(source, ty, row).unwrap();
    }
    changed.push(id("4")).unwrap();
    let actual = changed.traces().last().copied().unwrap();
    assert_eq!(actual.position, expected.position);
    assert_eq!(actual.value, "-4");
    assert_eq!(actual.support, expected.support);
    assert_eq!(actual.posterior, expected.posterior);
    if field == NUMERIC_READ {
        assert_eq!(actual.lam.to_bits(), row[0].to_bits());
        assert_eq!(actual.key, expected.key);
    } else {
        assert_eq!(actual.lam.to_bits(), expected.lam.to_bits());
        assert_eq!(actual.key, Some(vec![None, Some(format!("c{}", id("4")))]));
        assert_ne!(actual.key, expected.key);
    }
}

#[test]
fn settlement_uses_the_substituted_pre_sign_weight() {
    substituted_trace(NUMERIC_READ, &[0.375]);
}

#[test]
fn settlement_uses_the_substituted_pre_sign_key() {
    substituted_trace(NUMERIC_READ_KEY, &[-1., f64::from(id("4") + 1)]);
}
