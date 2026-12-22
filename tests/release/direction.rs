// Supplied graph fixture. Only the acquired invocation computes the product.
#[test]
fn delivery_pinned_double() {
    use qlm_block::cycle::{
        identity::{reference, revision},
        selection::is_eligible,
    };
    use qlm_block::quantity::graph::write_result;
    let c = caps(&["arithmetic.add", "arithmetic.double", "arithmetic.subtract"]);
    let (mut g, t, goal) = setup(&[]);
    let supplied = || Provenance {
        mode: Mode::Supplied,
        by: None,
        op: "fixture".into(),
    };
    let owner = g.add_node(NodeKind::Support, supplied()).unwrap();
    let endpoints = [3, 5].map(|v| {
        write_result(
            &mut g,
            (t.value, t.derived_from),
            Value::int(v),
            &[],
            supplied(),
        )
        .unwrap()
    });
    let mut old = Vec::new();
    for (target, expected) in [(endpoints[0], 6), (endpoints[1], 10), (endpoints[0], 6)] {
        identify(&mut g, owner, &[target]);
        let pin = revision(&g, owner).unwrap().unwrap();
        for &(prior, result) in &old {
            assert_ne!(pin, prior);
            assert!(reference::target(&g, prior).is_err());
            assert!(!is_eligible(&g, result).unwrap());
        }
        let source = reference::target(&g, pin).unwrap();
        assert_eq!(source, target);
        let value = g.attr(source, t.value).unwrap().clone();
        let payload = write_result(
            &mut g,
            (t.value, t.derived_from),
            value,
            &[owner, source],
            supplied(),
        )
        .unwrap();
        let uses = reference::uses(&g, payload).unwrap();
        assert_eq!(uses.len(), 1);
        assert_eq!((uses[0].owner, uses[0].revision), (owner, pin));
        let ops = operands(&g, &t, &|_| vec![]).unwrap();
        let out = invoke_step(
            &mut g,
            &t,
            goal,
            &c,
            &keys().log_posterior(&w("twice")),
            &binds(),
            &ops,
            &cfg(true, Some(payload)),
            &alu(),
        )
        .unwrap();
        let best = &out[0];
        assert_eq!(c[best.cap].name, "arithmetic.double");
        assert_eq!(best.operands, [payload]);
        let product = best.node.unwrap();
        assert_eq!(g.provenance(product).unwrap().mode, Mode::Acquired);
        assert_eq!(g.attr(product, t.value), Some(&Value::int(expected)));
        assert!(is_eligible(&g, product).unwrap());
        old.push((pin, product));
    }
}
