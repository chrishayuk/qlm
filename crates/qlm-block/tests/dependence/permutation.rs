//! Detached slot fixture only. Token insertion order must remain stable so the
//! sparse position features, successor words and cursor are unchanged.
use qlm_alu::Value;
use qlm_wgraph::{Graph, NodeKind};

pub fn preserve_tokens(g: &Graph, map: &mut [usize]) {
    let mut token_ids: Vec<_> = g.token_nodes().iter().map(|&n| map[n]).collect();
    token_ids.sort_unstable();
    for (&n, id) in g.token_nodes().iter().zip(token_ids) {
        map[n] = id;
    }
}

pub fn relabel(g: &Graph, map: &[usize], end: i64) -> Option<Graph> {
    if g.open_regions() != 0 || map.len() != g.len() {
        return None;
    }
    let mut order = vec![None; g.len()];
    for (old, &new) in map.iter().enumerate() {
        if order.get_mut(new)?.replace(old).is_some() {
            return None;
        }
    }
    if !g.token_nodes().windows(2).all(|w| map[w[0]] < map[w[1]]) {
        return None;
    }
    let mut out = Graph::new(&[], vec![], vec![], end, g.frozen, g.predict);
    out.set_state_budgets(g.state_budgets()?);
    let types = 0..u16::try_from(g.types.len()).ok()?;
    for t in types.clone() {
        let name = g.types.name(t);
        assert_eq!(out.types.id(name), t);
        match g.dense_declared(t) {
            Some((w, true)) => {
                out.declare_dense_log(name, w).unwrap();
            }
            Some((w, false)) => {
                out.declare_dense(name, w).unwrap();
            }
            None => {}
        }
    }
    for old in order {
        let i = old?;
        let prov = g.provenance(i).cloned();
        match g.kind(i)? {
            NodeKind::Token => {
                out.add(g.token(i)?);
                if let Some(p) = prov {
                    out.set_provenance(map[i], p).unwrap();
                }
            }
            kind => assert_eq!(out.add_node(kind, prov.unwrap()).unwrap(), map[i]),
        }
    }
    for (i, &j) in map.iter().enumerate() {
        if let Some(m) = g.model_ref(i) {
            out.set_model_ref(j, m).unwrap();
        }
        if let Some(s) = g.surface(i) {
            out.set_surface(j, s).unwrap();
        }
        for t in types.clone() {
            let name = g.types.name(t);
            let f = g.features(i, name);
            if g.kind(i) != Some(NodeKind::Token) && !f.is_empty() {
                out.set_features(j, t, &f.iter().map(|(&k, &v)| (k, v)).collect::<Vec<_>>())
                    .unwrap();
            }
            assert_eq!(out.features(j, name), f);
            if let Some(row) = g.dense(i, t) {
                out.set_dense(j, t, row).unwrap();
            }
            if let Some(v) = g.attr(i, t) {
                let v = match v {
                    Value::Ref(r) => Value::Ref(out.node_ref(map[g.resolve(*r)?])?),
                    x => x.clone(),
                };
                out.set_attr(j, t, v).unwrap();
            }
        }
        for e in g.out_edges(i) {
            out.add_qualified_edge(j, e.rel, map[e.dst], e.weight, e.qualifier)
                .unwrap();
        }
    }
    assert_eq!(out.current(), g.current().map(|i| map[i]));
    Some(out)
}
