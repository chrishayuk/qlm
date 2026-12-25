//! Scope validation and graph records for declared invocations.
use super::*;
pub(super) fn attr(at: Place, name: &str, value: Value) -> W {
    W::Attr {
        at,
        name: name.into(),
        value,
    }
}
pub(super) fn edge(from: Place, r: &str, to: Place) -> W {
    W::Edge {
        from,
        relation: r.into(),
        to,
        weight: 1.,
    }
}
pub(super) fn action(node: NodeKind, id: Id) -> W {
    W::Node {
        kind: node,
        provenance: Provenance {
            mode: Mode::Acquired,
            by: Some(ModelRef(id.bytes())),
            op: "scoped-call".into(),
        },
    }
}
pub(super) fn get<'g>(g: &'g Graph, n: usize, k: &str) -> Option<&'g Value> {
    g.attr(n, g.types.get(k)?)
}
pub(super) fn num(g: &Graph, n: usize, k: &str) -> Result<u64, String> {
    match get(g, n, k) {
        Some(Value::Int(x)) => u64::try_from(x).map_err(|_| "frame number".into()),
        _ => Err(format!("missing {k}")),
    }
}
pub(super) fn last(g: &Graph, n: usize, k: &str) -> Option<usize> {
    g.relation_edges(n, g.types.get(k)?)
        .next_back()
        .map(|e| e.dst)
}
pub(super) const START: &str = "scope.start";
pub(super) const NEED: &str = "scope.needs";
pub(super) const READY: &str = "scope.output";
pub(super) const NEXT: &str = "scope.answer";
pub(super) const VALUE: &str = "scope.value";
pub(super) const INPUT: &str = "scope.input";
pub(super) const SEAL: &str = "scope.frame_id";
pub(super) const SPENT: &str = "scope.spent";
pub(super) const TRACE: &str = "scope.bits";
pub(super) const WANT: &str = "scope.want";
pub(super) const USED: &str = "scope.work";
pub(super) fn charge(v: &mut Visit<'_>, count: u64, scratch: u64) -> Result<(), String> {
    v(count, scratch).map_err(|e| format!("{e:?}"))
}
pub(super) fn place(g: &Graph, pos: usize) -> Result<usize, String> {
    g.token_nodes()
        .get(pos)
        .copied()
        .ok_or_else(|| "outside visible scope".into())
}
pub(super) fn output(writes: Vec<W>, work: u64) -> Option<(Settlement, u64)> {
    Some((
        Settlement {
            rows: vec![],
            writes,
        },
        work,
    ))
}
