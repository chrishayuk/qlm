//! Slot fixtures: declared relations, bindings on a bare graph, and the account of a settled slot read.
#![allow(dead_code)]
use qlm_alu::Value;
use qlm_block::compose::SLOT_READ;
use qlm_block::cycle::identity::{resolve, Resolution};
use qlm_block::cycle::selection::names::{DERIVED_FROM, IDENTITY};
use qlm_block::cycle::{apply_writes, GraphWrite, Place};
use qlm_block::slots::versions::names::{RELATION, REVISION, STATE_OF, VALUE_OF};
use qlm_block::slots::versions::{supersede, VERSION_KIND};
use qlm_block::slots::{is_version, Binding, Declared, SUPPORT_VALUE, SUPPORT_VIA};
use qlm_block::state::{Graph, Mode, NodeId, NodeKind, Provenance};

fn slot_name(class: u32) -> String {
    format!("slot/{class}")
}

/// Declares the relations a stage declares when a session is built.
pub fn declare_relations(g: &mut Graph, declared: &[Declared]) {
    for d in declared {
        match *d {
            Declared::SlotClasses(n) => (0..n).for_each(|c| {
                g.types.id(&slot_name(c));
            }),
            Declared::Identity => {
                g.types.id(IDENTITY);
            }
        }
    }
}

/// Writes the first version of a slot: what a read needs, with none of the writer's checks.
pub fn first_binding(g: &mut Graph, b: Binding) -> NodeId {
    let slot = g.types.get(&slot_name(b.class)).expect("a declared class");
    assert!(g.edges(b.source, slot).is_empty(), "a first version");
    write_version(g, b)
}

/// Writes a version that supersedes the slot's current one and takes its place at the head.
pub fn next_binding(g: &mut Graph, b: Binding) -> NodeId {
    let relation = slot_name(b.class);
    let slot = g.types.get(&relation).expect("a declared class");
    let [old] = g.edges(b.source, slot)[..] else {
        panic!("one current version")
    };
    let old = old.dst;
    let head = GraphWrite::RemoveEdges {
        from: Place::Node(b.source),
        relation,
    };
    apply_writes(g, None, &[head]).unwrap();
    let new = write_version(g, b);
    apply_writes(g, None, &[supersede(Place::Node(old), Place::Node(new))]).unwrap();
    new
}

fn write_version(g: &mut Graph, b: Binding) -> NodeId {
    let by = Provenance {
        mode: Mode::Supplied,
        by: None,
        op: "fixture".into(),
    };
    let slot = g.types.get(&slot_name(b.class)).expect("a declared class");
    let version = g.add_node(VERSION_KIND, by).unwrap();
    for (name, value) in [
        (RELATION, Value::Int(slot.into())),
        (REVISION, Value::Int(b.revision.into())),
    ] {
        let t = g.types.id(name);
        g.set_attr(version, t, value).unwrap();
    }
    for (from, name, to) in [
        (version, STATE_OF, b.source),
        (version, VALUE_OF, b.target),
        (b.source, &*slot_name(b.class), version),
    ] {
        let t = g.types.id(name);
        g.add_edge(from, t, to, 1.0).unwrap();
    }
    version
}

/// One support of a settled read: per support node of a read that marginalised, or per read edge of a resolved one.
#[derive(Clone, Debug, PartialEq)]
pub struct ReadSupport {
    /// The support node (None: a resolved read, whose support is its pins).
    pub node: Option<NodeId>,
    /// The value node supported and the assignment's own offer for it.
    pub value: NodeId,
    pub offer: f64,
    /// Each identity edge the support went through: (mention, candidate, share).
    pub identities: Vec<(NodeId, NodeId, f64)>,
    /// The version nodes its walk went through.
    pub versions: Vec<NodeId>,
}

/// The support of the read settled at Token `t`, from the graph alone (replay rebuilds it equal):
/// - a read that marginalised: one entry per support node it is derived from, each with the identity edges its
///   assignment went through;
/// - a resolved read: one entry per `slots.read` edge, with the versions it pinned that reach the value and the
///   identity edge of the holder it started from: the latest identified mention before `t` whose set holds that
///   holder (the mention the read resolved, the read's own rule).
pub fn read_support(g: &Graph, t: NodeId) -> Vec<ReadSupport> {
    let marginal = marginal_support(g, t);
    if !marginal.is_empty() {
        return marginal;
    }
    resolved_support(g, t)
}

fn resolved_support(g: &Graph, t: NodeId) -> Vec<ReadSupport> {
    let (Some(read), Some(from), Some(value_of), Some(state_of)) = (
        g.types.get(SLOT_READ),
        g.types.get(DERIVED_FROM),
        g.types.get(VALUE_OF),
        g.types.get(STATE_OF),
    ) else {
        return Vec::new();
    };
    let one = |n: NodeId, rel| g.edges(n, rel).first().map(|e| e.dst);
    let pinned: Vec<NodeId> = (g.edges(t, from).iter())
        .map(|e| e.dst)
        .filter(|&n| is_version(g, n))
        .collect();
    let mut out = Vec::new();
    for e in g.edges(t, read) {
        let mut versions = Vec::new();
        let mut identities = Vec::new();
        for &d in pinned.iter().filter(|&&d| one(d, value_of) == Some(e.dst)) {
            versions.push(d);
            // a second hop: the first hop's version holds the holder this one starts from
            let holder = one(d, state_of);
            let first = pinned
                .iter()
                .copied()
                .find(|&f| holder.is_some() && one(f, value_of) == holder);
            if let Some(f) = first {
                versions.push(f);
            }
            let Some(h) = first.and_then(|f| one(f, state_of)).or(holder) else {
                continue;
            };
            let mention = (g.token_nodes().iter().rev())
                .copied()
                .filter(|&m| m < t)
                .find(|&m| qlm_block::cycle::identity::targets(g, m).contains(&h));
            if let Some(m) = mention {
                if let Ok(Resolution::Identified(set)) = resolve(g, m) {
                    if let Some(&(_, share)) = set.iter().find(|x| x.0 == h) {
                        if !identities.contains(&(m, h, share)) {
                            identities.push((m, h, share));
                        }
                    }
                }
            }
        }
        out.push(ReadSupport {
            node: None,
            value: e.dst,
            offer: e.weight,
            identities,
            versions,
        });
    }
    out
}

fn marginal_support(g: &Graph, t: NodeId) -> Vec<ReadSupport> {
    let (Some(from), Some(value), Some(via)) = (
        g.types.get(DERIVED_FROM),
        g.types.get(SUPPORT_VALUE),
        g.types.get(SUPPORT_VIA),
    ) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for e in g.edges(t, from) {
        let s = e.dst;
        if g.kind(s) != Some(NodeKind::Support) {
            continue;
        }
        let Some(v) = g.edges(s, value).first().map(|e| (e.dst, e.weight)) else {
            continue;
        };
        let mentions: Vec<NodeId> = (g.edges(s, from).iter())
            .map(|e| e.dst)
            .filter(|&n| g.kind(n) == Some(NodeKind::Token))
            .collect();
        // the i-th via edge is the i-th mention's candidate (written in that order), so the account survives a later
        // re-point that replaces the mention's identity set
        let identities = (mentions.iter().zip(g.edges(s, via)))
            .map(|(&m, e)| (m, e.dst, e.weight))
            .collect();
        let versions = (g.edges(s, from).iter())
            .map(|e| e.dst)
            .filter(|&n| is_version(g, n))
            .collect();
        out.push(ReadSupport {
            node: Some(s),
            value: v.0,
            offer: v.1,
            identities,
            versions,
        });
    }
    out
}
