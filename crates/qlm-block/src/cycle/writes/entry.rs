//! The ways into `apply_writes`: joining lists, the operator, checked and edit entries, and the row checks.

use super::*;

/// Joins independently produced lists (one per settlement) into ONE list for one [`apply_operator_writes`], keeping each
/// list's [`Place::New`] references scoped to the list that produced them: list `k`'s `New(i)` names the `i`-th node
/// list `k` adds, never a node of another list. A reference to a node its own list has not added (yet) is refused
/// here, by list and index, before anything is applied, so an invalid local reference can never become valid
/// through an earlier list's nodes.
pub fn join_scoped<'a>(
    lists: impl IntoIterator<Item = &'a [GraphWrite]>,
) -> Result<Vec<GraphWrite>, WriteRefusal> {
    let mut out = Vec::new();
    let mut offset = 0;
    for (k, list) in lists.into_iter().enumerate() {
        let mut added = 0;
        let local = |p: &Place, added: usize| match p {
            Place::New(i) if *i < added => Ok(Place::New(offset + i)),
            Place::New(i) => Err(WriteRefusal::NoLocalNew { list: k, index: *i }),
            other => Ok(other.clone()),
        };
        for w in list {
            let w = match w {
                GraphWrite::Node { .. } | GraphWrite::Form(_) => w.clone(),
                GraphWrite::RetireSlot(r) => {
                    GraphWrite::RetireSlot(r.at(local(r.parts().0, added)?))
                }
                GraphWrite::Edge {
                    from,
                    relation,
                    to,
                    weight,
                } => GraphWrite::Edge {
                    from: local(from, added)?,
                    relation: relation.clone(),
                    to: local(to, added)?,
                    weight: *weight,
                },
                GraphWrite::RemoveEdges { from, relation } => GraphWrite::RemoveEdges {
                    from: local(from, added)?,
                    relation: relation.clone(),
                },
                GraphWrite::Attr { at, name, value } => GraphWrite::Attr {
                    at: local(at, added)?,
                    name: name.clone(),
                    value: value.clone(),
                },
                GraphWrite::Row { at, name, values } => GraphWrite::Row {
                    at: local(at, added)?,
                    name: name.clone(),
                    values: values.clone(),
                },
                GraphWrite::Identity {
                    mention,
                    candidates,
                } => GraphWrite::Identity {
                    mention: local(mention, added)?,
                    candidates: (candidates.iter())
                        .map(|(c, w, r)| Ok((local(c, added)?, *w, *r)))
                        .collect::<Result<_, WriteRefusal>>()?,
                },
                GraphWrite::Pending { at, scope, role } => GraphWrite::Pending {
                    at: local(at, added)?,
                    scope: local(scope, added)?,
                    role: *role,
                },
            };
            if matches!(w, GraphWrite::Node { .. } | GraphWrite::Form(_)) {
                added += 1;
            }
            out.push(w);
        }
        offset += added;
    }
    Ok(out)
}

/// Applies `writes` to `g` in order, with `token` the accepted word's Token node, if a word is being accepted
/// (see the module docs). Each node a write names is resolved to its id first, and the edges every node would hold
/// at any point of the list are checked against the budget before anything is written.
pub fn apply_operator_writes(
    g: &mut Graph,
    token: Option<NodeId>,
    writes: &[GraphWrite],
) -> Result<AppliedWrites, WriteRefusal> {
    apply_checked(g, token, writes, &mut |_, _| Ok(()), None)
}

pub(crate) fn inspect_head(
    g: &Graph,
    n: NodeId,
    held: u64,
    charge: &mut crate::cycle::selection::Visit<'_>,
    single: Option<&mut BTreeMap<NodeId, NodeId>>,
) -> Result<ObservedHead, crate::cycle::selection::EligibilityError> {
    charge(1, held)?;
    // A direct dependency on a revision is already pinned. Cache
    // the classification too, including a miss on an Event.
    let cost = identity::revision_cost(g, n);
    if cost != 0 {
        charge(cost, held)?;
    }
    let pin = if cost != 0 && identity::is_revision(g, n) {
        None
    } else {
        identity::observed_history(
            g,
            n,
            &mut |reads, extra| charge(reads, held + extra),
            single,
        )?
        .first()
        .copied()
    };
    Ok(ObservedHead { owner: n, pin })
}

pub(in crate::cycle) fn apply_checked(
    g: &mut Graph,
    token: Option<NodeId>,
    writes: &[GraphWrite],
    charge: &mut crate::cycle::selection::Visit<'_>,
    single: Option<&mut BTreeMap<NodeId, NodeId>>,
) -> Result<AppliedWrites, WriteRefusal> {
    apply_typed(
        &mut TypedWrite::direct(g),
        token,
        writes,
        charge,
        single,
        &[],
    )
}

// A reversible edit uses the ordinary writer, including its preflight,
// pins and cycle checks. The observer reports the subset of admitted
// reads spent in preflight. Each reservation precedes the graph access.
pub(crate) fn apply_edit(
    g: &mut TypedWrite<'_>,
    writes: &[GraphWrite],
    work: &mut crate::cycle::Physical,
    pins: &[ObservedHead],
    pay: &mut crate::cycle::selection::Visit,
) -> Result<AppliedWrites, WriteRefusal> {
    let (prior, remaining) = g.scratch();
    let caller = prior - g.retained();
    let result = apply_typed(
        g,
        None,
        writes,
        &mut |reads, extra| {
            if extra > remaining {
                return Err(crate::cycle::selection::EligibilityError::Budget);
            }
            pay(reads, prior + extra)?;
            work.nodes_read += reads;
            work.held = work.held.max(prior + extra);
            Ok(())
        },
        None,
        pins,
    );
    // Emission has dropped the head map. Keep only caller state and undo.
    g.reserve_scratch(caller).map_err(state)?;
    result
}

fn apply_typed(
    g: &mut TypedWrite<'_>,
    token: Option<NodeId>,
    writes: &[GraphWrite],
    charge: &mut crate::cycle::selection::Visit<'_>,
    single: Option<&mut BTreeMap<NodeId, NodeId>>,
    pins: &[ObservedHead],
) -> Result<AppliedWrites, WriteRefusal> {
    for write in writes {
        if let GraphWrite::Edge { relation, .. } | GraphWrite::RemoveEdges { relation, .. } = write
        {
            if relation.starts_with("sequence.") {
                return Err(WriteRefusal::ReservedSequence);
            }
        }
        let lexical = match write {
            GraphWrite::Form(_) => true,
            GraphWrite::Edge { relation: name, .. }
            | GraphWrite::RemoveEdges { relation: name, .. }
            | GraphWrite::Attr { name, .. } => RESERVED.contains(&name.as_str()),
            _ => false,
        };
        if lexical {
            return Err(WriteRefusal::ReservedLexical);
        }
    }
    apply_writes(g, token, writes, charge, single, pins)
}

/// Only the token writer supplies these endpoints. No caller-provided relation names.
pub(crate) fn write_sequence(
    g: &mut Graph,
    n: NodeId,
    previous: Option<NodeId>,
    membership: Option<(NodeId, usize)>,
) -> Result<AppliedWrites, WriteRefusal> {
    use crate::state::sequence::{IN_SENTENCE, PRECEDES};
    // Standalone stage documents have no sentence model. All pushes
    // link successive occurrences through the same transaction.
    let mut writes = vec![];
    if let Some((sentence, position)) = membership {
        writes.push(GraphWrite::Attr {
            at: Place::Token,
            name: crate::token_graph::POSITION.into(),
            value: qlm_alu::Value::int(position as u64),
        });
        writes.push(GraphWrite::Edge {
            from: Place::Token,
            relation: IN_SENTENCE.into(),
            to: Place::Node(sentence),
            weight: 1.0,
        });
    }
    if let Some(p) = previous {
        writes.push(GraphWrite::Edge {
            from: Place::Node(p),
            relation: PRECEDES.into(),
            to: Place::Token,
            weight: 1.0,
        });
    }
    apply_writes(
        &mut TypedWrite::direct(g),
        Some(n),
        &writes,
        &mut |_, _| Ok(()),
        None,
        &[],
    )
}

/// Begins a sentence: a Sentence node (provenance `op`), ordered after the open one along
/// [`crate::state::sequence::NEXT_SENTENCE`], so that it becomes the open sentence. The open sentence is read from
/// the graph, never kept beside it. The relation is named on the graph with the first sentence, before anything is
/// ordered along it: a document of one sentence has an order with nothing in it, which a reader must be able to tell
/// from a relation that nothing writes. Refused (nothing written) beyond the budgets or inside an open region.
pub fn begin_sentence(g: &mut Graph, op: &str) -> Result<NodeId, StateError> {
    let open = g.room_for_sentence()?;
    (g.types.try_id(crate::state::sequence::NEXT_SENTENCE))
        .ok_or(StateError::Budget("type names"))?;
    let mut writes = vec![GraphWrite::Node {
        kind: NodeKind::Sentence,
        provenance: Provenance {
            mode: Mode::Observed,
            by: None,
            op: op.into(),
        },
    }];
    writes.extend(open.map(|s| GraphWrite::Edge {
        from: Place::Node(s),
        relation: crate::state::sequence::NEXT_SENTENCE.into(),
        to: Place::New(0),
        weight: 1.0,
    }));
    let written = apply_writes(
        &mut TypedWrite::direct(g),
        None,
        &writes,
        &mut |_, _| Ok(()),
        None,
        &[],
    )
    .map_err(|refused| match refused {
        WriteRefusal::Budget(limit) => StateError::Budget(limit),
        WriteRefusal::State(e) => e,
        _ => StateError::Malformed("a sentence's write list was refused"),
    })?;
    Ok(written.nodes[0].1)
}

/// Applies, as one list, what the engine's own writers plan for an occurrence beside its sequence: one list per
/// writer (the lexical form today), each with its own [`Place::New`] references. Operators write through
/// [`apply_operator_writes`], which refuses these relations.
pub(crate) fn write_occurrence_lists(
    g: &mut Graph,
    lists: &[Vec<GraphWrite>],
) -> Result<AppliedWrites, WriteRefusal> {
    let joined = join_scoped(lists.iter().map(Vec::as_slice))?;
    apply_writes(
        &mut TypedWrite::direct(g),
        None,
        &joined,
        &mut |_, _| Ok(()),
        None,
        &[],
    )
}

// A detach or reattachment changes only the label of one witness.
// Removing and appending it would reorder the graph on undo. Keep the
// same two entries in the write record and the same preflight checks.
pub(super) fn move_form_link(
    g: &mut TypedWrite<'_>,
    src: NodeId,
    old: &str,
    next: &GraphWrite,
    out: &mut AppliedWrites,
) -> Result<bool, WriteRefusal> {
    use crate::lexical::{DETACHED, FORM};
    let GraphWrite::Edge {
        from: Place::Node(at),
        relation: new,
        to: Place::Node(dst),
        weight,
    } = next
    else {
        return Ok(false);
    };
    if src != *at || !matches!((old, new.as_str()), (FORM, DETACHED) | (DETACHED, FORM)) {
        return Ok(false);
    }
    let Some(rel) = g.types.get(old) else {
        return Ok(false);
    };
    if !matches!(g.edges(src,rel).as_slice(),[e] if e.dst==*dst && e.weight==*weight && e.qualifier.is_none())
        || g.types
            .get(new)
            .is_some_and(|r| !g.edges(src, r).is_empty())
    {
        return Ok(false);
    }
    let label = g.intern(new).map_err(state)?;
    g.direct_graph()
        .map_err(state)?
        .relabel_edge(src, rel, label)
        .map_err(state)?;
    out.removed.push((src, old.into()));
    out.edges.push((src, new.clone(), *dst, *weight));
    Ok(true)
}

pub(super) fn check_row(
    g: &Graph,
    name: &str,
    values: &[f64],
    widths: &mut BTreeMap<String, usize>,
) -> Result<(), WriteRefusal> {
    if crate::state::runs::FIELDS.contains(&name) {
        return Err(WriteRefusal::ProtectedRelation(name.to_owned()));
    }
    if values.is_empty() || values.iter().any(|x| !x.is_finite()) {
        return Err(match values.is_empty() {
            true => WriteRefusal::RowWidth(name.to_owned()),
            false => WriteRefusal::Weight,
        });
    }
    let declared = g.types.get(name).and_then(|t| g.dense_declared(t));
    if declared.is_some_and(|d| d != (values.len(), false)) {
        return Err(WriteRefusal::RowWidth(name.to_owned()));
    }
    // a type the list declares takes the width of its first row: every other row of it must match
    if *widths.entry(name.to_owned()).or_insert(values.len()) != values.len() {
        return Err(WriteRefusal::RowWidth(name.to_owned()));
    }
    Ok(())
}

/// Reserve only rows for one fresh Token. There is no Token node to
/// resolve until the document has released its temporary regions.
pub(crate) fn token_row_size(
    g: &Graph,
    rows: &[(String, Vec<f64>)],
) -> Result<usize, WriteRefusal> {
    let mut widths = BTreeMap::new();
    for (name, values) in rows {
        check_row(g, name, values, &mut widths)?;
    }
    Ok(widths.values().sum())
}
