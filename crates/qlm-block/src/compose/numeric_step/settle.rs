//! What a pushed word makes the computation reads write: a said value's trace (rebuilt from the graph while the
//! offer is active), the settlement on the word's Token, and the expiry of an offer that ended.

use super::*;
use crate::state::Mode;
use knotrail::walk::{walk, Order, Step};

impl NumericStep {
    /// The account of a value said at word `at` (said form `said`), if the read of that word start offered it:
    /// built from the read's Goal on the graph. Returns the saying to write once the value's last Token exists.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn trace(
        &self,
        g: &Graph,
        words: &Stream,
        at: usize,
        said: String,
        tokens: usize,
        goal: Option<NodeId>,
        traces: &mut Vec<ValueTrace>,
    ) -> Result<Option<Said>, String> {
        let (Some(goal), Some(t)) = (goal, QuantityTypes::lookup(g)) else {
            return Ok(None);
        };
        let posterior = self.values(g, goal);
        if !posterior.iter().any(|(v, _)| *v == said) {
            return Ok(None);
        }
        let anchors = &words.nodes[..at.min(words.len())];
        let words = &words[..anchors.len()];
        // the read's frame, addressed as the read took it (its mentions were written by the read)
        let f = self.frame_state(g, words, anchors)?;
        let state = &f.state;
        let caps: Vec<(Id, String)> = (self.cfg.derive.capabilities.iter())
            .map(|c| (c.id, c.name.clone()))
            .collect();
        // the configuration the read ran under, named as it was when the Results were made
        let search = crate::quantity::derivation_id(&self.cfg.derive)?;
        let (derivations, nodes) = derivations_of(g, goal, &t, state, &f.nodes, &caps, search)?;
        let support = trace::support(&derivations, &said, &self.cfg.expression);
        // what the saying holds (deferred commitment): every Result that produced the said value and what each
        // was derived from (records included). Nothing is selected: the alternatives stay weighted.
        let mut retained: Vec<(usize, NodeId)> = Vec::new();
        let Ok(None::<()>) = walk(
            Order::Depth,
            support.iter().copied(),
            |_| Ok::<_, std::convert::Infallible>(()),
            |i| {
                retained.push((i, nodes[i]));
                let operands = derivations.items[i].operands.iter();
                Ok(Step::Into(operands.map(|op| {
                    let (Operand::Record(parent) | Operand::Derived(parent)) = *op;
                    parent
                })))
            },
        ) else {
            unreachable!("the walk is never told to stop")
        };
        retained.sort();
        let saying = support.first().map(|&first| Said {
            goal,
            value: derivations.items[first].value.clone(),
            // every Result on the graph that produced the said value, whatever its status: expression is not
            // commitment, and saying changes no status (the offer is still active here: nothing is expired yet)
            results: (support.iter())
                .filter(|&&i| g.kind(nodes[i]) == Some(NodeKind::Result))
                .map(|&i| (nodes[i], derivations.probs[i]))
                .collect(),
            tokens,
        });
        // Both address modes recorded the weight before the saying,
        // including before a sign or an open spelling.
        let n = *at
            .checked_sub(1)
            .and_then(|i| anchors.get(i))
            .ok_or("numeric offer has no preceding Token")?;
        let lam = recorded_weight(g, n, NUMERIC_READ)?;
        let key = self
            .bound
            .value
            .columns
            .as_ref()
            .map(|a| a.read_key(g, n))
            .transpose()?;
        traces.push(ValueTrace {
            position: at,
            value: said,
            lam,
            key,
            posterior,
            read: Arc::new(ReadRecord {
                frame: f.text.clone(),
                state: f.state.clone(),
                derivations,
                goal: Some(goal),
                retained,
            }),
            support,
        });
        Ok(saying)
    }

    /// What the word a push ends makes the read write on the graph once its Token exists, as data for the one write
    /// routine ([`crate::cycle::apply_writes`], all or nothing, room checked first): the word's author on its Token;
    /// then the answered mark, a said value (its span's first Token: the value, its length, `responds_to` the Goal,
    /// `expresses` every Result that produced it, and who wrote the span, from its words' authors), the continuation
    /// after the sign word (the offer moves to the word's Token), and the expiry of the offer that ended.
    pub(super) fn settlement(
        &self,
        g: &Graph,
        nodes: &[NodeId],
        ends: Ends,
        author: Option<Mode>,
    ) -> Result<Settlement, String> {
        // `expire` plans its holder writes from `g`, before this list is applied. That is sound only because a
        // settlement never both moves an offer (`continues`) and closes one (`expire`).
        debug_assert!(
            ends.continues.is_none() || ends.expire.is_none(),
            "a settlement both continues and expires an offer"
        );
        // An expiring offer is held by its Token: without that edge `expire` treats the offer as already closed
        // and its uncommitted Results would never expire.
        debug_assert!(
            ends.expire.is_none_or(|(goal, holder)| g
                .types
                .get(NUMERIC_OFFER)
                .is_some_and(|r| g.edges(holder, r).iter().any(|e| e.dst == goal))),
            "an expiring offer has no holder edge"
        );
        let mut w = Vec::new();
        let attr = |at: Place, name: &str, value: Value| GraphWrite::Attr {
            at,
            name: name.into(),
            value,
        };
        let edge = |from: Place, relation: &str, to: Place, weight: f64| GraphWrite::Edge {
            from,
            relation: relation.into(),
            to,
            weight,
        };
        if let Some(a) = author {
            // who wrote the word, on its Token: a later saying over it is produced only if every word was
            w.push(attr(
                Place::Token,
                super::author::WORD_AUTHOR,
                super::author::encode(a),
            ));
        }
        if ends.answered {
            w.push(attr(Place::Token, NUMERIC_ANSWERED, Value::Bool(true)));
        }
        let said_results: Vec<(NodeId, f64)> = ends
            .said
            .as_ref()
            .map_or_else(Vec::new, |s| s.results.clone());
        if let Some(s) = ends.said {
            let back = (s.tokens.checked_sub(1)).ok_or("a said value over no Token node")?;
            let first = if back == 0 {
                Place::Token
            } else {
                let pos = nodes
                    .len()
                    .checked_sub(back)
                    .ok_or("a saying extends beyond the prefix")?;
                Place::Node(nodes[pos])
            };
            let said = crate::quantity::graph::said_writes(
                g,
                first.clone(),
                s.tokens,
                s.value,
                s.goal,
                &s.results,
            );
            w.extend(said.map_err(|e| format!("{e:?}"))?);
            // who wrote the span: its earlier words' authors on their Tokens, and this word's
            let earlier = (nodes.len() + 1)
                .checked_sub(s.tokens)
                .ok_or("a said value spans more Token nodes than the document holds")?;
            let wa = g.types.get(super::author::WORD_AUTHOR);
            let mut span: Vec<Option<Mode>> = (nodes[earlier..].iter())
                .map(|&n| {
                    wa.and_then(|t| g.attr(n, t))
                        .and_then(super::author::decode)
                })
                .collect();
            span.push(author);
            if let Some(m) = super::author::span(&span) {
                w.push(attr(
                    first,
                    super::author::SAID_AUTHOR,
                    super::author::encode(m),
                ));
            }
        }
        if let Some((weight, goal)) = ends.continues {
            // the offer moves to the sign word's Token
            if let Some(&previous) = nodes.last() {
                w.push(GraphWrite::RemoveEdges {
                    from: Place::Node(previous),
                    relation: NUMERIC_OFFER.into(),
                });
            }
            w.push(attr(Place::Token, NUMERIC_CONTINUES, Value::Bool(true)));
            w.push(edge(Place::Token, NUMERIC_OFFER, Place::Node(goal), weight));
        }
        if let Some((goal, holder)) = ends.expire {
            // what this settlement's saying expresses is held by it: not expired with the offer
            let kept: Vec<NodeId> = said_results.iter().map(|r| r.0).collect();
            w.extend(crate::cycle::selection::expire(
                g,
                goal,
                holder,
                NUMERIC_OFFER,
                &kept,
            ));
        }
        Ok(Settlement {
            rows: Vec::new(),
            writes: w,
        })
    }
}

/// A read's derivation set, rebuilt from its Goal while the offer is active: one item per `candidate` edge, in
/// order (a Quantity node is its record; a Result its operation over the nodes it was derived from), with each
/// item's node. The scores are not on the graph (the probabilities are): `scores` is empty, `refused` zero.
/// That candidate node `n` is record `r` of the read. A record the read addressed on the graph (`node`: a mention, or
/// the Result a mention is) must be that very node. A record parsed for the read must be a Quantity node with the
/// record's value, sentence and position. Anything else is refused, so a change in the order of a Goal's candidates
/// can never silently map derivations to the wrong records.
pub(crate) fn check_record(
    g: &Graph,
    t: &QuantityTypes,
    n: NodeId,
    rec: &crate::quantity::Record,
    node: Option<NodeId>,
    r: usize,
) -> Result<(), String> {
    let text = |ty| g.attr(n, ty).map(|v: &Value| v.to_string());
    let ok = g.attr(n, t.value) == Some(&rec.value)
        && match node {
            Some(x) => n == x,
            None => {
                g.kind(n) == Some(NodeKind::Quantity)
                    && text(t.sentence) == Some(rec.sentence.to_string())
                    && text(t.position) == Some(rec.position.to_string())
            }
        };
    match ok {
        true => Ok(()),
        false => Err(format!("candidate {r} of the read is not its record {r}")),
    }
}

pub(crate) fn derivations_of(
    g: &Graph,
    goal: NodeId,
    t: &QuantityTypes,
    state: &QuantityState,
    record_nodes: &[Option<NodeId>],
    caps: &[(Id, String)],
    search: Id,
) -> Result<(Derivations, Vec<NodeId>), String> {
    let edges = g.edges(goal, t.candidate);
    let nodes: Vec<NodeId> = edges.iter().map(|e| e.dst).collect();
    let mut uses = crate::quantity::graph::uses::Read::new(g, goal, &nodes)?;
    let mut items: Vec<Derivation> = Vec::with_capacity(nodes.len());
    // the first candidates are the records, in order (a mention, the Result a mention is, or a Quantity node written
    // for the read)
    let records = state.records.len();
    for (i, &n) in nodes.iter().enumerate() {
        let value = (g.attr(n, t.value).cloned()).ok_or("a derivation's node has no value")?;
        if i < records {
            let r = i;
            check_record(
                g,
                t,
                n,
                &state.records[r],
                record_nodes.get(r).copied().flatten(),
                r,
            )?;
            let sentence = state.records.get(r).map_or(0, |x| x.sentence);
            items.push(Derivation {
                value,
                level: 0,
                op: None,
                operands: vec![Operand::Record(r)],
                used: vec![r],
                last_sentence: sentence,
            });
            continue;
        }
        let prov = g
            .provenance(n)
            .ok_or("a derivation's node has no provenance")?;
        // one operation identity: the Result names its operation's library entry; its mode says which library
        let by =
            (prov.by.as_ref()).ok_or("a derivation's Result without its operation's identity")?;
        let op = match prov.mode {
            Mode::Supplied => crate::quantity::supplied::set()?
                .op_of(&by.0)
                .map(Transform::Alu)
                .ok_or("a supplied Result whose operation is not in the supplied set")?,
            Mode::Acquired => (caps.iter())
                .find(|c| c.0.bytes() == by.0 && c.1 == prov.op)
                .map(|c| Transform::Capability {
                    id: c.0,
                    name: prov.op.clone(),
                })
                .ok_or("a Result of a capability the read does not offer")?,
            // fail-safe: a derivation is an operation's, supplied or acquired; any other mode is refused
            Mode::Statistical
            | Mode::Verified
            | Mode::UnverifiedNative
            | Mode::Observed
            | Mode::Intervention => {
                return Err(format!(
                "a derivation's Result of mode {}: only supplied and acquired operations derive",
                prov.mode.name()
            ))
            }
        };
        // its operands: what it was derived from, less the identity revisions C1 pinned beside them
        let operands: Vec<Operand> = (g.edges(n, t.derived_from).iter())
            .filter(|e| !crate::cycle::identity::is_revision(g, e.dst))
            .enumerate()
            .map(|(slot, e)| {
                let i = uses.parent(items.len(), slot, e.dst)?;
                Ok(match items[i].op {
                    None => Operand::Record(items[i].used[0]),
                    Some(_) => Operand::Derived(i),
                })
            })
            .collect::<Result<_, String>>()?;
        let mut used: Vec<usize> = Vec::new();
        let mut last = 0;
        for o in &operands {
            let i = match *o {
                Operand::Record(r) => r,
                Operand::Derived(i) => i,
            };
            let (u, l) = match *o {
                Operand::Record(r) => (vec![r], state.records.get(r).map_or(0, |x| x.sentence)),
                Operand::Derived(_) => (items[i].used.clone(), items[i].last_sentence),
            };
            used.extend(u);
            last = last.max(l);
        }
        used.sort_unstable();
        used.dedup();
        let level = match g.attr(n, t.level) {
            Some(qlm_alu::Value::Int(i)) => num_traits::ToPrimitive::to_usize(i).unwrap_or(0),
            _ => 0,
        };
        items.push(Derivation {
            value,
            level,
            op: Some(op),
            operands,
            used,
            last_sentence: last,
        });
    }
    uses.finish()?;
    let d = Derivations {
        items,
        scores: Vec::new(),
        probs: edges.iter().map(|e| e.weight).collect(),
        refused: 0,
        // read back from the graph, not run: the Results were made by the read's derivation configuration (named by
        // the caller); the policy that scored them is not on the graph
        search,
        policy: crate::cycle::PolicyIdentity::NotRecorded,
    };
    Ok((d, nodes))
}
