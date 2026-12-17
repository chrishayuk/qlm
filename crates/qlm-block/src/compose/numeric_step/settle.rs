//! What a pushed word makes the computation reads write: a said value's trace (rebuilt from the graph while the
//! offer is active), the settlement on the word's Token, and the expiry of an offer that ended.

use super::*;
use qlm_wgraph::Mode;

impl NumericStep {
    /// The account of a value said at word `at` (said form `said`), if the read of that word start offered it:
    /// built from the read's Goal on the graph. Returns the saying to write once the value's last Token exists.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn trace(
        &self,
        g: &Graph,
        words: &[String],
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
        let words = &words[..at.min(words.len())];
        // the read's frame, addressed as the read took it (its mentions were written by the read)
        let f = self.frame_state(g, words)?;
        let state = &f.state;
        let caps: Vec<(Id, String)> = (self.cfg.derive.capabilities.iter())
            .map(|c| (c.id, c.name.clone()))
            .collect();
        let (derivations, nodes) = derivations_of(g, goal, &t, state, &f.nodes, &caps)?;
        let support = trace::support(&derivations, &said, &self.cfg.expression);
        // what the selector kept: the selected Result and what it was derived from (records included)
        let mut retained: Vec<(usize, NodeId)> = Vec::new();
        let mut todo: Vec<NodeId> = g.edges(goal, t.asked).iter().map(|e| e.dst).collect();
        while let Some(x) = todo.pop() {
            if let Some(i) = nodes.iter().position(|&m| m == x) {
                if !retained.iter().any(|r| r.0 == i) {
                    retained.push((i, x));
                    todo.extend(g.edges(x, t.derived_from).iter().map(|e| e.dst));
                }
            }
        }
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
        // with an address table: the weight and the key the read wrote on the Token before word `at`
        let (lam, key) = match (
            &self.data.address,
            at.checked_sub(1)
                .and_then(|i| g.token_nodes().get(i).copied()),
        ) {
            (Some(a), Some(n)) => (
                one(g, n, NUMERIC_READ).unwrap_or(0.0),
                (g.types.get(NUMERIC_READ_KEY))
                    .and_then(|t| g.dense(n, t))
                    .map(|r| a.key_of_row(r)),
            ),
            _ => (self.gate(words)?, None),
        };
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
        ends: Ends,
        author: Option<Mode>,
    ) -> Result<Settlement, String> {
        use crate::quantity::graph::names as q;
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
            replace: false,
        };
        // the Token `back` words before the word's own (0: its own)
        let token = |back: usize| match back {
            0 => Place::Token,
            k => Place::Earlier(k),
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
        if let Some(s) = ends.said {
            if g.kind(s.goal) != Some(NodeKind::Goal) {
                return Err("a saying runs from a Token to a Goal".into());
            }
            if (s.results.iter()).any(|r| g.kind(r.0) != Some(NodeKind::Result)) {
                return Err("a saying expresses Results".into());
            }
            let first = token(s.tokens - 1);
            w.push(attr(first.clone(), q::SAID_VALUE, s.value));
            w.push(attr(first.clone(), q::LENGTH, Value::int(s.tokens as i64)));
            w.push(edge(
                first.clone(),
                q::RESPONDS_TO,
                Place::Node(s.goal),
                1.0,
            ));
            for &(r, p) in &s.results {
                w.push(edge(first.clone(), q::EXPRESSES, Place::Node(r), p));
            }
            // who wrote the span: its earlier words' authors on their Tokens, and this word's
            let nodes = g.token_nodes();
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
            if !g.token_nodes().is_empty() {
                w.push(GraphWrite::RemoveEdges {
                    from: Place::Earlier(1),
                    relation: NUMERIC_OFFER.into(),
                });
            }
            w.push(attr(Place::Token, NUMERIC_CONTINUES, Value::Bool(true)));
            w.push(edge(Place::Token, NUMERIC_OFFER, Place::Node(goal), weight));
        }
        if let Some((goal, holder)) = ends.expire {
            self.expiry(g, goal, holder, &mut w);
        }
        Ok(Settlement {
            rows: Vec::new(),
            writes: w,
        })
    }

    /// The offer of `goal` ends: its Results that were not committed are marked expired, the Goal's `candidate`
    /// edges are cut back to the Result it asked for (as the selector left it), and the Token `holder` no longer
    /// offers it.
    fn expiry(&self, g: &Graph, goal: NodeId, holder: NodeId, w: &mut Vec<GraphWrite>) {
        use crate::quantity::graph::names as q;
        let Some(t) = QuantityTypes::lookup(g) else {
            w.push(GraphWrite::RemoveEdges {
                from: Place::Node(holder),
                relation: NUMERIC_OFFER.into(),
            });
            return;
        };
        let asked: Vec<NodeId> = g.edges(goal, t.asked).iter().map(|e| e.dst).collect();
        let candidates = g.edges(goal, t.candidate);
        for c in &candidates {
            let committed = g.attr(c.dst, t.committed) == Some(&Value::Bool(true));
            if g.kind(c.dst) == Some(NodeKind::Result) && !committed {
                w.push(GraphWrite::Attr {
                    at: Place::Node(c.dst),
                    name: q::EXPIRED.into(),
                    value: Value::Bool(true),
                });
            }
        }
        w.push(GraphWrite::RemoveEdges {
            from: Place::Node(goal),
            relation: q::CANDIDATE.into(),
        });
        for c in candidates.iter().filter(|c| asked.contains(&c.dst)) {
            w.push(GraphWrite::Edge {
                from: Place::Node(goal),
                relation: q::CANDIDATE.into(),
                to: Place::Node(c.dst),
                weight: c.weight,
                replace: false,
            });
        }
        w.push(GraphWrite::RemoveEdges {
            from: Place::Node(holder),
            relation: NUMERIC_OFFER.into(),
        });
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
) -> Result<(Derivations, Vec<NodeId>), String> {
    let edges = g.edges(goal, t.candidate);
    let nodes: Vec<NodeId> = edges.iter().map(|e| e.dst).collect();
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
                .find(|c| c.0.bytes() == by.0)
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
        let operands: Vec<Operand> = (g.edges(n, t.derived_from).iter())
            .map(|e| {
                let i = (nodes.iter().position(|&m| m == e.dst))
                    .ok_or("a derivation consumed a node outside its read")?;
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
    let d = Derivations {
        items,
        scores: Vec::new(),
        probs: edges.iter().map(|e| e.weight).collect(),
        refused: 0,
    };
    Ok((d, nodes))
}
