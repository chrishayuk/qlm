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

    /// Writes what the push left, now that the pushed word's Token is the graph's newest: the answered mark, the
    /// continuation after the sign word, a said value, and the expiry of the offer that ended. Room is checked
    /// first: a refusal writes nothing. A saying records who wrote its span ([`super::author::SAID_AUTHOR`]), from its
    /// words' Tokens.
    pub fn settle(&self, g: &mut Graph, p: Pending) -> Result<(), String> {
        let e = |e: qlm_wgraph::StateError| format!("the numeric read's settlement: {e:?}");
        if !p.token
            || !(p.answered || p.continues.is_some() || p.said.is_some() || p.expire.is_some())
        {
            return Ok(());
        }
        let nodes = g.token_nodes();
        let &token = nodes.last().ok_or("a pushed word has no Token node")?;
        let t = QuantityTypes::intern(g);
        let offer = g.types.id(NUMERIC_OFFER);
        let answered = g.types.id(NUMERIC_ANSWERED);
        let continues = g.types.id(NUMERIC_CONTINUES);
        let nodes = g.token_nodes();
        let first = match &p.said {
            Some(s) => Some(
                *(nodes.len().checked_sub(s.tokens))
                    .and_then(|i| nodes.get(i))
                    .ok_or("a said value spans more Token nodes than the document holds")?,
            ),
            None => None,
        };
        // room for everything, before anything is written
        let mut edges = vec![(token, usize::from(p.continues.is_some()))];
        if let (Some(s), Some(f)) = (&p.said, first) {
            edges.push((f, 1 + s.results.len()));
        }
        g.room_for(0, &edges).map_err(e)?;
        if p.answered {
            g.set_attr(token, answered, Value::Bool(true)).map_err(e)?;
        }
        if let (Some(s), Some(f)) = (p.said, first) {
            let s_tokens = s.tokens;
            write_said(g, &t, f, s.tokens, s.value, s.goal, &s.results).map_err(e)?;
            // who wrote the span: every word of it, from its Tokens' authors
            let words = g.token_nodes();
            let wa = g.types.get(super::author::WORD_AUTHOR);
            let span: Vec<Option<Mode>> = (words[words.len() - s_tokens..].iter())
                .map(|&n| {
                    wa.and_then(|t| g.attr(n, t))
                        .and_then(super::author::decode)
                })
                .collect();
            if let Some(m) = super::author::span(&span) {
                let said = g.types.id(super::author::SAID_AUTHOR);
                g.set_attr(f, said, super::author::encode(m)).map_err(e)?;
            }
        }
        if let Some((w, goal)) = p.continues {
            // the offer moves to the sign word's Token
            let before = nodes_before(g, token);
            if let Some(b) = before {
                g.remove_edges(b, offer).map_err(e)?;
            }
            g.set_attr(token, continues, Value::Bool(true)).map_err(e)?;
            g.add_edge(token, offer, goal, w).map_err(e)?;
        }
        if let Some((goal, holder)) = p.expire {
            self.expire(g, &t, goal, holder).map_err(e)?;
        }
        Ok(())
    }

    /// The offer of `goal` ends: its Results that were not committed are marked expired, the Goal's `candidate`
    /// edges are cut back to the Result it asked for (as the selector left it), and the Token `holder` no longer
    /// offers it.
    fn expire(
        &self,
        g: &mut Graph,
        t: &QuantityTypes,
        goal: NodeId,
        holder: NodeId,
    ) -> Result<(), qlm_wgraph::StateError> {
        let offer = g.types.id(NUMERIC_OFFER);
        let asked: Vec<NodeId> = g.edges(goal, t.asked).iter().map(|e| e.dst).collect();
        let candidates = g.edges(goal, t.candidate);
        for c in &candidates {
            expire_result(g, c.dst, t)?;
        }
        g.remove_edges(goal, t.candidate)?;
        for c in candidates.iter().filter(|c| asked.contains(&c.dst)) {
            g.add_edge(goal, t.candidate, c.dst, c.weight)?;
        }
        g.remove_edges(holder, offer)?;
        Ok(())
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
