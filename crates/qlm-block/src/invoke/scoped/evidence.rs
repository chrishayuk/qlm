//! Reconstruct the current contribution and historical attempts from the same graph.
//! No shadow trace and no authority to issue an entry or complete a dependency.
use super::*;
use qlm_program::template::Ref;
use serde_json::{json, Value as Json};

impl Bound {
    pub(crate) fn declaration(&self) -> Json {
        let w = &self.wire;
        let view = if self.parent.is_none() {
            "index"
        } else if w.link {
            "link"
        } else if w.prefix {
            "prefix"
        } else if self.cap.op.memory == qlm_program::graph::Memory::None {
            "value"
        } else {
            "payload"
        };
        let operands = w
            .operands
            .iter()
            .map(|r| match r {
                Ref::Constant(k) => json!({"constant":k,"value":w.constants[*k]}),
                Ref::Input(k) => json!({"input":k}),
                Ref::Step { step, output } => json!({"step":step,"output":output}),
                _ => unreachable!("rejected during binding"),
            })
            .collect::<Vec<_>>();
        let limits = self.policy.limits;
        json!({"declared":w.declared,"chain":w.chain.to_string(),"program":self.cap.id.to_string(),
             "operator":self.content().to_string(),"view":view,"operands":operands,
             "relation":w.to,"when":w.when,"predicate":w.choice.map(|c|c.test),
             "domain":"integer-and-node/1","store_bits":limits.store_bits,
             "result_bits":limits.result_bits,"work_bits":limits.work_bits,
             "trace_bits":self.policy.trace_bits,"instructions":self.work(),"positions":self.layout.limit})
    }

    /// As in apply_metered, only the sink may offer an answer to the shared
    /// selection. The caller checks every reconstructed output bit.
    pub(crate) fn explain(
        &self,
        g: &Graph,
        input: &[f64],
        meter: &Traversal<'_>,
    ) -> Result<(Vec<f64>, Json), String> {
        let mut v = meter.visitor(Physical::default());
        let mut terms = self.declaration();
        let selected = if self.wire.emit {
            self.require_open(g, &mut v)?;
            self.resolved_word(g, input.len(), &mut v)?
        } else {
            None
        };
        let row = if let Some((node, word)) = selected {
            let (selection, proposal) = self.proposal(word)?;
            let mut actual = Vec::new();
            let row = selection
                .apply_recorded(input, Some(&proposal), |&x| actual.push(x))
                .map_err(|e| e.to_string())?;
            terms["source"] = json!(node);
            terms["column"] = json!(word);
            terms["selection"] = selection.evidence(&proposal, &actual);
            row
        } else {
            input.to_vec()
        };
        terms["sink"] = json!(self.wire.emit);
        let costs = meter.costs();
        terms["inspection"] = json!({"reads":costs.nodes_read_bound,"held":costs.held_bound_peak});
        Ok((row, terms))
    }
}

fn value(g: &Graph, n: usize, k: &str) -> Result<Json, String> {
    match get(g, n, k) {
        Some(Value::Int(i)) => Ok(json!({"integer":i.to_string()})),
        Some(Value::Ref(id)) => Ok(json!({"node":id.index().ok_or("unrepresentable reference")?})),
        _ => Err("missing or unsupported recorded value".into()),
    }
}

// Each row belongs to a particular use, even when two uses run the
// same program against equal inputs. Preserve order and repeated edges.
fn links(g: &Graph, n: usize, name: &str, v: &mut Visit<'_>) -> Result<Vec<usize>, String> {
    charge(v, 2, 2)?;
    let Some(rel) = g.types.get(name) else {
        return Ok(vec![]);
    };
    let edges = g.relation_edges(n, rel);
    charge(v, edges.len() as u64, edges.len() as u64)?;
    Ok(edges.map(|e| e.dst).collect())
}

impl Bound {
    fn receipt(
        &self,
        g: &Graph,
        n: usize,
        waiting: bool,
        v: &mut Visit<'_>,
    ) -> Result<Json, String> {
        charge(v, 8, 8)?;
        if g.provenance(n).and_then(|p| p.by) != Some(ModelRef(self.cap.id.bytes())) {
            return Err("unexpected producer".into());
        }
        let w = &self.wire;
        let dependencies = links(g, n, DERIVED_FROM, v)?;
        let mut pins = vec![];
        for &id in &dependencies {
            charge(v, 1, dependencies.len() as u64 + pins.len() as u64)?;
            if g.kind(id) == Some(identity::REVISION_KIND) {
                charge(v, 6, 8 + dependencies.len() as u64 + pins.len() as u64)?;
                if !identity::is_revision(g, id) {
                    continue;
                }
                pins.push(id);
            }
        }
        // The growing ordered lists remain live while reading subsequent
        // operands, witnesses and predicate links.
        let mut retained = 8 + (dependencies.len() + pins.len()) as u64;
        let mut operands = Vec::new();
        for (slot, role) in w.operands.iter().enumerate() {
            if matches!(role, Ref::Constant(_)) {
                continue;
            }
            let refs = links(g, n, &format!("scope.operand.{slot}"), &mut |r, h| {
                v(r, h + retained)
            })?;
            let [source] = refs.as_slice() else {
                return Err("missing ordered operand".into());
            };
            retained += 2;
            operands.push(json!({"slot":slot,"source":source}));
        }
        let mut reads = Vec::new();
        for i in 0..self.work() {
            let xs = links(g, n, &projection::witness(i), &mut |r, h| {
                v(r, h + retained)
            })?;
            if xs.is_empty() {
                break;
            }
            let [read] = xs.as_slice() else {
                return Err("ambiguous read witness".into());
            };
            reads.push(*read);
            retained += 1;
        }
        let guard = links(g, n, choice::CONDITION, &mut |r, h| v(r, h + retained))?;
        charge(
            v,
            if waiting { 3 } else { 1 },
            retained + guard.len() as u64,
        )?;
        let cost = num(g, n, if waiting { SPENT } else { USED })?;
        let mut row = json!({"node":n,"blocked":waiting,"uses":operands,"guard":guard,
            "ordered_loads":reads,"dependencies":dependencies,"pins":pins,
            "work_through_attempt":cost,"attempt_trace_bits":num(g,n,TRACE)?});
        if self.parent.is_none() {
            let l = self.located(g, v)?;
            charge(v, 2, 1)?;
            let mut query = place(g, l.input)?;
            let mut lookups = vec![];
            for (i, &target) in reads.iter().enumerate() {
                let found = w.map.lookup(g, &l, query, v, i == 0)?;
                if found.target != target {
                    return Err("changed occurrence witness".into());
                }
                let route = found
                    .witness
                    .map(|(source, field)| json!({"source":source,"field":field}));
                lookups.push(json!({"key":query,"target":target,"route":route,"trigger":place(g,l.mention)?}));
                query = target;
            }
            row["lookups"] = Json::Array(lookups);
        }
        if waiting {
            row["need"] = json!(last(g, n, NEED).ok_or("missing wake dependency")?);
            row["address"] = value(g, n, WANT)?;
        } else {
            row["output"] = value(g, n, VALUE)?;
        }
        Ok(row)
    }
}

/// Measure the wire payload without building a second serialized report.
/// The graph visitor separately charges traversal and logical scratch.
struct EvidenceSize {
    limit: u64,
    bytes: u64,
}
impl std::io::Write for EvidenceSize {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        let len = bytes.len() as u64;
        if len > self.limit - self.bytes {
            return Err(std::io::Error::other(
                "invocation evidence exceeds byte limit",
            ));
        }
        self.bytes += len;
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Inspect the session's retained invocation history. The visitor is separate
/// from inference budgets and can cancel. It counts graph lookups and link
/// destinations. The caller owns the returned report and its storage.
/// Earlier attempts are historical observations, never warrants to resume.
pub fn invocations(
    session: &ComposedSession<Arc<crate::Model>>,
    visit: &mut Visit<'_>,
) -> Result<Json, String> {
    report(session, visit, None)
}

/// Inspect the same history with a limit on compact JSON bytes. Count the
/// fixed fields and each complete call before visiting the next one. A
/// refusal returns no partial report. The limit covers the delivered JSON
/// and does not bound the storage required for the current call.
pub fn bounded_invocations(
    session: &ComposedSession<Arc<crate::Model>>,
    max_bytes: u64,
    visit: &mut Visit<'_>,
) -> Result<(Json, u64), String> {
    let mut size = EvidenceSize {
        limit: max_bytes,
        bytes: 0,
    };
    let value = report(session, visit, Some(&mut size))?;
    Ok((value, size.bytes))
}

#[derive(serde::Serialize)]
struct Envelope<'a> {
    position: usize,
    model: &'a str,
    status: &'a status::Status,
    calls: [Json; 0],
}

fn report(
    session: &ComposedSession<Arc<crate::Model>>,
    visit: &mut Visit<'_>,
    mut measure: Option<&mut EvidenceSize>,
) -> Result<Json, String> {
    let state = status::inspect(session, visit)?;
    // Both array brackets belong to the envelope. Inserting complete calls
    // adds their compact encodings and one comma after the first call.
    let envelope = Envelope {
        position: session.pushed(),
        model: &session.base().model().id,
        status: &state,
        calls: [],
    };
    if let Some(size) = measure.as_deref_mut() {
        serde_json::to_writer(size, &envelope).map_err(|e| e.to_string())?;
    }
    let g = session.document().graph();
    let mut calls = vec![];
    for (i, step) in session.invocation_order().iter().enumerate() {
        let StepOperator::Invocation(op) = &step.op else {
            return Err("unbound invocation".into());
        };
        charge(visit, 1, 1)?;
        let mut rows = vec![];
        let mut current = vec![];
        if let Some(q) = state.trigger {
            for blocked in [false, true] {
                if blocked && !op.wire.link {
                    continue;
                }
                let rel = if blocked {
                    node::pending(&op.wire.to)
                } else {
                    op.wire.to.clone()
                };
                let ids = links(&g, q, &rel, visit)?;
                for &n in &ids {
                    let scratch = ids.len() as u64 + rows.len() as u64;
                    let mut seen = |r, h| visit(r, h + scratch);
                    let row = op.receipt(&g, n, blocked, &mut seen)?;
                    if !blocked
                        && selection::Eligibility::new(&g)
                            .inspect(n, &mut seen)
                            .map_err(|e| format!("{e:?}"))?
                            .is_none()
                    {
                        current.push(Json::from(n));
                    }
                    rows.push((n, row));
                }
            }
        }
        rows.sort_unstable_by_key(|r| r.0);
        let mut entry = json!({"index":i});
        entry["dependencies_current"] = Json::Array(current);
        entry["declaration"] = op.declaration();
        entry["attempts"] = Json::Array(rows.into_iter().map(|r| r.1).collect());
        if let Some(size) = measure.as_deref_mut() {
            if !calls.is_empty() {
                use std::io::Write;
                size.write_all(b",").map_err(|e| e.to_string())?;
            }
            serde_json::to_writer(size, &entry).map_err(|e| e.to_string())?;
        }
        calls.push(entry);
    }
    let mut report = serde_json::to_value(envelope).map_err(|e| e.to_string())?;
    report["calls"] = Json::Array(calls);
    Ok(report)
}
