//! A materialised graph result can supply several ordered operands.
use super::*;
use qlm_program::template::Ref;
impl Bound {
    // Ordinary memory-free consumers run via the existing Invocable. Their
    // output remains on the working graph until the declared sink is read.
    pub(super) fn use_result(
        &self,
        g: &Graph,
        delta: &AppliedWrites,
        v: &mut Visit<'_>,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Option<(Settlement, u64)>, String> {
        {
            charge(v, (delta.edges.len() * self.wire.parents.len()) as u64, 16)?;
            if !self
                .wire
                .parents
                .values()
                .any(|(rel, _)| delta.edges.iter().any(|(_, r, _, _)| r == rel))
            {
                return Ok(None);
            }
        }
        let active = self.located(g, v)?;
        let mut sources = Vec::new();
        let mut values = Vec::new();
        let mut checks = selection::Eligibility::new(g);
        let mut uses = Vec::new();
        if let Some(desired) = self.wire.when {
            if delta.edges.is_empty() {
                return Ok(None);
            }
            charge(v, 1, 2)?;
            let q = place(g, active.mention)?;
            let Some(test) = self.wire.choice.ok_or("missing guard")?.guard(
                g,
                q,
                delta,
                v,
                desired,
                (self, &mut checks),
            )?
            else {
                return Ok(None);
            };
            sources.push(test);
            uses.push(edge(New(0), choice::CONDITION, Node(test)));
        }
        let mut absent = false;
        for (slot, operand) in self.wire.operands.iter().enumerate() {
            match operand {
                Ref::Constant(k) => values.push(Value::int(
                    *self.wire.constants.get(*k).ok_or("unknown constant")?,
                )),
                Ref::Step { step, output: 0 } => {
                    let (rel, expected) = self.wire.parents.get(step).ok_or("missing supplier")?;
                    let mut entries = delta.edges.iter().filter(|(_, r, _, _)| r == rel);
                    let arrival = entries.next();
                    charge(v, delta.edges.len() as u64, 16 + checks.held())?;
                    charge(v, 6, 16 + checks.held())?;
                    let q = place(g, active.mention)?;
                    let held;
                    let prev = if let Some((n, _, prev, _)) = arrival {
                        if *n != q {
                            return Err("incorrect supplier scope".into());
                        }
                        prev
                    } else if let Some(prior) = last(g, q, rel) {
                        held = prior;
                        &held
                    } else {
                        absent = true;
                        continue;
                    };
                    if entries.next().is_some()
                        || last(g, q, rel) != Some(*prev)
                        || g.kind(*prev) != Some(NodeKind::Result)
                        || g.provenance(*prev).and_then(|p| p.by)
                            != Some(ModelRef(expected.bytes()))
                    {
                        return Err("incorrect or duplicate supplier".into());
                    }
                    if checks
                        .checked(*prev, &mut |r, h| v(r, 16 + h))
                        .map_err(|e| format!("{e:?}"))?
                        .is_some()
                    {
                        if arrival.is_none() {
                            absent = true;
                            continue;
                        }
                        return Err("stale supplier".into());
                    }
                    values.push(
                        get(g, *prev, VALUE)
                            .ok_or("missing supplier value")?
                            .clone(),
                    );
                    if !sources.contains(prev) {
                        sources.push(*prev)
                    }
                    {
                        uses.push(edge(New(0), &format!("scope.operand.{slot}"), Node(*prev)));
                    }
                }
                _ => return Err("unsupported operand".into()),
            }
        }
        if sources.is_empty() {
            return Ok(None);
        }
        if absent {
            if self.waits_for_node(g, place(g, active.mention)?, v)? {
                return Ok(None);
            }
            return Err("missing current supplier".into());
        }
        charge(v, 2, 16 + checks.held())?;
        let q = place(g, active.mention)?;
        {
            if let Some(old) = last(g, q, &self.wire.to) {
                if checks
                    .checked(old, &mut |r, h| v(r, 16 + h))
                    .map_err(|e| format!("{e:?}"))?
                    .is_none()
                {
                    return Err("prior consumer still eligible".into());
                }
            }
        }
        let args = values;
        if cancel() {
            return Err("cancelled".into());
        }
        let (value, used, bits) = if self.wire.prefix {
            let result = self.read_prefix(g, &args, v, cancel)?;
            for (index, node) in result.occurrences.into_iter().enumerate() {
                if !sources.contains(&node) {
                    sources.push(node)
                }
                uses.push(edge(New(0), &projection::witness(index as u64), Node(node)));
            }
            (result.value, result.used, result.bits)
        } else {
            self.call_value(&args, cancel)?
        };
        let mut writes = vec![
            action(NodeKind::Result, self.cap.id),
            attr(New(0), VALUE, value),
            attr(New(0), USED, Value::int(used)),
            attr(New(0), TRACE, Value::int(bits)),
        ];
        for src in sources {
            writes.push(edge(New(0), DERIVED_FROM, Node(src)));
        }
        writes.extend(uses);
        writes.push(edge(Node(q), &self.wire.to, New(0)));
        Ok(output(writes, used))
    }
}
