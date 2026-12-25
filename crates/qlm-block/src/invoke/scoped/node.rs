//! Each read uses the executor's actual node address. The model declares
//! whether that address exposes its current referent or its token payload.
use super::*;

pub(super) fn pending(rel: &str) -> String {
    format!("scope.pending.{rel}")
}

impl Bound {
    pub(super) fn waits_for_node(
        &self,
        g: &Graph,
        q: usize,
        v: &mut Visit<'_>,
    ) -> Result<bool, String> {
        Self::waiting(
            g,
            q,
            &self.wire.frames,
            v,
            &mut selection::Eligibility::new(g),
        )
    }
    pub(super) fn waits_for_guard(
        &self,
        g: &Graph,
        q: usize,
        v: &mut Visit<'_>,
    ) -> Result<bool, String> {
        Self::waiting(
            g,
            q,
            &self.wire.guard_frames,
            v,
            &mut selection::Eligibility::new(g),
        )
    }
    pub(super) fn waiting(
        g: &Graph,
        q: usize,
        frames: &[String],
        v: &mut Visit<'_>,
        checks: &mut selection::Eligibility<'_>,
    ) -> Result<bool, String> {
        for rel in frames {
            if Self::current_wait(g, q, rel, v, checks)?.is_some() {
                return Ok(true);
            }
        }
        Ok(false)
    }
    pub(super) fn current_wait(
        g: &Graph,
        q: usize,
        rel: &str,
        v: &mut Visit<'_>,
        checks: &mut selection::Eligibility<'_>,
    ) -> Result<Option<(usize, usize)>, String> {
        charge(v, 1, checks.held())?;
        let Some(wait) = last(g, q, rel) else {
            return Ok(None);
        };
        charge(v, 3, 2 + checks.held())?;
        let anchor = last(g, wait, NEED).ok_or("missing wake address")?;
        if revision(g, anchor).map_err(|e| format!("{e:?}"))?.is_none()
            && checks
                .inspect(wait, v)
                .map_err(|e| format!("{e:?}"))?
                .is_none()
        {
            Ok(Some((wait, anchor)))
        } else {
            Ok(None)
        }
    }
    fn follow(&self, g: &Graph, anchor: usize, v: &mut Visit<'_>) -> Result<Option<Value>, String> {
        match resolve_checked::<EligibilityError>(g, anchor, &mut |r, h| v(r, 128 + h))
            .map_err(|e| format!("{e:?}"))?
        {
            Resolution::Unexamined => Ok(None),
            Resolution::Identified(c)
                if c.len() == 1 && self.visible_target(g, c[0].0, &self.located(g, v)?, v)? =>
            {
                Ok(Some(Value::Ref(RefId::from_index(c[0].0))))
            }
            _ => Err("unresolved, ambiguous or foreign binding".into()),
        }
    }

    pub(super) fn read_node(
        &self,
        g: &Graph,
        parent: Id,
        delta: &AppliedWrites,
        v: &mut Visit<'_>,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Option<(Settlement, u64)>, String> {
        let id = self.cap.id;
        let rel = &self.wire.from;
        charge(v, (delta.revisions.len() + delta.edges.len()) as u64, 8)?;
        let mut arriving = delta.edges.iter().filter(|(_, r, _, _)| r == rel);
        let signal = arriving.next();
        if signal.is_none() && (!self.wire.link || delta.revisions.is_empty()) {
            return Ok(None);
        }
        charge(v, 1, 8)?;
        let q = place(g, self.located(g, v)?.mention)?;
        if signal.is_none() {
            charge(v, 3, 4)?
        }
        let Some(producer) = last(g, q, rel) else {
            return if signal.is_some() {
                Err("foreign producer".into())
            } else {
                Ok(None)
            };
        };
        if signal.is_some_and(|(n, _, out, _)| *n != q || *out != producer)
            || arriving.next().is_some()
        {
            return Err("incorrect pending use".into());
        }
        let Some(Value::Ref(target)) = get(g, producer, VALUE) else {
            return Err("reference required".into());
        };
        let target = *target;
        let occurrence = target.index().ok_or("foreign payload")?;
        let anchor = if self.wire.link {
            stream::role(g, occurrence, v)?
        } else {
            occurrence
        };
        let fresh = signal.is_some();
        if !fresh {
            let Some(&(_, rev)) = delta.revisions.iter().find(|(n, _)| *n == anchor) else {
                return Ok(None);
            };
            if revision(g, anchor).map_err(|e| format!("{e:?}"))? != Some(rev) {
                return Err("obsolete anchor revision".into());
            }
        }
        charge(v, 20, 128)?;
        if g.provenance(producer).and_then(|p| p.by) != Some(ModelRef(parent.bytes())) {
            return Err("foreign producer".into());
        }
        let mut checks = selection::Eligibility::new(g);
        if checks
            .inspect(producer, &mut |r, h| v(r, 128 + h))
            .map_err(|e| format!("{e:?}"))?
            .is_some()
        {
            return if fresh {
                Err("stale producer".into())
            } else {
                Ok(None)
            };
        }
        let condition = if let Some(desired) = self.wire.when {
            let choice = self.wire.choice.ok_or("missing decision")?;
            let Some(test) = choice.guard(g, q, delta, v, desired, (self, &mut checks))? else {
                return Ok(None);
            };
            Some(test)
        } else {
            None
        };
        drop(checks);
        let same_input = |n| last(g, n, "scope.operand.0") == Some(producer);
        if fresh && last(g, q, &self.wire.to).is_some_and(same_input) {
            return Err("duplicate delivery".into());
        }
        feedback::ordinal(g.token_nodes(), occurrence, v)?;
        let wait = pending(&self.wire.to);
        let saved = if self.wire.link && !fresh {
            charge(v, 5 + self.cap.op.data as u64, 128)?;
            last(g, q, &wait).filter(|&n| same_input(n))
        } else {
            None
        };
        let seal = self.seal(q, producer, target);
        let spent = if let Some(n) = saved {
            if last(g, n, NEED) != Some(anchor)
                || get(g, n, INPUT) != Some(&Value::Ref(RefId::from_index(producer)))
                || get(g, n, SEAL) != Some(&seal)
                || get(g, n, WANT) != Some(&Value::Ref(target))
                || g.provenance(n).and_then(|p| p.by) != Some(ModelRef(id.bytes()))
                || num(g, n, SPENT)? != 1
            {
                return Err("changed node demand".into());
            }
            1
        } else {
            0
        };
        let mut work = Work {
            used: spent,
            limit: self.work(),
        };
        let mut read = None;
        let mut refusal = None;
        let args = self.wire.bind(None, Some(Value::Ref(target)))?;
        let result = self.call_read(
            &args,
            &mut work,
            |a| {
                if *a != Address::Node(target) {
                    refusal = Some(String::from("out-of-scope address"));
                    return None;
                }
                read = if self.wire.link {
                    match self.follow(g, anchor, v) {
                        Ok(x) => x,
                        Err(e) => {
                            refusal = Some(e);
                            None
                        }
                    }
                } else {
                    g.token(anchor).map(Value::int)
                };
                read.clone()
            },
            cancel,
        );
        if let Some(e) = refusal {
            return Err(e);
        }
        let result = result?;
        let bits = result.bits;
        let exit = result.result;
        let mut writes = match exit {
            contract::Read::Missing(a) if self.wire.link && fresh && a == Address::Node(target) => {
                self.retry_fits(&args, work)?;
                vec![
                    action(NodeKind::Event, id),
                    edge(Node(q), &wait, New(0)),
                    edge(New(0), NEED, Node(anchor)),
                    attr(New(0), SEAL, seal),
                    attr(New(0), INPUT, Value::Ref(RefId::from_index(producer))),
                    attr(New(0), WANT, Value::Ref(target)),
                    attr(New(0), SPENT, Value::int(work.used)),
                    attr(New(0), TRACE, Value::int(bits)),
                    edge(New(0), "scope.operand.0", Node(producer)),
                ]
            }
            contract::Read::Missing(_) => return Err("unresolved node".into()),
            contract::Read::Complete(value) => {
                if Some(&value) != read.as_ref() {
                    return Err("projection changed value or type".into());
                }
                let mut ws = vec![
                    action(NodeKind::Result, id),
                    attr(New(0), VALUE, value.clone()),
                    attr(New(0), TRACE, Value::int(bits)),
                    edge(New(0), "scope.operand.0", Node(producer)),
                    attr(New(0), USED, Value::int(work.used as i64)),
                    edge(New(0), DERIVED_FROM, Node(producer)),
                ];
                if let Some(test) = condition {
                    ws.push(edge(New(0), choice::CONDITION, Node(test)));
                    ws.push(edge(New(0), DERIVED_FROM, Node(test)));
                }
                if let Some(saved) = saved {
                    ws.push(edge(New(0), DERIVED_FROM, Node(saved)))
                }
                {
                    ws.push(edge(New(0), &projection::witness(0), Node(anchor)));
                    ws.push(edge(New(0), DERIVED_FROM, Node(anchor)));
                    if self.wire.link {
                        charge(v, 5, 128)?;
                        let key =
                            last(g, anchor, stream::SUBJECT).ok_or("unwitnessed reference")?;
                        let dst = last(g, key, stream::OBJECT).ok_or("unwitnessed destination")?;
                        if value != Value::Ref(RefId::from_index(dst))
                            || g.token(key) != g.token(occurrence)
                        {
                            return Err("conflicting reference evidence".into());
                        }
                        ws.push(edge(New(0), DERIVED_FROM, Node(key)));
                        ws.push(edge(New(0), DERIVED_FROM, Node(dst)));
                    }
                }
                ws.push(edge(Node(q), &self.wire.to, New(0)));
                return Ok(output(ws, work.used - spent));
            }
        };
        if let Some(test) = condition {
            writes.push(edge(New(0), choice::CONDITION, Node(test)));
            writes.push(edge(New(0), DERIVED_FROM, Node(test)));
        }
        writes.push(edge(New(0), DERIVED_FROM, Node(producer)));
        Ok(output(writes, work.used))
    }
}
