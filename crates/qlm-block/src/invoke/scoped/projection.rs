//! Read the model-declared closed prefix through the actual LOAD requests.
//! Index i selects the ith observed token, never a later assertion or question.
use super::*;
pub(super) const PREFIX: &str = "research-occurrence-prefix/10";
pub(super) fn witness(i: u64) -> String {
    format!("scope.load.{i}")
}
pub(super) struct Read {
    pub value: Value,
    pub used: u64,
    pub bits: u64,
    pub occurrences: Vec<usize>,
}
impl Bound {
    pub(super) fn read_prefix(
        &self,
        g: &Graph,
        args: &[Value],
        v: &mut Visit<'_>,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Read, String> {
        let mut work = Work::new(self.work());
        let mut occurrences = Vec::new();
        let mut failure = None;
        let mut verified = false;
        let input = self.located(g, v)?.input;
        let output = self.call_read(
            args,
            &mut work,
            |address| {
                let mut resolve = || -> Result<Value, String> {
                    if !verified {
                        charge(v, g.token_nodes().len() as u64 * 4 + 6, 160)?;
                        if g.token_sequence().map_err(|e| format!("{e:?}"))? != g.token_nodes() {
                            return Err("unverified prefix".into());
                        }
                        verified = true;
                    }
                    charge(v, 5 + occurrences.len() as u64, 160)?;
                    let Address::Index(i) = address else {
                        return Err("prefix requires integer address".into());
                    };
                    let index = usize::try_from(i).map_err(|_| "outside sealed prefix")?;
                    let node = g
                        .token_nodes()
                        .get(..input)
                        .and_then(|p| p.get(index))
                        .copied()
                        .ok_or("outside sealed prefix")?;
                    let word = g.token(node).ok_or("missing prefix occurrence")?;
                    occurrences.push(node);
                    Ok(Value::int(word))
                };
                resolve().map_err(|e| failure = Some(e)).ok()
            },
            cancel,
        );
        if let Some(e) = failure {
            return Err(e);
        }
        let output = output?;
        let contract::Read::Complete(value) = output.result else {
            return Err("closed view cannot wait".into());
        };
        if !matches!(value, Value::Int(_)) {
            return Err("invalid result of prefix call".into());
        }
        Ok(Read {
            value,
            used: work.used,
            bits: output.bits,
            occurrences,
        })
    }
}

impl Bound {
    /// Execute the acquired address operation over the sealed prefix.
    /// Every LOAD follows the previous occurrence, including repeated
    /// absent-key stops. The model's control edges decide when to halt.
    pub(super) fn read_index(
        &self,
        g: &Graph,
        q: usize,
        v: &mut Visit<'_>,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Option<(Settlement, u64)>, String> {
        let l = &self.located(g, v)?;
        charge(v, 6, 128)?;
        if place(g, l.mention)? != q || last(g, q, READY).is_some() {
            return Err("invalid or repeated activation".into());
        }
        let input = place(g, l.input)?;
        let mut work = Work::new(self.work());
        let mut observed: Vec<feedback::Found> = vec![];
        let mut failure = None;
        let mut returned = None;
        let mut next_address = l.input;
        let args = self.wire.bind(Some(Value::int(l.input)), None)?;
        let run = self.call_read(
            &args,
            &mut work,
            |a| {
                let mut load = || -> Result<Value, String> {
                    let key = observed.last().map_or(input, |x| x.target);
                    let order = g.token_nodes();
                    if *a != Address::Index(next_address.into()) {
                        return Err("unreachable occurrence".into());
                    }
                    let found = self.wire.map.read_in(g, l, key, v, observed.is_empty())?;
                    let pos = feedback::ordinal(order, found.target, v)?;
                    next_address = pos;
                    returned = Some(Value::int(pos));
                    observed.push(found);
                    Ok(Value::int(pos))
                };
                load().map_err(|e| failure = Some(e)).ok()
            },
            cancel,
        );
        if let Some(e) = failure {
            return Err(e);
        }
        let record = run?;
        let contract::Read::Complete(value) = record.result else {
            return Err("unresolved index".into());
        };
        if returned != Some(value) {
            return Err("unproven ordinal".into());
        }
        let target = observed.last().ok_or("missing load")?.target;
        let mut writes = vec![
            action(NodeKind::Result, self.cap.id),
            attr(New(0), VALUE, Value::Ref(RefId::from_index(target))),
            attr(New(0), USED, Value::int(work.used)),
            attr(New(0), TRACE, Value::int(record.bits)),
            edge(Node(q), READY, New(0)),
            edge(New(0), "scope.operand.0", Node(input)),
            edge(
                New(0),
                DERIVED_FROM,
                Node(place(g, l.input - self.wire.map.opening.query_after)?),
            ),
        ];
        for (i, found) in observed.into_iter().enumerate() {
            writes.push(edge(New(0), &witness(i as u64), Node(found.target)));
            found.dependencies(&mut writes);
        }
        Ok(output(writes, work.used))
    }
}
