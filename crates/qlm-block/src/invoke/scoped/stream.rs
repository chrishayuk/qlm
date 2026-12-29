//! A later ordered pair can supply identity evidence for an occurrence.
//! Neither the destination nor the current outstanding query is supplied.
use super::*;
use crate::occurrence::{directed, LINKS};
use feedback::{Map, Pair, Scope};
pub(super) const PIN: &str = "scope.basis";
fn subject(g: &Graph, n: usize, v: &mut Visit<'_>) -> Result<usize, String> {
    charge(v, 3, 158)?;
    let mut incoming = g
        .arrivals(n)
        .sources(g.types.get(SUBJECT).ok_or("absent subject type")?);
    if incoming.len() != 1 {
        return Err("ambiguous assertion subject".into());
    }
    incoming.next().ok_or_else(|| "absent subject".into())
}
pub(super) const ROLE: &str = "scope.role";
pub(super) fn role(g: &Graph, n: usize, v: &mut Visit<'_>) -> Result<usize, String> {
    charge(v, 6, 128)?;
    let mut edges = g
        .outgoing(n)
        .of(g.types.get(ROLE).ok_or("unregistered role")?);
    let id = edges.next().ok_or("missing role")?.dst;
    if edges.next().is_some()
        || g.kind(id) != Some(NodeKind::Entity)
        || last(g, id, DERIVED_FROM) != Some(n)
    {
        return Err("unverified role".into());
    }
    Ok(id)
}
pub(super) const SUBJECT: &str = "scope.subject";
pub(super) const OBJECT: &str = "scope.object";
impl Pair {
    pub(super) fn object(self) -> usize {
        match self {
            Self::KeyValue => 1,
            Self::ValueKey => 0,
        }
    }
}
impl Bound {
    pub(super) fn visible_target(
        &self,
        g: &Graph,
        n: usize,
        l: &Layout,
        v: &mut Visit<'_>,
    ) -> Result<bool, String> {
        let suffix = g
            .token_nodes()
            .get(l.mention + 1..)
            .ok_or("no visible assertion scope")?;
        let pairs = suffix.as_chunks::<2>().0;
        charge(v, pairs.len() as u64, 128)?;
        Ok(pairs.iter().any(|r| r[self.wire.map.stream.object()] == n))
    }
}

impl Map {
    pub(super) fn arrival(
        self,
        pair: Pair,
        g: &Graph,
        l: &Layout,
        word: u32,
        v: &mut Visit<'_>,
    ) -> Result<Option<Settlement>, String> {
        let order = g.token_nodes();
        let after = &order[l.mention + 1..];
        let opening = after.len().is_multiple_of(2);
        let early = matches!(pair, Pair::KeyValue);
        if opening && order.len() + 1 >= l.limit {
            return Err("no room for second field".into());
        }
        if opening && !early {
            return Ok(None);
        }
        let first = after.last().copied();
        let symbol = match (pair, opening) {
            (Pair::KeyValue, false) => g
                .token(first.ok_or("missing pending key")?)
                .ok_or("absent key")?,
            _ => i64::from(word),
        };
        charge(v, order.len() as u64 * 4 + 6, 128)?;
        if !super::verified_order(g)? {
            return Err("unverified occurrence order".into());
        }
        let marker = g.token(order[l.mention]).ok_or("missing predicate")?;
        let active = self.scope == Scope::Current;
        // Each opening row needs both offsets inside the input. Each
        // complete pair contributes at most one more role. The skipped
        // tail, query and trigger leave space for the previous resolution
        // inside the original one-word-per-token scratch bound.
        let rows = l.input.saturating_sub(self.field.max(self.value));
        let capacity = rows + after.len() / 2;
        let mut reachable = Vec::with_capacity(capacity);
        let mut source = None;
        let mut offer = |n: usize, v: &mut Visit<'_>| -> Result<(), String> {
            charge(v, 1, 128)?;
            if g.token(n) == Some(symbol) && source.replace(n).is_some() {
                return Err("multiple eligible keys".into());
            }
            Ok(())
        };
        // Follow the actual incoming-role declarations. A prior subject or
        // the question alone does not qualify. Repeated labels cannot be
        // resolved by looking at which consumer happens to be waiting.
        for (i, &row) in order[..l.input].iter().enumerate() {
            if i + self.field.max(self.value) >= l.input {
                continue;
            }
            let mut follow = |offset: usize| -> Result<usize, String> {
                charge(v, 6, 128)?;
                let rel = g.types.get(LINKS[offset - 1]).ok_or("absent role")?;
                let dst = directed(g, row, rel, 1)
                    .map_err(|e| format!("{e:?}"))?
                    .ok_or("missing declared edge")?;
                if !feedback::in_scope(&order[..l.input], i + offset, dst, v, 128)? {
                    return Err("outside role memory".into());
                }
                Ok(dst)
            };
            let field = follow(self.field)?;
            if g.token(field) == Some(marker) {
                let payload = follow(self.value)?;
                {
                    reachable.push(role(g, payload, v)?);
                }
                offer(payload, v)?;
            }
        }
        // Only this immutable arrival can share a resolution. The same parent
        // may have a different revision on the very next push. Never reuse
        // a fact's eligibility, even when both its words are repeated.
        let mut last_resolution: Option<(usize, usize)> = None;
        debug_assert!(
            capacity * std::mem::size_of::<usize>() + std::mem::size_of_val(&last_resolution)
                <= std::mem::size_of_val(order)
        );
        for fact in after.as_chunks::<2>().0 {
            let value = fact[pair.object()];
            {
                let key = fact[1 - pair.object()];
                charge(v, 4, 158)?;
                let relation = g.types.get(OBJECT).ok_or("missing object type")?;
                let mut objects = g.outgoing(key).of(relation);
                if objects.next().map(|e| e.dst) != Some(value) || objects.next().is_some() {
                    return Err("missing or ambiguous assertion object".into());
                }
                // Old witnesses remain visible. A current witness needs
                // an unbroken chain of live role identities to this row.
                let parent = subject(g, key, v)?;
                charge(v, reachable.len() as u64, 158)?;
                if !reachable.contains(&parent) {
                    if active {
                        continue;
                    }
                    return Err("unavailable assertion source".into());
                }
                if active {
                    let target = match last_resolution {
                        Some((id, target)) if id == parent => target,
                        _ => {
                            let resolution =
                                resolve_checked::<EligibilityError>(g, parent, &mut |r, h| {
                                    v(r, 158 + h)
                                })
                                .map_err(|e| format!("{e:?}"))?;
                            let target = match resolution {
                                Resolution::Identified(c) if c.len() == 1 => c[0].0,
                                _ => return Err("missing or ambiguous active assertion".into()),
                            };
                            last_resolution = Some((parent, target));
                            target
                        }
                    };
                    if target != value {
                        continue;
                    }
                }
                reachable.push(role(g, value, v)?);
            }
            offer(value, v)?;
        }
        let anchor = role(g, source.ok_or("no eligible key")?, v)?;
        if early {
            charge(v, 6, 158)?;
            let pin = revision(g, anchor)
                .map_err(|e| format!("{e:?}"))?
                .unwrap_or(anchor);
            if opening {
                return Ok(Some(Settlement {
                    rows: vec![],
                    writes: vec![
                        edge(Node(anchor), SUBJECT, Token),
                        edge(Token, PIN, Node(pin)),
                    ],
                }));
            }
            let pending = first.ok_or("missing pending key")?;
            let mut pins = g
                .outgoing(pending)
                .of(g.types.get(PIN).ok_or("absent pin type")?);
            if subject(g, pending, v)? != anchor
                || pins.next().map(|e| e.dst) != Some(pin)
                || pins.next().is_some()
            {
                return Err("stale pending subject".into());
            }
        }
        let first = Node(first.ok_or("missing first field")?);
        let (key, object) = match pair {
            Pair::KeyValue => (first, Token),
            Pair::ValueKey => (Token, first),
        };
        let mut writes = vec![];
        if !early {
            writes.push(edge(Node(anchor), SUBJECT, key.clone()));
        }
        writes.extend([
            edge(key, OBJECT, object.clone()),
            W::Identity {
                mention: Node(anchor),
                candidates: vec![(object, 1., IdentityReason::Asserted)],
            },
        ]);
        Ok(Some(Settlement {
            rows: vec![],
            writes,
        }))
    }
}
