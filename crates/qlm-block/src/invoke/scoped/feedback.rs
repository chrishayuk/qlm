//! A declared projection over a closed prefix. Use the same directed paths
//! as occurrence reads, with an occurrence query independent of recency.
use super::*;
use crate::occurrence::{directed, writes, LINKS, SIDE};
use serde::Deserialize;
pub(super) const FEATURE: &str = "research-occurrence-view/5";

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
enum EmptyKey {
    Stop,
    Refuse,
}
#[derive(Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Map {
    pub(super) value: usize,
    // A positive offset requires a token equal to the closing observation.
    // This view always requires an explicit predicate role.
    pub(super) field: usize,
    absent: EmptyKey,
    pub stream: Pair,
    pub scope: Scope,
    pub delivery: Delivery,
    pub opening: opening::Opening,
}
#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Delivery {
    OnChange,
}
#[derive(Clone, Copy, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub(super) enum Scope {
    Current,
    Historical,
}
#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Pair {
    KeyValue,
    ValueKey,
}
pub(super) struct Found {
    pub target: usize,
    query: usize,
    pub(super) witness: Option<(usize, usize)>,
    marker: usize,
}
impl Found {
    pub fn dependencies(&self, ws: &mut Vec<W>) {
        let mut add = |n| ws.push(edge(New(0), DERIVED_FROM, Node(n)));
        add(self.query);
        add(self.marker);
        if let Some((source, field)) = self.witness {
            add(source);
            add(field);
            add(self.target);
        }
    }
}
impl Map {
    pub fn check(self, l: &Layout) -> Result<(), String> {
        if !(1..=SIDE).contains(&self.value)
            || self.field > SIDE
            || self.value == self.field
            || l.mention >= l.limit
            || l.input >= l.mention
            || self.field == 0
        {
            return Err("invalid occurrence layout".into());
        }
        Ok(())
    }
    pub fn hash(self, h: &mut ContentHasher) {
        self.opening.hash(h);
        match self.delivery {
            Delivery::OnChange => h.text("on_change"),
        };
        h.text(match self.scope {
            Scope::Current => "current",
            Scope::Historical => "historical",
        });
        h.text(match self.stream {
            Pair::KeyValue => "key_value",
            Pair::ValueKey => "value_key",
        });
        h.text(FEATURE);
        h.n(self.value as u64);
        h.n(self.field as u64);
        h.n(match self.absent {
            EmptyKey::Stop => 0,
            EmptyKey::Refuse => 1,
        })
    }
    pub(super) fn distances(&self) -> impl Iterator<Item = usize> {
        [self.value, self.field].into_iter().filter(|&i| i != 0)
    }
    pub fn observe(
        self,
        g: &Graph,
        l: &Layout,
        word: u32,
        v: &mut Visit<'_>,
    ) -> Result<Option<Settlement>, String> {
        let n = g.token_nodes().len();
        if n > l.mention {
            return self.arrival(self.stream, g, l, word, v);
        }
        let writes = if n < l.input {
            charge(v, 2, 2)?;
            writes(g.token_nodes(), self.distances())
        } else if n == l.mention {
            if word != l.start {
                return Err("unexpected marker".into());
            }
            vec![attr(Token, START, Value::int(1))]
        } else {
            vec![]
        };
        Ok((!writes.is_empty()).then_some(Settlement {
            rows: vec![],
            writes,
        }))
    }
    pub fn read_in(
        self,
        g: &Graph,
        l: &Layout,
        query: usize,
        v: &mut Visit<'_>,
        verify: bool,
    ) -> Result<Found, String> {
        // The full, observed prefix is the key space. A missing edge on
        // incomplete data has no closed-world interpretation.
        if g.token_nodes().len() != l.mention + 1 {
            return Err("unsealed observation".into());
        }
        self.lookup(g, l, query, v, verify)
    }

    /// Recheck a LOAD against the same sealed prefix, even if the graph
    /// has since grown. Neither a later observation nor a substitution of
    /// an equal token can take the place of its original occurrence.
    pub(super) fn lookup(
        self,
        g: &Graph,
        l: &Layout,
        query: usize,
        v: &mut Visit<'_>,
        verify: bool,
    ) -> Result<Found, String> {
        let n = g.token_nodes().len() as u64;
        if n <= l.mention as u64 {
            return Err("missing trigger".into());
        }
        // Charge both passes through the sequence (node and predecessor,
        // node and successor), token comparison and the active frame.
        let held = 128 + n + 48;
        charge(v, if verify { 5 * n + 3 } else { n + 3 }, held)?;
        let order = g.token_nodes();
        if verify && g.token_sequence().map_err(|e| format!("{e:?}"))? != order {
            return Err("unverified occurrence order".into());
        }
        let marker = place(g, l.mention)?;
        let symbol = g.token(query).ok_or("missing query token")?;
        let predicate = g.token(marker).ok_or("missing field")?;
        let mut out = None;
        for (i, &src) in order[..l.input].iter().enumerate() {
            if g.token(src) != Some(symbol) {
                continue;
            }
            let mut route = |d: usize| -> Result<usize, String> {
                if i + d >= l.input {
                    return Err("incomplete field".into());
                }
                // Cardinality check and walk at the same source. No other
                // source is admitted into this one-hop graph walk.
                charge(v, 5, held)?;
                let rel = g.types.get(LINKS[d - 1]).ok_or("absent role")?;
                let dst = directed(g, src, rel, 1)
                    .map_err(|e| format!("{e:?}"))?
                    .ok_or("missing declared edge")?;
                if !feedback::in_scope(&order[..l.input], i + d, dst, v, held)? {
                    return Err("outside role memory".into());
                }
                Ok(dst)
            };
            let field = route(self.field)?;
            if g.token(field) != Some(predicate) {
                continue;
            }
            let dst = route(self.value)?;
            if out.is_some() {
                return Err("multiple eligible sources".into());
            }
            out = Some(Found {
                target: dst,
                query,
                witness: Some((src, field)),
                marker,
            });
        }
        match (out, self.absent) {
            (Some(x), _) => Ok(x),
            // The opening key is a query outside payload memory. An
            // absence rule may end a walk but cannot widen its scope.
            (None, EmptyKey::Stop) if query == order[l.input] => Err("no initial source".into()),
            (None, EmptyKey::Stop) => Ok(Found {
                target: query,
                query,
                witness: None,
                marker,
            }),
            (None, EmptyKey::Refuse) => Err("no eligible source".into()),
        }
    }
}

// The nominal offset is a hint, never the source of a payload. Verify
// the actual endpoint. A redirected edge may name any role in the view.
pub(super) fn in_scope(
    order: &[usize],
    hint: usize,
    dst: usize,
    v: &mut Visit<'_>,
    held: u64,
) -> Result<bool, String> {
    charge(v, 1, held)?;
    if order.get(hint) == Some(&dst) {
        return Ok(true);
    }
    charge(v, order.len() as u64, held)?;
    Ok(order.contains(&dst))
}

// The graph token index is monotone in allocation order. Inspect each
// visited index slot once, including the unsuccessful path.
pub(super) fn ordinal(order: &[usize], node: usize, v: &mut Visit<'_>) -> Result<usize, String> {
    let (mut lo, mut hi) = (0, order.len());
    while lo < hi {
        let k = lo + (hi - lo) / 2;
        charge(v, 1, 128)?;
        match order[k].cmp(&node) {
            std::cmp::Ordering::Equal => return Ok(k),
            std::cmp::Ordering::Less => lo = k + 1,
            std::cmp::Ordering::Greater => hi = k,
        }
    }
    Err("foreign ordinal".into())
}
