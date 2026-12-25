//! Resolve a declared observation relative to its first delimiter occurrence.
//! The graph owns the anchor. There is no position cursor in the operator.
use super::*;
use serde::Deserialize;

pub(super) const FEATURE: &str = "research-anchored-observations/11";
pub(super) const ANCHOR: &str = "scope.anchor";
pub(super) const POSITION: &str = "scope.position";

#[derive(Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Opening {
    pub token: u32,
    pub query_after: usize,
    pub trigger_after: usize,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Relative {
    start: u32,
    limit: usize,
}

impl Opening {
    pub(super) fn decode(config: &mut serde_json::Value) -> Result<(), String> {
        let raw = config
            .get("ordinal")
            .and_then(|x| x.get("opening"))
            .ok_or("missing anchor")?;
        let offset: Self = serde_json::from_value(raw.clone()).map_err(|e| e.to_string())?;
        let rel: Relative = serde_json::from_value(config["wiring"]["layout"].clone())
            .map_err(|e| e.to_string())?;
        if offset.query_after == 0
            || offset.query_after >= offset.trigger_after
            || offset.trigger_after >= rel.limit
            || rel.limit != 24
        {
            return Err("invalid opening offsets".into());
        }
        config["wiring"]["layout"] = serde_json::to_value(Layout {
            start: rel.start,
            limit: rel.limit,
            input: offset.query_after,
            mention: offset.trigger_after,
            key: offset.query_after as u32,
        })
        .map_err(|e| e.to_string())?;
        Ok(())
    }
    pub fn hash(self, h: &mut ContentHasher) {
        h.text(FEATURE);
        h.n(self.token.into());
        h.n(self.query_after as u64);
        h.n(self.trigger_after as u64);
    }
}

impl Bound {
    pub(super) fn located(&self, g: &Graph, v: &mut Visit<'_>) -> Result<Layout, String> {
        let offset = self.wire.map.opening;
        charge(v, 6, 8)?;
        let order = g.token_nodes();
        let anchor = order.first().and_then(|root| last(g, *root, ANCHOR));
        let mut l = self.layout.clone();
        if let Some(at) = anchor {
            let pos = usize::try_from(num(g, at, POSITION)?).map_err(|_| "invalid position")?;
            if order.get(pos) != Some(&at)
                || g.token(at) != Some(i64::from(offset.token))
                || pos + offset.trigger_after >= l.limit
            {
                return Err("invalid anchor".into());
            }
            l.mention = pos + offset.trigger_after;
            l.input = pos + offset.query_after;
            l.key = l.input as u32;
        } else {
            l.input = l.limit;
            l.mention = l.limit;
            l.key = l.limit as u32;
        }
        Ok(l)
    }
    pub(super) fn mark_opening(
        &self,
        g: &Graph,
        l: &Layout,
        word: u32,
        v: &mut Visit<'_>,
        ws: &mut Vec<W>,
    ) -> Result<(), String> {
        let offset = self.wire.map.opening;
        if l.mention != l.limit || word != offset.token {
            return Ok(());
        }
        let order = g.token_nodes();
        let n = order.len();
        let map = self.wire.map;
        if n == 0
            || n + offset.query_after <= map.field.max(map.value)
            || n + offset.trigger_after >= l.limit
        {
            return Err("unavailable query span".into());
        }
        charge(v, 4 * n as u64 + 8, 48)?;
        if g.token_sequence().map_err(|e| format!("{e:?}"))? != order {
            return Err("unverified anchor order".into());
        }
        ws.push(edge(Node(order[0]), ANCHOR, Token));
        ws.push(attr(Token, POSITION, Value::int(n)));
        Ok(())
    }
}
