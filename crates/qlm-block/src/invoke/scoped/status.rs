//! Read the current waits, without changing a score or execution allowance.
//! Only for the paired-observation contracts of graph calls.
use super::*;
use serde::Serialize;

#[derive(Clone, Serialize, PartialEq, Eq, Debug)]
pub struct Demand {
    pub frame: usize,
    pub address: usize,
    pub occurrence: usize,
    pub producer: usize,
    pub relation: String,
}
#[derive(Clone, Serialize, PartialEq, Eq, Debug)]
#[serde(rename_all = "snake_case")]
pub enum State {
    BeforeTrigger,
    NoLiveWait,
    Waiting,
    InsufficientTokenRoom,
}
#[derive(Clone, Serialize, PartialEq, Eq, Debug)]
pub struct Status {
    pub state: State,
    pub trigger: Option<usize>,
    pub remaining: usize,
    pub next_fields: Option<usize>,
    pub demands: Vec<Demand>,
}

/// Report an actual capacity obstruction. Enough room to finish the next
/// observation group guarantees neither resolution nor sufficient graph work.
/// Inspection has its own caller meter and cannot advance or change a frame.
pub fn inspect(
    s: &ComposedSession<Arc<crate::Model>>,
    v: &mut Visit<'_>,
) -> Result<Status, String> {
    let g = s.document().graph();
    let (remaining, relations) = s.pending_relations().ok_or("not an observed session")?;
    let tokens = g.token_nodes();
    if tokens.len() != s.pushed() || tokens.len() + remaining > 24 {
        return Err("not an observed session".into());
    }
    let mut found = None;
    for (i, &n) in tokens.iter().enumerate() {
        charge(v, 2, 2)?;
        if get(&g, n, START).is_some() && found.replace((i, n)).is_some() {
            return Err("multiple triggers".into());
        }
    }
    let Some((position, q)) = found else {
        return Ok(Status {
            state: State::BeforeTrigger,
            trigger: None,
            remaining,
            next_fields: None,
            demands: vec![],
        });
    };
    charge(v, 2, 2)?;
    let next = 2 - (tokens.len() - position - 1) % 2;
    let mut demands = vec![];
    for rel in relations {
        charge(v, 1, 8 + demands.len() as u64 * 6)?;
        if let Some((frame, address)) =
            Bound::current_wait(&g, q, rel, v, &mut selection::Eligibility::new(&g))?
        {
            charge(v, 6, 16 + demands.len() as u64 * 6)?;
            let Some(Value::Ref(source)) = get(&g, frame, INPUT) else {
                return Err("missing frame producer".into());
            };
            let producer = source.index().ok_or("invalid producer")?;
            let occurrence = last(&g, address, DERIVED_FROM).ok_or("unbound role")?;
            if stream::role(&g, occurrence, v)? != address
                || get(&g, producer, VALUE) != Some(&Value::Ref(RefId::from_index(occurrence)))
            {
                return Err("wrong frame reference".into());
            }
            demands.push(Demand {
                frame,
                address,
                occurrence,
                producer,
                relation: rel.to_string(),
            });
        }
    }
    let state = if demands.is_empty() {
        State::NoLiveWait
    } else if next > remaining {
        State::InsufficientTokenRoom
    } else {
        State::Waiting
    };
    Ok(Status {
        state,
        trigger: Some(q),
        remaining,
        next_fields: tokens
            .last()
            .and_then(|&n| g.provenance(n))
            .filter(|p| p.mode == Mode::Observed)
            .map(|_| next),
        demands,
    })
}
