//! Read-only policies for graph operators. The checked entry point is also the
//! implementation of Address. Query projections precede scoring and normalisation
//! follows it. Neither step changes the candidate order used by a weighted read.
use crate::basics::{NodeId, Token, TypeId};
use crate::linalg::{dot, pairwise_sum};
use crate::{Address, Graph, Matrix, Mode, StateError};
use std::collections::BTreeMap;

type Scores = Vec<(NodeId, f64)>;

/// Operators borrow the graph immutably and must surface malformed rows.
pub trait ReadAddress: Address {
    fn scores(&self, g: &Graph, from: NodeId) -> Result<Scores, StateError>;
}

fn ranked(mut pairs: Scores) -> Result<Scores, StateError> {
    if pairs.iter().any(|(_, s)| !s.is_finite()) {
        return Err(StateError::Weight);
    }
    pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    Ok(pairs)
}

#[derive(Clone, Copy, Debug)]
pub enum Kernel {
    Dot,
    NegSquaredDistance,
}

impl Kernel {
    /// Workspace is reused across candidates. Preserve the pairwise reduction
    /// of squared differences even for narrow rows.
    pub fn score(self, q: &[f64], k: &[f64], work: &mut Vec<f64>) -> Result<f64, StateError> {
        if q.len() != k.len() || q.is_empty() {
            return Err(StateError::Malformed("incompatible address rows"));
        }
        let s = match self {
            Self::Dot => dot(k, q),
            Self::NegSquaredDistance => {
                work.clear();
                work.extend(k.iter().zip(q).map(|(a, b)| (a - b) * (a - b)));
                -pairwise_sum(work)
            }
        };
        if s.is_finite() {
            Ok(s)
        } else {
            Err(StateError::Weight)
        }
    }
}

pub enum Query<'a> {
    Vector(&'a [f64]),
    Dense(TypeId),
    Mapped(TypeId, &'a Matrix),
}
pub enum Keys<'a> {
    Dense(TypeId),
    Mapped(TypeId, &'a Matrix),
    TokenTable(&'a Matrix),
}
pub enum Candidates<'a> {
    Dense {
        kind: TypeId,
        causal: bool,
    },
    /// A position with a predecessor and a permitted successor, before the query.
    Successors {
        except: Token,
        modes: &'a [Mode],
    },
    /// Prior completed sentences, newest bucket zero. The delimiter is excluded.
    Sentences {
        end: Token,
        window: usize,
    },
}
pub enum Bias<'a> {
    None,
    Attribute(TypeId, &'a [f64]),
    Distance(&'a [f64]),
}

pub struct Bilinear<'a> {
    pub query: Query<'a>,
    pub keys: Keys<'a>,
    pub candidates: Candidates<'a>,
    pub bias: Bias<'a>,
    pub kernel: Kernel,
}
impl Candidates<'_> {
    fn nodes(&self, g: &Graph, from: NodeId) -> Result<Vec<(NodeId, usize)>, StateError> {
        let tokens = g.token_nodes();
        match *self {
            Self::Dense { kind, causal } => Ok(g
                .dense_nodes(kind)
                .into_iter()
                .filter(|&n| n != from && (!causal || n < from))
                .map(|n| (n, 0))
                .collect()),
            Self::Successors { except, modes } => {
                let mut out = vec![];
                for pair in tokens.windows(2).skip(1).take_while(|p| p[0] < from) {
                    let origin = g
                        .provenance(pair[1])
                        .ok_or(StateError::Malformed("missing successor provenance"))?;
                    if g.token(pair[1]) != Some(except) && modes.contains(&origin.mode) {
                        out.push((pair[0], 0));
                    }
                }
                Ok(out)
            }
            Self::Sentences { end, window } => {
                let mut distance = 0;
                let mut out = vec![];
                for &n in tokens[..tokens.partition_point(|&n| n < from)].iter().rev() {
                    if g.token(n) == Some(end) {
                        distance += 1;
                        if distance > window {
                            break;
                        }
                    } else if distance > 0 {
                        out.push((n, distance - 1));
                    }
                }
                Ok(out)
            }
        }
    }
}
impl ReadAddress for Bilinear<'_> {
    fn scores(&self, g: &Graph, from: NodeId) -> Result<Scores, StateError> {
        let missing = StateError::Malformed("missing address row");
        let projected;
        let q = match self.query {
            Query::Vector(v) => v,
            Query::Dense(t) => g.dense(from, t).ok_or(missing)?,
            Query::Mapped(t, m) => {
                projected = m.apply(g.dense(from, t).ok_or(missing)?)?;
                &projected
            }
        };
        let mut out = Vec::new();
        let mut work = Vec::new();
        for (n, d) in self.candidates.nodes(g, from)? {
            let mapped;
            let k = match self.keys {
                Keys::Dense(t) => g.dense(n, t).ok_or(StateError::Malformed("missing key"))?,
                Keys::Mapped(t, m) => {
                    mapped = m.apply(g.dense(n, t).ok_or(StateError::Malformed("missing key"))?)?;
                    &mapped
                }
                Keys::TokenTable(m) => {
                    let i = g
                        .token(n)
                        .and_then(|w| usize::try_from(w).ok())
                        .filter(|&w| w < m.rows())
                        .ok_or(StateError::Malformed("invalid token key"))?;
                    m.row(i)
                }
            };
            let mut score = self.kernel.score(q, k, &mut work)?;
            match self.bias {
                Bias::None => {}
                Bias::Attribute(t, b) => {
                    if let Some(qlm_alu::Value::Int(i)) = g.attr(n, t) {
                        if let Some(x) = usize::try_from(i).ok().and_then(|i| b.get(i)) {
                            score += x;
                        }
                    }
                }
                Bias::Distance(b) => {
                    score += b
                        .get(d)
                        .ok_or(StateError::Malformed("missing distance bucket"))?
                }
            }
            out.push((n, score));
        }
        ranked(out)
    }
}

/// A graph-defined candidate set. Distinct sequences group repeated
/// occurrences for scoring while preserving all their Token identities.
#[derive(Clone, Copy, Debug)]
pub enum TypedNodes<'a> {
    All(TypeId),
    Sequences { length: TypeId, rows: &'a str },
}

impl TypedNodes<'_> {
    /// First occurrence order, with each group's members in Token order.
    pub fn groups(self, g: &Graph) -> Result<Vec<Vec<NodeId>>, StateError> {
        let Self::Sequences { length, rows } = self else {
            let Self::All(t) = self else { unreachable!() };
            return Ok(g.dense_nodes(t).into_iter().map(|n| vec![n]).collect());
        };
        let mut groups: Vec<Vec<NodeId>> = Vec::new();
        let mut at = BTreeMap::new();
        for n in g.dense_nodes(length) {
            if g.kind(n) != Some(crate::NodeKind::Token) {
                continue;
            }
            let Some(&[l]) = g.dense(n, length) else {
                return Err(StateError::Malformed("invalid sequence length"));
            };
            let width = l as usize;
            let v = g
                .types
                .get(&format!("{rows}{width}"))
                .and_then(|t| g.dense(n, t))
                .filter(|r| r.len() == width && width as f64 == l)
                .ok_or(StateError::Malformed("missing sequence row"))?;
            let key: Vec<_> = v.iter().map(|x| x.to_bits()).collect();
            let i = *at.entry(key).or_insert_with(|| {
                groups.push(vec![]);
                groups.len() - 1
            });
            groups[i].push(n);
        }
        Ok(groups)
    }
}

/// The querying node carries one score per group. The caller cannot
/// substitute another node for the row's candidate.
pub struct Typed<'a> {
    pub candidates: TypedNodes<'a>,
    pub row: TypeId,
}
impl ReadAddress for Typed<'_> {
    fn scores(&self, g: &Graph, from: NodeId) -> Result<Scores, StateError> {
        let row = g
            .dense(from, self.row)
            .ok_or(StateError::Malformed("missing score row"))?;
        let groups = self.candidates.groups(g)?;
        if row.len() != groups.len() {
            return Err(StateError::Malformed(
                "score row and typed candidates disagree",
            ));
        }
        ranked(
            groups
                .iter()
                .map(|group| group[0])
                .zip(row.iter().copied())
                .collect(),
        )
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Combine {
    Max,
    Sum,
}
/// Select existing outgoing edges. Numbered relations are functional:
/// a later edge of the same class replaces the earlier edge.
#[derive(Clone, Copy, Debug)]
pub enum Relations<'a> {
    Only(&'a [TypeId]),
    Numbered(&'a str),
}

#[derive(Clone, Copy, Debug)]
pub enum EdgeScore {
    Weight,
    /// Interpret edge weights as clocks relative to the newest selected
    /// edge of this source. Recompute the reference clock at each hop.
    Recency(crate::decay::Decay),
}

/// Indexed view used both to enumerate facts and to follow them.
pub fn numbered_edges<'a>(g: &'a Graph, n: NodeId, prefix: &str) -> BTreeMap<u32, &'a crate::Edge> {
    g.out_edges(n)
        .iter()
        .filter_map(|e| {
            let class = g.types.name(e.rel).strip_prefix(prefix)?.parse().ok()?;
            Some((class, e))
        })
        .collect()
}

/// One hop, optionally followed by a second weighted hop. Exclusions
/// apply to the output only, never prune intermediate paths.
pub struct Walk<'a> {
    pub starts: &'a [NodeId],
    pub exclude: &'a [NodeId],
    pub second: Option<f64>,
    pub combine: Combine,
    pub relations: Relations<'a>,
    pub scoring: EdgeScore,
}
impl Walk<'_> {
    fn follow(&self, g: &Graph, n: NodeId) -> Scores {
        let edges: Vec<_> = match self.relations {
            Relations::Only(ids) => g
                .out_edges(n)
                .iter()
                .filter(|e| ids.contains(&e.rel))
                .collect(),
            Relations::Numbered(prefix) => numbered_edges(g, n, prefix).into_values().collect(),
        };
        match self.scoring {
            EdgeScore::Weight => edges.into_iter().map(|e| (e.dst, e.weight)).collect(),
            EdgeScore::Recency(decay) => {
                let newest = edges.iter().map(|e| e.weight as u64).max().unwrap_or(0);
                edges
                    .into_iter()
                    .map(|e| (e.dst, decay.weight(newest - e.weight as u64)))
                    .collect()
            }
        }
    }
}
impl ReadAddress for Walk<'_> {
    fn scores(&self, g: &Graph, _from: NodeId) -> Result<Scores, StateError> {
        if let EdgeScore::Recency(d) = self.scoring {
            d.check().map_err(|_| StateError::Weight)?;
        }
        let mut weights = BTreeMap::<NodeId, f64>::new();
        let mut put = |n: NodeId, w: f64| {
            if n >= g.len() {
                return Err(StateError::Malformed("unknown walk target"));
            }
            if !w.is_finite() {
                return Err(StateError::Weight);
            }
            weights
                .entry(n)
                .and_modify(|v| match self.combine {
                    Combine::Max => *v = v.max(w),
                    Combine::Sum => *v += w,
                })
                .or_insert(w);
            Ok(())
        };
        if self.second.is_some_and(|w| !w.is_finite()) {
            return Err(StateError::Weight);
        }
        for &start in self.starts {
            if start >= g.len() {
                return Err(StateError::Malformed("unknown walk start"));
            }
            for (n, a) in self.follow(g, start) {
                put(n, a)?;
                if let Some(rho) = self.second {
                    for (m, b) in self.follow(g, n) {
                        put(m, rho * a * b)?;
                    }
                }
            }
        }
        for n in self.exclude {
            weights.remove(n);
        }
        ranked(weights.into_iter().collect())
    }
}
macro_rules! address {
    ($policy:ty) => {
        impl Address for $policy {
            fn address(&self, g: &mut Graph, from: NodeId) -> Scores {
                self.scores(g, from).unwrap_or_default()
            }
        }
    };
}
address!(Bilinear<'_>);
address!(Typed<'_>);
address!(Walk<'_>);
