//! Read-only policies for graph operators. The checked entry point is also the
//! implementation of Address. Query projections precede scoring and normalisation
//! follows it. Neither step changes the candidate order used by a weighted read.
use crate::basics::{NodeId, Token, TypeId};
use crate::linalg::{dot, pairwise_sum};
use crate::occurrence::Path;
use crate::{Address, Graph, Matrix, Mode, NodeKind, StateError};
use std::collections::BTreeMap;

type Scores = Vec<(NodeId, f64)>;

/// Operators borrow the graph immutably and must surface malformed rows.
pub trait ReadAddress: Address {
    fn scores(&self, g: &Graph, from: NodeId) -> Result<Scores, StateError>;
}

fn finite(pairs: &[(NodeId, f64)]) -> Result<(), StateError> {
    if pairs.iter().any(|(_, s)| !s.is_finite()) {
        return Err(StateError::Weight);
    }
    Ok(())
}

fn ranked(mut pairs: Scores) -> Result<Scores, StateError> {
    finite(&pairs)?;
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
// Preserve directed order until the consumer requests a ranking.
// The follower supplies eligibility. The predecessor supplies the key.
fn successors<K>(
    g: &Graph,
    at: usize,
    token: impl Fn(usize) -> NodeId,
    except: Token,
    modes: &[Mode],
    project: impl Fn(NodeId, usize) -> K,
) -> Result<Vec<K>, StateError> {
    let mut out = vec![];
    for place in 1..at {
        let follower = token(place + 1);
        let origin = g
            .provenance(follower)
            .ok_or(StateError::Malformed("missing successor provenance"))?;
        if g.token(follower) != Some(except) && modes.contains(&origin.mode) {
            out.push(project(token(place), place));
        }
    }
    Ok(out)
}

impl Candidates<'_> {
    fn nodes(&self, g: &Graph, from: NodeId) -> Result<Vec<(NodeId, usize)>, StateError> {
        match *self {
            Self::Dense { kind, causal } => Ok(g
                .dense_nodes(kind)
                .into_iter()
                .filter(|&n| n != from && (!causal || n < from))
                .map(|n| (n, 0))
                .collect()),
            Self::Successors { except, modes } => {
                let tokens = g.token_sequence()?;
                let at = tokens
                    .iter()
                    .position(|&t| t == from)
                    .ok_or(StateError::Malformed("expected Token query"))?;
                successors(g, at, |i| tokens[i], except, modes, |node, _| (node, 0))
            }
            Self::Sentences { end, window } => {
                let mut distance = 0;
                let mut out = vec![];
                let tokens = g.token_sequence()?;
                let at = tokens
                    .iter()
                    .position(|&t| t == from)
                    .ok_or(StateError::Malformed("expected Token query"))?;
                for &n in tokens[..at].iter().rev() {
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
        ranked(self.evaluate(g, from, || {
            Ok(self
                .candidates
                .nodes(g, from)?
                .into_iter()
                .map(|(node, distance)| (node, distance, node)))
        })?)
    }
}
impl Bilinear<'_> {
    /// Score predecessors of eligible successors at the tail of a validated
    /// path. Return occurrence positions in path order, before ranking.
    pub fn successor_places(&self, path: &Path<'_>) -> Result<Vec<(usize, f64)>, StateError> {
        let Candidates::Successors { except, modes } = self.candidates else {
            return Err(StateError::Malformed("expected successor candidates"));
        };
        let g = path.graph();
        let order = path.sources();
        let from = order
            .last()
            .ok_or(StateError::Malformed("expected Token query"))?
            .token;
        let scores = self.evaluate(g, from, || {
            let pairs = successors(
                g,
                order.len() - 1,
                |i| order[i].token,
                except,
                modes,
                |node, place| (node, place),
            )?;
            // Successors always use bias bucket zero, regardless of position.
            Ok(pairs.into_iter().map(|(node, place)| (node, 0, place)))
        })?;
        finite(&scores)?;
        Ok(scores)
    }

    // Resolve the query before enumerating candidates, as in the ranked read.
    // A key, its distance bucket and its output identifier are distinct.
    fn evaluate<I>(
        &self,
        g: &Graph,
        from: NodeId,
        candidates: impl FnOnce() -> Result<I, StateError>,
    ) -> Result<Scores, StateError>
    where
        I: Iterator<Item = (NodeId, usize, usize)>,
    {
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
        for (n, d, output) in candidates()? {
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
            out.push((output, score));
        }
        Ok(out)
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
        match self {
            Self::All(t) => Ok(g.dense_nodes(t).into_iter().map(|n| vec![n]).collect()),
            Self::Sequences { .. } => self.sequence_groups(g, |_, n| n),
        }
    }

    /// Keep each occurrence's zero-based position in the full directed Token
    /// sequence. Non-spelled words count towards age too.
    pub fn occurrences(self, g: &Graph) -> Result<Vec<Vec<(usize, NodeId)>>, StateError> {
        self.sequence_groups(g, |i, n| (i, n))
    }

    fn sequence_groups<T>(
        self,
        g: &Graph,
        item: impl Fn(usize, NodeId) -> T,
    ) -> Result<Vec<Vec<T>>, StateError> {
        let Self::Sequences { length, rows } = self else {
            return Err(StateError::Malformed("expected sequence candidates"));
        };
        let mut groups: Vec<Vec<T>> = Vec::new();
        let mut at = BTreeMap::new();
        for (i, n) in g.token_sequence()?.into_iter().enumerate() {
            let Some(row) = g.dense(n, length) else {
                continue;
            };
            let &[l] = row else {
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
            let group = *at.entry(key).or_insert_with(|| {
                groups.push(vec![]);
                groups.len() - 1
            });
            groups[group].push(item(i, n));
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

impl Combine {
    /// Reduce a bounded stream of path weights in visit order. Keys are
    /// graph nodes or their positions in the caller's directed sequence.
    /// Retain one weight per addressed destination. Equal labels on two
    /// destinations do not merge them. The caller owns witness recording.
    pub fn destinations(
        self,
        width: usize,
        visit: impl FnOnce(
            &mut dyn FnMut(usize, f64) -> Result<(), StateError>,
        ) -> Result<(), StateError>,
    ) -> Result<BTreeMap<usize, f64>, StateError> {
        let mut weights = BTreeMap::<usize, f64>::new();
        visit(&mut |destination, w| {
            if destination >= width {
                return Err(StateError::Malformed("unknown walk target"));
            }
            if !w.is_finite() {
                return Err(StateError::Weight);
            }
            weights
                .entry(destination)
                .and_modify(|v| match self {
                    Self::Max => *v = v.max(w),
                    Self::Sum => *v += w,
                })
                .or_insert(w);
            Ok(())
        })?;
        if weights.values().any(|x| !x.is_finite()) {
            return Err(StateError::Weight);
        }
        Ok(weights)
    }
}

/// Select existing outgoing edges. Numbered relations are functional:
/// a later edge of the same class replaces the earlier edge.
#[derive(Clone, Copy, Debug)]
pub enum Relations<'a> {
    Only(&'a [TypeId]),
    Numbered(&'a str),
    /// Filter reified edges before computing recency or expanding a hop.
    /// Reuse the exact edges inspected before a walk. Reject an
    /// unprepared source or a projection from another graph.
    Prepared(&'a NumberedRows<'a>, &'a std::collections::BTreeSet<NodeId>),
    /// As Numbered, excluding rejected targets.
    NumberedExcept(&'a str, &'a std::collections::BTreeSet<NodeId>),
}

#[derive(Clone, Copy, Debug)]
pub enum EdgeScore {
    Weight,
    /// Recency by a clock: `clock`, the exact non-negative integer attribute of the node each selected edge reaches
    /// (for a reified relation, its version node's revision), relative to the newest selected edge of the same
    /// source and decayed by age. Recomputed at each hop. A reached node without the clock attribute is refused,
    /// never read as age 0. The edge's weight is not a clock: it stays the relation's confidence.
    Recency {
        decay: crate::decay::Decay,
        clock: TypeId,
    },
}

fn numbered<'g>(g: &'g Graph, n: NodeId, prefix: &str) -> BTreeMap<u32, (usize, &'g crate::Edge)> {
    g.out_edges(n)
        .iter()
        .enumerate()
        .filter_map(|(i, e)| {
            let class = g.types.name(e.rel).strip_prefix(prefix)?.parse().ok()?;
            Some((class, (i, e)))
        })
        .collect()
}

/// Indexed view used both to enumerate facts and to follow them.
pub fn numbered_edges<'a>(g: &'a Graph, n: NodeId, prefix: &str) -> BTreeMap<u32, &'a crate::Edge> {
    numbered(g, n, prefix)
        .into_iter()
        .map(|(c, (_, e))| (c, e))
        .collect()
}

mod numbered;
pub use numbered::NumberedRows;

/// One hop, optionally followed by a second weighted hop. Exclusions
/// apply to the output only, never prune intermediate paths.
///
/// `through`: each hop is a **reified relation**. The selected edge reaches a relation node (a version), and the
/// hop continues along that node's edges of `through` to the value (every one is a contribution of the hop, with
/// the selected edge's score). None: a hop is the selected edge alone. The relation node stays on the path
/// ([`Hop::edge`]), so a consumer can depend on the exact version a read used.
pub struct Walk<'a> {
    pub starts: &'a [NodeId],
    pub exclude: &'a [NodeId],
    pub second: Option<f64>,
    pub combine: Combine,
    pub relations: Relations<'a>,
    pub through: Option<Relations<'a>>,
    pub scoring: EdgeScore,
}

/// One hop of a path: the selected edge and, for a reified relation, the edge out of its relation node.
#[derive(Clone, Copy, Debug)]
pub struct Hop<'g> {
    pub edge: &'g crate::Edge,
    pub through: Option<&'g crate::Edge>,
}

impl Hop<'_> {
    /// Where the hop arrives: the value (the relation node's target), or the selected edge's destination.
    pub fn dst(&self) -> NodeId {
        self.through.unwrap_or(self.edge).dst
    }
    /// The relation node of a reified hop (the selected edge's destination).
    pub fn relation_node(&self) -> Option<NodeId> {
        self.through.map(|_| self.edge.dst)
    }
}

/// A single contribution before destination reduction. Borrowing the actual
/// edges ties each occurrence to this graph snapshot, even for equal edges.
/// The second hop, when present, leaves the first hop's arrival.
#[derive(Clone, Copy, Debug)]
pub struct WalkPath<'g> {
    pub start: NodeId,
    pub first: Hop<'g>,
    pub second: Option<Hop<'g>>,
    pub weight: f64,
}

impl WalkPath<'_> {
    pub fn destination(&self) -> NodeId {
        self.second.unwrap_or(self.first).dst()
    }
}

/// The edges of `n` a relation filter selects.
fn select<'g>(
    g: &'g Graph,
    n: NodeId,
    relations: Relations<'_>,
) -> Result<Vec<&'g crate::Edge>, StateError> {
    Ok(match relations {
        Relations::Prepared(rows,rejected)=>rows.selected(g,n)?.filter(|e| !rejected.contains(&e.dst)).collect(),
        Relations::Only([rel]) => g.relation_edges(n, *rel).collect(),
        Relations::Only(ids) => g
            .out_edges(n)
            .iter()
            .filter(|e| ids.contains(&e.rel))
            .collect(),
        Relations::Numbered(prefix) | Relations::NumberedExcept(prefix,_) => numbered_edges(g,n,prefix)
            .into_values().filter(|e| !matches!(relations,Relations::NumberedExcept(_,rejected) if rejected.contains(&e.dst))).collect(),
    })
}

/// The exact clock attribute `clock` of `n` (refused when absent, negative or not an integer).
fn clock_of(g: &Graph, n: NodeId, clock: TypeId) -> Result<u64, StateError> {
    match g.attr(n, clock) {
        Some(qlm_alu::Value::Int(i)) => {
            u64::try_from(i).map_err(|_| StateError::Malformed("walk clock"))
        }
        _ => Err(StateError::Malformed("walk clock")),
    }
}

impl Walk<'_> {
    /// The hops out of `n`, each with its score.
    fn follow<'g>(
        &self,
        g: &'g Graph,
        n: NodeId,
        prepared: Option<&NumberedRows<'g>>,
    ) -> Result<Vec<(Hop<'g>, f64)>, StateError> {
        let edges = match (prepared, self.relations) {
            (Some(rows), Relations::Prepared(_, skip)) => rows
                .borrowed(g, n)?
                .filter(|e| !skip.contains(&e.dst))
                .collect(),
            _ => select(g, n, self.relations)?,
        };
        let scored: Vec<(&crate::Edge, f64)> = match self.scoring {
            EdgeScore::Weight => edges.into_iter().map(|e| (e, e.weight)).collect(),
            EdgeScore::Recency { decay, clock } => {
                let clocks = (edges.iter())
                    .map(|e| match self.relations {
                        Relations::Prepared(rows, _) => rows.clock(g, e.dst, clock),
                        _ => clock_of(g, e.dst, clock),
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let newest = clocks.iter().copied().max().unwrap_or(0);
                (edges.into_iter().zip(clocks))
                    .map(|(e, c)| (e, decay.weight(newest - c)))
                    .collect()
            }
        };
        let mut out = Vec::with_capacity(scored.len());
        for (edge, w) in scored {
            // A prepared walk may already have validated a functional
            // through edge. Reuse the original reference for every witness.
            if let (Some(rows), Some(Relations::Only([rel]))) = (prepared, self.through) {
                if let Some(link) = rows.projected(edge.dst, *rel) {
                    if let Some(t) = link {
                        out.push((
                            Hop {
                                edge,
                                through: Some(t),
                            },
                            w,
                        ));
                    }
                    continue;
                }
            }
            match self.through {
                None => out.push((
                    Hop {
                        edge,
                        through: None,
                    },
                    w,
                )),
                Some(through) => out.extend((select(g, edge.dst, through)?.into_iter()).map(|t| {
                    (
                        Hop {
                            edge,
                            through: Some(t),
                        },
                        w,
                    )
                })),
            }
        }
        Ok(out)
    }

    // Both ordinary reads and inspection visit exactly the same contributions.
    fn visit<'g>(
        &self,
        g: &'g Graph,
        prepared: Option<&NumberedRows<'g>>,
        mut emit: impl FnMut(WalkPath<'g>) -> Result<(), StateError>,
    ) -> Result<(), StateError> {
        if let EdgeScore::Recency { decay, .. } = self.scoring {
            decay.check().map_err(|_| StateError::Weight)?;
        }
        if self.second.is_some_and(|w| !w.is_finite()) {
            return Err(StateError::Weight);
        }
        let put = |path: WalkPath<'g>| {
            if path.destination() >= g.len() {
                return Err(StateError::Malformed("unknown walk target"));
            }
            if !path.weight.is_finite() {
                return Err(StateError::Weight);
            }
            emit(path)
        };
        // An ordinary row is already owned by this expansion. Only
        // prepared reads need to share one scored row across visits.
        if !matches!(self.relations, Relations::Prepared(..)) {
            // A sparse through projection can leave a large spare capacity.
            // Release it before expanding another row, as the old Rc did.
            return self.visit_rows(
                g.len(),
                |n| self.follow(g, n, prepared).map(Vec::into_boxed_slice),
                put,
            );
        }
        // Prepared rows belong to one borrowed graph. Reuse the scored
        // hops within this walk only. Emit every witness in original order.
        let mut rows = BTreeMap::new();
        let follow = |n| -> Result<std::rc::Rc<[(Hop<'g>, f64)]>, StateError> {
            let row = match rows.entry(n) {
                std::collections::btree_map::Entry::Occupied(s) => s.into_mut(),
                std::collections::btree_map::Entry::Vacant(s) => {
                    s.insert(self.follow(g, n, prepared)?.into())
                }
            };
            Ok(std::rc::Rc::clone(row))
        };
        self.visit_rows(g.len(), follow, put)
    }

    /// Borrow each scored row for its expansion. The provider is scoped to
    /// this immutable graph. Read the next row only after the first path
    /// was accepted, so cancellation and malformed rows retain their order.
    fn visit_rows<'g, Row: AsRef<[(Hop<'g>, f64)]>>(
        &self,
        width: usize,
        mut follow: impl FnMut(NodeId) -> Result<Row, StateError>,
        mut put: impl FnMut(WalkPath<'g>) -> Result<(), StateError>,
    ) -> Result<(), StateError> {
        for &start in self.starts {
            if start >= width {
                return Err(StateError::Malformed("unknown walk start"));
            }
            for &(first, a) in follow(start)?.as_ref() {
                put(WalkPath {
                    start,
                    first,
                    second: None,
                    weight: a,
                })?;
                if let Some(rho) = self.second {
                    for &(second, b) in follow(first.dst())?.as_ref() {
                        put(WalkPath {
                            start,
                            first,
                            second: Some(second),
                            weight: rho * a * b,
                        })?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Stream eligible witnesses in traversal order before aggregation.
    /// As for scores, the graph limits and hop count bound traversal.
    /// A consumer must bound any retained state and discard it on error.
    pub fn visit_paths<'g>(
        &self,
        g: &'g Graph,
        emit: impl FnMut(WalkPath<'g>) -> Result<(), StateError>,
    ) -> Result<(), StateError> {
        self.eligible(g, None, emit)
    }
    fn eligible<'g>(
        &self,
        g: &'g Graph,
        prepared: Option<&NumberedRows<'g>>,
        mut emit: impl FnMut(WalkPath<'g>) -> Result<(), StateError>,
    ) -> Result<(), StateError> {
        self.visit(g, prepared, |path| {
            if self.exclude.contains(&path.destination()) {
                Ok(())
            } else {
                emit(path)
            }
        })
    }

    /// All eligible paths in traversal order before Max or Sum. The budget
    /// counts visited paths including excluded destinations. Refuse an
    /// incomplete answer rather than silently dropping alternative support.
    pub fn paths<'g>(
        &self,
        g: &'g Graph,
        mut budget: usize,
    ) -> Result<Vec<WalkPath<'g>>, StateError> {
        let mut paths = vec![];
        self.visit(g, None, |path| {
            budget = budget
                .checked_sub(1)
                .ok_or(StateError::Budget("walk paths"))?;
            if !self.exclude.contains(&path.destination()) {
                paths.push(path);
            }
            Ok(())
        })?;
        Ok(paths)
    }

    /// Rank and retain support from the same visit. The observer sees
    /// every eligible path in order, before pooling. Keep bounded
    /// scratch in `support`; neither output is returned on failure.
    pub fn scores_with<'g, T>(
        &self,
        g: &'g Graph,
        support: T,
        observe: impl FnMut(&mut T, WalkPath<'g>) -> Result<(), StateError>,
    ) -> Result<(Scores, T), StateError> {
        self.score_rows(g, None, support, observe)
    }
    fn score_rows<'g, T>(
        &self,
        g: &'g Graph,
        prepared: Option<&NumberedRows<'g>>,
        mut support: T,
        mut observe: impl FnMut(&mut T, WalkPath<'g>) -> Result<(), StateError>,
    ) -> Result<(Scores, T), StateError> {
        let weights = self.combine.destinations(g.len(), |emit| {
            self.eligible(g, prepared, |path| {
                observe(&mut support, path)?;
                emit(path.destination(), path.weight)
            })
        })?;
        Ok((ranked(weights.into_iter().collect())?, support))
    }
}
impl ReadAddress for Walk<'_> {
    fn scores(&self, g: &Graph, _from: NodeId) -> Result<Scores, StateError> {
        self.scores_with(g, (), |_, _| Ok(()))
            .map(|(scores, _)| scores)
    }
}
/// The Tokens before the query, nearest first, at most `most` of them. A score is minus the number of Tokens between.
/// A Token stands after its own predecessors. A Result is a pending prediction's position, after the document's last
/// Token. No other kind of node has a place in the text, so any other is refused.
#[derive(Clone, Copy, Debug)]
pub struct Preceding {
    pub most: usize,
}
impl ReadAddress for Preceding {
    fn scores(&self, g: &Graph, from: NodeId) -> Result<Scores, StateError> {
        if self.most == 0 {
            return Ok(Vec::new());
        }
        let tokens = g.token_sequence()?;
        let before = match g.kind(from).ok_or(StateError::NoNode(from))? {
            NodeKind::Token => (tokens.iter().position(|&t| t == from))
                .ok_or(StateError::Malformed("expected Token query"))?,
            NodeKind::Result => tokens.len(),
            _ => return Err(StateError::Malformed("expected Token or Result query")),
        };
        let nearest = tokens[..before].iter().rev().take(self.most);
        Ok(nearest
            .enumerate()
            .map(|(between, &n)| (n, 0.0 - between as f64))
            .collect())
    }
}
macro_rules! address {
    ($policy:ty) => {
        impl Address for $policy {
            fn address(&self, g: &mut Graph, from: NodeId) -> Result<Scores, StateError> {
                self.scores(g, from)
            }
        }
    };
}
address!(Bilinear<'_>);
address!(Typed<'_>);
address!(Walk<'_>);
address!(Preceding);
