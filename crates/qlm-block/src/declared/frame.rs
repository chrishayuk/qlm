//! The one evaluator of declared features: the document's occurrences as the named relations give them, read once
//! for a position, and every feature evaluated against that reading.
use super::{
    EngineInput, Feature, Keep, Measure, Origin, Outcome, Path, Pick, Quantity, Reach, Shape, Step,
    When,
};
use crate::occurrence::ReadError;
use qlm_wgraph::occurrence::Runs;
use qlm_wgraph::{basics::NodeId, path, Graph};
use std::borrow::Cow;
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};

/// The occurrences one relation links to one node, in document order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Group {
    pub nodes: Vec<NodeId>,
    /// Where each is in the document.
    pub at: Vec<usize>,
    /// Its longest match, when the frame reads the matches and it has one.
    pub longest: Option<Longest>,
}

/// The occurrence a longest-match pick chose: a tie went to the later one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Longest {
    pub at: usize,
    pub length: usize,
    pub crosses_boundary: bool,
    pub witness: NodeId,
}

#[derive(Default)]
struct Grouping {
    groups: BTreeMap<NodeId, Group>,
    /// How many Tokens the relation links to anything.
    linked: usize,
}

/// What a feature is evaluated for: a candidate (the node its uses are linked to) or, with no node, the pending
/// position alone; and the engine inputs known for it.
#[derive(Clone, Copy, Debug, Default)]
pub struct Subject {
    pub node: Option<NodeId>,
    pub rarity: Option<f64>,
    pub base: Option<f64>,
    pub native_odds: Option<f64>,
}

/// One position's reading of the document, shared by every feature evaluated at it.
pub struct Frame<'g> {
    /// How many Tokens precede the pending position.
    length: usize,
    /// The Tokens the first relation links to nothing.
    unresolved: Vec<NodeId>,
    relations: Vec<(String, Grouping)>,
    graph: &'g Graph,
    /// The document's Tokens by place, and each one's place.
    tokens: Vec<NodeId>,
    places: BTreeMap<NodeId, usize>,
    /// How many edges a path may follow for each of its steps.
    limit: usize,
    /// What each path that is the same for every subject reaches, walked once.
    fixed: Vec<(Path, BTreeSet<NodeId>)>,
    /// The nodes each test passes that is the same for every subject, walked once.
    passing: Vec<(Keep, BTreeSet<NodeId>)>,
    runs: Option<Runs<'g>>,
    /// How many edges its walks have followed: a measurement, not a charge.
    followed: Cell<usize>,
}

/// Declarations evaluated together for each subject, and what they share (rule 4): each distinct quantity is
/// evaluated once for a subject, and a count only as far as the declarations that read it tell counts apart
/// ([`Shape::enough`]). Nothing is kept between subjects or positions: [`Frame::values`] evaluates every
/// quantity afresh, so there is nothing to invalidate. Two declarations share a quantity when they spell it
/// alike; equal values of different quantities are never shared (rule 4: computational, not referential).
/// A count that stops early spends less of the bound: a declaration that reads it, alone or in a sum, is read
/// where walking every count would have been refused, and refused only when what it tells apart does not fit.
pub struct Shared<'f> {
    /// Each distinct quantity, in the order the declarations first read it, and the count from which none of
    /// them tells a larger count apart (none: every count matters).
    quantities: Vec<(&'f Quantity, Option<u64>)>,
    reads: Vec<Read>,
}

/// How one declaration is read from the shared quantities: its own, shaped; or a product of two factors' own,
/// each shaped, then the product's shape.
enum Read {
    One((usize, Shape)),
    Product([(usize, Shape); 2], Shape),
}

impl<'f> Shared<'f> {
    pub fn of(features: impl IntoIterator<Item = &'f Feature>) -> Self {
        let mut shared = Shared {
            quantities: vec![],
            reads: vec![],
        };
        for feature in features {
            let read = match &feature.of {
                Quantity::Product(a, b) => {
                    Read::Product([shared.slot(a), shared.slot(b)], feature.shape)
                }
                _ => Read::One(shared.slot(feature)),
            };
            shared.reads.push(read);
        }
        shared
    }

    /// How many declarations it reads.
    pub fn len(&self) -> usize {
        self.reads.len()
    }

    pub fn is_empty(&self) -> bool {
        self.reads.is_empty()
    }

    fn slot(&mut self, feature: &'f Feature) -> (usize, Shape) {
        let enough = feature.shape.enough();
        let known = self.quantities.iter().position(|(q, _)| **q == feature.of);
        let i = match known {
            Some(i) => {
                let most = &mut self.quantities[i].1;
                // a count every reader tells apart only so far is counted as far as the furthest of them
                *most = most.zip(enough).map(|(a, b)| a.max(b));
                i
            }
            None => {
                self.quantities.push((&feature.of, enough));
                self.quantities.len() - 1
            }
        };
        (i, feature.shape)
    }
}

const UNREAD: &str = "a feature reads a relation its read did not declare";
const UNPREPARED: &str = "a feature reads a match its read did not demand";
const NO_INPUT: &str = "a feature reads an engine input that is not known here";
const UNWRITTEN: &str = "a declared relation is not on the graph";
const NO_SUBJECT: &str = "a path from the subject has no subject";
const NO_PICK: &str = "a path from a picked occurrence has none";
const NO_OPEN: &str = "a path from the open sentence on a graph that has no sentence";
const OUTSIDE: &str = "an occurrence is picked among nodes that are not Tokens of the document";

#[derive(Clone, Copy)]
enum Raw {
    Count(u64),
    Real(f64),
    Absent,
}

/// What the walks of one evaluation may follow: each path its own bound, or, inside a sum, the edges left of
/// the one bound the whole sum has.
enum Bound {
    Each,
    Shared(usize),
}

impl<'g> Frame<'g> {
    /// Read the document once. `relations` are the Token relations the features name; the first is the one the
    /// candidates come from, and only its unlinked Tokens are reported. `paths` are the paths they follow;
    /// each may follow `limit` edges for each of its steps. `depth` is how far a match is traced back, and is
    /// given only when a feature reads the matches (reading them unprepared is refused by the graph).
    pub fn read(
        g: &'g Graph,
        relations: &[&str],
        paths: &[&Path],
        width: usize,
        limit: usize,
        depth: Option<usize>,
    ) -> Result<Self, ReadError> {
        let (first, others) = relations.split_first().ok_or(UNREAD)?;
        let path = crate::occurrence::witness::sequence_of(g, first, width, limit)?;
        let sources = path.sources();
        let length = sources.len();
        let mut unresolved = vec![];
        let mut primary = Grouping::default();
        for (i, occurrence) in sources.iter().enumerate() {
            match occurrence.form {
                // an END Token is no candidate's use
                _ if occurrence.boundary => {}
                None => unresolved.push(occurrence.token),
                Some(node) => primary.add(node, occurrence.token, i),
            }
        }
        let tokens: Vec<NodeId> = sources.iter().map(|o| o.token).collect();
        let places = tokens.iter().enumerate().map(|(i, &t)| (t, i)).collect();
        // an unregistered name is a relation nothing has written: reading it as empty would hide a
        // misspelling. With no Tokens there is nothing a name could link, written or not.
        let written = |name: &str| g.types.get(name).is_some() || length == 0;
        let followed = paths.iter().flat_map(|p| p.all_steps());
        if !followed.map(|s| s.relation.as_str()).all(written) {
            return Err(UNWRITTEN.into());
        }
        let runs = depth.map(|d| path.runs(d)).transpose();
        let runs = runs.map_err(ReadError::Graph)?;
        if let Some(row) = &runs {
            for group in primary.groups.values_mut() {
                group.longest = longest(row, group.at.iter().copied());
            }
        }
        let mut read = vec![(first.to_string(), primary)];
        for name in others {
            if !written(name) {
                return Err(UNWRITTEN.into());
            }
            let mut grouping = Grouping::default();
            let path = crate::occurrence::witness::sequence_of(g, name, width, limit)?;
            for (i, occurrence) in path.sources().iter().enumerate() {
                if let (false, Some(node)) = (occurrence.boundary, occurrence.form) {
                    grouping.add(node, occurrence.token, i);
                }
            }
            if let Some(row) = &runs {
                for group in grouping.groups.values_mut() {
                    group.longest = longest(row, group.at.iter().copied());
                }
            }
            read.push((name.to_string(), grouping));
        }
        let mut frame = Frame {
            length,
            unresolved,
            relations: read,
            graph: g,
            tokens,
            places,
            limit,
            fixed: vec![],
            passing: vec![],
            runs,
            followed: Cell::new(0),
        };
        for keep in paths.iter().flat_map(|p| p.keep.iter()) {
            let other = keep.of.as_deref().filter(|_| keep.fixed());
            if let (Some(other), false) = (other, frame.passing.iter().any(|(k, _)| k == keep)) {
                let mut budget = frame.budget(keep.size());
                let passes = frame.passes(keep, other, &Subject::default(), None, &mut budget)?;
                frame.passing.push((keep.clone(), passes));
            }
        }
        for path in paths.iter().filter(|p| p.fixed()) {
            let reached = frame.walk(path, &Subject::default(), None, &mut Bound::Each, None)?;
            frame.fixed.push(((*path).clone(), reached));
        }
        Ok(frame)
    }

    pub fn length(&self) -> usize {
        self.length
    }

    /// How many edges the walks of this frame have followed so far, at its reading and in every evaluation since.
    pub fn followed(&self) -> usize {
        self.followed.get()
    }

    /// The Tokens the first relation links to nothing, in document order.
    pub fn take_unresolved(&mut self) -> Vec<NodeId> {
        std::mem::take(&mut self.unresolved)
    }

    /// The first relation's groups, by node.
    pub fn groups(&self) -> impl Iterator<Item = (NodeId, &Group)> {
        self.relations[0].1.groups.iter().map(|(n, g)| (*n, g))
    }

    fn grouping(&self, relation: &str) -> Result<&Grouping, ReadError> {
        let found = self.relations.iter().find(|(name, _)| name == relation);
        found.map(|(_, g)| g).ok_or(UNREAD.into())
    }

    /// The nodes a path reaches for this subject and, inside a measure, from this picked occurrence. With
    /// `enough`, the walk may stop once that many are reached (fewer is all of them).
    fn reached(
        &self,
        path: &Path,
        subject: &Subject,
        picked: Option<NodeId>,
        bound: &mut Bound,
        enough: Option<usize>,
    ) -> Result<Cow<'_, BTreeSet<NodeId>>, ReadError> {
        match self.fixed.iter().find(|(known, _)| known == path) {
            Some((_, reached)) => Ok(Cow::Borrowed(reached)),
            None => self
                .walk(path, subject, picked, bound, enough)
                .map(Cow::Owned),
        }
    }

    /// The edges one evaluation of so many steps may follow.
    fn budget(&self, steps: usize) -> usize {
        self.limit.saturating_mul(steps)
    }

    /// The nodes the steps reach from `from`, by the graph's one walk; with `enough`, its last step stops once
    /// that many are reached.
    fn reach(
        &self,
        from: BTreeSet<NodeId>,
        steps: &[Step],
        budget: &mut usize,
        enough: Option<usize>,
    ) -> Result<BTreeSet<NodeId>, ReadError> {
        let steps = steps.iter().map(Step::walked);
        let before = *budget;
        let found = match enough {
            Some(enough) => path::reached_enough(self.graph, from, steps, budget, enough),
            None => path::reached(self.graph, from, steps, budget),
        };
        self.followed.set(self.followed.get() + (before - *budget));
        found.map_err(ReadError::Graph)
    }

    fn start(
        &self,
        from: Origin,
        subject: &Subject,
        picked: Option<NodeId>,
    ) -> Result<BTreeSet<NodeId>, ReadError> {
        let node = match from {
            Origin::Subject => Some(subject.node.ok_or(NO_SUBJECT)?),
            Origin::Latest => self.tokens.last().copied(),
            Origin::Picked => Some(picked.ok_or(NO_PICK)?),
            Origin::Open => Some(
                (self.graph.open_sentence())
                    .map_err(ReadError::Graph)?
                    .ok_or(NO_OPEN)?,
            ),
        };
        Ok(node.into_iter().collect())
    }

    /// The nodes whose own steps reach something the test's other path reaches: that path walked forward, then
    /// the test's steps walked back from what it reached. One walk serves every node tested.
    fn passes(
        &self,
        keep: &Keep,
        of: &Path,
        subject: &Subject,
        picked: Option<NodeId>,
        budget: &mut usize,
    ) -> Result<BTreeSet<NodeId>, ReadError> {
        let from = self.start(of.from, subject, picked)?;
        let other = self.reach(from, &of.steps, budget, None)?;
        let back: Vec<Step> = keep.steps.iter().rev().map(Step::reversed).collect();
        self.reach(other, &back, budget, None)
    }

    /// The nodes of `reached` that pass one test. A test with no other path walks its steps from each node in
    /// turn: nothing says where they could lead, so there is no walk back to share.
    fn kept(
        &self,
        reached: BTreeSet<NodeId>,
        keep: &Keep,
        subject: &Subject,
        picked: Option<NodeId>,
        budget: &mut usize,
    ) -> Result<BTreeSet<NodeId>, ReadError> {
        let meets = keep.when == When::Meets;
        let Some(of) = keep.of.as_deref() else {
            let mut kept = BTreeSet::new();
            for node in reached {
                let found = self.reach(BTreeSet::from([node]), &keep.steps, budget, None)?;
                if found.is_empty() != meets {
                    kept.insert(node);
                }
            }
            return Ok(kept);
        };
        let known = self.passing.iter().find(|(known, _)| known == keep);
        let passes = match known {
            Some((_, passes)) => Cow::Borrowed(passes),
            None => Cow::Owned(self.passes(keep, of, subject, picked, budget)?),
        };
        let pass = |node: &NodeId| passes.contains(node) == meets;
        Ok(reached.into_iter().filter(pass).collect())
    }

    /// `enough` stops the walk early only where what it reaches is what is counted: a path with tests keeps a
    /// part of it, and which part is not known until every node is tested.
    fn walk(
        &self,
        path: &Path,
        subject: &Subject,
        picked: Option<NodeId>,
        bound: &mut Bound,
        enough: Option<usize>,
    ) -> Result<BTreeSet<NodeId>, ReadError> {
        let mut own = self.budget(path.size());
        let budget = match bound {
            Bound::Each => &mut own,
            Bound::Shared(left) => left,
        };
        let from = self.start(path.from, subject, picked)?;
        let enough = enough.filter(|_| path.keep.is_empty());
        let mut reached = self.reach(from, &path.steps, budget, enough)?;
        for keep in &path.keep {
            reached = self.kept(reached, keep, subject, picked, budget)?;
        }
        Ok(reached)
    }

    /// The places of the reached nodes, in document order: each must be a Token of the document.
    fn places_of(&self, reached: &BTreeSet<NodeId>) -> Result<Vec<usize>, ReadError> {
        let place = |node| self.places.get(node).copied().ok_or(OUTSIDE.into());
        let mut places = reached
            .iter()
            .map(place)
            .collect::<Result<Vec<_>, ReadError>>()?;
        places.sort_unstable();
        Ok(places)
    }

    fn row(&self) -> Result<&Runs<'g>, ReadError> {
        self.runs.as_ref().ok_or(UNPREPARED.into())
    }

    pub fn value(&self, feature: &Feature, subject: &Subject) -> Result<Outcome, ReadError> {
        self.value_within(feature, subject, &mut Bound::Each)
    }

    /// The value of each declaration of `shared` for one subject, in their order: each as [`Frame::value`]
    /// gives it, with each distinct quantity evaluated once. A quantity has the bound it would have alone and is
    /// walked as far as the furthest of its readers needs, so every value is the one it has alone, and the set is
    /// refused exactly when one of its declarations alone would be.
    pub fn values(
        &self,
        shared: &Shared<'_>,
        subject: &Subject,
    ) -> Result<Vec<Outcome>, ReadError> {
        let raws = (shared.quantities.iter())
            .map(|&(of, enough)| self.raw(of, subject, &mut Bound::Each, enough))
            .collect::<Result<Vec<_>, _>>()?;
        let own = |(i, shape): (usize, Shape)| shaped(shape, raws[i]);
        let read = |read: &Read| match *read {
            Read::One(slot) => own(slot),
            Read::Product([a, b], shape) => match (own(a), own(b)) {
                (Outcome::Value(x), Outcome::Value(y)) => shaped(shape, Raw::Real(x * y)),
                _ => Outcome::Absent,
            },
        };
        Ok(shared.reads.iter().map(read).collect())
    }

    /// The sum of `of` over the nodes `over` reaches. Every walk of it spends one bound: the edges its paths'
    /// steps may follow, the path's and the summed feature's together.
    fn sum(&self, over: &Path, of: &Feature, subject: &Subject) -> Result<Raw, ReadError> {
        let mut bound = Bound::Shared(self.budget(over.size() + of.steps()));
        let reached = self.reached(over, subject, None, &mut bound, None)?;
        let mut total = 0.0;
        for &node in reached.iter() {
            let at = Subject {
                node: Some(node),
                ..Subject::default()
            };
            match self.value_within(of, &at, &mut bound)? {
                Outcome::Value(x) => total += x,
                Outcome::Absent => return Ok(Raw::Absent),
            }
        }
        Ok(Raw::Real(total))
    }

    fn value_within(
        &self,
        feature: &Feature,
        subject: &Subject,
        bound: &mut Bound,
    ) -> Result<Outcome, ReadError> {
        let raw = self.raw(&feature.of, subject, bound, feature.shape.enough())?;
        Ok(shaped(feature.shape, raw))
    }

    /// A quantity before its shape. `enough`: the count from which the reader tells no larger count apart, so a
    /// walk counted by it may stop there (none: count everything).
    fn raw(
        &self,
        of: &Quantity,
        subject: &Subject,
        bound: &mut Bound,
        enough: Option<u64>,
    ) -> Result<Raw, ReadError> {
        let enough = enough.and_then(|n| usize::try_from(n).ok());
        Ok(match of {
            Quantity::Product(a, b) => match (self.value(a, subject)?, self.value(b, subject)?) {
                (Outcome::Value(x), Outcome::Value(y)) => Raw::Real(x * y),
                _ => Raw::Absent,
            },
            Quantity::Sum { over, of } => self.sum(over, of, subject)?,
            Quantity::Unit => Raw::Real(1.0),
            Quantity::Input(input) => Raw::Real(
                match input {
                    EngineInput::Rarity => subject.rarity,
                    EngineInput::Base => subject.base,
                    EngineInput::NativeOdds => subject.native_odds,
                }
                .ok_or(NO_INPUT)?,
            ),
            Quantity::Count(reach) => Raw::Count(self.count(reach, subject, bound, enough)? as u64),
            Quantity::Distinct { relation } => {
                Raw::Count(self.grouping(relation)?.groups.len() as u64)
            }
            Quantity::Measure {
                reach,
                pick,
                measure,
            } => match self.pick(reach, pick, subject, bound)? {
                Some(chosen) => {
                    Raw::Count(self.measure(measure, chosen, subject, bound, enough)? as u64)
                }
                None => Raw::Absent,
            },
        })
    }

    fn uses(&self, relation: &str, subject: &Subject) -> Result<Option<&Group>, ReadError> {
        let node = subject
            .node
            .ok_or("a candidate's feature has no candidate")?;
        Ok(self.grouping(relation)?.groups.get(&node))
    }

    fn count(
        &self,
        reach: &Reach,
        subject: &Subject,
        bound: &mut Bound,
        enough: Option<usize>,
    ) -> Result<usize, ReadError> {
        Ok(match reach {
            Reach::Uses { relation } => self.uses(relation, subject)?.map_or(0, |g| g.at.len()),
            Reach::Linked { relation } => self.grouping(relation)?.linked,
            Reach::Path(path) => self.reached(path, subject, None, bound, enough)?.len(),
        })
    }

    /// The chosen occurrence: its place and, for a longest-match pick, the match that chose it.
    fn pick(
        &self,
        reach: &Reach,
        pick: &Pick,
        subject: &Subject,
        bound: &mut Bound,
    ) -> Result<Option<(usize, Option<Longest>)>, ReadError> {
        let latest = |at: Option<usize>| at.map(|i| (i, None));
        let matched = |l: Option<Longest>| l.map(|l| (l.at, Some(l)));
        Ok(match (reach, pick) {
            (Reach::Uses { relation }, Pick::Latest) => latest(
                self.uses(relation, subject)?
                    .and_then(|g| g.at.last().copied()),
            ),
            (Reach::Uses { relation }, Pick::Longest { .. }) => {
                self.row()?;
                matched(self.uses(relation, subject)?.and_then(|g| g.longest))
            }
            (Reach::Linked { relation }, Pick::Latest) => {
                let groups = self.grouping(relation)?.groups.values();
                latest(groups.filter_map(|g| g.at.last().copied()).max())
            }
            (Reach::Linked { relation }, Pick::Longest { .. }) => {
                self.row()?;
                let groups = self.grouping(relation)?.groups.values();
                let all = groups.filter_map(|g| g.longest);
                matched(crate::cycle::Selection::ranked(all, 1, |l| (l.length, l.at)).pop())
            }
            (Reach::Path(path), pick) => {
                let reached = self.reached(path, subject, None, bound, None)?;
                let places = self.places_of(&reached)?;
                match pick {
                    Pick::Latest => latest(places.last().copied()),
                    Pick::Longest { .. } => matched(longest(self.row()?, places.into_iter())),
                }
            }
        })
    }

    fn measure(
        &self,
        measure: &Measure,
        (at, chosen): (usize, Option<Longest>),
        subject: &Subject,
        bound: &mut Bound,
        enough: Option<usize>,
    ) -> Result<usize, ReadError> {
        // the match that chose the occurrence is the one measured; a latest pick reads its own match
        let matched = || match chosen {
            Some(l) => Ok((l.length, l.crosses_boundary)),
            None => {
                let (_, span) = self.row()?.at(at).ok_or(UNPREPARED)?;
                Ok::<_, ReadError>((span.length, span.crosses_end()))
            }
        };
        Ok(match measure {
            Measure::Steps => self.length - at,
            Measure::Match { .. } => matched()?.0,
            Measure::MatchCrossesBoundary { .. } => usize::from(matched()?.1),
            Measure::Reached { path } => {
                let picked = Some(self.tokens[at]);
                self.reached(path, subject, picked, bound, enough)?.len()
            }
        })
    }
}

fn shaped(shape: Shape, raw: Raw) -> Outcome {
    match raw {
        Raw::Count(n) => shape.of_count(n),
        Raw::Real(x) => shape.of_real(x),
        Raw::Absent => Outcome::Absent,
    }
}

impl Grouping {
    fn add(&mut self, node: NodeId, token: NodeId, at: usize) {
        let group = self.groups.entry(node).or_default();
        group.nodes.push(token);
        group.at.push(at);
        self.linked += 1;
    }
}

/// The longest match among these places of the document, read at each occurrence before any pooling. A tie goes
/// to the later occurrence; places with no match pick nothing.
fn longest(row: &Runs<'_>, at: impl Iterator<Item = usize>) -> Option<Longest> {
    let spans = at.map(|j| {
        let (node, span) = row.at(j).expect("a place of the same occurrence path");
        (span.length, j, span.crosses_end(), node)
    });
    let best = crate::cycle::Selection::ranked(spans, 1, |r| (r.0, r.1)).pop();
    best.filter(|r| r.0 > 0).map(|r| Longest {
        at: r.1,
        length: r.0,
        crosses_boundary: r.2,
        witness: r.3,
    })
}
