//! The one evaluator of declared features: the document's occurrences as the named relations give them, read once
//! for a position, and every feature evaluated against that reading.
use super::{EngineInput, Feature, Measure, Outcome, Pick, Quantity, Reach};
use crate::occurrence::ReadError;
use qlm_wgraph::occurrence::Runs;
use qlm_wgraph::{basics::NodeId, Graph};
use std::collections::BTreeMap;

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
    /// How many boundaries precede each place, and (last) the pending position.
    boundaries: Vec<usize>,
    /// Where the open segment begins.
    begins: usize,
    /// The Tokens the first relation links to nothing.
    unresolved: Vec<NodeId>,
    relations: Vec<(String, Grouping)>,
    runs: Option<Runs<'g>>,
}

const UNREAD: &str = "a feature reads a relation its read did not declare";
const UNPREPARED: &str = "a feature reads a match its read did not demand";
const NO_INPUT: &str = "a feature reads an engine input that is not known here";

enum Raw {
    Count(u64),
    Real(f64),
    Absent,
}

impl<'g> Frame<'g> {
    /// Read the document once. `relations` are the Token relations the features name; the first is the one the
    /// candidates come from, and only its unlinked Tokens are reported. `depth` is how far a match is traced back,
    /// and is given only when a feature reads the matches (reading them unprepared is refused by the graph).
    pub fn read(
        g: &'g Graph,
        relations: &[&str],
        width: usize,
        limit: usize,
        depth: Option<usize>,
    ) -> Result<Self, ReadError> {
        let (first, others) = relations.split_first().ok_or(UNREAD)?;
        let path = crate::occurrence::witness::sequence_of(g, first, width, limit)?;
        let sources = path.sources();
        let length = sources.len();
        let mut boundaries = Vec::with_capacity(length + 1);
        let (mut seen, mut begins) = (0, 0);
        let mut unresolved = vec![];
        let mut primary = Grouping::default();
        for (i, occurrence) in sources.iter().enumerate() {
            boundaries.push(seen);
            match occurrence.form {
                _ if occurrence.boundary => {
                    seen += 1;
                    begins = i + 1;
                }
                None => unresolved.push(occurrence.token),
                Some(node) => primary.add(node, occurrence.token, i),
            }
        }
        boundaries.push(seen);
        let runs = depth.map(|d| path.runs(d)).transpose();
        let runs = runs.map_err(ReadError::Graph)?;
        if let Some(row) = &runs {
            for group in primary.groups.values_mut() {
                group.longest = longest(row, group.at.iter().copied());
            }
        }
        let mut read = vec![(first.to_string(), primary)];
        for name in others {
            // an unregistered name is a relation nothing has written: reading it as empty would hide a misspelling
            if g.types.get(name).is_none() {
                return Err("a declared relation is not on the graph".into());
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
        Ok(Frame {
            length,
            boundaries,
            begins,
            unresolved,
            relations: read,
            runs,
        })
    }

    pub fn length(&self) -> usize {
        self.length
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

    fn row(&self) -> Result<&Runs<'g>, ReadError> {
        self.runs.as_ref().ok_or(UNPREPARED.into())
    }

    pub fn value(&self, feature: &Feature, subject: &Subject) -> Result<Outcome, ReadError> {
        let raw = match &feature.of {
            Quantity::Product(a, b) => match (self.value(a, subject)?, self.value(b, subject)?) {
                (Outcome::Value(x), Outcome::Value(y)) => Raw::Real(x * y),
                _ => Raw::Absent,
            },
            Quantity::Unit => Raw::Real(1.0),
            Quantity::Input(input) => Raw::Real(
                match input {
                    EngineInput::Rarity => subject.rarity,
                    EngineInput::Base => subject.base,
                    EngineInput::NativeOdds => subject.native_odds,
                }
                .ok_or(NO_INPUT)?,
            ),
            Quantity::Count(reach) => Raw::Count(self.count(reach, subject)? as u64),
            Quantity::Distinct { relation } => {
                Raw::Count(self.grouping(relation)?.groups.len() as u64)
            }
            Quantity::Measure {
                reach,
                pick,
                measure,
            } => match self.pick(reach, pick, subject)? {
                Some(chosen) => Raw::Count(self.measure(measure, chosen)? as u64),
                None => Raw::Absent,
            },
        };
        Ok(match raw {
            Raw::Count(n) => Outcome::Value(feature.shape.of_count(n)),
            Raw::Real(x) => Outcome::Value(feature.shape.of_real(x)),
            Raw::Absent => Outcome::Absent,
        })
    }

    fn uses(&self, relation: &str, subject: &Subject) -> Result<Option<&Group>, ReadError> {
        let node = subject
            .node
            .ok_or("a candidate's feature has no candidate")?;
        Ok(self.grouping(relation)?.groups.get(&node))
    }

    fn count(&self, reach: &Reach, subject: &Subject) -> Result<usize, ReadError> {
        Ok(match reach {
            Reach::Uses { relation } => self.uses(relation, subject)?.map_or(0, |g| g.at.len()),
            Reach::Linked { relation } => self.grouping(relation)?.linked,
            Reach::Segment => self.length - self.begins,
        })
    }

    /// The chosen occurrence: its place and, for a longest-match pick, the match that chose it.
    fn pick(
        &self,
        reach: &Reach,
        pick: &Pick,
        subject: &Subject,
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
            (Reach::Segment, Pick::Latest) => {
                latest((self.length > self.begins).then(|| self.length - 1))
            }
            (Reach::Segment, Pick::Longest { .. }) => {
                matched(longest(self.row()?, self.begins..self.length))
            }
        })
    }

    fn measure(
        &self,
        measure: &Measure,
        (at, chosen): (usize, Option<Longest>),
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
            Measure::Boundaries => self.boundaries[self.length] - self.boundaries[at],
            Measure::Match { .. } => matched()?.0,
            Measure::MatchCrossesBoundary { .. } => usize::from(matched()?.1),
        })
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
