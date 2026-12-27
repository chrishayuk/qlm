//! Materialise only the demanded gap. One directed edge per follower,
//! including zero length. Length is a distance, never an evidence weight.
//! The link order, form and boundary fields pin the exact input to the
//! comparison. A changed dependency invalidates the entire projection.
use super::{Error, Graph, Occurrence, Row, Span, StateError};
use qlm_alu::{NodeId as Ref, Value};

pub const MATCH: &str = "occurrence.match";
const ACTIVE: &str = "occurrence.anchor";
const DEPTH: &str = "occurrence.depth";
const FORM: &str = "occurrence.source";
const END: &str = "occurrence.end";
pub const FIELDS: [&str; 5] = [MATCH, ACTIVE, DEPTH, FORM, END];

#[derive(Clone, Copy, Debug)]
pub struct Demand {
    pub width: usize,
    pub input_width: usize,
    pub limit: usize,
    pub depth: usize,
}

// The source edge pins a Form. An unresolved position pins its own
// Token instead, which cannot be a Form. Its distance remains observable.
fn source(o: Occurrence) -> usize {
    o.form.unwrap_or(o.token)
}

fn number(field: Option<&Value>) -> Result<usize, StateError> {
    if let Some(Value::Int(n)) = field {
        if let Ok(i) = usize::try_from(n) {
            return Ok(i);
        }
    }
    Err(StateError::Malformed("occurrence distance"))
}

impl Graph {
    pub(super) fn read_relation(&self, order: Vec<Occurrence>) -> Result<Row, StateError> {
        let mut row = Row {
            order,
            ..Row::default()
        };
        self.fill_relation(&mut row)?;
        Ok(row)
    }

    fn fill_relation(&self, row: &mut Row) -> Result<(), StateError> {
        let Some(anchor) = row.order.last().map(|o| o.token) else {
            return Ok(());
        };
        let [Some(rel), Some(active), Some(depth), Some(form), Some(end)] =
            FIELDS.map(|name| self.types.get(name))
        else {
            return Ok(());
        };
        let root = self.token_nodes()[0];
        if self.attr(root, active) != Some(&Value::Ref(Ref::from_index(anchor))) {
            return Ok(());
        }
        let mut links = self.relation_edges(anchor, rel);
        row.depth = number(self.attr(root, depth))?;
        let boundary = row
            .order
            .iter()
            .rev()
            .position(|o| o.boundary)
            .map(|i| i + 1);
        row.spans.reserve_exact(row.order.len());
        for (i, o) in row.order.iter().enumerate() {
            let invalid = StateError::Malformed("incomplete occurrence relation");
            let e = links.next().ok_or_else(|| invalid.clone())?;
            let mut pins = self.relation_edges(o.token, form);
            let pin = pins.next().ok_or_else(|| invalid.clone())?;
            if pins.next().is_some() || pin.qualifier.is_some() {
                return Err(invalid);
            }
            if e.dst != o.token || e.qualifier != o.boundary.then_some(end) || pin.dst != source(*o)
            {
                row.depth = 0;
                row.spans.clear();
                return Ok(());
            }
            let length = e.weight as usize;
            let forms = pin.weight as usize;
            if pin.weight != forms as f64
                || e.weight != length as f64
                || length.max(forms) > i.min(row.depth)
            {
                return Err(StateError::Malformed("occurrence length"));
            }
            row.spans.push(Span {
                length,
                forms,
                first_end: boundary.filter(|&k| k <= length),
            });
        }
        if links.next().is_some() {
            return Err(StateError::Malformed("duplicate occurrence support"));
        }
        Ok(())
    }

    /// Returns whether a new projection was written. Refuse a short graph
    /// budget before interning any name or retiring the previous projection.
    /// This happens before the temporary distribution region is opened.
    pub fn prepare_runs(&mut self, relation: &str, d: Demand) -> Result<bool, Error> {
        let path = self.occurrences_in(relation, d.width, d.limit, d.input_width)?;
        let row = self.read_relation(path.order).map_err(Error::Graph)?;
        if row.order.is_empty()
            || (row.depth >= d.depth.min(row.order.len()) && row.spans.len() == row.order.len())
        {
            return Ok(false);
        }
        self.write_runs(row, d.depth)?;
        Ok(true)
    }

    /// Explicit recovery only. Report the detected fault on success. A valid,
    /// absent or stale projection needs no repair and is left alone. The
    /// caller must still prepare the requested depth before reading it.
    pub fn repair_runs(&mut self, relation: &str, d: Demand) -> Result<Option<StateError>, Error> {
        let path = self.occurrences_in(relation, d.width, d.limit, d.input_width)?;
        let mut row = Row {
            order: path.order,
            ..Row::default()
        };
        match self.fill_relation(&mut row) {
            Ok(()) => Ok(None),
            Err(fault @ StateError::Malformed(_)) => {
                row.depth = 0;
                row.spans.clear();
                self.write_runs(row, d.depth)?;
                Ok(Some(fault))
            }
            Err(e) => Err(Error::Graph(e)),
        }
    }

    fn write_runs(&mut self, mut row: Row, depth: usize) -> Result<(), Error> {
        let Some(anchor) = row.order.last().map(|o| o.token) else {
            return Err(Error::Graph(StateError::Malformed(
                "missing occurrence anchor",
            )));
        };
        let n = row.order.len();
        let depth = depth.min(n);
        if row.spans.is_empty() {
            row.spans.resize(n, Span::default());
        }
        if depth > row.depth {
            let order = &row.order;
            for (i, span) in row.spans.iter_mut().enumerate() {
                span.extend(row.depth, depth.min(i), |k| {
                    let (a, b) = (order[i - k], order[n - k]);
                    (a.form.is_some() && a.form == b.form, a.boundary, b.boundary)
                });
            }
            row.depth = depth;
        }
        self.store_runs(anchor, row).map_err(Error::Graph)
    }

    fn store_runs(&mut self, anchor: usize, row: Row) -> Result<(), StateError> {
        let n = row.order.len();
        let root = self.token_nodes()[0];
        let old = match self.types.get(ACTIVE).and_then(|t| self.attr(root, t)) {
            None => None,
            Some(Value::Ref(r)) if r.index().is_some() => r.index(),
            _ => return Err(StateError::Malformed("occurrence anchor")),
        };
        let prior = self.types.get(MATCH);
        let pin = self.types.get(FORM);
        let limit = self.scope_budgets()?.max_edges;
        for o in &row.order {
            self.writable(o.token)?;
            let mut used = 1usize;
            for edge in self.out_edges(o.token) {
                if Some(edge.rel) == prior {
                    if Some(o.token) != old {
                        return Err(StateError::Malformed("orphan occurrence support"));
                    }
                } else if Some(edge.rel) != pin {
                    used += 1;
                }
            }
            if o.token == anchor {
                used = used.saturating_add(n);
            }
            if used > limit {
                return Err(StateError::Budget("max_edges"));
            }
        }
        if let Some(last) = old {
            if !row.order.iter().any(|o| o.token == last) {
                return Err(StateError::Malformed("occurrence anchor outside sequence"));
            }
            prior.ok_or(StateError::Malformed("missing occurrence relation"))?;
        }
        let [rel, active, depth, form, end] = self.types.try_names(FIELDS)?;
        if let Some(last) = old {
            self.erase_edges(last, rel)?;
        }
        self.put_attr(root, active, Value::Ref(Ref::from_index(anchor)))?;
        self.put_attr(root, depth, Value::int(row.depth))?;
        // Install all source pins first, including the anchor's. Otherwise
        // a rebuilt relation would move its own pin among the match edges.
        for (&o, s) in row.order.iter().zip(&row.spans) {
            let dst = source(o);
            let (previous, extra) = {
                let mut pins = self.relation_edges(o.token, form);
                (pins.next().copied(), pins.next().is_some())
            };
            let previous = if previous.is_some_and(|p| p.qualifier.is_some()) || extra {
                self.erase_edges(o.token, form)?;
                None
            } else {
                previous
            };
            let weight = s.forms as f64;
            match previous {
                None => self
                    .append_edge(o.token, form, dst, weight, None)
                    .map(drop)?,
                Some(p) if p.dst != dst || p.weight != weight => {
                    self.revise_edge(o.token, form, |e| {
                        e.dst = dst;
                        e.weight = weight;
                    })?
                }
                _ => {}
            }
        }
        for (o, s) in row.order.into_iter().zip(row.spans) {
            self.append_edge(
                anchor,
                rel,
                o.token,
                s.length as f64,
                o.boundary.then_some(end),
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Mode, NodeKind, Predict, Provenance, StateBudgets};
    #[test]
    fn detached_boundaries_preserve_structural_but_not_lexical_continuity() {
        let mut g = Graph::new(&[], vec![], vec![0; 4], 3, true, Predict::Final);
        g.set_state_budgets(StateBudgets {
            max_nodes: 2,
            max_edges: 10,
            max_dense_values: 0,
        });
        let form = g
            .add_node(
                NodeKind::Form,
                Provenance {
                    mode: Mode::Observed,
                    by: None,
                    op: String::new(),
                },
            )
            .unwrap();
        let link = g.types.id("form");
        let next = g.types.id(crate::sequence::PRECEDES);
        for w in [1, 3, 1, 1, 3, 1] {
            let prev = g.token_nodes().last().copied();
            g.add(w);
            let token = *g.token_nodes().last().unwrap();
            if let Some(p) = prev {
                g.add_edge(p, next, token, 1.).unwrap();
            }
            if w != 3 {
                g.add_edge(token, link, form, 1.).unwrap();
            }
        }
        let d = Demand {
            width: 4,
            input_width: 4,
            limit: 6,
            depth: 3,
        };
        let mut tight = g.clone();
        while tight.types.len() < u16::MAX as usize {
            tight
                .types
                .try_id(&format!("reserved-{}", tight.types.len()))
                .unwrap();
        }
        let before = tight.clone();
        assert_eq!(
            tight.prepare_runs("form", d),
            Err(Error::Graph(StateError::Budget("type names")))
        );
        assert_eq!(tight.first_difference(&before, &|_| false), None);
        assert_eq!(tight.mutation_revision(), before.mutation_revision());
        assert!(g.prepare_runs("form", d).unwrap());
        let read = g.occurrences("form", 4, 6).unwrap().runs(3).unwrap();
        assert!(read.stored());
        let span = read.at(3).unwrap().1;
        assert_eq!((span.length, span.forms, span.within_sentence()), (3, 1, 1));
        let short = g.occurrences("form", 4, 6).unwrap().runs(1).unwrap();
        assert!(!short.at(3).unwrap().1.crosses_end());
        assert!(short.stored());
        assert!(!g.prepare_runs("form", d).unwrap());
    }

    #[test]
    fn a_long_prefix_has_one_gap_and_each_follower_once_even_after_an_edit() {
        let mut g = Graph::new(&[], vec![], vec![0; 4], 3, true, Predict::Final);
        let mut limits = StateBudgets {
            max_nodes: 2,
            max_edges: 1026,
            max_dense_values: 0,
        };
        g.set_state_budgets(limits);
        let form = g
            .add_node(
                NodeKind::Form,
                Provenance {
                    mode: Mode::Observed,
                    by: None,
                    op: "fixture".into(),
                },
            )
            .unwrap();
        let link = g.types.id("form");
        let follows = g.types.id(crate::sequence::PRECEDES);
        let demand = Demand {
            width: 4,
            input_width: 4,
            limit: 1024,
            depth: 8,
        };
        for i in 0..1024 {
            let previous = g.token_nodes().last().copied();
            g.add(1);
            let newest = *g.token_nodes().last().unwrap();
            if let Some(before) = previous {
                g.add_edge(before, follows, newest, 1.).unwrap();
            }
            g.add_edge(newest, link, form, 1.).unwrap();
            if !(i + 1usize).is_power_of_two() {
                continue;
            }
            if i == 1023 {
                let mut tight = g.clone();
                limits.max_edges = 1025;
                tight.set_state_budgets(limits);
                let before = tight.clone();
                assert_eq!(
                    tight.prepare_runs("form", demand),
                    Err(Error::Graph(StateError::Budget("max_edges")))
                );
                assert_eq!(tight.first_difference(&before, &|_| false), None);
                assert_eq!(tight.mutation_revision(), before.mutation_revision());
            }
            assert!(g.prepare_runs("form", demand).unwrap());
            let rel = g.types.get(MATCH).unwrap();
            let edges: usize = g
                .token_nodes()
                .iter()
                .map(|&n| g.relation_edges(n, rel).count())
                .sum();
            assert_eq!(edges, i + 1);
            let runs = g.occurrences("form", 4, 1024).unwrap().runs(8).unwrap();
            assert!(runs.stored());
            assert_eq!(runs.anchor(), Some(newest));
            assert_eq!(runs.at(0).unwrap().1.length, 0);
            assert_eq!(runs.at(i).unwrap().1.length, i.min(8));
            for (place, e) in g.relation_edges(newest, rel).enumerate() {
                assert_eq!(runs.at(place).unwrap().0, e.dst);
                assert_eq!(e.weight, place.min(8) as f64);
            }
        }
        let last = g.token_nodes()[1023];
        let rel = g.types.get(FORM).unwrap();
        let denied = StateError::Malformed("derived occurrence field");
        let matched = g.types.get(MATCH).unwrap();
        let active = g.types.get(ACTIVE).unwrap();
        let depth = g.types.get(DEPTH).unwrap();
        let before = g.clone();
        let rev = g.mutation_revision();
        for t in [rel, matched] {
            assert_eq!(g.set_edge(last, t, last, 0.), Err(denied.clone()));
            assert_eq!(g.remove_edges(last, t), Err(denied.clone()));
            assert_eq!(
                g.add_qualified_edge(last, t, last, 1., Some(link)),
                Err(denied.clone())
            );
            assert_eq!(g.relabel_edge(last, link, t), Err(denied.clone()));
            assert_eq!(g.relabel_edge(last, t, link), Err(denied.clone()));
        }
        for t in [depth, active] {
            assert_eq!(
                g.set_attr(g.token_nodes()[0], t, Value::int(0)),
                Err(denied.clone())
            );
        }
        assert!(!g.prepare_runs("form", demand).unwrap());
        assert_eq!(g.first_difference(&before, &|_| false), None);
        assert_eq!(g.mutation_revision(), rev);
        // Inject corruption inside this crate to check the read guard too.
        let mut incomplete = g.clone();
        incomplete.erase_edges(last, rel).unwrap();

        let mut malformed = g.clone();
        malformed
            .revise_edge(last, rel, |e| e.weight = 0.25)
            .unwrap();
        let mut duplicate = g.clone();
        duplicate
            .append_edge(g.token_nodes()[0], rel, form, 0., Some(link))
            .unwrap();
        let mut missing = g.clone();
        missing.erase_edges(last, matched).unwrap();
        let mut ambiguous = missing.clone();
        ambiguous.add_edge(last, link, form, 1.).unwrap();
        let revision = ambiguous.mutation_revision();
        assert_eq!(
            ambiguous.repair_runs("form", demand),
            Err(Error::Malformed(last))
        );
        assert_eq!(
            ambiguous.repair_runs(
                "form",
                Demand {
                    limit: 1023,
                    ..demand
                }
            ),
            Err(Error::Limit)
        );
        assert_eq!(ambiguous.mutation_revision(), revision);
        let mut fractional = missing.clone();
        for e in g.relation_edges(last, matched) {
            let weight = if e.dst == last { 0.5 } else { e.weight };
            fractional
                .append_edge(last, matched, e.dst, weight, e.qualifier)
                .unwrap();
        }
        for mut broken in [incomplete, malformed, duplicate, fractional, missing] {
            let read = |g: &Graph| {
                g.occurrences("form", 4, 1024)
                    .unwrap()
                    .runs(8)
                    .map(|r| r.row.spans)
            };
            let fault = read(&broken).unwrap_err();
            assert!(matches!(fault, StateError::Malformed(_)));
            let untouched = broken.clone();
            assert_eq!(
                broken.prepare_runs("form", demand),
                Err(Error::Graph(fault.clone()))
            );
            assert_eq!(broken.first_difference(&untouched, &|_| false), None);
            assert_eq!(broken.mutation_revision(), untouched.mutation_revision());
            assert_eq!(read(&broken), Err(fault.clone()));
            let mut tight = broken.clone();
            tight.set_state_budgets(limits);
            let before = tight.clone();
            let rev = tight.mutation_revision();
            assert_eq!(
                tight.repair_runs("form", demand),
                Err(Error::Graph(StateError::Budget("max_edges")))
            );
            assert_eq!(tight.mutation_revision(), rev);
            assert_eq!(tight.first_difference(&before, &|_| false), None);
            assert_eq!(broken.repair_runs("form", demand), Ok(Some(fault)));
            let repaired = broken.mutation_revision();
            assert_eq!(broken.repair_runs("form", demand), Ok(None));
            assert_eq!(broken.mutation_revision(), repaired);
            assert_eq!(read(&broken), read(&g));
            assert!(!broken.prepare_runs("form", demand).unwrap());
        }
        g.remove_edges(last, link).unwrap();
        let revision = g.mutation_revision();
        assert_eq!(g.repair_runs("form", demand), Ok(None));
        assert!(matches!(
            g.occurrences("form", 4, 1024).unwrap().runs(8),
            Err(StateError::OccurrenceNotPrepared)
        ));
        assert_eq!(g.mutation_revision(), revision);
        assert!(g.prepare_runs("form", demand).unwrap());
        let edited = g.occurrences("form", 4, 1024).unwrap().runs(8).unwrap();
        assert_eq!(edited.witness(last).unwrap().length, 0);
        assert_eq!(edited.sources()[1023].form, None);
        g.add_edge(last, link, form, 1.).unwrap();
        assert!(g.prepare_runs("form", demand).unwrap());
        let restored = g.occurrences("form", 4, 1024).unwrap().runs(8).unwrap();
        assert_eq!(restored.witness(last).unwrap().length, 8);
    }
}
