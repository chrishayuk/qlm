//! What a read leaves on the document's graph before any distribution is computed: the rows and occurrence links its
//! operators need, and the names of the rows a distribution is computed in. A read does this and then computes. A
//! replay does this alone ([`make_ready`]), because a distribution is computed in a region that is discarded.

use super::{chain, declare, unit, DistributionStep, PlacedStep, BASE};
use crate::state::{Graph, StateError};

type Rows = [(String, Vec<f64>)];

/// The widest and the summed width of a chain's distributions, its input included.
pub(super) struct Widths {
    pub widest: usize,
    pub total: usize,
    out: usize,
}

/// Gets the graph ready for `unit`, a chain over a distribution of `width`: writes what its operators need from the
/// position's `rows`, and declares the types of its distributions, of `rows` and of the rows named in `kept`.
pub(super) fn ready(
    g: &mut Graph,
    order: &[PlacedStep],
    chain: &[DistributionStep<'_>],
    rows: &Rows,
    kept: &[(&str, usize)],
    width: usize,
) -> Result<Widths, String> {
    let e = |e: StateError| format!("{e:?}");
    super::prepare(
        g,
        chain,
        rows,
        chain.iter().filter_map(|s| s.op.occurrences()),
    )?;
    // each step's input type has the width of what reaches it, its output type the width its operator gives
    let mut all = Widths {
        widest: width,
        total: width,
        out: width,
    };
    for s in chain {
        g.declare_dense_log(s.from, all.out).map_err(e)?;
        all.out = s.op.out_width(all.out);
        g.declare_dense_log(s.to, all.out).map_err(e)?;
        all.widest = all.widest.max(all.out);
        all.total += all.out;
    }
    let rows = rows.iter().map(|(name, row)| (name.as_str(), row.len()));
    for (name, width) in rows.chain(kept.iter().copied()) {
        declare(g, order, name, width)?;
    }
    Ok(all)
}

/// The distributions of a position as a replay knows them: by width, without their values.
pub(crate) struct Position<'a> {
    /// The block's rows of the position (none when no step reads rows).
    pub rows: &'a Rows,
    width: usize,
    kept: Vec<(&'a str, usize)>,
}

impl<'a> Position<'a> {
    /// The position before any step ran: the base distribution has `width`.
    pub fn new(order: &'a [PlacedStep], rows: &'a Rows, width: usize) -> Self {
        let mut p = Position {
            rows,
            width,
            kept: Vec::new(),
        };
        p.keep(order, BASE);
        p
    }

    /// The position after a stack that was computed: its distribution has `width`, and it kept `kept`.
    pub fn computed(rows: &'a Rows, width: usize, kept: &'a super::Kept) -> Self {
        Position {
            rows,
            width,
            kept: kept
                .iter()
                .map(|(name, row)| (name.as_str(), row.len()))
                .collect(),
        }
    }

    fn keep(&mut self, order: &'a [PlacedStep], made: &str) {
        for (_, name) in order.iter().flat_map(|s| &s.reads).filter(|r| r.0 == made) {
            if !self.kept.iter().any(|k| k.0 == name) {
                self.kept.push((name, self.width));
            }
        }
    }
}

/// Gets the graph ready for `order[range]`, unit by unit, as [`super::run_recorded`] does before it computes each.
pub(crate) fn make_ready<'a>(
    g: &mut Graph,
    order: &'a [PlacedStep],
    range: std::ops::Range<usize>,
    at: &mut Position<'a>,
) -> Result<(), String> {
    let mut i = range.start;
    while i < range.end {
        let j = unit(order, i, range.end);
        let steps = &order[i..j];
        let (rows, kept): (&Rows, Vec<_>) = match steps[0].rows {
            false => (&[], Vec::new()),
            true => {
                let read = |name: &str| steps.iter().any(|s| s.reads.iter().any(|r| r.1 == name));
                let kept = at.kept.iter().copied().filter(|k| read(k.0));
                (at.rows, kept.collect())
            }
        };
        at.width = ready(g, order, &chain(steps), rows, &kept, at.width)?.out;
        at.keep(order, &steps[j - i - 1].to);
        i = j;
    }
    Ok(())
}
