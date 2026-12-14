//! **Readout terms over named rows** (engine requirement 32, part 1). The readout's input as a model-defined
//! list of rows besides the block state: each term is a row (one or more named parts, concatenated in order)
//! times its own weight block, added to the logits after the base readout:
//!
//! ```text
//! z = [x, 1] W  +  row_1 W_1  +  row_2 W_2  + ...        (each product summed in full, then added, in list order)
//! ```
//!
//! A part says where its values come from:
//! - [`RowPart::Lookup`]: the row of a model table for the token `offset` positions back in the story (1 = the
//!   last token), read from the story's Token nodes; a position before the story's first token reads the table's
//!   row for the model's `before` token.
//! - [`RowPart::DecayedMean`] (part 2): for each decay λ of a fixed list, the mean of a table's rows over every
//!   story token at least `min_offset` positions back, weighted `λ^(offset − min_offset)` and divided by the
//!   weights' sum; then an empty flag (1 when no token is that far back, every mean then 0). No addressing and
//!   no content dependence: a fixed recency profile. Kept as running sums ([`DecayState`]), derived state
//!   advanced one token at a time and rebuilt from the story's tokens whenever they are not an extension of
//!   what it has seen.
//!
//! Tables, weights, offsets, decays and `before` are model data; the engine only addresses, sums and multiplies.
//!
//! Applied in story execution only ([`crate::story::StorySession`] on its token graph), as the story read is;
//! a model with readout rows is not a single-read model, so interventions and explanations refuse it.

/// A model table that terms read rows of: `rows x width`, row-major.
#[derive(Clone, Debug, PartialEq)]
pub struct RowTable {
    pub name: String,
    pub rows: usize,
    pub width: usize,
    pub data: Vec<f64>,
}

/// Where one part of a term's row comes from.
#[derive(Clone, Debug, PartialEq)]
pub enum RowPart {
    /// The row of table `table` (an index into [`ReadoutRows::tables`]) for the token `offset >= 1` positions
    /// back in the story.
    Lookup { table: usize, offset: usize },
    /// For each decay λ in `decays` (each in [0, 1)), the mean of table `table`'s rows over the story's tokens at
    /// offset `>= min_offset >= 1`, the token at offset o weighted `λ^(o − min_offset)`, divided by the weights'
    /// sum; the means concatenated in list order, then an empty flag (1 when there is no such token, every
    /// mean then 0). Width: `decays.len() x` the table's width, + 1.
    DecayedMean {
        table: usize,
        min_offset: usize,
        decays: Vec<f64>,
    },
}

/// The running sums of one decayed-mean part.
#[derive(Clone, Debug, PartialEq)]
struct Sums {
    /// Per decay, the decayed sum of the table's rows (`decays x width`).
    num: Vec<f64>,
    /// Per decay, the decayed sum of the weights.
    den: Vec<f64>,
    /// How many of the story's first tokens are summed.
    count: usize,
}

/// The running sums of a model's decayed-mean parts over one story ([`ReadoutRows::decay_state`]): derived
/// state, never authoritative. [`ReadoutRows::advance`] brings it up to a story's tokens; a caller whose tokens
/// are not an extension of those it has seen starts a new one.
#[derive(Clone, Debug, PartialEq)]
pub struct DecayState {
    /// One per decayed-mean part, in term then part order.
    sums: Vec<Sums>,
    /// How many story tokens it has seen.
    seen: usize,
}

impl DecayState {
    /// How many story tokens it has seen.
    pub fn seen(&self) -> usize {
        self.seen
    }
}

/// The decayed means of `table`'s rows over `story` (oldest first) at the next position, by the direct sum (not
/// the recursion): the reference [`RowPart::DecayedMean`] is tested against.
pub fn decayed_means_direct(
    table: &RowTable,
    min_offset: usize,
    decays: &[f64],
    story: &[usize],
) -> Vec<f64> {
    let w = table.width;
    let count = (story.len() + 1).saturating_sub(min_offset);
    let mut out = vec![0.0; decays.len() * w + 1];
    if count == 0 {
        out[decays.len() * w] = 1.0;
        return out;
    }
    for (i, &lam) in decays.iter().enumerate() {
        let (mut num, mut den) = (vec![0.0; w], 0.0);
        for (j, &tok) in story[..count].iter().enumerate() {
            let wt = lam.powi((count - 1 - j) as i32);
            let row = &table.data[tok * w..(tok + 1) * w];
            num.iter_mut().zip(row).for_each(|(a, &b)| *a += wt * b);
            den += wt;
        }
        for (o, a) in out[i * w..(i + 1) * w].iter_mut().zip(&num) {
            *o = a / den;
        }
    }
    out
}

/// One term: its parts' rows concatenated in order, times `w` (`width x v1`, row-major).
#[derive(Clone, Debug, PartialEq)]
pub struct RowTerm {
    pub parts: Vec<RowPart>,
    pub w: Vec<f64>,
}

/// The terms a model adds to its readout, and the tables they read.
#[derive(Clone, Debug, PartialEq)]
pub struct ReadoutRows {
    /// The token a position before the story's first token reads.
    pub before: usize,
    pub tables: Vec<RowTable>,
    pub terms: Vec<RowTerm>,
    v1: usize,
    /// The furthest offset any part reads.
    reach: usize,
}

/// A part's width over table `t`.
fn part_width(p: &RowPart, t: &RowTable) -> usize {
    match p {
        RowPart::Lookup { .. } => t.width,
        RowPart::DecayedMean { decays, .. } => decays.len() * t.width + 1,
    }
}

fn name_ok(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
}

impl ReadoutRows {
    /// The terms over `v1` outcomes. Refused: a table of the wrong size, an unnamed or repeated table (names are
    /// `[a-z0-9_]+`), a part reading a table that is not there or at offset 0, `before` outside a table, a term
    /// with no parts or a weight block that is not `width x v1`, or any value that is not finite.
    pub fn new(
        before: usize,
        tables: Vec<RowTable>,
        terms: Vec<RowTerm>,
        v1: usize,
    ) -> Result<Self, String> {
        for (i, t) in tables.iter().enumerate() {
            if !name_ok(&t.name) || tables[..i].iter().any(|u| u.name == t.name) {
                return Err(format!(
                    "table {i}: the name {:?} is not [a-z0-9_]+ or is repeated",
                    t.name
                ));
            }
            if t.width == 0 || t.data.len() != t.rows * t.width {
                return Err(format!(
                    "table {}: {} values for {} x {}",
                    t.name,
                    t.data.len(),
                    t.rows,
                    t.width
                ));
            }
            if before >= t.rows {
                return Err(format!(
                    "table {}: {} rows, no row for before ({before})",
                    t.name, t.rows
                ));
            }
            if t.data.iter().any(|x| !x.is_finite()) {
                return Err(format!("table {}: a value that is not finite", t.name));
            }
        }
        let mut reach = 0;
        for (i, term) in terms.iter().enumerate() {
            if term.parts.is_empty() {
                return Err(format!("term {i}: no parts"));
            }
            let mut width = 0;
            for p in &term.parts {
                let table = match p {
                    RowPart::Lookup { table, .. } | RowPart::DecayedMean { table, .. } => *table,
                };
                let t = tables
                    .get(table)
                    .ok_or(format!("term {i}: table {table} is not there"))?;
                match p {
                    RowPart::Lookup { offset, .. } => {
                        if *offset == 0 {
                            return Err(format!("term {i}: offset 0 (1 is the last token)"));
                        }
                        reach = reach.max(*offset);
                    }
                    RowPart::DecayedMean {
                        min_offset, decays, ..
                    } => {
                        if *min_offset == 0 {
                            return Err(format!(
                                "term {i}: minimum offset 0 (1 is the last token)"
                            ));
                        }
                        if decays.is_empty() || decays.iter().any(|&l| !(0.0..1.0).contains(&l)) {
                            return Err(format!(
                                "term {i}: decays {decays:?}: at least one, each in [0, 1)"
                            ));
                        }
                    }
                }
                width += part_width(p, t);
            }
            if term.w.len() != width * v1 {
                return Err(format!(
                    "term {i}: {} weights for {width} x {v1}",
                    term.w.len()
                ));
            }
            if term.w.iter().any(|x| !x.is_finite()) {
                return Err(format!("term {i}: a weight that is not finite"));
            }
        }
        Ok(ReadoutRows {
            before,
            tables,
            terms,
            v1,
            reach,
        })
    }

    pub fn v1(&self) -> usize {
        self.v1
    }

    /// The furthest offset back any lookup part reads: how many of the story's last tokens
    /// [`ReadoutRows::add_to`] needs (decayed-mean parts read the whole story, through a [`DecayState`]).
    pub fn reach(&self) -> usize {
        self.reach
    }

    /// The decayed-mean parts, in term then part order.
    fn decayed(&self) -> impl Iterator<Item = (&RowTable, usize, &[f64])> {
        (self.terms.iter().flat_map(|t| t.parts.iter())).filter_map(|p| match p {
            RowPart::DecayedMean {
                table,
                min_offset,
                decays,
            } => Some((&self.tables[*table], *min_offset, decays.as_slice())),
            RowPart::Lookup { .. } => None,
        })
    }

    /// Whether any part is a decayed mean (so [`ReadoutRows::add_to`] needs an advanced [`DecayState`]).
    pub fn has_decay(&self) -> bool {
        self.decayed().next().is_some()
    }

    /// The sums of an empty story.
    pub fn decay_state(&self) -> DecayState {
        let sums = (self.decayed())
            .map(|(t, _, decays)| Sums {
                num: vec![0.0; decays.len() * t.width],
                den: vec![0.0; decays.len()],
                count: 0,
            })
            .collect();
        DecayState { sums, seen: 0 }
    }

    /// Brings `st` up to `story` (every token so far, oldest first; an extension of the tokens `st` has seen):
    /// each part sums the tokens at offset `>= min_offset` from the next position, one token at a time,
    /// `num <- row + λ num` and `den <- 1 + λ den` (sequential in the token's position).
    pub fn advance(&self, st: &mut DecayState, story: &[usize]) {
        assert!(
            story.len() >= st.seen,
            "a story shorter than the tokens seen"
        );
        assert_eq!(
            st.sums.len(),
            self.decayed().count(),
            "another model's sums"
        );
        for ((t, min_offset, decays), s) in self.decayed().zip(&mut st.sums) {
            let w = t.width;
            let count = (story.len() + 1).saturating_sub(min_offset);
            for &tok in &story[s.count.min(count)..count] {
                assert!(tok < t.rows, "token {tok} outside table {}", t.name);
                let row = &t.data[tok * w..(tok + 1) * w];
                for (i, &lam) in decays.iter().enumerate() {
                    for (a, &b) in s.num[i * w..(i + 1) * w].iter_mut().zip(row) {
                        *a = b + lam * *a;
                    }
                    s.den[i] = 1.0 + lam * s.den[i];
                }
            }
            s.count = s.count.max(count);
        }
        st.seen = story.len();
    }

    /// A term's row: its parts' rows in order, `recent` the story's last tokens, most recent first; `decay`
    /// the decayed-mean sums, `k` the index of the term's first decayed-mean part among them.
    fn row(&self, term: &RowTerm, recent: &[usize], decay: &DecayState, k: &mut usize) -> Vec<f64> {
        let mut row = Vec::new();
        for p in &term.parts {
            match p {
                RowPart::Lookup { table, offset } => {
                    let t = &self.tables[*table];
                    let tok = recent.get(offset - 1).copied().unwrap_or(self.before);
                    assert!(
                        tok < t.rows,
                        "token {tok} outside table {} ({} rows)",
                        t.name,
                        t.rows
                    );
                    row.extend_from_slice(&t.data[tok * t.width..(tok + 1) * t.width]);
                }
                RowPart::DecayedMean { decays, table, .. } => {
                    let (s, w) = (&decay.sums[*k], self.tables[*table].width);
                    *k += 1;
                    if s.count == 0 {
                        row.extend(std::iter::repeat_n(0.0, decays.len() * w));
                        row.push(1.0);
                    } else {
                        for i in 0..decays.len() {
                            row.extend(s.num[i * w..(i + 1) * w].iter().map(|a| a / s.den[i]));
                        }
                        row.push(0.0);
                    }
                }
            }
        }
        row
    }

    /// Every term's row at the next position, in list order (for inspection and parity).
    pub fn rows(&self, recent: &[usize], decay: &DecayState) -> Vec<Vec<f64>> {
        let mut k = 0;
        (self.terms.iter())
            .map(|t| self.row(t, recent, decay, &mut k))
            .collect()
    }

    /// Adds every term to the logits `z` (`v1`), in list order: each term's product `row W` summed in full over
    /// the row (in row order), then added. `recent`: the story's last tokens, most recent first (at least
    /// [`ReadoutRows::reach`] of them, or every token of a shorter story); `decay`: the decayed-mean sums,
    /// advanced to the story ([`ReadoutRows::advance`]).
    pub fn add_to(&self, z: &mut [f64], recent: &[usize], decay: &DecayState) {
        assert_eq!(z.len(), self.v1, "logits over v1 outcomes");
        assert_eq!(
            decay.sums.len(),
            self.decayed().count(),
            "another model's sums"
        );
        let mut acc = vec![0.0; self.v1];
        let mut k = 0;
        for term in &self.terms {
            let row = self.row(term, recent, decay, &mut k);
            acc.iter_mut().for_each(|a| *a = 0.0);
            for (j, &a) in row.iter().enumerate() {
                let w = &term.w[j * self.v1..(j + 1) * self.v1];
                acc.iter_mut().zip(w).for_each(|(s, &b)| *s += a * b);
            }
            z.iter_mut().zip(&acc).for_each(|(s, &a)| *s += a);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(name: &str, rows: usize, width: usize) -> RowTable {
        let data = (0..rows * width).map(|i| (i as f64 * 0.37).sin()).collect();
        RowTable {
            name: name.into(),
            rows,
            width,
            data,
        }
    }

    #[test]
    fn a_term_adds_its_rows_product_and_reads_before_at_the_story_start() {
        let v1 = 3;
        let t = table("ew", 4, 2);
        let w: Vec<f64> = (0..4 * v1).map(|i| i as f64 - 5.0).collect();
        let parts = vec![
            RowPart::Lookup {
                table: 0,
                offset: 1,
            },
            RowPart::Lookup {
                table: 0,
                offset: 2,
            },
        ];
        let rr = ReadoutRows::new(
            3,
            vec![t.clone()],
            vec![RowTerm {
                parts,
                w: w.clone(),
            }],
            v1,
        )
        .unwrap();
        assert_eq!(rr.reach(), 2);
        // one token so far: offset 1 is token 1, offset 2 is before (3)
        let mut z = vec![1.0, 2.0, 3.0];
        rr.add_to(&mut z, &[1], &rr.decay_state());
        let row: Vec<f64> = [&t.data[2..4], &t.data[6..8]].concat();
        for k in 0..v1 {
            let p: f64 = (0..4).fold(0.0, |s, j| s + row[j] * w[j * v1 + k]);
            assert_eq!(z[k], (k + 1) as f64 + p);
        }
    }

    #[test]
    fn malformed_terms_are_refused() {
        let v1 = 3;
        let ok = || RowTerm {
            parts: vec![RowPart::Lookup {
                table: 0,
                offset: 1,
            }],
            w: vec![0.0; 2 * v1],
        };
        assert!(ReadoutRows::new(0, vec![table("ew", 4, 2)], vec![ok()], v1).is_ok());
        assert!(ReadoutRows::new(4, vec![table("ew", 4, 2)], vec![ok()], v1).is_err());
        assert!(ReadoutRows::new(0, vec![table("E W", 4, 2)], vec![ok()], v1).is_err());
        assert!(
            ReadoutRows::new(0, vec![table("a", 4, 2), table("a", 4, 2)], vec![ok()], v1).is_err()
        );
        assert!(ReadoutRows::new(0, vec![], vec![ok()], v1).is_err());
        let mut t = ok();
        t.parts[0] = RowPart::Lookup {
            table: 0,
            offset: 0,
        };
        assert!(ReadoutRows::new(0, vec![table("ew", 4, 2)], vec![t], v1).is_err());
        let mut t = ok();
        t.w.pop();
        assert!(ReadoutRows::new(0, vec![table("ew", 4, 2)], vec![t], v1).is_err());
        let mut t = ok();
        t.w[0] = f64::NAN;
        assert!(ReadoutRows::new(0, vec![table("ew", 4, 2)], vec![t], v1).is_err());
        assert!(ReadoutRows::new(
            0,
            vec![table("ew", 4, 2)],
            vec![RowTerm {
                parts: vec![],
                w: vec![]
            }],
            v1
        )
        .is_err());
    }

    fn decayed(min_offset: usize, decays: Vec<f64>, width: usize, v1: usize) -> ReadoutRows {
        let part = RowPart::DecayedMean {
            table: 0,
            min_offset,
            decays: decays.clone(),
        };
        let w = (0..(decays.len() * width + 1) * v1)
            .map(|i| (i as f64 * 0.11).cos())
            .collect();
        ReadoutRows::new(
            0,
            vec![table("ew", 9, width)],
            vec![RowTerm {
                parts: vec![part],
                w,
            }],
            v1,
        )
        .unwrap()
    }

    /// The running sums, advanced a token at a time (and in jumps), give the direct sum's means at every
    /// position, within rounding; the empty flag is 1 (every mean 0) until a token is `min_offset` back.
    #[test]
    fn the_decayed_means_are_the_direct_sums_at_every_position() {
        let decays = vec![0.7, 0.9, 0.97, 0.995];
        let rr = decayed(4, decays.clone(), 3, 2);
        let story: Vec<usize> = (0..60).map(|i| (i * 7 + i / 5) % 9).collect();
        let mut st = rr.decay_state();
        for n in 0..=story.len() {
            rr.advance(&mut st, &story[..n]);
            let got = &rr.rows(&[], &st)[0];
            let want = decayed_means_direct(&rr.tables[0], 4, &decays, &story[..n]);
            assert_eq!(got.len(), 4 * 3 + 1);
            assert_eq!(got[12], if n < 4 { 1.0 } else { 0.0 }, "empty flag at {n}");
            for (a, b) in got.iter().zip(&want) {
                assert!((a - b).abs() <= 1e-12 * (1.0 + b.abs()), "{n}: {a} vs {b}");
            }
            if n < 4 {
                assert!(got[..12].iter().all(|&x| x == 0.0));
            }
        }
        // in jumps, and repeated advances to the same story, the same sums as one token at a time
        let mut jumps = rr.decay_state();
        for n in [0, 3, 3, 4, 17, 17, 60] {
            rr.advance(&mut jumps, &story[..n]);
        }
        assert_eq!(jumps, st);
        assert_eq!(st.seen(), 60);
        // the term adds its row's product
        let mut z = vec![0.5, -0.5];
        rr.add_to(&mut z, &[], &st);
        let row = &rr.rows(&[], &st)[0];
        for k in 0..2 {
            let p = (0..row.len()).fold(0.0, |s, j| s + row[j] * rr.terms[0].w[j * 2 + k]);
            assert_eq!(z[k], [0.5, -0.5][k] + p);
        }
    }

    #[test]
    fn malformed_decayed_means_are_refused() {
        let term = |min_offset, decays: Vec<f64>| RowTerm {
            w: vec![0.0; (decays.len() * 2 + 1) * 3],
            parts: vec![RowPart::DecayedMean {
                table: 0,
                min_offset,
                decays,
            }],
        };
        let new = |t| ReadoutRows::new(0, vec![table("ew", 4, 2)], vec![t], 3);
        assert!(new(term(1, vec![0.0, 0.5])).is_ok());
        assert!(new(term(0, vec![0.5])).is_err());
        assert!(new(term(2, vec![])).is_err());
        assert!(new(term(2, vec![1.0])).is_err());
        assert!(new(term(2, vec![-0.1])).is_err());
        assert!(new(term(2, vec![f64::NAN])).is_err());
        let mut t = term(2, vec![0.5]);
        t.w.pop();
        assert!(new(t).is_err());
    }
}
