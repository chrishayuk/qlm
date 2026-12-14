//! **Readout terms over named rows** (engine requirement 32, part 1). The readout's input as a model-defined
//! list of rows besides the block state: each term is a row (one or more named parts, concatenated in order)
//! times its own weight block, added to the logits after the base readout:
//!
//! ```text
//! z = [x, 1] W  +  row_1 W_1  +  row_2 W_2  + ...        (each product summed in full, then added, in list order)
//! ```
//!
//! A part says where its values come from. Part 1 has one kind: [`RowPart::Lookup`], the row of a model table
//! for the token `offset` positions back in the story (1 = the last token), read from the story's Token nodes;
//! a position before the story's first token reads the table's row for the model's `before` token. Tables,
//! weights, offsets and `before` are model data; the engine only addresses and multiplies.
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
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RowPart {
    /// The row of table `table` (an index into [`ReadoutRows::tables`]) for the token `offset >= 1` positions
    /// back in the story.
    Lookup { table: usize, offset: usize },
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
                let RowPart::Lookup { table, offset } = *p;
                let t = tables
                    .get(table)
                    .ok_or(format!("term {i}: table {table} is not there"))?;
                if offset == 0 {
                    return Err(format!("term {i}: offset 0 (1 is the last token)"));
                }
                reach = reach.max(offset);
                width += t.width;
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

    /// The furthest offset back any part reads: how many of the story's last tokens [`ReadoutRows::add_to`] needs.
    pub fn reach(&self) -> usize {
        self.reach
    }

    /// A term's row: its parts' rows in order, `recent` the story's last tokens, most recent first.
    pub fn row(&self, term: &RowTerm, recent: &[usize]) -> Vec<f64> {
        let mut row = Vec::new();
        for p in &term.parts {
            let RowPart::Lookup { table, offset } = *p;
            let t = &self.tables[table];
            let tok = recent.get(offset - 1).copied().unwrap_or(self.before);
            assert!(
                tok < t.rows,
                "token {tok} outside table {} ({} rows)",
                t.name,
                t.rows
            );
            row.extend_from_slice(&t.data[tok * t.width..(tok + 1) * t.width]);
        }
        row
    }

    /// Adds every term to the logits `z` (`v1`), in list order: each term's product `row W` summed in full over
    /// the row (in row order), then added. `recent`: the story's last tokens, most recent first (at least
    /// [`ReadoutRows::reach`] of them, or every token of a shorter story).
    pub fn add_to(&self, z: &mut [f64], recent: &[usize]) {
        assert_eq!(z.len(), self.v1, "logits over v1 outcomes");
        let mut acc = vec![0.0; self.v1];
        for term in &self.terms {
            let row = self.row(term, recent);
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
        rr.add_to(&mut z, &[1]);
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
}
