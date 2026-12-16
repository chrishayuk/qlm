//! Shared fixtures for readout terms over named rows (`qlm_block::readout::rows`): a base model with story
//! memory, readout terms of lookups, decayed means, origin policies and target filters, and short stories.
#![allow(dead_code)]

use super::{memory, PARAMS};
use qlm_block::bench_data::{self, lcg};
use qlm_block::*;

pub fn rand(n: usize, scale: f64, seed: u64) -> Vec<f64> {
    let mut s = seed;
    (0..n).map(|_| scale * lcg(&mut s)).collect()
}

pub fn base_model() -> Model {
    let mut m = bench_data::model(bench_data::Sizes::SMALL, false, 21);
    m.story = Some(memory(m.v1(), PARAMS, 7));
    m
}

pub fn stories(m: &Model) -> Vec<Vec<Vec<usize>>> {
    (0..3)
        .map(|k| {
            (0..5)
                .map(|i| {
                    let mut s = bench_data::sentence(3 + (k + i) % 4, m.v, (10 * k + i) as u64);
                    *s.last_mut().unwrap() = m.end();
                    s
                })
                .collect()
        })
        .collect()
}

pub const LIMITS: StoryLimits = StoryLimits { max_tokens: 1000 };

/// Readout terms over two offsets of one table and a third offset of another, `before` END.
pub fn rows(m: &Model) -> readout::rows::ReadoutRows {
    use readout::rows::{RowPart, RowTable, RowTerm, Target};
    let v1 = m.v1();
    let tables = vec![
        RowTable {
            name: "ew".into(),
            rows: v1,
            width: 3,
            data: rand(v1 * 3, 0.8, 31),
        },
        RowTable {
            name: "f2".into(),
            rows: v1 + 1,
            width: 2,
            data: rand((v1 + 1) * 2, 0.8, 32),
        },
    ];
    let terms = vec![
        RowTerm {
            parts: vec![
                RowPart::Lookup {
                    table: 0,
                    offset: 1,
                },
                RowPart::Lookup {
                    table: 0,
                    offset: 2,
                },
            ],
            w: rand(6 * v1, 0.5, 33),
            target: Target::All,
            exclude_recent: 0,
        },
        RowTerm {
            parts: vec![RowPart::Lookup {
                table: 1,
                offset: 3,
            }],
            w: rand(2 * v1, 0.5, 34),
            target: Target::All,
            exclude_recent: 0,
        },
    ];
    readout::rows::ReadoutRows::new(m.end(), tables, terms, v1).unwrap()
}

/// Readout rows with a decayed-mean part (engine requirement 32, part 2): a lookup term and a term of a lookup and
/// the decayed means of a table over the tokens at least 4 back.
pub fn decay_rows(m: &Model) -> readout::rows::ReadoutRows {
    use readout::rows::{RowPart, RowTerm, Target};
    let mut r = rows(m);
    let v1 = m.v1();
    let decays = vec![0.7, 0.9, 0.97, 0.995];
    let terms = vec![
        r.terms[0].clone(),
        RowTerm {
            parts: vec![
                RowPart::Lookup {
                    table: 1,
                    offset: 3,
                },
                RowPart::DecayedMean {
                    table: 0,
                    min_offset: 4,
                    decays,
                    origins: None,
                },
            ],
            w: rand((2 + 4 * 3 + 1) * v1, 0.5, 35),
            target: Target::All,
            exclude_recent: 0,
        },
    ];
    r = readout::rows::ReadoutRows::new(m.end(), r.tables, terms, v1).unwrap();
    assert!(r.has_decay());
    r
}

/// `decay_rows` with an origin policy on its decayed mean.
pub fn decay_rows_from(m: &Model, o: readout::rows::OriginWeights) -> readout::rows::ReadoutRows {
    let mut r = decay_rows(m);
    if let readout::rows::RowPart::DecayedMean { origins, .. } = &mut r.terms[1].parts[1] {
        *origins = Some(o);
    }
    readout::rows::ReadoutRows::new(m.end(), r.tables, r.terms, m.v1()).unwrap()
}

/// [`decay_rows`] with its decayed-mean term filtered to the story's unseen outcomes (requirement 34); the lookup term
/// is left unfiltered, so one model has both.
pub fn filtered_rows(m: &Model) -> readout::rows::ReadoutRows {
    let mut r = decay_rows(m);
    r.terms[1].target = readout::rows::Target::UnseenInStory;
    let v1 = r.v1();
    r = readout::rows::ReadoutRows::new(r.before, r.tables, r.terms, v1).unwrap();
    assert!(r.has_target_filter());
    r
}
