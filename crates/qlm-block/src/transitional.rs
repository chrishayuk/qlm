//! TRANSITIONAL, test-only (T1.2c-b, 17 Dec 2026): a frame's quantity state built from its tokens alone, outside
//! any session. No production path calls it (tests/transitional_quarantine.rs fails if one does). The numeric read
//! takes its records from the graph's mentions (compose/numeric_step/frame_state.rs).
//!
//! It is kept for two research-parity harnesses (Python `qlm.transitional.QuantityState` in python/tests/test_compute.py
//! and test_graph_state.py) and the crate's own fixtures, because the scorer's Document facts (the tokens around a
//! record, units, subjects) still come from a QuantityState.
//!
//! **Removal condition:** T2. When the scorer's Document facts come from the graph, the harnesses move to a composed
//! session's read trace (`"derivations": true`), and this module is deleted.

use crate::quantity::mention::{self, FrameSegment};
use crate::quantity::{QuantityLexicon, QuantityState};
use qlm_alu::Alu;

/// The quantity state of `tokens`, read as one frame: the one segment parser ([`mention::parse_segment`]) over its
/// sentences ([`mention::sentences`]), and the frame's records ([`mention::frame_records`]). No parse of its own.
/// Scaling is exact (through the ALU, under `alu`'s limits); a scaled value the ALU refuses is not a record.
pub fn quantity_state<S: AsRef<str>>(
    tokens: &[S],
    lex: &QuantityLexicon,
    alu: &Alu,
) -> Result<QuantityState, String> {
    let tokens: Vec<String> = tokens.iter().map(|t| t.as_ref().to_string()).collect();
    let sentences = mention::sentences(&tokens, lex);
    let mentions: Vec<Vec<mention::Mention>> = (sentences.iter())
        .map(|r| mention::parse_segment(&tokens[r.clone()], lex, alu))
        .collect::<Result<_, _>>()?;
    let segments: Vec<FrameSegment> = (sentences.iter().zip(&mentions))
        .map(|(r, m)| FrameSegment {
            tokens: &tokens[r.clone()],
            mentions: m,
        })
        .collect();
    let question = mention::question(&segments, lex);
    let records = (mention::frame_records(&segments, lex).into_iter())
        .map(|r| r.record)
        .collect();
    drop(segments);
    Ok(QuantityState {
        tokens,
        sentences,
        question,
        records,
    })
}
