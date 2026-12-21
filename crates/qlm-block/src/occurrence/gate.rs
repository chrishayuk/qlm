//! What the reuse read's gate may look at. Every input describes the pending position: none names a word or a class.
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Input {
    Constant,
    /// The base's own log-odds that the next word is a used one, and their square with its sign (a supplied
    /// transform: it lets the gate trust strong odds more or less than weak ones).
    NativeOdds,
    NativeOddsSquared,
    /// ln(1 + the different words the document has used).
    DistinctWords,
    /// ln(1 + the Tokens this sentence has so far), and whether it has none.
    Position,
    SentenceStart,
}

/// The pending position, as every input sees it.
pub(super) struct Position {
    pub native_odds: f64,
    pub distinct_words: usize,
    pub in_sentence: usize,
}

impl Input {
    pub const ALL: [Input; 6] = [
        Input::Constant,
        Input::NativeOdds,
        Input::NativeOddsSquared,
        Input::DistinctWords,
        Input::Position,
        Input::SentenceStart,
    ];

    /// Before its scale.
    pub(super) fn value(self, at: &Position) -> f64 {
        let odds = at.native_odds;
        match self {
            Input::Constant => 1.0,
            Input::NativeOdds => odds,
            Input::NativeOddsSquared => odds * odds.abs(),
            Input::DistinctWords => (at.distinct_words as f64).ln_1p(),
            Input::Position => (at.in_sentence as f64).ln_1p(),
            Input::SentenceStart => f64::from(u8::from(at.in_sentence == 0)),
        }
    }
}
