//! What the reuse read's gate may look at. Every input describes the pending position: none names a word or a class.
//!
//! Each name is a supplied declaration ([`Input::declaration`]), evaluated by the one evaluator of declared
//! features ([`crate::declared::Frame`]). The names stay because format 3 checkpoints spell their policy with them.
use super::paths::open_sentence;
use crate::declared::{EngineInput, Feature, Measure, Pick, Quantity, Reach, Shape};
use crate::lexical::FORM;
use qlm_wgraph::occurrence::MATCH;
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
    /// ln(1 + the longest copy run any candidate offers) (`super::reuse::Run`).
    LongestRun,
}

impl Input {
    pub const ALL: [Input; 7] = [
        Input::Constant,
        Input::NativeOdds,
        Input::NativeOddsSquared,
        Input::DistinctWords,
        Input::Position,
        Input::SentenceStart,
        Input::LongestRun,
    ];

    /// What the name stands for, before its scale.
    pub fn declaration(self) -> Feature {
        let odds = Quantity::Input(EngineInput::NativeOdds);
        let relation = || FORM.to_string();
        match self {
            Input::Constant => Feature::new(Quantity::Unit, Shape::Identity),
            Input::NativeOdds => Feature::new(odds, Shape::Identity),
            Input::NativeOddsSquared => Feature::new(odds, Shape::SignedSquare),
            Input::DistinctWords => Feature::new(
                Quantity::Distinct {
                    relation: relation(),
                },
                Shape::Ln1p,
            ),
            Input::Position => Feature::new(Quantity::Count(open_sentence()), Shape::Ln1p),
            Input::SentenceStart => Feature::new(
                Quantity::Count(open_sentence()),
                Shape::Within { lo: 0, hi: Some(0) },
            ),
            Input::LongestRun => Feature::new(
                Quantity::Measure {
                    reach: Reach::Linked {
                        relation: relation(),
                    },
                    pick: Pick::Longest {
                        relation: MATCH.into(),
                    },
                    measure: Measure::Match {
                        relation: MATCH.into(),
                    },
                },
                Shape::Ln1p,
            ),
        }
    }
}
