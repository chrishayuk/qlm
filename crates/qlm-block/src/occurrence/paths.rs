//! The reuse read's named path types. Each name is a supplied declaration ([`Path::declaration`]): the engine has
//! no code for any one of them. The names stay because format 3 checkpoints spell their policy with them.
use crate::declared::{
    EngineInput, Feature, Measure, Origin, Path as Walk, Pick, Quantity, Reach, Shape, Step,
};
use crate::lexical::FORM;
use qlm_wgraph::occurrence::MATCH;
use qlm_wgraph::sequence::{IN_SENTENCE, NEXT_SENTENCE};
use serde::{Deserialize, Serialize};

/// What a candidate's uses in the document say about it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Path {
    /// Last used in this sentence, or one, two, or three to four sentences before it.
    SameSentence,
    Gap1,
    Gap2,
    Gap3To4,
    /// Used twice, three to four times, or more.
    Uses2,
    Uses3To4,
    Uses5Up,
    /// The word's surprise in the statistics text, alone and with other paths.
    Rarity,
    RaritySquared,
    RaritySameSentence,
    RarityGap1,
    BaseLogp,
    BaseLogpSameSentence,
    LogDistance,
    LastWord,
    PreviousWord,
    /// ln(1 + the candidate's copy run): the most Tokens just before the pending position whose resolved forms match
    /// those just before one of its witnesses ([`super::reuse::Run`]), and whether that stretch crosses a sentence
    /// end.
    CopyRun,
    RunCrossesEnd,
    /// The same two values taken from the next candidate in order of first active occurrence: a control that keeps
    /// each position's runs but breaks their tie to the witness. It is a fixed, structured reassignment (a long run
    /// goes to a neighbouring form), not a random one; with one form it is the form's own run.
    CopyRunShifted,
    RunCrossesEndShifted,
}

/// The Tokens of the open sentence: those the pending position's sentence holds.
pub(super) fn open_sentence() -> Reach {
    Reach::Path(Walk::new(Origin::Open, vec![Step::back(IN_SENTENCE)]))
}

/// From an occurrence: the sentences begun after its own, the open one included.
fn sentences_after() -> Measure {
    let later = vec![Step::out(IN_SENTENCE), Step::out(NEXT_SENTENCE).any()];
    Measure::Reached {
        path: Walk::new(Origin::Picked, later),
    }
}

fn uses() -> Reach {
    Reach::Uses {
        relation: FORM.into(),
    }
}

/// A count at the candidate's latest use.
fn latest(measure: Measure, shape: Shape) -> Feature {
    let (reach, pick) = (uses(), Pick::Latest);
    Feature::new(
        Quantity::Measure {
            reach,
            pick,
            measure,
        },
        shape,
    )
}

/// A count at the use with the candidate's longest match.
fn run(measure: Measure, shape: Shape) -> Feature {
    let pick = Pick::Longest {
        relation: MATCH.into(),
    };
    Feature::new(
        Quantity::Measure {
            reach: uses(),
            pick,
            measure,
        },
        shape,
    )
}

fn within(lo: u64, hi: u64) -> Shape {
    Shape::Within { lo, hi: Some(hi) }
}

fn input(input: EngineInput) -> Feature {
    Feature::new(Quantity::Input(input), Shape::Identity)
}

fn product(left: Feature, right: Path) -> Feature {
    let right = right
        .declaration()
        .expect("a factor is a path, not a control");
    Feature::new(
        Quantity::Product(Box::new(left), Box::new(right)),
        Shape::Identity,
    )
}

impl Path {
    /// Every path type of this version.
    pub const ALL: [Path; 20] = [
        Path::SameSentence,
        Path::Gap1,
        Path::Gap2,
        Path::Gap3To4,
        Path::Uses2,
        Path::Uses3To4,
        Path::Uses5Up,
        Path::Rarity,
        Path::RaritySquared,
        Path::RaritySameSentence,
        Path::RarityGap1,
        Path::BaseLogp,
        Path::BaseLogpSameSentence,
        Path::LogDistance,
        Path::LastWord,
        Path::PreviousWord,
        Path::CopyRun,
        Path::RunCrossesEnd,
        Path::CopyRunShifted,
        Path::RunCrossesEndShifted,
    ];

    /// Whether a value needs the copy runs.
    pub(super) fn needs_runs(self) -> bool {
        matches!(
            self,
            Path::CopyRun | Path::RunCrossesEnd | Path::CopyRunShifted | Path::RunCrossesEndShifted
        )
    }

    /// The path a control reads at the neighbouring candidate instead of its own.
    pub fn control(self) -> Option<Path> {
        match self {
            Path::CopyRunShifted => Some(Path::CopyRun),
            Path::RunCrossesEndShifted => Some(Path::RunCrossesEnd),
            _ => None,
        }
    }

    /// What the name stands for, before its scale. A control has no declaration of its own ([`Path::control`]).
    pub fn declaration(self) -> Option<Feature> {
        let rarity = || input(EngineInput::Rarity);
        let base = || input(EngineInput::Base);
        let matched = || MATCH.to_string();
        Some(match self {
            Path::SameSentence => latest(sentences_after(), within(0, 0)),
            Path::Gap1 => latest(sentences_after(), within(1, 1)),
            Path::Gap2 => latest(sentences_after(), within(2, 2)),
            Path::Gap3To4 => latest(sentences_after(), within(3, 4)),
            Path::Uses2 => Feature::new(Quantity::Count(uses()), within(2, 2)),
            Path::Uses3To4 => Feature::new(Quantity::Count(uses()), within(3, 4)),
            Path::Uses5Up => {
                Feature::new(Quantity::Count(uses()), Shape::Within { lo: 5, hi: None })
            }
            Path::Rarity => rarity(),
            Path::RaritySquared => product(rarity(), Path::Rarity),
            Path::RaritySameSentence => product(rarity(), Path::SameSentence),
            Path::RarityGap1 => product(rarity(), Path::Gap1),
            Path::BaseLogp => base(),
            Path::BaseLogpSameSentence => product(base(), Path::SameSentence),
            Path::LogDistance => latest(Measure::Steps, Shape::Ln),
            Path::LastWord => latest(Measure::Steps, within(1, 1)),
            Path::PreviousWord => latest(Measure::Steps, within(2, 2)),
            Path::CopyRun => run(
                Measure::Match {
                    relation: matched(),
                },
                Shape::Ln1p,
            ),
            Path::RunCrossesEnd => run(
                Measure::MatchCrossesBoundary {
                    relation: matched(),
                },
                Shape::Identity,
            ),
            Path::CopyRunShifted | Path::RunCrossesEndShifted => return None,
        })
    }
}
