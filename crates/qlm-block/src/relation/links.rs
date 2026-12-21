//! The link model: a log-linear distribution over the Tokens an anchor can stand in a role to.
//!
//! Its features are the direction, whether another quantity lies between, and (when the configuration has any) the
//! number of order steps, capped. The feature vector never names a word, a Token id or a sentence position.

use serde_json::{json, Value};

/// Where a Token stands from its anchor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Side {
    Before,
    After,
}

impl Side {
    pub fn name(self) -> &'static str {
        match self {
            Side::Before => "before",
            Side::After => "after",
        }
    }
    fn index(self) -> usize {
        self as usize
    }
}

/// What a Goal's links are measured from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GoalOrigin {
    /// Back from the last Token of the Goal's sentence.
    SentenceEnd,
    /// From the nearest quantity of the Goal's sentence (the earlier on a tie). A sentence without one gives every
    /// Token the same features, so the links are uniform.
    Quantities,
}

impl GoalOrigin {
    pub fn name(self) -> &'static str {
        match self {
            GoalOrigin::SentenceEnd => "sentence_end",
            GoalOrigin::Quantities => "quantities",
        }
    }
    pub fn from_name(s: &str) -> Option<Self> {
        [GoalOrigin::SentenceEnd, GoalOrigin::Quantities]
            .into_iter()
            .find(|o| o.name() == s)
    }
}

/// How many Tokens an anchor stands in a role to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Linking {
    /// Exactly one: the link weights are a distribution over the candidates.
    OneWord,
    /// Any number, each candidate on its own: a link weight is the probability that its Token is linked.
    EachWord,
}

impl Linking {
    pub fn name(self) -> &'static str {
        match self {
            Linking::OneWord => "one_word",
            Linking::EachWord => "each_word",
        }
    }
    pub fn from_name(s: &str) -> Option<Self> {
        [Linking::OneWord, Linking::EachWord]
            .into_iter()
            .find(|l| l.name() == s)
    }

    /// The evidence of links with weights `p` and word ratios `ratio`, summed over every link assignment, and each
    /// link's posterior. No link: no evidence either way.
    pub fn evidence(self, p: &[f64], ratio: &[f64]) -> (f64, Vec<f64>) {
        if p.is_empty() {
            return (1.0, Vec::new());
        }
        match self {
            Linking::OneWord => {
                let z: f64 = p.iter().sum();
                let total: f64 = p.iter().zip(ratio).map(|(p, r)| p * r).sum();
                let post = p.iter().zip(ratio).map(|(p, r)| p * r / total).collect();
                (total / z, post)
            }
            Linking::EachWord => {
                let each: Vec<f64> = p.iter().zip(ratio).map(|(p, r)| 1.0 - p + p * r).collect();
                let post = (p.iter().zip(ratio).zip(&each))
                    .map(|((p, r), e)| p * r / e)
                    .collect();
                (each.iter().product(), post)
            }
        }
    }
}

/// What the link model reads. The caller states all of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinkConfig {
    /// The largest step count told apart (0: the step count is not a feature).
    pub steps: usize,
    pub goal_origin: GoalOrigin,
    pub linking: Linking,
}

impl LinkConfig {
    /// Per side: a bias, whether a quantity lies between, and one indicator for each step count.
    fn per_side(&self) -> usize {
        2 + self.steps
    }
    /// The number of features of one anchor kind.
    pub fn width(&self) -> usize {
        2 * self.per_side()
    }
    /// What feature `i` means, for a report of the fitted weights.
    pub fn feature_name(&self, i: usize) -> String {
        let side = match i / self.per_side() {
            0 => Side::Before,
            _ => Side::After,
        };
        match i % self.per_side() {
            0 => side.name().to_string(),
            1 => format!("{}:past_quantity", side.name()),
            k if k - 1 == self.steps => format!("{}:steps>={}", side.name(), k - 1),
            k => format!("{}:steps={}", side.name(), k - 1),
        }
    }
    fn features(&self, side: Side, past_quantity: bool, steps: usize) -> Vec<usize> {
        let at = side.index() * self.per_side();
        let mut f = vec![at];
        if past_quantity {
            f.push(at + 1);
        }
        if self.steps > 0 && steps > 0 {
            f.push(at + 1 + steps.min(self.steps));
        }
        f
    }
}

/// An anchor of links in a sentence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Anchor {
    /// The quantity at this position.
    Quantity(usize),
    Goal,
}

/// One Token an anchor may link to: its position in the sentence, its side and its active features.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Candidate {
    pub position: usize,
    pub side: Side,
    pub features: Vec<usize>,
}

/// Whether a quantity stands strictly between positions `a` and `b`.
fn past(a: usize, b: usize, quantity: &[bool]) -> bool {
    let (lo, hi) = (a.min(b) + 1, a.max(b));
    lo < hi && quantity[lo..hi].iter().any(|&q| q)
}

/// The link of the quantity at `at` to the Token at `j`. It reads nothing past the later of the two, so it is known
/// when that one is accepted.
pub fn quantity_link(at: usize, j: usize, quantity: &[bool], c: &LinkConfig) -> Candidate {
    let side = if j < at { Side::Before } else { Side::After };
    Candidate {
        position: j,
        side,
        features: c.features(side, past(at, j, quantity), at.abs_diff(j)),
    }
}

fn goal_link(j: usize, quantity: &[bool], c: &LinkConfig) -> Candidate {
    let n = quantity.len();
    let near = (0..n)
        .filter(|&q| quantity[q])
        .min_by_key(|&q| (q.abs_diff(j), q));
    let (side, features) = match (c.goal_origin, near) {
        (GoalOrigin::SentenceEnd, _) => (
            Side::Before,
            c.features(Side::Before, past(j, n, quantity), n - j),
        ),
        (GoalOrigin::Quantities, Some(q)) => {
            let side = if j < q { Side::Before } else { Side::After };
            // whether it lies between two quantities
            let between = [&quantity[..j], &quantity[j..]]
                .iter()
                .all(|part| part.contains(&true));
            (side, c.features(side, between, q.abs_diff(j)))
        }
        (GoalOrigin::Quantities, None) => (Side::Before, c.features(Side::Before, false, 0)),
    };
    Candidate {
        position: j,
        side,
        features,
    }
}

/// The Tokens `anchor` may link to in a sentence, in order: every Token that is not a quantity
/// (`quantity[i]`: Token i is one).
pub fn candidates(anchor: Anchor, quantity: &[bool], c: &LinkConfig) -> Vec<Candidate> {
    (0..quantity.len())
        .filter(|&j| !quantity[j])
        .map(|j| match anchor {
            Anchor::Quantity(at) => quantity_link(at, j, quantity, c),
            Anchor::Goal => goal_link(j, quantity, c),
        })
        .collect()
}

/// The fitted weights of the two anchor kinds.
#[derive(Clone, Debug, PartialEq)]
pub struct LinkWeights {
    pub quantity: Vec<f64>,
    pub goal: Vec<f64>,
}

impl LinkWeights {
    /// Every link equally likely.
    pub fn uniform(c: &LinkConfig) -> Self {
        LinkWeights {
            quantity: vec![0.0; c.width()],
            goal: vec![0.0; c.width()],
        }
    }
    pub fn of(&self, a: Anchor) -> &[f64] {
        match a {
            Anchor::Quantity(_) => &self.quantity,
            Anchor::Goal => &self.goal,
        }
    }
    /// The fitted weights by feature name.
    pub fn report(&self, c: &LinkConfig) -> Value {
        let named = |w: &[f64]| -> serde_json::Map<String, Value> {
            (w.iter().enumerate())
                .map(|(i, x)| (c.feature_name(i), json!(x)))
                .collect()
        };
        json!({"quantity": named(&self.quantity), "goal": named(&self.goal)})
    }
}

/// A candidate's link weight under `w`, as an edge carries it: the probability that it is linked, or, where an anchor
/// has one word, its odds among the anchor's candidates ([`Linking::evidence`] divides by their sum).
pub fn edge_weight(w: &[f64], c: &Candidate, linking: Linking) -> f64 {
    let s: f64 = c.features.iter().map(|&i| w[i]).sum();
    match linking {
        Linking::OneWord => s.exp(),
        Linking::EachWord => 1.0 / (1.0 + (-s).exp()),
    }
}

/// Each candidate's link probability under `w` (empty for none): a distribution over them, or each its own.
pub fn probabilities(w: &[f64], cands: &[Candidate], linking: Linking) -> Vec<f64> {
    let p: Vec<f64> = cands.iter().map(|c| edge_weight(w, c, linking)).collect();
    match linking {
        Linking::OneWord => {
            let z: f64 = p.iter().sum();
            p.iter().map(|x| x / z).collect()
        }
        Linking::EachWord => p,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(steps: usize, goal_origin: GoalOrigin) -> LinkConfig {
        LinkConfig {
            steps,
            goal_origin,
            linking: Linking::OneWord,
        }
    }

    /// "what is # minus # ?"
    const Q: [bool; 6] = [false, false, true, false, true, false];

    #[test]
    fn a_quantity_links_to_the_words_of_its_sentence_by_path() {
        let c = config(2, GoalOrigin::SentenceEnd);
        let got = candidates(Anchor::Quantity(2), &Q, &c);
        let at: Vec<usize> = got.iter().map(|x| x.position).collect();
        assert_eq!(at, [0, 1, 3, 5], "no quantity is a candidate");
        let names = |i: usize| -> Vec<String> {
            got[i].features.iter().map(|&f| c.feature_name(f)).collect()
        };
        assert_eq!(names(1), ["before", "before:steps=1"]);
        assert_eq!(names(0), ["before", "before:steps>=2"]);
        assert_eq!(names(2), ["after", "after:steps=1"]);
        assert_eq!(names(3), ["after", "after:past_quantity", "after:steps>=2"]);
    }

    #[test]
    fn without_step_counts_distance_is_not_a_feature() {
        let c = config(0, GoalOrigin::SentenceEnd);
        assert_eq!(c.width(), 4);
        let got = candidates(Anchor::Quantity(2), &Q, &c);
        assert_eq!(got[0].features, got[1].features);
        assert_ne!(got[1].features, got[2].features);
    }

    #[test]
    fn a_goal_is_measured_from_the_declared_origin() {
        let end = candidates(Anchor::Goal, &Q, &config(9, GoalOrigin::SentenceEnd));
        assert!(end.iter().all(|x| x.side == Side::Before));
        let near = candidates(Anchor::Goal, &Q, &config(9, GoalOrigin::Quantities));
        // "minus": the earlier quantity on a tie, between the two
        assert_eq!(near[2].side, Side::After);
        // a cue keeps its features from the quantities when words are added at the sentence end
        let longer = [&Q[..5], &[false, false, false][..]].concat();
        let c = config(9, GoalOrigin::Quantities);
        assert_eq!(candidates(Anchor::Goal, &longer, &c)[2], near[2]);
        let c = config(9, GoalOrigin::SentenceEnd);
        assert_ne!(
            candidates(Anchor::Goal, &longer, &c)[2].features,
            end[2].features
        );
        // no quantity: every Token alike
        let none = candidates(
            Anchor::Goal,
            &[false; 3],
            &config(9, GoalOrigin::Quantities),
        );
        let p = probabilities(&LinkWeights::uniform(&c).goal, &none, Linking::OneWord);
        assert!(p.iter().all(|x| (x - 1.0 / 3.0).abs() < 1e-12));
    }

    #[test]
    fn no_candidate_is_no_distribution() {
        let c = config(1, GoalOrigin::SentenceEnd);
        assert!(candidates(Anchor::Quantity(0), &[true], &c).is_empty());
        assert!(
            probabilities(&LinkWeights::uniform(&c).quantity, &[], Linking::OneWord).is_empty()
        );
    }

    #[test]
    fn a_word_like_any_other_is_no_evidence_and_words_support_together() {
        let each = Linking::EachWord;
        assert_eq!(each.evidence(&[0.5, 0.9], &[1.0, 1.0]).0, 1.0);
        let (one, _) = each.evidence(&[0.5], &[3.0]);
        let (two, post) = each.evidence(&[0.5, 0.5], &[3.0, 3.0]);
        assert!(two > one && post == [0.75, 0.75]);
        // one word: a distribution, so a second equal word adds nothing
        let (a, _) = Linking::OneWord.evidence(&[1.0], &[3.0]);
        let (b, post) = Linking::OneWord.evidence(&[0.5, 0.5], &[3.0, 3.0]);
        assert!(a == b && post == [0.5, 0.5]);
        assert_eq!(each.evidence(&[], &[]), (1.0, vec![]));
    }
}
