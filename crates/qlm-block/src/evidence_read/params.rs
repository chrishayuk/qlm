//! The element's model data and its shape checks.

use crate::bounds;
use crate::state::Mode;
use crate::state_read::StateSpec;

/// The weights of one origin mode, per sentence-distance bucket.
#[derive(Clone, Debug, PartialEq)]
pub struct Trust {
    /// Recency evidence is multiplied by 1 + this.
    pub recency: Vec<f64>,
    /// Added to recency evidence, times ln(use count).
    pub count: Vec<f64>,
    /// The one-word match is multiplied by 1 + this.
    pub match1: Vec<f64>,
    /// The two-word match is multiplied by 1 + this.
    pub match2: Vec<f64>,
    /// The context term is multiplied by 1 + this.
    pub context: Vec<f64>,
}

impl Trust {
    /// Equal trust: every weight zero.
    pub fn zero(buckets: usize) -> Trust {
        let z = vec![0.0; buckets];
        Trust {
            recency: z.clone(),
            count: z.clone(),
            match1: z.clone(),
            match2: z.clone(),
            context: z,
        }
    }
    pub(super) fn rows(&self) -> [&Vec<f64>; 5] {
        [
            &self.recency,
            &self.count,
            &self.match1,
            &self.match2,
            &self.context,
        ]
    }
}

/// The model data of one provenance-weighted evidence read. Matrices are row-major.
#[derive(Clone, Debug, PartialEq)]
pub struct EvidenceParams {
    /// Words (rows of `vectors`); the distribution may be wider (ids at or above this get no evidence).
    pub words: usize,
    /// Width of a word vector.
    pub d: usize,
    /// Word vectors, words × d.
    pub vectors: Vec<f64>,
    /// Starting evidence per word.
    pub bias: Vec<f64>,
    /// Recency: per bucket; per bucket × d; per word; per bucket (times ln use count).
    pub rec: Vec<f64>,
    pub rec_word: Vec<f64>,
    pub word_free: Vec<f64>,
    pub count: Vec<f64>,
    /// Recency from the state: state × buckets, and state × d.
    pub gate: Vec<f64>,
    pub state_word: Vec<f64>,
    /// Match: per bucket (one word); d (one word, by the current word's vector); per bucket (two words).
    pub match1: Vec<f64>,
    pub match1_word: Vec<f64>,
    pub match2: Vec<f64>,
    /// Context: d × d.
    pub context: Vec<f64>,
    /// Topic: (fades × d) × d, and the divisor of the concatenated decayed sums.
    pub topic: Vec<f64>,
    pub topic_scale: Vec<f64>,
    pub fades: Vec<f64>,
    /// The incoming scores are multiplied by 1 + this.
    pub scale: f64,
    /// The incoming scores are first raised to at least this.
    pub floor: Option<f64>,
    /// The state is divided by this (one per state column).
    pub state_scale: Vec<f64>,
    /// Sentence-distance bucket edges: the bucket of distance d is the number of edges below d.
    pub edges: Vec<i64>,
    /// Uses read: the last this many Token nodes.
    pub window: usize,
    /// The word that ends a sentence (it gets no recency or match evidence and is never a use's own word).
    pub end: u32,
    /// Words whose evidence is cleared after everything is added.
    pub cleared: Vec<u32>,
    /// The origin modes the read accepts, each with its weights.
    pub trust: Vec<(Mode, Trust)>,
    /// How the state is read from the position node (a general state read; its precision flag is its own).
    pub state: StateSpec,
}

impl EvidenceParams {
    pub fn buckets(&self) -> usize {
        self.edges.len() + 1
    }
    /// Width of the state vector.
    pub fn state_width(&self) -> usize {
        self.state_scale.len()
    }
    /// The weights of `mode`, if the read accepts it.
    pub fn trust_of(&self, mode: Mode) -> Option<&Trust> {
        self.trust.iter().find(|t| t.0 == mode).map(|t| &t.1)
    }
    /// Whether a word of origin `origin` can be read (a missing origin never can).
    pub fn accepts(&self, origin: Option<Mode>) -> Result<(), String> {
        match origin {
            None => Err(
                "the evidence read needs every word's origin: a word with none is refused".into(),
            ),
            Some(m) if self.trust_of(m).is_none() => Err(format!(
                "the evidence read has no weights for origin '{}': refused",
                m.name()
            )),
            Some(_) => Ok(()),
        }
    }

    pub fn check(&self) -> Result<(), String> {
        let (v, d, b, s, f) = (
            self.words,
            self.d,
            self.buckets(),
            self.state_width(),
            self.fades.len(),
        );
        let shapes: [(&str, usize, usize); 16] = [
            ("vectors", self.vectors.len(), v * d),
            ("bias", self.bias.len(), v),
            ("rec", self.rec.len(), b),
            ("rec_word", self.rec_word.len(), b * d),
            ("word_free", self.word_free.len(), v),
            ("count", self.count.len(), b),
            ("gate", self.gate.len(), s * b),
            ("state_word", self.state_word.len(), s * d),
            ("match1", self.match1.len(), b),
            ("match1_word", self.match1_word.len(), d),
            ("match2", self.match2.len(), b),
            ("context", self.context.len(), d * d),
            ("topic", self.topic.len(), f * d * d),
            ("topic_scale", self.topic_scale.len(), f * d),
            (
                "cleared",
                usize::from(self.cleared.iter().any(|&c| c as usize >= v)),
                0,
            ),
            ("end", usize::from(self.end as usize >= v), 0),
        ];
        if let Some((name, got, want)) = shapes.iter().find(|x| x.1 != x.2) {
            return Err(format!(
                "evidence read: {name} has {got} values, expected {want}"
            ));
        }
        if v == 0 || d == 0 || s == 0 || self.window == 0 {
            return Err(
                "evidence read: words, vector width, state width and window are positive".into(),
            );
        }
        if self.edges.windows(2).any(|w| w[0] >= w[1]) {
            return Err("evidence read: the bucket edges increase".into());
        }
        for (i, (m, t)) in self.trust.iter().enumerate() {
            if self.trust[..i].iter().any(|x| x.0 == *m) {
                return Err(format!("evidence read: origin '{}' has two rows", m.name()));
            }
            if t.rows().iter().any(|r| r.len() != b) {
                return Err(format!(
                    "evidence read: the weights of origin '{}' are not one per bucket",
                    m.name()
                ));
            }
        }
        let by_origin = self.trust.iter().flat_map(|(_, t)| t.rows()).flatten();
        let all = [
            &self.vectors,
            &self.bias,
            &self.rec,
            &self.rec_word,
            &self.word_free,
            &self.count,
            &self.gate,
            &self.state_word,
            &self.match1,
            &self.match1_word,
            &self.match2,
            &self.context,
            &self.topic,
        ];
        bounds::numbers("evidence read", all.into_iter().flatten().chain(by_origin))?;
        bounds::divisors("evidence read: a state scale", &self.state_scale)?;
        bounds::divisors("evidence read: a topic scale", &self.topic_scale)?;
        if self.fades.iter().any(|x| !(0.0..=1.0).contains(x)) {
            return Err("evidence read: a rate of decay outside [0, 1]".into());
        }
        crate::mix::log_weight("evidence read: the scale", self.scale)?;
        crate::mix::log_weight("evidence read: the floor", self.floor.unwrap_or(0.0))?;
        self.state.check()?;
        let width = self.state.projected();
        if self.state.scale.len() != width || width > s {
            return Err(format!(
                "evidence read: the projections give {width} columns, the scale {} and the state {s}",
                self.state.scale.len()
            ));
        }
        Ok(())
    }
}
