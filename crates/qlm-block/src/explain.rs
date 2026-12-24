//! **Explain.** One next-word prediction, stage by stage, from the model's own computation:
//!
//! ```text
//!   address   every earlier word's score, split into terms: content q M k, distance (the part
//!             that depends only on the band), and distance-by-query (the rest of q · qb[band])
//!   weigh     the attention weights the engine routes with (the fitted configuration)
//!   read      r = Σ weight · value: the blended vector the position reads
//!   decode    logits = current-word part + read part + bias, per word
//!   ablate    the same position decoded with the read set to zero: a recomputation of the
//!             state and the readout, not a subtraction from the logits. With an attended role
//!             block (FR's K4), the position is recomputed with an empty route, so that block
//!             reads nothing either (its input u = 0); route-independent role blocks are kept
//! ```
//!
//! Everything is computed by the engine's own functions ([`Model::route_on_graph`],
//! [`crate::Model::read_values`], [`crate::Readout::logits`]), so an explanation always matches what the
//! model predicts (tested against [`crate::Session`]).
//!
//! Only checkpoints without the memory (F0, F1) are explained: with the memory the transform
//! depends on the read, so "the read's part" is not one additive term. Role blocks (occurrence,
//! static, attended) are explained: their columns are part of the state, each block's part of a
//! logit is reported, and an attended block counts as part of what the position reads.

use crate::cycle::selection::Reduction;
use crate::model::Model;
use crate::route::Route;

/// One read candidate: an earlier word, its score by term, and its weight.
#[derive(Clone, Debug, PartialEq)]
pub struct Candidate {
    /// Its position in the prefix (0-based).
    pub node: usize,
    pub token: usize,
    /// Distance from the current word, in words (1 = the word before it).
    pub dist: usize,
    pub band: usize,
    /// q M k: depends on the candidate word.
    pub content: f64,
    /// bb[band] plus qb's term on the query's constant component: depends only on the band.
    pub distance: f64,
    /// The rest of q · qb[band]: how this query word shifts the band's preference.
    pub by_query: f64,
    /// The engine's score (content + distance + by_query, up to rounding).
    pub score: f64,
    /// The routed weight (0 if the candidate was not selected).
    pub weight: f64,
}

/// One next-word prediction, stage by stage.
#[derive(Clone, Debug)]
pub struct Explanation {
    /// The position predicted: the prefix's length.
    pub t: usize,
    /// The query: the current word (START at t = 0).
    pub query: usize,
    /// The earlier words, in prefix order.
    pub candidates: Vec<Candidate>,
    pub effective_reads: f64,
    pub entropy_bits: f64,
    /// The current word's embedding (the state's first block).
    pub current: Vec<f64>,
    /// The read: Σ weight · value (zeros without attention or candidates).
    pub read: Vec<f64>,
    /// Logits over words and END, as the model computes them.
    pub logits: Vec<f64>,
    /// Logits with the read set to zero, recomputed from the state.
    pub logits_without_read: Vec<f64>,
    /// The role columns g, every block's in state order (empty without role blocks).
    pub roles: Vec<f64>,
    /// The role columns recomputed with an empty route (attended blocks read nothing).
    pub roles_without_read: Vec<f64>,
}

impl Model {
    /// Explain the prediction of the word after `prefix` (token ids, no END).
    pub fn explain(&self, prefix: &[usize]) -> Result<Explanation, String> {
        self.explain_routed(prefix, None)
    }

    /// Explain the prediction under an intervention on attention: `route` replaces the
    /// engine's route at this position (the scores are still reported as the engine computes
    /// them; the weights, read, attended role blocks and prediction follow `route`). Every slot
    /// must be an earlier word (before the current word) with a finite, non-negative weight.
    /// The ablation (`logits_without_read`) is unchanged: it does not depend on the route.
    pub fn explain_with_route(
        &self,
        prefix: &[usize],
        route: &Route,
    ) -> Result<Explanation, String> {
        let t = prefix.len();
        for s in route {
            if s.node >= t.saturating_sub(1) {
                return Err(format!(
                    "an intervened route reads earlier words only: node {} is not before the \
                     current word (prefix of {t})",
                    s.node
                ));
            }
            if !(s.weight.is_finite() && s.weight >= 0.0) {
                return Err(format!(
                    "weight {} is not finite and non-negative",
                    s.weight
                ));
            }
        }
        if !self.arm.attention {
            return Err("this checkpoint has no attention to intervene on".into());
        }
        self.explain_routed(prefix, Some(route))
    }

    fn explain_routed(
        &self,
        prefix: &[usize],
        route: Option<&Route>,
    ) -> Result<Explanation, String> {
        if !self.single_read() {
            return Err(
                "explain covers single-read models (no further heads, contextual values, story read or \
                 interaction block)"
                    .into(),
            );
        }

        if self.arm.memory {
            return Err(
                "explain covers models without the memory (F0, F1): with the memory, the \
                 transform depends on the read"
                    .into(),
            );
        }
        let t = prefix.len();
        let query = if t == 0 { self.start() } else { prefix[t - 1] };
        let mut session = crate::Session::new(self, crate::Policy::Threshold, t)?;
        for &tok in prefix {
            session
                .try_push_unscored(tok)
                .map_err(|e| format!("prefix: {e:?}"))?;
        }
        let mut scored = Vec::new();
        let fitted = self
            .route_recorded(
                session.token_graph().expect("graph session"),
                &crate::Policy::Threshold,
                Some(&mut scored),
            )
            .map_err(|e| format!("address: {e:?}"))?;
        let det = crate::attention::Detail::new(scored, route.cloned().unwrap_or(fitted));
        let weight_of = |node: usize| {
            det.route
                .iter()
                .filter(|s| s.node == node)
                .map(|s| s.weight)
                .sum::<f64>()
        };
        let mut candidates = Vec::new();
        for &(node, score) in &det.candidates {
            if node >= t.saturating_sub(1) {
                return Err(
                    "explain covers earlier-word candidates only (no self or START candidates)"
                        .into(),
                );
            }
            let dist = t - 1 - node;
            let [content, distance, by_query] =
                self.address
                    .score_parts(query, prefix[node], dist, &self.relevance);
            candidates.push(Candidate {
                node,
                token: prefix[node],
                dist,
                band: self.address.band(dist),
                content,
                distance,
                by_query,
                score,
                weight: weight_of(node),
            });
        }
        candidates.sort_by_key(|c| c.node);
        let current = self.embed.row(query);
        let decode = |route: &Route| {
            let p = session.position(route, false, None);
            let roles = p.x[p.x.len() - self.role_width()..].to_vec();
            (p.read, self.readout.logits(&p.x, 1), roles)
        };
        let (read, logits, roles) = decode(&det.route);
        let (_, logits_without_read, roles_without_read) = decode(&Route::new());
        Ok(Explanation {
            t,
            query,
            candidates,
            effective_reads: det.effective_reads,
            entropy_bits: det.entropy_bits,
            current,
            read,
            logits,
            logits_without_read,
            roles,
            roles_without_read,
        })
    }
}

/// What a boundary reports when scores make no distribution.
pub const NO_DISTRIBUTION: &str =
    "the scores have no mass to share (every one is -inf, or one is +inf or NaN)";

/// exp(z - logsumexp(z)): the probabilities `explain` reports. No scores is the empty distribution. `None` when there
/// are scores but no mass to share (every one −∞) or a score is +∞ or NaN: never a uniform, never a row of NaN.
pub fn softmax(z: &[f64]) -> Option<Vec<f64>> {
    Reduction::Probability.apply(z.to_vec(), [], None)
}

impl Explanation {
    /// The reported distribution ([`softmax`] of the logits: `None` when they have no mass to share).
    pub fn probs(&self) -> Option<Vec<f64>> {
        softmax(&self.logits)
    }

    /// As [`Explanation::probs`], with the read removed.
    pub fn probs_without_read(&self) -> Option<Vec<f64>> {
        softmax(&self.logits_without_read)
    }

    /// Word `c`'s logit split as `[current word, read, bias]`; they sum to `logits[c]`.
    pub fn contributions(&self, m: &Model, c: usize) -> [f64; 3] {
        let (w, v1, d) = (&m.readout.w, m.readout.v1, self.current.len());
        let part = |lo: usize, xs: &[f64]| -> f64 {
            xs.iter()
                .enumerate()
                .map(|(i, x)| x * w[(lo + i) * v1 + c])
                .sum()
        };
        let read = if m.arm.attention {
            part(d, &self.read)
        } else {
            0.0
        };
        [part(0, &self.current), read, w[m.readout.din * v1 + c]]
    }

    /// Word `c`'s logit from the role columns, one value per block in state order (empty
    /// without role blocks); with [`Explanation::contributions`] they sum to `logits[c]`.
    pub fn role_contributions(&self, m: &Model, c: usize) -> Vec<f64> {
        let (w, v1) = (&m.readout.w, m.readout.v1);
        let mut lo = m.width() - m.role_width();
        let mut at = 0;
        m.roles
            .iter()
            .map(|r| {
                let z = self.roles[at..at + r.dim]
                    .iter()
                    .enumerate()
                    .map(|(i, x)| x * w[(lo + i) * v1 + c])
                    .sum();
                at += r.dim;
                lo += r.dim;
                z
            })
            .collect()
    }

    /// The `k` words (not END) whose value vectors are closest to the read, by cosine.
    pub fn nearest_to_read(&self, m: &Model, k: usize) -> Vec<(usize, f64)> {
        m.nearest_values(&self.read, k)
    }
}

impl Model {
    /// The `k` words (not END) whose value vectors are closest to `v` by cosine (ties by index);
    /// empty for a zero vector.
    pub fn nearest_values(&self, v: &[f64], k: usize) -> Vec<(usize, f64)> {
        let rn = v.iter().map(|a| a * a).sum::<f64>().sqrt();
        if rn == 0.0 {
            return Vec::new();
        }
        let vt = self.value_table();
        let mut cos: Vec<(usize, f64)> = (0..self.v)
            .map(|w| {
                let e = vt.row(w);
                let en = e.iter().map(|a| a * a).sum::<f64>().sqrt();
                let dot: f64 = e.iter().zip(v).map(|(a, b)| a * b).sum();
                (w, if en > 0.0 { dot / (en * rn) } else { 0.0 })
            })
            .collect();
        cos.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
        cos.truncate(k);
        cos
    }
}

/// Indices of the `k` largest values (ties by index).
pub fn top(p: &[f64], k: usize) -> Vec<usize> {
    let mut o: Vec<usize> = (0..p.len()).collect();
    o.sort_by(|&a, &b| p[b].partial_cmp(&p[a]).unwrap().then(a.cmp(&b)));
    o.truncate(k);
    o
}
