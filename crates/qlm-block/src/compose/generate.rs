//! Generation through a composition: choose an id from each distribution and push it.

use super::ComposedSession;
use crate::model::Model;
use crate::sample::{greedy, Sampler};
use crate::state::Mode;
use std::ops::Deref;

/// When generation ends, whatever was chosen: after `max_tokens` ids, or after the `ends`-th
/// `end` (which is pushed).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stop {
    pub max_tokens: usize,
    pub end: Option<(u32, usize)>,
}

impl<M: Deref<Target = Model> + Clone> ComposedSession<M> {
    /// Generate until `stop`, each id what `choose` makes of the log-probabilities, pushed
    /// unscored as a statistical id. Returns the ids pushed, and what ended generation early, if
    /// anything did: they are in the document either way.
    pub fn generate(
        &mut self,
        stop: Stop,
        mut choose: impl FnMut(&[f64]) -> Result<usize, String>,
    ) -> (Vec<u32>, Result<(), String>) {
        let (mut out, mut ends) = (Vec::new(), 0);
        while out.len() < stop.max_tokens && stop.end.is_none_or(|(_, n)| ends < n) {
            let step = (self.next_log_probs())
                .and_then(|lp| choose(&lp))
                .and_then(|t| {
                    // never narrowed: an id past u32 would wrap to a valid one and be pushed silently
                    let t = u32::try_from(t).map_err(|_| format!("id {t} out of range"))?;
                    self.push_unscored_from(t, Mode::Statistical)?;
                    Ok(t)
                });
            match step {
                Ok(t) => {
                    out.push(t);
                    ends += usize::from(stop.end.is_some_and(|(e, _)| e == t));
                }
                Err(e) => return (out, Err(e)),
            }
        }
        (out, Ok(()))
    }

    /// The most probable id each time.
    pub fn generate_greedy(&mut self, stop: Stop) -> (Vec<u32>, Result<(), String>) {
        self.generate(stop, |lp| Ok(greedy(lp)))
    }

    /// Draws, one for each of `uniforms` at most.
    pub fn generate_sampled(
        &mut self,
        stop: Stop,
        sampler: Sampler,
        uniforms: &[f64],
    ) -> (Vec<u32>, Result<(), String>) {
        let stop = Stop {
            max_tokens: stop.max_tokens.min(uniforms.len()),
            ..stop
        };
        let mut u = uniforms.iter();
        self.generate(stop, |lp| {
            sampler.draw(lp, *u.next().expect("one for each token"))
        })
    }
}
