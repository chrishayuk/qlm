//! Addressing and routing: every position's candidates, scores and route under a policy.

use super::Model;
use crate::address::Relevance;
use crate::attention::{slots, AttentionConfig, Detail};
use crate::heads::Head;
use crate::route::{matched_route, Policy, Route, START_NODE};

impl Model {
    /// Relevance of every earlier node at position t under `rel`.
    pub fn scores(&self, seq: &[usize], t: usize, rel: &Relevance) -> Vec<f64> {
        let cur = if t == 0 { self.start() } else { seq[t - 1] };
        self.address.scores(cur, seq, t, rel)
    }

    /// Every read candidate at position t with its relevance under the fitted addressing, as
    /// (node, score): earlier words j < t - 1 (within the window, if any), then the current
    /// node (self) and START when the attention configuration includes them.
    pub fn candidates_at(&self, seq: &[usize], t: usize) -> Vec<(usize, f64)> {
        self.candidates_with(seq, t, &self.relevance, &self.attention)
    }

    /// Every read candidate at position t under a relevance and attention configuration (the
    /// primary head's, or a further head's).
    pub fn candidates_with(
        &self,
        seq: &[usize],
        t: usize,
        rel: &Relevance,
        cfg: &AttentionConfig,
    ) -> Vec<(usize, f64)> {
        let c = cfg.candidates;
        let mut out: Vec<(usize, f64)> = self.scores(seq, t, rel).into_iter().enumerate().collect();
        if let Some(w) = c.window {
            // candidates j < t - 1 are at distance t - 1 - j >= 1; keep distances 1..=w
            let lo = t.saturating_sub(1).saturating_sub(w);
            out.retain(|&(j, _)| j >= lo);
        }
        if t >= 1 {
            let cur = seq[t - 1];
            if c.self_node {
                out.push((t - 1, self.address.score(cur, cur, 0, rel)));
            }
            if c.start {
                out.push((START_NODE, self.address.score(cur, self.start(), t, rel)));
            }
        }
        out
    }

    /// The fitted policy's route at position t under the attention configuration.
    pub fn attention_route(&self, seq: &[usize], t: usize) -> Route {
        self.attention_at(seq, t).route
    }

    /// A further head's route at position t (its own relevance and rule; [`crate::heads`]).
    pub fn head_route(&self, head: &Head, seq: &[usize], t: usize) -> Route {
        let cand = self.candidates_with(seq, t, &head.relevance, &head.attention);
        let scores: Vec<f64> = cand.iter().map(|&(_, s)| s).collect();
        slots(head.attention.weigh(&scores), |i| cand[i].0)
    }

    /// Position t's attention in full, for inspection: every candidate's score, the route, mass,
    /// entropy and effective reads (the same computation as the route itself).
    pub fn attention_at(&self, seq: &[usize], t: usize) -> Detail {
        if !self.arm.attention {
            return Detail::new(Vec::new(), Vec::new());
        }
        let cand = self.candidates_at(seq, t);
        let scores: Vec<f64> = cand.iter().map(|&(_, s)| s).collect();
        let route = slots(self.attention.weigh(&scores), |i| cand[i].0);
        Detail::new(cand, route)
    }

    /// The route at one position (it depends only on `seq[..t]`). `Explicit` policies hold
    /// their routes; use [`Model::routes`] for them.
    pub fn route_at(&self, seq: &[usize], t: usize, policy: &Policy) -> Route {
        if let Policy::Explicit(rows) = policy {
            crate::route::validate_route(t, &rows[t]).expect("invalid explicit route");
        }
        if !self.arm.attention {
            return Vec::new();
        }
        let fitted = || self.attention_route(seq, t);
        match policy {
            Policy::Explicit(r) => r[t].clone(),
            Policy::Threshold => fitted(),
            Policy::Matched(rank) => {
                let tpl = fitted();
                if tpl.is_empty() {
                    tpl
                } else {
                    matched_route(&tpl, &self.scores(seq, t, rank))
                }
            }
        }
    }

    /// Address and route every position under a policy.
    pub fn routes(&self, seq: &[usize], policy: &Policy) -> Vec<Route> {
        let mut rows = Vec::with_capacity(seq.len());
        self.walk_prefix(seq, seq.len(), policy, false, |_, _, route| {
            rows.push(route.clone());
            Ok(None)
        })
        .expect("invalid sentence or policy");
        rows
    }
}
