//! **The block:** the stages composed. The model holds one value per stage of the
//! architecture and runs them in order; it adds no computation of its own beyond assembling
//! the state x = [e_cur; r; f; g_1; ...; g_n] (the arm's blocks, then the role blocks in
//! order: none for most checkpoints).
//!
//! Layout: this module holds the model's parts and accessors; `load` (from a checkpoint),
//! `routing` (addressing and routes), `execute` (the per-position code path, execution modes,
//! evaluation), `intervene` (counterfactuals on a recorded provenance), `load_heads` (further heads and
//! contextual values, [`crate::heads`]).

mod execute;
mod identity;
mod intervene;
mod load;
mod load_heads;
pub mod native_config;
mod routing;

pub use load::{composition_features, COMPOSED_REFUSED, SUPPORTED};

pub use identity::Derivation;

use crate::address::{Addressing, Relevance};
use crate::attention::AttentionConfig;
use crate::embed::Embeddings;
use crate::memory::Memory;
use crate::readout::Readout;
use crate::role::{Role, RoleFilter};
use crate::route::{Policy, Route};

/// Which stages the block uses (the FBLOCK arms: F0 [e], F1 [e; r], F2 [e; f(e)], F3 [e; r; f([e; r])]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Arm {
    pub attention: bool,
    pub memory: bool,
}

impl Arm {
    pub fn name(&self) -> &'static str {
        match (self.attention, self.memory) {
            (false, false) => "F0",
            (true, false) => "F1",
            (false, true) => "F2",
            (true, true) => "F3",
        }
    }
    pub fn blocks(&self) -> usize {
        1 + self.attention as usize + self.memory as usize
    }
}

#[derive(Clone, Debug)]
pub struct Model {
    /// The checkpoint's id, or a changed model's own ([`Model::derived_from`]).
    pub id: String,
    /// What was changed since the checkpoint; `None` for a model as its checkpoint gives it.
    pub derivation: Option<Derivation>,
    pub arm: Arm,
    /// Words; END = v (output only), START = v + 1 (input only).
    pub v: usize,
    pub embed: Embeddings,
    /// The value table: what a read returns for each token. `None` means the embedding itself
    /// (every model so far). Replaceable independently of addressing, routing and memory.
    pub values: Option<Embeddings>,
    pub address: Addressing,
    pub relevance: Relevance,
    /// Read budget of the fitted routing rule (the checkpoint's `top`).
    pub top: usize,
    /// How a position's read is formed: candidates, selection, weighting
    /// ([`AttentionConfig`]). From the checkpoint's `attention` section, or the fitted rule.
    pub attention: AttentionConfig,
    pub memory: Option<Memory>,
    /// The role blocks ([`Role`]), in state order: the checkpoint's `roles` list, or its legacy
    /// single `role` section. Empty for every checkpoint without one (their states and results
    /// are unchanged).
    pub roles: Vec<Role>,
    pub readout: Readout,
    /// Story memory ([`crate::story`]): the checkpoint's `config.story` section, `None` for
    /// sentence-level models. Sentence execution (`run`, `Session`) gives the block's own
    /// distribution; story execution applies it.
    pub story: Option<crate::story::StoryMemory>,
    /// The primary head's contextual value ([`crate::heads`]): `None` for every checkpoint
    /// without `context-value/1`.
    pub context: Option<crate::heads::ContextValue>,
    /// Further attention heads ([`crate::heads`]): empty for every checkpoint without `heads/1`.
    pub heads: Vec<crate::heads::Head>,
    /// The interaction block ([`crate::interact`]), applied to the finished state before the
    /// readout: `None` for every checkpoint (set with [`Model::with_interaction`]).
    pub interaction: Option<crate::interact::Interaction>,
    /// The story read ([`crate::story::StoryRead`]): cross-sentence attention over the story's
    /// recent sentences, added to the read columns in story execution. `None` for every
    /// checkpoint (set with [`Model::with_story_read`]).
    pub story_read: Option<crate::story::StoryRead>,
    /// Readout terms over named rows ([`crate::readout::rows`]), added to the logits in story execution: `None`
    /// for every checkpoint without `readout-rows/1` (set with [`Model::with_readout_rows`]).
    pub readout_rows: Option<crate::readout::rows::ReadoutRows>,
}

impl Model {
    /// The role columns at positions 0..n of `seq` (n <= seq.len() + 1), every block's in order:
    /// the filters read `seq[t - 1]` before position t, from a sentence start, and attended
    /// blocks read the position's route under `policy`. Empty rows without role blocks.
    pub fn role_features(&self, seq: &[usize], n: usize, policy: &Policy) -> Vec<Vec<f64>> {
        let mut fs = self.role_filters();
        (0..n)
            .map(|t| {
                if t > 0 {
                    self.advance_roles(&mut fs, seq[t - 1]);
                }
                let route = if self.roles_read_route() {
                    self.route_at(seq, t, policy)
                } else {
                    Route::new()
                };
                self.role_columns(&fs, seq, t, &route)
            })
            .collect()
    }

    /// The role blocks' inputs u (before projection) at positions 0..n of `seq`: per position,
    /// one K-vector per block, computed exactly as [`Model::role_features`] computes them.
    pub fn role_inputs(&self, seq: &[usize], n: usize, policy: &Policy) -> Vec<Vec<Vec<f64>>> {
        let mut fs = self.role_filters();
        (0..n)
            .map(|t| {
                if t > 0 {
                    self.advance_roles(&mut fs, seq[t - 1]);
                }
                let route = if self.roles_read_route() {
                    self.route_at(seq, t, policy)
                } else {
                    Route::new()
                };
                self.roles
                    .iter()
                    .zip(&fs)
                    .map(|(r, f)| r.input(f, seq, t, self.start(), &route))
                    .collect()
            })
            .collect()
    }

    /// The role filters at a sentence start, one per block.
    pub(crate) fn role_filters(&self) -> Vec<RoleFilter> {
        self.roles.iter().map(Role::start).collect()
    }

    /// Advance every block's filter by token `tok` (the current node of the next position).
    pub(crate) fn advance_roles(&self, fs: &mut [RoleFilter], tok: usize) {
        for (r, f) in self.roles.iter().zip(fs) {
            r.push(f, tok);
        }
    }

    /// Whether every role filter can read `tok` ([`Role::reads`]).
    pub(crate) fn roles_read(&self, fs: &[RoleFilter], tok: usize) -> bool {
        self.roles.iter().zip(fs).all(|(r, f)| r.reads(f, tok))
    }

    /// Position t's role columns g = [g_1; ...; g_n] given the filters (advanced over
    /// `seq[..t]`) and the position's route.
    pub(crate) fn role_columns(
        &self,
        fs: &[RoleFilter],
        seq: &[usize],
        t: usize,
        route: &Route,
    ) -> Vec<f64> {
        let mut g = Vec::with_capacity(self.role_width());
        for (r, f) in self.roles.iter().zip(fs) {
            g.extend(r.feature(f, seq, t, self.start(), route));
        }
        g
    }

    /// Recorded role columns `g` at position t with the route-dependent blocks recomputed for
    /// another route (the other blocks depend only on the tokens, so they are kept).
    pub(crate) fn reroute_roles(
        &self,
        g: &[f64],
        seq: &[usize],
        t: usize,
        route: &Route,
    ) -> Vec<f64> {
        let mut out = g.to_vec();
        let mut at = 0;
        for r in &self.roles {
            if r.reads_route() {
                // an attended block has no filter state
                let col = r.feature(&r.start(), seq, t, self.start(), route);
                out[at..at + r.dim].copy_from_slice(&col);
            }
            at += r.dim;
        }
        out
    }

    /// Whether any role block's columns depend on the route.
    pub fn roles_read_route(&self) -> bool {
        self.roles.iter().any(Role::reads_route)
    }

    /// Width of the role columns (0 without role blocks).
    pub fn role_width(&self) -> usize {
        self.roles.iter().map(|r| r.dim).sum()
    }

    /// The same model with sparse embedding storage (identical results).
    pub fn with_sparse_embeddings(mut self) -> Self {
        self.embed = self.embed.to_sparse();
        self
    }

    /// The same model with an interaction block (or without one). The block reads the whole
    /// state, so its width is the model's. Refused for models with the memory stage (its
    /// transform is another function of [e; r]; the two are not composed).
    pub fn with_interaction(
        mut self,
        block: Option<crate::interact::Interaction>,
    ) -> Result<Self, String> {
        if let Some(b) = &block {
            if self.memory.is_some() {
                return Err("an interaction block needs a model without the memory stage".into());
            }
            if b.din() != self.width() {
                return Err(format!(
                    "the interaction block reads states of width {}, the model's are {}",
                    b.din(),
                    self.width()
                ));
            }
        }
        self.interaction = block;
        Ok(self)
    }

    /// The same model with a story read (or without one). Its values have the embedding's
    /// shape and its query reads the first-pass state. Refused for models with the memory stage
    /// or without attention (as further heads are).
    pub fn with_story_read(
        mut self,
        read: Option<crate::story::StoryRead>,
    ) -> Result<Self, String> {
        if let Some(r) = &read {
            if self.memory.is_some() || !self.arm.attention {
                return Err("a story read needs attention and no memory stage".into());
            }
            let p = r.parts();
            if (r.rows(), p.d, p.din) != (self.embed.rows(), self.d(), self.first_pass_width()) {
                return Err(format!(
                    "the story read has values {} x {} and queries of width {}; the model needs \
                     {} x {} and {}",
                    r.rows(),
                    p.d,
                    p.din,
                    self.embed.rows(),
                    self.d(),
                    self.first_pass_width()
                ));
            }
        }
        self.story_read = read;
        Ok(self)
    }

    /// The same model with readout terms over named rows ([`crate::readout::rows`]), or without (`None`).
    /// Refused: terms over another number of outcomes, or a table without a row for every word and END.
    pub fn with_readout_rows(
        mut self,
        rows: Option<crate::readout::rows::ReadoutRows>,
    ) -> Result<Self, String> {
        if let Some(r) = &rows {
            if r.v1() != self.v1() {
                return Err(format!(
                    "readout rows over {} outcomes; the model has {}",
                    r.v1(),
                    self.v1()
                ));
            }
            // every token a story can push (words and END, `0..=end`) and every outcome needs a row: with this,
            // no row read can fall outside a table
            let need = self.v1().max(self.end() + 1);
            if let Some(t) = r.tables.iter().find(|t| t.rows < need) {
                return Err(format!(
                    "table {} has {} rows; a story's tokens (words and END, 0..={}) need {need}",
                    t.name,
                    t.rows,
                    self.end()
                ));
            }
        }
        self.readout_rows = rows;
        Ok(self)
    }

    /// The story read's candidates for a sentence that follows `recent` (completed sentences,
    /// oldest first, END excluded); `None` without a story read or without a word to read.
    pub fn story_context<'a, I>(&self, recent: I) -> Option<crate::story::StoryContext>
    where
        I: ExactSizeIterator<Item = &'a [usize]>,
    {
        self.story_read
            .as_ref()
            .and_then(|r| r.context(&self.embed, recent))
    }

    /// The last steps of a position's state `x` (one state row), after the sentence's own
    /// reads: the story read (with candidates `story`; from the position's first-pass state
    /// `first`, read only then) is added to the read columns, then the interaction block (if any) adds its
    /// output to its columns. Shared by every execution mode and by sessions. Read plans and
    /// first-pass states hold the state before both.
    pub(crate) fn finish_state(
        &self,
        x: &mut [f64],
        first: &[f64],
        story: Option<&crate::story::StoryContext>,
    ) {
        self.finish_recorded(x, first, story, None);
    }

    /// [`Model::finish_state`], the story read and the state before the interaction block also
    /// recorded in `parts` ([`crate::read_parts`]); the state is the same.
    pub(crate) fn finish_recorded(
        &self,
        x: &mut [f64],
        first: &[f64],
        story: Option<&crate::story::StoryContext>,
        parts: Option<&mut crate::read_parts::ReadParts>,
    ) {
        let mut record = None;
        if let Some(r) = &self.story_read {
            let d = self.d();
            if let Some(ctx) = story {
                // the read is formed on its own and then added (as the corpus kernel forms it,
                // so the two agree bit for bit)
                let mut sr = vec![0.0; d];
                let b = r.weights(first, ctx);
                let acc = r.by_distance(&b, ctx);
                r.add_distances(&acc, &mut sr);
                x[d..2 * d].iter_mut().zip(&sr).for_each(|(a, b)| *a += b);
                record = Some((b, acc, sr));
            } else if parts.is_some() {
                record = Some((Vec::new(), vec![0.0; r.window() * d], vec![0.0; d]));
            }
        }
        if let Some(p) = parts {
            if let Some((b, acc, sr)) = record {
                let slot = |(node, &weight)| crate::route::Slot { node, weight };
                let route = b.iter().enumerate().map(slot).collect();
                p.add(crate::read_parts::ReadSource::Story, &route, acc, sr);
            }
            p.combined = x.to_vec();
        }
        if let Some(b) = &self.interaction {
            b.apply(x);
        }
    }

    /// A position's first-pass state after [`Model::position`] has run for it: kept in `first`
    /// by second-pass models, otherwise formed from the position's read `rt` and state row `x`
    /// (models with a story read have no memory stage, so the role columns follow the read).
    pub(crate) fn first_pass_at(
        &self,
        seq: &[usize],
        t: usize,
        route: &Route,
        rt: &[f64],
        x: &[f64],
        first: &[Vec<f64>],
    ) -> Vec<f64> {
        self.first_pass_at_from(
            crate::token_graph::Reads::Array,
            seq,
            t,
            route,
            rt,
            x,
            first,
        )
    }

    /// [`Model::first_pass_at`] with its reads taken from `reads`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn first_pass_at_from<F: crate::heads::FirstPassRows + ?Sized>(
        &self,
        reads: crate::token_graph::Reads<'_>,
        seq: &[usize],
        t: usize,
        route: &Route,
        rt: &[f64],
        x: &[f64],
        first: &F,
    ) -> Vec<f64> {
        if self.second_pass() {
            first.row(t).to_vec()
        } else {
            self.first_pass_state(reads, seq, route, &x[2 * self.d()..], rt)
        }
    }

    /// Whether interventions and explanations cover this model: one read, decoded directly
    /// (no further heads, contextual values, story read or interaction block).
    pub(crate) fn single_read(&self) -> bool {
        !self.second_pass()
            && self.interaction.is_none()
            && self.story_read.is_none()
            && self.readout_rows.is_none()
    }

    /// Whether reads go beyond one head over one value table (further heads or a contextual
    /// value): such a model keeps first-pass states ([`crate::heads`]).
    pub fn second_pass(&self) -> bool {
        self.context.is_some() || !self.heads.is_empty()
    }

    /// Width of a first-pass state: the read and the role columns.
    pub fn first_pass_width(&self) -> usize {
        self.d() + self.role_width()
    }

    /// The table reads take their vectors from.
    pub fn value_table(&self) -> &Embeddings {
        self.values.as_ref().unwrap_or(&self.embed)
    }

    /// The same model with another value table (same rows and width as the embedding).
    pub fn with_values(mut self, values: Embeddings) -> Self {
        assert_eq!(
            (values.rows(), values.d()),
            (self.embed.rows(), self.embed.d()),
            "a value table has the embedding's shape"
        );
        self.values = Some(values);
        self
    }

    pub fn d(&self) -> usize {
        self.embed.d()
    }
    pub fn v1(&self) -> usize {
        self.readout.v1
    }
    pub fn end(&self) -> usize {
        self.v
    }
    pub fn start(&self) -> usize {
        self.v + 1
    }
    /// State width D.
    pub fn width(&self) -> usize {
        self.readout.din
    }

    pub fn cur(&self, seq: &[usize]) -> Vec<usize> {
        (0..seq.len())
            .map(|t| if t == 0 { self.start() } else { seq[t - 1] })
            .collect()
    }
}
