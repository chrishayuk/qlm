//! Sessions of a composition: the document graph's budgets and the composed session over a model.

use super::*;

/// Quantity mentions a pushed id may bring (one per token; a word of several number tokens is bounded by the fallback:
/// a segment with no room is parsed for its read).
const MENTIONS_PER_TOKEN: usize = 1;
/// A mention's edges: from its Token, and to the Result it is.
const EDGES_PER_MENTION: usize = 2;
/// Identity revisions a pushed id may bring (C2, S3 §3): its slot mention's set and its quantity mention's, each a
/// revision node; re-points are interventions, budgeted by the edit that makes them.
const IDENTITY_REVISIONS_PER_TOKEN: usize = 2;
/// Edges per kept numeric node: its links from the Goal and to what it consumed.
const EDGES_PER_KEPT_NODE: usize = 4;
/// Edges the numeric read keeps on each Token whatever its depth (as sized before T3: 2 + 1).
const READ_EDGES_PER_TOKEN: usize = 3;
/// Further edges per Token for each derivation level the read offers.
const EDGES_PER_DERIVATION_LEVEL: usize = 1;
/// Dense values the numeric read keeps on each Token (its weight, key and posterior rows).
const NUMERIC_VALUES_PER_TOKEN: usize = 5;

impl Composition {
    /// Total document limit declared by graph-calls/1, before a caller's tighter cap.
    pub fn graph_call_limit(&self) -> Option<usize> {
        self.graph_calls.as_ref().map(|graph| graph.limit)
    }

    /// A document over `model` (its story session under `policy`), at most `max_tokens` ids.
    /// A numeric read requires a scorer declared by the composition.
    pub fn session<M: Deref<Target = Model> + Clone>(
        &self,
        model: M,
        policy: Policy,
        max_tokens: usize,
    ) -> Result<ComposedSession<M>, String> {
        self.try_session(model, policy, max_tokens)
            .map_err(|e| e.to_string())
    }

    /// As [`Composition::session`] with a typed refusal for missing derivation data.
    pub fn try_session<M: Deref<Target = Model> + Clone>(
        &self,
        model: M,
        policy: Policy,
        max_tokens: usize,
    ) -> Result<ComposedSession<M>, NumericConfigError> {
        self.build_session(model, policy, max_tokens, None)
    }

    /// Comparison hook only for the crate's own integration fixtures.
    #[cfg(feature = "reconstruct-fault")]
    pub fn session_with<M: Deref<Target = Model> + Clone>(
        &self,
        model: M,
        policy: Policy,
        max_tokens: usize,
        read_policy: Option<Box<dyn ReadPolicy>>,
    ) -> Result<ComposedSession<M>, String> {
        self.build_session(model, policy, max_tokens, read_policy)
            .map_err(|e| e.to_string())
    }

    /// One graph per document: the base story session writes its Token and Sentence nodes (with
    /// their addressing and value rows) into the document's working graph, whose budgets cover
    /// them ([`crate::token_graph::budgets`]) beside the stages' state.
    fn build_session<M: Deref<Target = Model> + Clone>(
        &self,
        model: M,
        policy: Policy,
        max_tokens: usize,
        read_policy: Option<Box<dyn ReadPolicy>>,
    ) -> Result<ComposedSession<M>, NumericConfigError> {
        let max_tokens = if let Some(graph) = &self.graph_calls {
            if graph.declaration.origin() != Some(model.id.as_str())
                || self.checkpoint.as_deref() != Some(model.id.as_str())
                || model.id.is_empty()
                || model.derivation.is_some()
            {
                return Err("graph calls require the declared model checkpoint"
                    .to_string()
                    .into());
            }
            max_tokens.min(graph.limit)
        } else {
            max_tokens
        };
        if model.v1() != self.v1 {
            return Err(format!(
                "the composition covers {} ids, the model {}",
                self.v1,
                model.v1()
            )
            .into());
        }
        if model.end() != self.config.end as usize {
            return Err(format!(
                "the composition's end token is {}, the model's {}",
                self.config.end,
                model.end()
            )
            .into());
        }
        let end = self.config.end;
        let (stages, complete) = self.order();
        let (stages, complete) = {
            let (mut stages, mut complete) = (stages, complete);
            for placed in stages.iter_mut().chain(&mut complete) {
                match (&mut placed.op, self.graph_calls.is_some()) {
                    (StepOperator::Invocation(op), true) => {
                        std::sync::Arc::make_mut(op).bind_limit(max_tokens)
                    }
                    (StepOperator::Invocation(_), false) | (_, true) => {
                        return Err("detached graph invocation".to_string().into())
                    }
                    (StepOperator::Other(op), false) if op.needs_declaration() => {
                        return Err("detached graph invocation".to_string().into())
                    }
                    _ => {}
                }
            }
            (stages, complete)
        };
        let spell = self.spell_step.clone();
        let own_policy = (!self.top.is_empty()).then_some(read_policy.is_none());
        let mut read_policy = read_policy;
        let mut numeric = None;
        for c in &self.top {
            let own = || Some(Box::new(TemplateScorer::new(self.data.scorer.clone()?)) as _);
            let p: Box<dyn ReadPolicy> = (read_policy.take().or_else(own))
                .ok_or(NumericConfigError::MissingDerivationPolicy)?;
            let step = NumericStep::from_bound(
                c.clone(),
                self.numeric_read.clone().expect("checked"),
                spell
                    .clone()
                    .expect("checked: the numeric read needs spell"),
                end,
                self.slot_step.is_some(),
            )?;
            numeric = Some((Arc::new(step), p));
        }
        if read_policy.is_some() {
            return Err("a derivation policy for a composition without a numeric read".into());
        }
        let sources = session::Sources {
            composition: self.checkpoint.clone(),
            own_policy,
            acquired_execution: self.acquired_execution(),
            contracts: (self.top.iter())
                .flat_map(|c| &c.derive.capabilities)
                .filter_map(|c| c.contract.as_ref().map(|p| p.id.to_string()))
                .collect(),
        };
        // the one construction path: this session and every reconstruction of it are assembled from the recipe,
        // which keeps the read policy's initial state
        let recipe = reconstruct::Recipe {
            model: model.clone(),
            policy: policy.clone(),
            max_tokens,
            budgets: self.document_budgets(&model, max_tokens),
            lexicon: self.lexicon.clone(),
            form_limits: self.form_limits(max_tokens),
            capabilities: self.capabilities.clone(),
            exact: self.data.exact.clone(),
            stages,
            complete,
            spell,
            numeric: (numeric.as_ref()).map(
                |(step, p): &(Arc<NumericStep>, Box<dyn ReadPolicy>)| (step.clone(), p.initial()),
            ),
            sources,
            admission: Default::default(),
        };
        std::rc::Rc::new(recipe)
            .assemble(numeric)
            .map_err(Into::into)
    }

    fn form_limits(&self, max_tokens: usize) -> FormLimits {
        (self.form_limits)
            .unwrap_or_else(|| FormLimits::for_document(max_tokens, self.lexicon.longest_word()))
    }

    /// The budgets of a session's document graph over `model`, for `max_tokens` pushed ids: the base story's, each
    /// stage's, and the numeric read's offers and quantity mentions.
    fn document_budgets(&self, model: &Model, max_tokens: usize) -> crate::state::StateBudgets {
        // a pushed id writes at most one forward and one reverse slot version
        const SLOT_WRITES_PER_TOKEN: usize = 2;
        // The numeric read's offers: each read keeps its Goal, its records and every derived Result (an expired
        // Result stays as a node). The checkpoint's declared budget, or one read per pushed id over the widest frame.
        let mut budgets = session::document_budgets(max_tokens);
        for c in &self.top {
            let widest = (self.data.numeric.as_ref()).map_or(0, |n| n.lexicon.frame_window);
            let nodes = (c.max_offered)
                .unwrap_or(max_tokens.saturating_mul(numeric::kept_per_read(&c.derive, widest)));
            budgets.max_nodes = budgets.max_nodes.saturating_add(nodes);
            // per node: its links from the Goal and to what it consumed; per Token: the step's rows and edges
            let per_token = READ_EDGES_PER_TOKEN + c.derive.depth * EDGES_PER_DERIVATION_LEVEL;
            budgets.max_edges = (budgets.max_edges)
                .saturating_add(nodes.saturating_mul(EDGES_PER_KEPT_NODE))
                .saturating_add(max_tokens.saturating_mul(per_token));
            budgets.max_dense_values = (budgets.max_dense_values)
                .saturating_add(max_tokens.saturating_mul(NUMERIC_VALUES_PER_TOKEN));
            // the frame's quantity mentions (T3), written once: at most one node per token of a pushed word, with
            // its mentions edge and at most one identity edge
            budgets.max_nodes =
                (budgets.max_nodes).saturating_add(max_tokens.saturating_mul(MENTIONS_PER_TOKEN));
            budgets.max_edges = (budgets.max_edges)
                .saturating_add(max_tokens.saturating_mul(MENTIONS_PER_TOKEN * EDGES_PER_MENTION));
        }
        // the identity revisions written at mention time
        budgets.max_nodes = (budgets.max_nodes)
            .saturating_add(max_tokens.saturating_mul(IDENTITY_REVISIONS_PER_TOKEN));
        // One Capability node per library capability: the budget grows by exactly the library's size.
        if let Some(l) = &self.capabilities {
            budgets.max_nodes = budgets.max_nodes.saturating_add(l.len());
        }
        // The base story's Token and Sentence nodes and their rows.
        let mut tokens = token_graph::budgets(max_tokens, token_graph::row_width(model));
        // Reserve sequence room once, after all existing section maxima.
        tokens.max_edges = 0;
        budgets = token_graph::add_budgets(budgets, tokens);
        // what the distribution steps keep on each Token node
        let (values, edges) = steps::token_room(steps::steps_of(&self.data.order));
        budgets.max_dense_values =
            (budgets.max_dense_values).saturating_add(max_tokens.saturating_mul(values));
        budgets.max_edges = budgets.max_edges.saturating_add(edges);
        if let Some(s) = &self.slot_step {
            // Each span value writes at most one version of a forward and one of a reverse slot: a version node
            // each (retired ones stay), holding its holder, value, predecessor and retirement edges.
            budgets.max_nodes = budgets
                .max_nodes
                .saturating_add(max_tokens.saturating_mul(SLOT_WRITES_PER_TOKEN));
            budgets.max_edges = budgets.max_edges.max(crate::slots::VERSION_EDGES);
            let room = crate::cycle::Operator::token_room(&**s);
            budgets.max_edges = budgets.max_edges.saturating_add(room.1);
            // a mention's Entity introduced beside its namesakes when its Token is written, and the support nodes of a
            // read that marginalises (at most one per assignment and value namesake): none under one candidate
            let p = s.identity();
            let per_token =
                usize::from(p.introduced_beside > 0.0).saturating_add(match p.max_assignments {
                    1 => 0,
                    n => n.saturating_mul(p.max_candidates),
                });
            budgets.max_nodes = budgets
                .max_nodes
                .saturating_add(max_tokens.saturating_mul(per_token));
        }
        // the spelled words' rows on their Token nodes
        if let Some(s) = &self.spell_step {
            budgets.max_dense_values =
                (budgets.max_dense_values).saturating_add(s.document_room(max_tokens));
        }
        budgets.max_edges = budgets
            .max_edges
            .saturating_add(token_graph::SEQUENCE_EDGES)
            .saturating_add(crate::lexical::FORM_EDGES);
        // the lexical forms have room of their own: they take none of the other populations'
        budgets.max_nodes =
            (budgets.max_nodes).saturating_add(self.form_limits(max_tokens).max_forms);
        budgets
    }
}
