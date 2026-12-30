//! Sessions of a composition: the document graph's budgets and the composed session over a model.

use super::*;
use crate::lexical::FormLimits;

/// Identity revisions a pushed id may bring: each re-statement of what a mention is adds a revision node.
const IDENTITY_REVISIONS_PER_TOKEN: usize = 2;
impl Composition {
    /// Total document limit declared by graph-calls/1, before a caller's tighter cap.
    pub fn graph_call_limit(&self) -> Option<usize> {
        self.graph_calls.as_ref().map(|graph| graph.limit)
    }

    /// A document over `model` (its story session under `policy`), at most `max_tokens` ids.
    pub fn session<M: Deref<Target = Model> + Clone>(
        &self,
        model: M,
        policy: Policy,
        max_tokens: usize,
    ) -> Result<ComposedSession<M>, String> {
        self.build_session(model, policy, max_tokens)
    }

    /// One graph per document: the base story session writes its Token and Sentence nodes (with
    /// their addressing and value rows) into the document's working graph, whose budgets cover
    /// them ([`crate::token_graph::budgets`]) beside the stages' state.
    fn build_session<M: Deref<Target = Model> + Clone>(
        &self,
        model: M,
        policy: Policy,
        max_tokens: usize,
    ) -> Result<ComposedSession<M>, String> {
        let max_tokens = if let Some(graph) = &self.graph_calls {
            if graph.declaration.origin() != Some(model.id.as_str())
                || self.saved_as.as_deref() != Some(model.id.as_str())
                || model.id.is_empty()
                || model.derivation.is_some()
            {
                return Err("graph calls require the declared model".into());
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
            ));
        }
        if model.end() != self.config.end as usize {
            return Err(format!(
                "the composition's end token is {}, the model's {}",
                self.config.end,
                model.end()
            ));
        }
        let (stages, complete) = self.order();
        let (stages, complete) = {
            let (mut stages, mut complete) = (stages, complete);
            for placed in stages.iter_mut().chain(&mut complete) {
                match (&mut placed.op, self.graph_calls.is_some()) {
                    (StepOperator::Invocation(op), true) => {
                        std::sync::Arc::make_mut(op).bind_limit(max_tokens)
                    }
                    (StepOperator::Invocation(_), false) | (_, true) => {
                        return Err("detached graph invocation".into())
                    }
                    (StepOperator::Other(op), false) if op.needs_declaration() => {
                        return Err("detached graph invocation".into())
                    }
                    _ => {}
                }
            }
            (stages, complete)
        };
        let sources = session::Sources {
            composition: self.saved_as.clone(),
            acquired_execution: self.acquired_execution(),
        };
        // the one construction path: this session and every reconstruction of it are assembled from the recipe
        let recipe = reconstruct::Recipe {
            model: model.clone(),
            policy: policy.clone(),
            max_tokens,
            budgets: self.document_budgets(&model, max_tokens),
            lexicon: self.lexicon.clone(),
            form_limits: self.form_limits(max_tokens),
            capabilities: self.capabilities.clone(),
            stages,
            complete,
            sources,
        };
        std::rc::Rc::new(recipe).assemble()
    }

    fn form_limits(&self, max_tokens: usize) -> FormLimits {
        FormLimits::for_document(max_tokens, self.lexicon.longest_word())
    }

    /// The budgets of a session's document graph over `model`, for `max_tokens` pushed ids: the base story's and each
    /// stage's.
    fn document_budgets(&self, model: &Model, max_tokens: usize) -> crate::state::StateBudgets {
        let mut budgets = session::document_budgets(max_tokens);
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
