//! The logged edit route every graph edit goes through ([`super::ComposedSession::apply_graph_edit`]): refused after a
//! failed push, while the graph is borrowed and on a graph without budgets ([`EditRouteError`]), checked before
//! anything is written; an applied edit is logged under the record's interventions ([`super::graph_edit::RECORD_KEY`])
//! and its nodes marked ([`NODE_MARK`]), and the session's caches at the position are dropped.

use super::edit_request::GraphEditError;
use super::graph_edit::{GraphEdit, NODE_MARK};
use qlm_alu::Value;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Graph, StateError};

/// Why the logged edit route refused an edit, whatever the edit: before it was checked (nothing changed), or after it
/// was applied and logged when a node it edited could not be marked (the session then ends).
#[derive(Clone, Debug, PartialEq)]
pub enum EditRouteError {
    /// The session has ended ([`super::BROKEN`]): a failed request could not be rolled back (an engine fault, never a
    /// valid input's: a step that panicked, or a replay of the committed transitions that was refused).
    SessionEnded,
    /// The graph is borrowed: a push or a read is in progress.
    GraphBorrowed,
    /// The graph has no budgets (every write needs them).
    NoBudgets,
    /// Edit `index` was applied and logged, but its node `node` could not be marked ([`NODE_MARK`]).
    NotMarked {
        index: usize,
        node: NodeId,
        error: StateError,
    },
    /// The form of the word a Token edit replaced could not be kept ([`crate::lexical`]).
    Form(crate::lexical::FormRefusal),
}

impl std::fmt::Display for EditRouteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EditRouteError::SessionEnded => f.write_str("a graph edit after the session ended (a failed request could not be rolled back)"),
            EditRouteError::GraphBorrowed => f.write_str("a graph edit during a push or a read"),
            EditRouteError::NoBudgets => f.write_str("a graph edit on a graph without budgets"),
            EditRouteError::Form(e) => write!(f, "the replaced word's form: {e}"),
            EditRouteError::NotMarked { index, node, error } => write!(
                f,
                "graph edit {index} applied and logged, but not marked: marking edited node {node}: {error:?}"
            ),
        }
    }
}

impl std::error::Error for EditRouteError {}

/// Whether marks can be written to `g` at all: it has budgets (every write needs them). Each mark goes to a node the
/// edit itself has just written under the same checks (`scope`, `writable`), so once an edit succeeds its marks can be
/// written.
fn markable(g: &Graph) -> Result<(), EditRouteError> {
    match g.state_budgets() {
        Some(_) => Ok(()),
        None => Err(EditRouteError::NoBudgets),
    }
}

/// Marks `nodes` with the index of their edit; refused with the node that could not be marked.
pub(super) fn mark(
    g: &mut Graph,
    nodes: &[NodeId],
    index: usize,
) -> Result<(), (NodeId, StateError)> {
    let (t, v) = (g.types.id(NODE_MARK), Value::int(index as i64));
    for &n in nodes {
        g.set_attr(n, t, v.clone()).map_err(|e| (n, e))?;
    }
    Ok(())
}

/// Logs an applied edit, then marks its nodes with `mark`: the edit is in the log before anything else can fail, so an
/// applied edit is never unlogged (and the session, having edits, makes no fitting rows). A marking failure is an
/// error naming the logged edit.
pub(super) fn log_and_mark(
    log: &mut Vec<GraphEdit>,
    g: &mut Graph,
    done: GraphEdit,
    mark: impl FnOnce(&mut Graph, &[NodeId], usize) -> Result<(), (NodeId, StateError)>,
) -> Result<(), EditRouteError> {
    let (index, nodes) = (log.len(), done.nodes());
    log.push(done);
    mark(g, &nodes, index).map_err(|(node, error)| EditRouteError::NotMarked { index, node, error })
}

impl<M: std::ops::Deref<Target = crate::Model> + Clone> super::ComposedSession<M> {
    /// Refused once the session has ended ([`super::BROKEN`]).
    pub(super) fn editable(&self) -> Result<(), EditRouteError> {
        match self.broken() {
            true => Err(EditRouteError::SessionEnded),
            false => Ok(()),
        }
    }

    /// Applies one edit to the document's graph, logs it, then marks the nodes it edited ([`NODE_MARK`]). Refused
    /// after a failed push, while the graph is borrowed (a push or a read in progress), and on a graph without budgets
    /// (checked before anything is written). Every node marked was written by the edit under the same checks, so the
    /// mark cannot fail after the edit. The edit's own refusal is returned as it is (an edit is one write list: a
    /// refused edit changed nothing). A marking failure after the edit marks the session incomplete, and the
    /// request's transition ([`super::ComposedSession::transition`]) rolls it back to its committed transitions:
    /// refused with nothing changed.
    pub(super) fn edit_graph(
        &mut self,
        edit: impl FnOnce(&mut Graph) -> Result<GraphEdit, GraphEditError>,
    ) -> Result<(), GraphEditError> {
        self.editable()?;
        let shared = self.document().shared();
        let mut g = (shared.try_borrow_mut()).map_err(|_| EditRouteError::GraphBorrowed)?;
        markable(&g)?;
        let done = edit(&mut g)?;
        // the edit is on the graph: the distributions already read at this position are not (they are read again)
        self.forget_position();
        #[cfg(feature = "reconstruct-fault")]
        if std::mem::take(&mut self.mark_fault) {
            let nodes = done.nodes();
            let out = log_and_mark(&mut self.graph_edits, &mut g, done, |_, _, _| {
                Err((
                    nodes.first().copied().unwrap_or_default(),
                    StateError::Malformed("injected"),
                ))
            });
            self.incomplete = true;
            return Err(out.expect_err("the injected fault refuses").into());
        }
        let out = log_and_mark(&mut self.graph_edits, &mut g, done, mark);
        if out.is_err() {
            self.incomplete = true;
        }
        Ok(out?)
    }
}

impl<M: std::ops::Deref<Target = crate::Model> + Clone> super::ComposedSession<M> {
    /// Logs and marks a Token edit a reconstruction made (its word was pushed), keeps the replaced word's form, and
    /// commits the edit to the session's log.
    pub(super) fn log_token_edit(
        &mut self,
        edit: super::reconstruct::LoggedEdit,
        record: GraphEdit,
    ) -> Result<(), EditRouteError> {
        let start = (
            self.document().graph().len(),
            self.document().graph().token_nodes().len(),
        );
        {
            let shared = self.document().shared();
            let mut g = (shared.try_borrow_mut()).map_err(|_| EditRouteError::GraphBorrowed)?;
            markable(&g)?;
            let replaced = match &record {
                // a word without an identity had no form to keep
                &GraphEdit::TokenSet { old, .. } => self.recipe.lexicon.of_id(old).ok(),
                _ => None,
            };
            log_and_mark(&mut self.graph_edits, &mut g, record, mark)?;
            if let Some(word) = replaced {
                crate::lexical::retire_unused(&mut g, &word, self.recipe.form_limits)
                    .map_err(EditRouteError::Form)?;
            }
        }
        self.forget_position();
        let index = self.graph_edits.len() - 1;
        self.commit(
            super::reconstruct::Transition::Intervention {
                edit,
                record: index,
            },
            start,
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qlm_wgraph::StateBudgets;

    fn bare() -> Graph {
        Graph::new(&[], vec![], vec![], 0, true, qlm_wgraph::Predict::Final)
    }

    fn graph() -> Graph {
        let mut g = bare();
        g.set_state_budgets(StateBudgets {
            max_nodes: 8,
            max_edges: 8,
            max_dense_values: 0,
        });
        g
    }

    /// An injected marking failure: the edit stays logged (never unlogged), and the error names it.
    #[test]
    fn a_failed_mark_leaves_the_edit_logged() {
        let mut g = graph();
        let mut log = Vec::new();
        let edit = GraphEdit::SlotClear {
            key: 1,
            class: 0,
            old: 2,
            node: 0,
        };
        let error = StateError::Malformed("injected");
        let e = log_and_mark(&mut log, &mut g, edit.clone(), |_, _, _| {
            Err((0, error.clone()))
        })
        .unwrap_err();
        assert_eq!(
            e,
            EditRouteError::NotMarked {
                index: 0,
                node: 0,
                error
            }
        );
        assert_eq!(
            e.to_string(),
            "graph edit 0 applied and logged, but not marked: marking edited node 0: Malformed(\"injected\")"
        );
        assert_eq!(log, [edit]);
    }

    #[test]
    fn marks_need_budgets() {
        assert_eq!(markable(&bare()), Err(EditRouteError::NoBudgets));
        assert!(markable(&graph()).is_ok());
    }

    /// Each route refusal's text, byte for byte the text the edit route gave before it was typed.
    #[test]
    fn each_route_refusal_says_what_it_said() {
        let cases = [
            (
                EditRouteError::SessionEnded,
                "a graph edit after the session ended (a failed request could not be rolled back)",
            ),
            (
                EditRouteError::GraphBorrowed,
                "a graph edit during a push or a read",
            ),
            (
                EditRouteError::NoBudgets,
                "a graph edit on a graph without budgets",
            ),
        ];
        for (e, want) in cases {
            assert_eq!(e.to_string(), want);
        }
    }
}
