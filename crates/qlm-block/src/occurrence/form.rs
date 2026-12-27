//! The policy forms one `occurrence_read` section can hold.
//!
//! TEMPORARY EXCEPTION (owner: the engine owner). [`Rules`] is the searched link policy, whose 64-Token limit no
//! language model's documents fit. [`Reuse`] has no evidence that follows a relation between words, so it does not
//! replace it. Exit test: a read of this section that follows such relations passes the frozen WRRU cases at a
//! language model's document length; then delete the rule form and its search. DB-41 tracks this
//! exit. The destination mask has already been removed. [`Program`] states such relations as model data, but no search
//! acquires one yet, so it does not meet the exit test.
use super::program::{self, Program};
use super::reuse::{self, Reuse};
use super::{invalid_policy, Change, Read as Rules, ReadError, Refusal};
use crate::cycle::Operator;
use qlm_wgraph::{basics::NodeId, Graph};
use serde_json::{json, Value};

/// What evidence calls the rule form.
const RULES: &str = "rules";

#[derive(Clone, Debug, PartialEq)]
pub enum Form {
    Rules(Rules),
    Reuse(Reuse),
    Program(Program),
}

impl Form {
    /// The policy a section's config states. A reuse policy's rarity table is an array, read by the caller.
    pub(crate) fn admitted(
        value: &Value,
        version: u64,
        width: Option<usize>,
    ) -> qlm_format::Result<Self> {
        let form = value.get("version").and_then(Value::as_u64);
        let found = match form {
            Some(v)
                if [reuse::VERSION, reuse::VERSION_DECLARED]
                    .map(u64::from)
                    .contains(&v) =>
            {
                Reuse::header(value).map(Form::Reuse)
            }
            Some(v) if v == u64::from(program::VERSION) => {
                Program::header(value).map(Form::Program)
            }
            _ => return Rules::admitted(value, version, width).map(Form::Rules),
        };
        found
            .filter(|f| {
                version == qlm_format::VERSION_NATIVE && width.is_none_or(|w| w == f.width())
            })
            .ok_or_else(invalid_policy)
    }
    pub(crate) fn to_value(&self) -> serde_json::Result<Value> {
        match self {
            Form::Rules(r) => serde_json::to_value(r),
            Form::Reuse(r) => serde_json::to_value(r),
            Form::Program(r) => serde_json::to_value(r),
        }
    }
    pub fn rules(&self) -> Option<&Rules> {
        match self {
            Form::Rules(r) => Some(r),
            Form::Reuse(_) | Form::Program(_) => None,
        }
    }
    /// Whether the form gives every surface of a prompt a row of its own ([`Form::bind_prefix`]). The reuse form
    /// leaves a new one unresolved instead.
    pub(crate) fn binds(&self) -> bool {
        !matches!(self, Form::Reuse(_))
    }
    /// Whether the form runs an operation of the checkpoint's capability library.
    pub(crate) fn runs_a_capability(&self) -> bool {
        matches!(self, Form::Program(_))
    }
    pub(crate) fn width(&self) -> usize {
        match self {
            Form::Rules(r) => r.width,
            Form::Reuse(r) => r.width,
            Form::Program(r) => r.width,
        }
    }
    pub(crate) fn max_tokens(&self) -> usize {
        match self {
            Form::Rules(r) => r.max_tokens,
            Form::Reuse(r) => r.max_tokens,
            Form::Program(r) => r.max_tokens,
        }
    }
    pub fn rules_mut(&mut self) -> Option<&mut Rules> {
        match self {
            Form::Rules(r) => Some(r),
            Form::Reuse(_) | Form::Program(_) => None,
        }
    }
    pub fn text(&self) -> &str {
        match self {
            Form::Rules(r) => &r.text,
            Form::Reuse(r) => &r.text,
            Form::Program(r) => &r.text,
        }
    }
    pub(crate) fn check_self(&self) -> Result<(), ReadError> {
        self.check(self.width())
    }
    pub(crate) fn check(&self, width: usize) -> Result<(), ReadError> {
        match self {
            Form::Rules(r) => r.check(width),
            Form::Reuse(r) => r.check(width),
            Form::Program(r) => r.check(width),
        }
    }
    pub(crate) fn check_vocab(&self, vocab: &[String]) -> Result<(), ReadError> {
        match self {
            Form::Reuse(r) => r.check_vocab(vocab),
            Form::Rules(_) | Form::Program(_) => {
                self.check(vocab.len() + 1)?;
                super::lexicon::check_vocab(self.text(), vocab)
            }
        }
    }
    pub fn allowance(&self) -> crate::compose::StepAllowance {
        self.operator().requirements().0
    }
    /// All editable links. Only the rule form writes any.
    pub fn links(&self, g: &Graph) -> Result<Vec<(usize, NodeId, NodeId)>, ReadError> {
        self.rules().map_or(Ok(vec![]), |r| r.links(g))
    }
    /// Every occurrence whose word identity an edit can take away or give back: the Token, its form, and whether it
    /// is attached. The rule form does not read identity edges.
    pub fn identities(&self, g: &Graph) -> Result<Vec<(NodeId, NodeId, bool)>, ReadError> {
        match self {
            Form::Rules(_) => Ok(vec![]),
            Form::Reuse(_) | Form::Program(_) => {
                super::witness::identities(g, self.width(), self.max_tokens())
            }
        }
    }
    pub(crate) fn edit(
        &self,
        g: &mut Graph,
        distance: usize,
        changes: &[Change<NodeId>],
    ) -> Result<(), Refusal> {
        let rules = self.rules().ok_or(Refusal::Undeclared)?;
        rules.edit(g, distance, changes)
    }
    pub(crate) fn evidence(
        &self,
        g: &Graph,
        row: &[f64],
        visit: &mut crate::cycle::selection::Visit<'_>,
    ) -> Result<(Vec<f64>, Value), ReadError> {
        match self {
            Form::Rules(r) => {
                let mut paths = Vec::new();
                let out = r.predict(g, row, |w| paths.push(w))?;
                Ok((out, json!({"form": RULES, "paths": paths})))
            }
            Form::Reuse(r) => r.evidence(g, row),
            Form::Program(r) => r.evidence(g, row, visit),
        }
    }
    pub(crate) fn operator(&self) -> &dyn Operator {
        match self {
            Form::Rules(r) => r,
            Form::Reuse(r) => r,
            Form::Program(r) => r,
        }
    }
}
impl From<Program> for Form {
    fn from(r: Program) -> Self {
        Form::Program(r)
    }
}
impl From<Rules> for Form {
    fn from(r: Rules) -> Self {
        Form::Rules(r)
    }
}
impl From<Reuse> for Form {
    fn from(r: Reuse) -> Self {
        Form::Reuse(r)
    }
}
