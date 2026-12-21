//! The policy forms one `occurrence_read` section can hold.
//!
//! TEMPORARY EXCEPTION (owner: the engine owner). [`Rules`] is the searched link policy, whose 64-Token limit no
//! language model's documents fit. [`Reuse`] has no evidence that follows a relation between words, so it does not
//! replace it. Exit test: a read of this section that follows such relations passes the frozen WRRU cases at a
//! language model's document length; then the rule form, its search and its Token mask are deleted.
use super::new_words::{self, NewWords};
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
    NewWords(NewWords),
}

impl Form {
    /// The policy a section's config states. A fitted read's model data are arrays, read by the caller.
    pub(crate) fn admitted(
        value: &Value,
        version: u64,
        width: Option<usize>,
    ) -> qlm_format::Result<Self> {
        let form = value.get("version").and_then(Value::as_u64);
        let is = |v: u32| form == Some(u64::from(v));
        let admits = |w: usize| {
            version == qlm_format::VERSION_NATIVE && width.is_none_or(|width| width == w)
        };
        let read = if is(reuse::VERSION) {
            (Reuse::header(value).filter(|r| admits(r.width))).map(Form::Reuse)
        } else if is(new_words::VERSION) {
            (NewWords::header(value).filter(|r| admits(r.width))).map(Form::NewWords)
        } else {
            return Rules::admitted(value, version, width).map(Form::Rules);
        };
        read.ok_or_else(invalid_policy)
    }
    pub(crate) fn to_value(&self) -> serde_json::Result<Value> {
        match self {
            Form::Rules(r) => serde_json::to_value(r),
            Form::Reuse(r) => serde_json::to_value(r),
            Form::NewWords(r) => serde_json::to_value(r),
        }
    }
    pub fn rules(&self) -> Option<&Rules> {
        match self {
            Form::Rules(r) => Some(r),
            Form::Reuse(_) | Form::NewWords(_) => None,
        }
    }
    pub fn rules_mut(&mut self) -> Option<&mut Rules> {
        match self {
            Form::Rules(r) => Some(r),
            Form::Reuse(_) | Form::NewWords(_) => None,
        }
    }
    pub fn text(&self) -> &str {
        match self {
            Form::Rules(r) => &r.text,
            Form::Reuse(r) => &r.text,
            Form::NewWords(r) => &r.text,
        }
    }
    pub(crate) fn check_self(&self) -> Result<(), ReadError> {
        match self {
            Form::Rules(r) => r.check(r.width),
            Form::Reuse(r) => r.check(r.width),
            Form::NewWords(r) => r.check(r.width),
        }
    }
    pub(crate) fn check(&self, width: usize) -> Result<(), ReadError> {
        match self {
            Form::Rules(r) => r.check(width),
            Form::Reuse(r) => r.check(width),
            Form::NewWords(r) => r.check(width),
        }
    }
    pub(crate) fn check_vocab(&self, vocab: &[String]) -> Result<(), ReadError> {
        match self {
            Form::Rules(r) => r.check_vocab(vocab),
            Form::Reuse(r) => r.check_vocab(vocab),
            Form::NewWords(r) => r.check_vocab(vocab),
        }
    }
    pub fn allowance(&self) -> crate::compose::StepAllowance {
        match self {
            Form::Rules(r) => r.allowance(),
            Form::Reuse(r) => r.allowance(),
            Form::NewWords(r) => r.allowance(),
        }
    }
    /// All editable links. The fitted reads write none.
    pub fn links(&self, g: &Graph) -> Result<Vec<(usize, NodeId, NodeId)>, ReadError> {
        self.rules().map_or(Ok(vec![]), |r| r.links(g))
    }
    /// Every occurrence whose word identity an edit can take away or give back: the Token, its form, and whether it
    /// is attached. The rule form does not read identity edges.
    pub fn identities(&self, g: &Graph) -> Result<Vec<(NodeId, NodeId, bool)>, ReadError> {
        match self {
            Form::Rules(_) => Ok(vec![]),
            Form::Reuse(r) => r.identities(g),
            Form::NewWords(r) => r.identities(g),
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
    pub(crate) fn evidence(&self, g: &Graph, row: &[f64]) -> Result<(Vec<f64>, Value), ReadError> {
        match self {
            Form::Rules(r) => {
                let mut paths = Vec::new();
                let out = r.predict(g, row, |w| paths.push(w))?;
                Ok((out, json!({"form": RULES, "paths": paths})))
            }
            Form::Reuse(r) => r.evidence(g, row),
            Form::NewWords(r) => r.evidence(g, row),
        }
    }
    pub(crate) fn operator(&self) -> &dyn Operator {
        match self {
            Form::Rules(r) => r,
            Form::Reuse(r) => r,
            Form::NewWords(r) => r,
        }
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
impl From<NewWords> for Form {
    fn from(r: NewWords) -> Self {
        Form::NewWords(r)
    }
}
