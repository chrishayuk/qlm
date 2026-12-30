//! What the parameters of the read policy mean, as data that the engine executes ([`crate::quantity::scorer`]). With it a
//! numeric read needs no registered policy.
use super::{Parameter, ReadPolicySection};
use crate::cycle::PolicyIdentity;
use crate::quantity::scorer::{ScorerData, ScorerParams, Templates};
use serde::{Deserialize, Serialize};

/// The `read_policy` parameters that hold the scorer's, by name.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScorerParamNames {
    pub theta: String,
    pub dense: String,
    pub word_classes: String,
    pub word_vectors: String,
}

/// The templates and the names of the parameters they are scored with.
#[derive(Clone, Debug, PartialEq)]
pub struct ReadTemplates {
    pub params: ScorerParamNames,
    pub templates: Templates,
}

impl ReadTemplates {
    /// The scorer of the policy's parameters, over a vocabulary and the numeric read's
    /// number words.
    pub fn scorer<'a>(
        &self,
        policy: &ReadPolicySection,
        vocab: &[String],
        number_words: impl IntoIterator<Item = &'a String>,
    ) -> std::result::Result<ScorerData, String> {
        let get = |n: &str| {
            (policy.param(n)).ok_or_else(|| format!("the read policy has no parameter {n:?}"))
        };
        let table = |n: &str| match get(n) {
            Ok(a) if a.shape.len() == 2 => Ok(a),
            Ok(a) => Err(format!(
                "parameter {n:?} has shape {:?}, not a table",
                a.shape
            )),
            Err(e) => Err(e),
        };
        let p = &self.params;
        let (dense, vectors) = (table(&p.dense)?, table(&p.word_vectors)?);
        if dense.shape[0] != self.templates.dense.len() {
            return Err(format!(
                "the dense weights have {} rows for {} template blocks",
                dense.shape[0],
                self.templates.dense.len()
            ));
        }
        if dense.shape[1] != vectors.shape[1] {
            return Err(format!(
                "the dense weights are {} wide, the word vectors {}",
                dense.shape[1], vectors.shape[1]
            ));
        }
        let params = ScorerParams {
            theta: get(&p.theta)?.data.clone(),
            dense: dense.data.clone(),
            dim: dense.shape[1],
            word_classes: whole(&p.word_classes, get(&p.word_classes)?)?,
            word_vectors: vectors.data.clone(),
        };
        ScorerData::new(
            PolicyIdentity::Section(policy.content_id()),
            self.templates.clone(),
            params,
            vocab,
            number_words,
        )
    }
}

fn whole(name: &str, a: &Parameter) -> std::result::Result<Vec<i64>, String> {
    (a.data.iter())
        .map(|&x| match x as i64 {
            i if i as f64 == x && x.abs() < 9e15 => Ok(i),
            _ => Err(format!("parameter {name:?}: {x} is not a class")),
        })
        .collect()
}
