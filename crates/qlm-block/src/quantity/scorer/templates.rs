//! **Feature templates as data**: which facts of a derivation are joined into a feature's key, and
//! how the words of its sentences are found. The engine knows the facts ([`Flag`], [`Count`]) and
//! how to evaluate a template; the templates, the word lists and every window come from the
//! checkpoint.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// A true-or-false fact of a derivation, its operand or the document.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Flag {
    /// The operand's record is in the question sentence.
    InQuestion,
    /// The operand's record is written as a word.
    AsWord,
    /// The operand's record is in the sentence before the last.
    InLastButOne,
    /// The record's unit is the question's unit, which is not empty.
    UnitIsQuestionUnit,
    /// The subject of the record's sentence is the question's entity (both may be empty).
    SubjectIsEntity,
    /// The same, and it is not empty.
    SubjectIsNamedEntity,
    /// The first operand's record comes before the second's.
    InOrder,
    /// Both operands' records are in one sentence.
    SameSentence,
    /// The sentences of both operands' records have the same subject.
    SameSubject,
    /// The earlier result is the first operand.
    ResultFirst,
    /// The new record comes after every record the earlier result used.
    AfterUsed,
    /// The new record's sentence is not before the latest sentence the earlier result used.
    SentenceInOrder,
    /// The value is within 1e-9 of a whole number.
    Whole,
    Negative,
    /// The document has more than one sentence.
    SeveralSentences,
}

/// A number among the facts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Count {
    Level,
    /// Records the derivation does not use, at most `max_unused`.
    Unused,
    /// The class of the template's word.
    WordClass,
}

/// One part of a feature's key. In a text, `{op}`, `{role}`, `{level}` and `{word}` are replaced.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Part {
    Text(String),
    Flag(Flag),
    Count(Count),
}

/// Whose words a template runs over, once per distinct content word.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Over {
    /// The operand's sentence.
    Sentence,
    Question,
}

/// Which words [`Over`] gives.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Words {
    pub of: Over,
    /// Without the units several records share.
    pub skip_shared_units: bool,
}

/// A feature: its key, once, or once per word.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Template {
    pub key: Vec<Part>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub words: Option<Words>,
    /// Only for an operand in this role.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
}

/// A dense term: the mean vector of some words, against the weights of `blocks[op, role]`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DenseBlock {
    pub op: String,
    pub role: String,
}

/// The first content word after a cue: the cue's words in order (each one of a list), then the
/// first content word within `window` tokens.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cue {
    pub cue: Vec<Vec<String>>,
    pub window: usize,
    /// Keep looking for another cue when no word follows this one.
    pub retry: bool,
}

/// The templates and the word lists a scorer reads.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Templates {
    /// Words that are not content words.
    pub function_words: Vec<String>,
    /// A record's unit: the first content word, not a number, within this many tokens after it.
    pub unit_window: usize,
    /// A unit is shared when at least this many records have it (the question's unit always is).
    pub shared_units: usize,
    pub question_unit: Cue,
    pub question_entity: Cue,
    pub max_unused: usize,
    /// The symbol of each transformation, by its name.
    pub op_symbols: BTreeMap<String, String>,
    /// The roles of an operation's first and second operand, and of the question's dense term.
    pub roles: [String; 3],
    /// A record by itself.
    pub record: Vec<Template>,
    /// An operation over two records.
    pub pair: Vec<Template>,
    /// An operation over an earlier result and a record.
    pub chain: Vec<Template>,
    /// Each record an operation takes, under its role.
    pub operand: Vec<Template>,
    /// Every derivation's value.
    pub value: Vec<Template>,
    /// The weight block of each dense term, in order.
    pub dense: Vec<DenseBlock>,
    /// Keys are hashed into this many weights.
    pub buckets: u32,
}

impl Part {
    fn uses(&self, name: &str) -> bool {
        matches!(self, Part::Text(t) if t.contains(name))
    }
}

impl Templates {
    /// Refuses what would otherwise be read as an absent or false fact.
    pub fn check(&self) -> Result<(), String> {
        if self.buckets == 0 {
            return Err("read policy: buckets must be > 0".into());
        }
        if self.roles[0] == self.roles[1] || self.roles[..2].contains(&self.roles[2]) {
            return Err("read policy: the three roles must differ".into());
        }
        for c in [&self.question_unit, &self.question_entity] {
            if c.cue.is_empty() || c.cue.iter().any(Vec::is_empty) || c.window == 0 {
                return Err("read policy: a cue needs words and a window".into());
            }
        }
        let groups = [
            ("record", &self.record),
            ("pair", &self.pair),
            ("chain", &self.chain),
            ("operand", &self.operand),
            ("value", &self.value),
        ];
        for (group, t) in groups
            .iter()
            .flat_map(|(g, l)| l.iter().map(move |t| (*g, t)))
        {
            self.check_template(group, t)
                .map_err(|e| format!("read policy: a {group} template {e}"))?;
        }
        let mut seen: Vec<_> = self.dense.iter().map(|d| (&d.op, &d.role)).collect();
        seen.sort_unstable();
        if seen.windows(2).any(|w| w[0] == w[1]) {
            return Err("read policy: a dense block is listed twice".into());
        }
        let mut pairs =
            (self.op_symbols.values()).flat_map(|o| self.roles.iter().map(move |r| (o, r)));
        match pairs.find(|(o, r)| !self.dense.iter().any(|d| d.op == **o && d.role == **r)) {
            Some((o, r)) => Err(format!("read policy: no dense block for ({o}, {r})")),
            None if self.dense.len() != self.op_symbols.len() * self.roles.len() => {
                Err("read policy: a dense block names no operation and role".into())
            }
            None => Ok(()),
        }
    }

    fn check_template(&self, group: &str, t: &Template) -> Result<(), String> {
        use Flag::*;
        if t.key.is_empty() {
            return Err("has an empty key".into());
        }
        if (t.role.is_some() && group != "operand")
            || t.role
                .as_ref()
                .is_some_and(|r| !self.roles[..2].contains(r))
        {
            return Err("has a role no operand takes".into());
        }
        let one_record = group == "record" || group == "operand";
        for p in &t.key {
            let ok = match p {
                Part::Text(_) => {
                    (t.words.is_some() || !p.uses("{word}"))
                        && (group == "operand" || !p.uses("{role}"))
                        && (!matches!(group, "record" | "value") || !p.uses("{op}"))
                }
                Part::Flag(f) => match f {
                    InQuestion | AsWord | InLastButOne | UnitIsQuestionUnit | SubjectIsEntity
                    | SubjectIsNamedEntity => one_record,
                    InOrder | SameSentence | SameSubject => group == "pair",
                    ResultFirst | AfterUsed | SentenceInOrder => group == "chain",
                    Whole | Negative => group == "value",
                    SeveralSentences => true,
                },
                Part::Count(Count::WordClass) => t.words.is_some(),
                Part::Count(Count::Unused) => group == "value",
                Part::Count(Count::Level) => true,
            };
            if !ok {
                return Err(format!("reads {p:?}, which it does not have"));
            }
        }
        match t.words {
            Some(w) if w.of == Over::Sentence && !one_record => {
                Err("runs over an operand's sentence, and has no one operand".into())
            }
            _ => Ok(()),
        }
    }
}
