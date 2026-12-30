//! The whole text as one prediction reads it: which Form each Token is an occurrence of, and which Sentence and
//! Clause hold it. It is read from one commit, for one prediction, and dropped with it.
use super::{CLAUSE, HOLDS, IS, TEXT};
use crate::lexical::Rows;
use knotrail::ordered2::Graph;
use knotrail::{Error, Id};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Token {
    pub id: Id,
    /// None for a word that has no lexical identity, and for the word that ends a Sentence.
    pub form: Option<Id>,
    /// Which Sentence holds it, by its place in the Text.
    pub sentence: usize,
    pub ends: bool,
}

pub(crate) struct Seen {
    pub tokens: Vec<Token>,
    /// Where the open Sentence starts.
    pub open: usize,
    pub sentences: usize,
    /// Each Clause of the completed Sentences with the Tokens it holds, in the order of the text.
    pub clauses: Vec<(Id, Vec<Id>)>,
}

impl Seen {
    pub fn read(g: &Graph<'_>) -> Result<Self, Error> {
        let rows = g.rows()?;
        let text = rows.row(TEXT)?;
        let held: Vec<Id> = targets(text.uses(), HOLDS).collect();
        let mut seen = Seen {
            tokens: vec![],
            open: 0,
            sentences: held.len(),
            clauses: vec![],
        };
        for (sentence, &id) in held.iter().enumerate() {
            seen.open = seen.tokens.len();
            let row = rows.row(id)?;
            for token in targets(row.uses(), HOLDS) {
                let form = targets(rows.row(token)?.uses(), IS).next();
                seen.tokens.push(Token {
                    id: token,
                    form,
                    sentence,
                    ends: false,
                });
            }
            if let (true, Some(last)) = (sentence + 1 < held.len(), seen.tokens.last_mut()) {
                last.ends = true;
            }
            for clause in targets(row.uses(), CLAUSE) {
                let words = targets(rows.row(clause)?.uses(), HOLDS).collect();
                seen.clauses.push((clause, words));
            }
        }
        Ok(seen)
    }

    /// The places of each Form's occurrences.
    pub fn uses(&self) -> BTreeMap<Id, Vec<usize>> {
        let mut uses: BTreeMap<Id, Vec<usize>> = BTreeMap::new();
        for (at, token) in self.tokens.iter().enumerate() {
            if let Some(form) = token.form {
                uses.entry(form).or_default().push(at);
            }
        }
        uses
    }

    /// How many Tokens just before place `at` say the same as those just before the pending position, `most` at most,
    /// and whether a Sentence ends among them.
    pub fn matched(&self, at: usize, most: usize) -> (usize, bool) {
        let (before, last) = (self.tokens[..at].iter().rev(), self.tokens.iter().rev());
        let same = |(a, b): &(&Token, &Token)| {
            a.ends == b.ends && (a.ends || a.form.is_some() && a.form == b.form)
        };
        let run = before.zip(last).take(most).take_while(same);
        run.fold((0, false), |(n, ends), (a, _)| (n + 1, ends || a.ends))
    }
}

/// The targets of the uses with this role, in the order of the row.
pub(crate) fn targets<'a>(
    uses: &'a [knotrail::ordered2::Outgoing<'_>],
    role: &'a str,
) -> impl Iterator<Item = Id> + 'a {
    uses.iter()
        .filter(move |u| u.record.label == role)
        .map(|u| u.target)
}

/// The Form of a vocabulary row. The frozen model names it, so no index of Forms is kept. Text identities count up
/// from 1 and never reach this half.
pub(crate) fn form(row: u32) -> Id {
    1 << 63 | u64::from(row)
}

pub(crate) fn row_of(form: Id) -> Option<u32> {
    (form >> 63 == 1)
        .then(|| u32::try_from(form & !(1 << 63)).ok())
        .flatten()
}

/// Which rows of the vocabulary are words with an identity of their own.
pub(crate) fn named(rows: &Rows, vocab: &[String]) -> Vec<bool> {
    vocab.iter().map(|w| rows.of_word(w).is_some()).collect()
}
