//! **A text as a Knotrail graph.** The Text holds its Sentences and a Sentence holds its Tokens, each in one ordered
//! row, so the order of the text is the order of the rows and nothing else says it. Every push is one commit, and a
//! reader opens the commit it reads. To take a push back is to go on from the commit before it.
//!
//! This module has no graph of its own: it says which occurrences and uses a text is made of, and hands out
//! [`knotrail::ordered2::Graph`].
use knotrail::ordered2::{commit, Body, EdgeDecl, Edit, Graph, Store, Value};
use knotrail::{Error, Id, Pin};

mod block;

/// The one Text of a session.
pub const TEXT: Id = 1;
/// A Text's use of a Sentence, and a Sentence's of a Token.
pub const HOLDS: &str = "holds";
/// A Token's word.
pub const WORD: &str = "word";

/// A text being read or written: the commits so far and the one it is at.
pub struct Text {
    store: Store<'static>,
    at: Pin,
    /// The next unused identity, of an occurrence or a use.
    next: Id,
}

/// Where the next Token goes: the last Sentence, and how many Tokens it holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Open {
    pub sentence: Id,
    pub tokens: usize,
}

impl Text {
    /// A text with one empty Sentence.
    pub fn new() -> Result<Self, Error> {
        let mut store = Store::new();
        let edits = [
            Edit::PutNode(TEXT, Body::new("Text", TEXT, &[])?),
            Edit::PutNode(2, Body::new("Sentence", 2, &[])?),
            Edit::InsertEdge(TEXT, 0, holds(3, 2)?),
        ];
        let at = commit(&store, &[], &edits)?.admit(&mut store)?;
        Ok(Text { store, at, next: 4 })
    }

    /// The text as it is now.
    pub fn graph(&self) -> Result<Graph<'_>, Error> {
        Graph::open(&self.store, self.at)
    }

    /// The Sentence the next Token joins.
    pub fn open(&self) -> Result<Open, Error> {
        let g = self.graph()?;
        let sentence = g.row(TEXT)?.uses().last().ok_or(Error::Missing)?.target;
        let tokens = g.row(sentence)?.uses().len();
        Ok(Open { sentence, tokens })
    }

    /// Adds `word` to the open Sentence, and begins the next one if the word `ends` it.
    pub fn push(&mut self, word: usize, ends: bool) -> Result<Id, Error> {
        let open = self.open()?;
        let token = self.next;
        let mut edits = vec![
            Edit::PutNode(
                token,
                Body::new("Token", token, &[(WORD, Value::Uint(word as u64))])?,
            ),
            Edit::InsertEdge(open.sentence, open.tokens, holds(token + 1, token)?),
        ];
        if ends {
            let sentence = token + 2;
            let place = self.graph()?.row(TEXT)?.uses().len();
            edits.push(Edit::PutNode(
                sentence,
                Body::new("Sentence", sentence, &[])?,
            ));
            edits.push(Edit::InsertEdge(
                TEXT,
                place,
                holds(sentence + 1, sentence)?,
            ));
        }
        self.at = commit(&self.store, &[self.at], &edits)?.admit(&mut self.store)?;
        self.next += 2 * (1 + u64::from(ends));
        Ok(token)
    }
}

fn holds(id: Id, target: Id) -> Result<EdgeDecl, Error> {
    let body = Body::new(HOLDS, id, &[])?;
    Ok(EdgeDecl {
        id,
        target,
        port: 0,
        weight: 1.0,
        body,
    })
}

/// The words a Sentence holds, in order.
pub fn words(g: &Graph<'_>, sentence: Id) -> Result<Vec<usize>, Error> {
    let row = g.row(sentence)?;
    let held = row.uses().iter().filter(|u| u.record.label == HOLDS);
    held.map(|u| match g.get(u.target)?.record.get(WORD) {
        Some(Value::Uint(word)) => usize::try_from(word).map_err(|_| Error::Invalid),
        _ => Err(Error::Invalid),
    })
    .collect()
}

#[cfg(test)]
mod tests;
