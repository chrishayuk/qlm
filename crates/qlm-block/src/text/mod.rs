//! **A text as a Knotrail graph.** The Text holds its Sentences and a Sentence holds its Tokens, each in one ordered
//! row, so the order of the text is the order of the rows and nothing else says it. Every push is one commit, and a
//! reader opens the commit it reads. To take a push back is to go on from the commit before it.
//!
//! This module has no graph of its own: it says which occurrences and uses a text is made of, and hands out
//! [`knotrail::ordered2::Graph`].
use crate::state::Mode;
use knotrail::ordered2::{
    commit, compact, Body, EdgeDecl, Edit, Failure, Graph, Outgoing, Segment, Store, Value, Verify,
};
use knotrail::{Error, Id, Pin};

mod block;
pub(crate) mod clauses;
mod features;
pub(crate) mod predict;
mod seen;

pub use predict::{Limits, Session};

/// The one Text of a session.
pub const TEXT: Id = 1;
/// A Text's use of a Sentence, and a Sentence's of a Token.
pub const HOLDS: &str = "holds";
/// A Sentence's use of a Clause of it.
pub const CLAUSE: &str = "clause";
/// A Token's use of the Form it is an occurrence of.
pub const IS: &str = "is";
/// The last Token's use of the choice made after it, and that Choice's of a Clause, with the weight it has.
pub const CHOICE: &str = "choice";
pub const SELECTS: &str = "selects";
/// The next unused identity of a Text.
const NEXT: &str = "next";
/// A Token's word.
pub const WORD: &str = "word";
/// How a Token came to be in the text.
pub const MODE: &str = "mode";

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
            Edit::PutNode(TEXT, text_body(4)?),
            Edit::PutNode(2, Body::new("Sentence", 2, &[])?),
            Edit::InsertEdge(TEXT, 0, used(3, HOLDS, 2)?),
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

    /// Adds `word` to the open Sentence, and begins the next one if the word ends it. The words of a Sentence that is
    /// complete are held a second time by its Clauses. The choice made for the text as it was is let go.
    pub fn push(&mut self, word: usize, mode: Mode, lexis: &Lexis) -> Result<Id, Error> {
        let (edits, token, next) = self.pushed(word, mode, lexis)?;
        self.write(edits, next)?;
        Ok(token)
    }

    /// One commit, or nothing. The Text says which identity is the next unused one, so that a text opened again from
    /// its bytes gives none out twice, not even one whose occurrence is gone. Identities given out on a side that was
    /// left with [`Text::go_to`] are not in those bytes and are not known there.
    fn write(&mut self, mut edits: Vec<Edit>, next: Id) -> Result<(), Error> {
        edits.push(Edit::PutNode(TEXT, text_body(next)?));
        self.at = commit(&self.store, &[self.at], &edits)?.admit(&mut self.store)?;
        self.next = next;
        Ok(())
    }

    fn pushed(&self, word: usize, mode: Mode, lexis: &Lexis) -> Result<(Vec<Edit>, Id, Id), Error> {
        let g = self.graph()?;
        let mut new = New {
            next: self.next,
            edits: vec![],
        };
        let text = g.row(TEXT)?;
        let sentence = text.uses().last().ok_or(Error::Missing)?.target;
        let row = g.row(sentence)?;
        let last = match row.uses().last() {
            Some(held) => Some(held.target),
            None => previous(&g, text.uses())?,
        };
        if let Some(choice) = last.map(|t| chosen(&g, t)).transpose()?.flatten() {
            let let_go = [
                Edit::RemoveEdge(choice.0),
                Edit::SetRow(choice.1, vec![]),
                Edit::RemoveNode(choice.1),
            ];
            new.edits.extend(let_go);
        }
        let token = new.node(
            "Token",
            &[
                (WORD, Value::Uint(word as u64)),
                (MODE, Value::Text(mode.name())),
            ],
        )?;
        new.insert(sentence, row.uses().len(), HOLDS, token)?;
        if let Some(form) = lexis.form(word) {
            if g.get(form).is_err() {
                new.edits
                    .push(Edit::PutNode(form, Body::new("Form", form, &[])?));
            }
            new.insert(token, 0, IS, form)?;
        }
        if word == lexis.end {
            let held = words_of(&g, row.uses())?;
            for (slot, clause) in (row.uses().len() + 1..).zip(cut(&held, &lexis.cuts)) {
                let id = new.node("Clause", &[])?;
                for (at, &(token, _)) in clause.iter().enumerate() {
                    new.insert(id, at, HOLDS, token)?;
                }
                new.insert(sentence, slot, CLAUSE, id)?;
            }
            let next = new.node("Sentence", &[])?;
            new.insert(TEXT, text.uses().len(), HOLDS, next)?;
        }
        Ok((new.edits, token, new.next))
    }

    /// Writes how much the next position takes from each Clause. It stands for the text as it is now, and an edit of
    /// one of its uses changes what is read ([`Text::revise`]).
    pub fn choose(&mut self, weights: &[(Id, f64)]) -> Result<(), Error> {
        let last = self.last()?.ok_or(Error::Missing)?;
        let mut new = New {
            next: self.next,
            edits: vec![],
        };
        let choice = new.node("Choice", &[])?;
        for (at, &(clause, weight)) in weights.iter().enumerate() {
            let id = new.id();
            let used = EdgeDecl {
                weight,
                ..used(id, SELECTS, clause)?
            };
            new.edits.push(Edit::InsertEdge(choice, at, used));
        }
        let slot = self.graph()?.row(last)?.uses().len();
        new.insert(last, slot, CHOICE, choice)?;
        self.write(new.edits, new.next)
    }

    /// The choice that stands for the text as it is now, if one was made.
    pub fn choice(&self) -> Result<Option<Id>, Error> {
        let g = self.graph()?;
        let last = self.last()?.map(|t| chosen(&g, t)).transpose()?;
        Ok(last.flatten().map(|c| c.1))
    }

    fn last(&self) -> Result<Option<Id>, Error> {
        let g = self.graph()?;
        previous(&g, g.row(TEXT)?.uses())
    }

    /// Any other change, as Knotrail's own edits: one commit, or nothing.
    pub fn revise(&mut self, edits: &[Edit]) -> Result<(), Error> {
        let named = edits.iter().flat_map(|e| match e {
            Edit::PutNode(id, _) => vec![*id],
            Edit::InsertEdge(_, _, used) => vec![used.id],
            Edit::SetRow(_, uses) => uses.iter().map(|u| u.id).collect(),
            Edit::RemoveNode(_) | Edit::ReplaceEdge(_) | Edit::RemoveEdge(_) => vec![],
        });
        let own = named.filter(|&id| seen::row_of(id).is_none());
        let next = own.fold(self.next, |next, id| next.max(id.saturating_add(1)));
        self.write(edits.to_vec(), next)
    }

    /// The text and its history as bytes, to open again with [`Text::reopen`] at [`Text::at`]. `limit` bounds the
    /// bytes read to make them.
    pub fn save(&self, limit: usize) -> Result<Segment, Failure> {
        compact(&self.store, &[self.at], limit)
    }

    /// A saved text in a store of its own, at the commit it was saved at. The bytes are checked against `segment`.
    pub fn reopen(bytes: Vec<u8>, segment: Pin, at: Pin) -> Result<Self, Error> {
        let mut store = Store::new();
        store.attach(bytes, segment, Verify::Now)?;
        let next = match Graph::open(&store, at)?.get(TEXT)?.record.get(NEXT) {
            Some(Value::Uint(next)) => next,
            _ => return Err(Error::Invalid),
        };
        Ok(Text { store, at, next })
    }

    /// Lets every earlier commit go: the present text, with the identities it has, becomes the first commit of a new
    /// store. Going back to a commit from before is refused afterwards. Knotrail's own `compact` keeps all ancestors
    /// of what it keeps, so this is the only public way to hold less.
    pub fn forget_history(&mut self) -> Result<(), Error> {
        let g = self.graph()?;
        let rows = g.rows()?;
        let mut edits = vec![];
        for node in g.nodes()? {
            let row = rows.row(node.id)?;
            let uses = row.uses().iter().map(Outgoing::declaration);
            edits.push(Edit::SetRow(node.id, uses.collect()));
            edits.push(Edit::PutNode(node.id, node.record.into()));
        }
        let mut store = Store::new();
        let at = commit(&store, &[], &edits)?.admit(&mut store)?;
        if Graph::open(&store, at)?.state() != g.state() {
            return Err(Error::Invalid);
        }
        (self.store, self.at) = (store, at);
        Ok(())
    }

    /// The bytes that the text and its earlier commits hold in memory.
    pub fn held(&self) -> usize {
        self.store.in_memory()
    }

    /// Where the text is, to go back to with [`Text::go_to`].
    pub fn at(&self) -> Pin {
        self.at
    }

    /// Goes on from a commit of this text. Identities given out since are not given out again.
    pub fn go_to(&mut self, at: Pin) -> Result<(), Error> {
        Graph::open(&self.store, at)?;
        self.at = at;
        Ok(())
    }
}

/// What the model says of its words when a text is written.
pub struct Lexis {
    /// Which rows have a lexical identity. The shared unknown row has none.
    pub named: Vec<bool>,
    /// The words that begin a Clause.
    pub cuts: Vec<u32>,
    pub end: usize,
}

impl Lexis {
    fn form(&self, word: usize) -> Option<Id> {
        let named = word != self.end && self.named.get(word) == Some(&true);
        named.then(|| seen::form(word as u32))
    }
}

/// Changes being put together for one commit.
struct New {
    next: Id,
    edits: Vec<Edit>,
}

impl New {
    fn id(&mut self) -> Id {
        self.next += 1;
        self.next - 1
    }
    fn node(&mut self, kind: &str, props: &[(&str, Value)]) -> Result<Id, Error> {
        let id = self.id();
        self.edits
            .push(Edit::PutNode(id, Body::new(kind, id, props)?));
        Ok(id)
    }
    fn insert(&mut self, owner: Id, slot: usize, role: &str, target: Id) -> Result<(), Error> {
        let id = self.id();
        self.edits
            .push(Edit::InsertEdge(owner, slot, used(id, role, target)?));
        Ok(())
    }
}

/// The last Token of the Sentences of a Text.
fn previous(g: &Graph<'_>, sentences: &[Outgoing<'_>]) -> Result<Option<Id>, Error> {
    for sentence in sentences.iter().rev() {
        let row = g.row(sentence.target)?;
        let last = seen::targets(row.uses(), HOLDS).last();
        if last.is_some() {
            return Ok(last);
        }
    }
    Ok(None)
}

/// The Choice a Token has, after the use of it.
fn chosen(g: &Graph<'_>, token: Id) -> Result<Option<(Id, Id)>, Error> {
    let row = g.row(token)?;
    let found = row.uses().iter().find(|u| u.record.label == CHOICE);
    Ok(found.map(|u| (u.id, u.target)))
}

/// A Sentence's words cut into Clauses: each word of `cuts` begins one.
fn cut<'a>(held: &'a [(Id, usize)], cuts: &'a [u32]) -> impl Iterator<Item = &'a [(Id, usize)]> {
    let begins = |w: usize| cuts.iter().any(|&c| c as usize == w);
    held.chunk_by(move |_, next| !begins(next.1))
}

fn text_body(next: Id) -> Result<Body, Error> {
    Body::new("Text", TEXT, &[(NEXT, Value::Uint(next))])
}

fn used(id: Id, role: &str, target: Id) -> Result<EdgeDecl, Error> {
    let body = Body::new(role, id, &[])?;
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
    let held = words_of(g, g.row(sentence)?.uses())?;
    Ok(held.into_iter().map(|(_, word)| word).collect())
}

fn words_of(g: &Graph<'_>, uses: &[Outgoing<'_>]) -> Result<Vec<(Id, usize)>, Error> {
    let word = |token| match g.get(token)?.record.get(WORD) {
        Some(Value::Uint(word)) => Ok((token, usize::try_from(word).map_err(|_| Error::Invalid)?)),
        _ => Err(Error::Invalid),
    };
    seen::targets(uses, HOLDS).map(word).collect()
}

/// The last `most` words of the Text, in order.
pub fn last_words(g: &Graph<'_>, most: usize) -> Result<Vec<usize>, Error> {
    let mut last = vec![];
    for sentence in g.row(TEXT)?.uses().iter().rev() {
        if last.len() >= most {
            break;
        }
        last.splice(..0, words(g, sentence.target)?);
    }
    Ok(last.split_off(last.len().saturating_sub(most)))
}

#[cfg(test)]
mod tests;
