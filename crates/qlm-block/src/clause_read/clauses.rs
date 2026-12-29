//! The clauses of the earlier sentences, and what the current sentence shares with them, read from the Token sequence
//! and the lexical identity edges at every prediction. Nothing here is kept.
use super::evidence::{values, Link};
use super::ClauseRead;
use crate::lexical::FORM;
use crate::occurrence::ReadError;
use crate::state::Graph;
use crate::state::NodeId;
use std::collections::{BTreeMap, BTreeSet};

/// One clause of an earlier sentence: its Tokens in order, without the sentence end. Its first Token names it.
#[derive(Clone, Debug, PartialEq)]
pub struct Clause {
    pub tokens: Vec<NodeId>,
}

impl Clause {
    pub fn start(&self) -> NodeId {
        self.tokens[0]
    }
}

/// A word of the current sentence that earlier clauses hold: each witness and the clause it stands in.
#[derive(Clone, Debug, PartialEq)]
pub struct Shared {
    pub word: u32,
    pub form: NodeId,
    pub witnesses: Vec<(NodeId, usize)>,
}

/// A word that exactly one earlier clause holds.
#[derive(Clone, Debug, PartialEq)]
pub struct Member {
    pub word: u32,
    pub form: NodeId,
    pub clause: usize,
    pub witnesses: Vec<NodeId>,
}

/// What the read finds at the pending position.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Reading {
    pub clauses: Vec<Clause>,
    /// In the order the current sentence first uses them.
    pub shared: Vec<Shared>,
    /// One scaled value per evidence type of the policy, for each clause.
    pub values: Vec<Vec<f64>>,
    /// In word order.
    pub members: Vec<Member>,
}

/// Where a shared word's witness counts, given its Token, its own clause and the number of clauses. The model always
/// uses [`own_clause`]; a control moves the witnesses instead.
pub type Place<'a> = dyn Fn(NodeId, usize, usize) -> Option<usize> + Sync + 'a;

pub fn own_clause(_: NodeId, clause: usize, _: usize) -> Option<usize> {
    Some(clause)
}

/// The document as one read sees it.
struct Cut {
    clauses: Vec<Clause>,
    /// The form and row of each Token of `clauses`, in the same order. None as in [`ClauseRead::word`].
    words: Vec<Option<(NodeId, u32)>>,
    /// The Tokens of the current sentence.
    here: Vec<NodeId>,
}

impl ClauseRead {
    /// The word of `token`: its form and vocabulary row. None: unresolved, or a word that is no outcome.
    pub(super) fn word(
        &self,
        g: &Graph,
        token: NodeId,
    ) -> Result<Option<(NodeId, u32)>, ReadError> {
        self.rows.member(g, token, self.width)
    }

    /// The clauses of the completed sentences and the Tokens of the current one. Each Token is resolved once, here.
    fn cut(&self, g: &Graph) -> Result<Cut, ReadError> {
        let nodes = g.token_sequence().map_err(ReadError::Graph)?;
        if nodes.len() > self.max_tokens {
            return Err(ReadError::TokenLimit);
        }
        let end = self.width - 1;
        let mut resolver = self.rows.members(g, self.width);
        let mut words = Vec::with_capacity(nodes.len());
        let (mut clauses, mut here): (Vec<Clause>, Vec<NodeId>) = (vec![], vec![]);
        for n in nodes {
            if g.token(n).and_then(|t| usize::try_from(t).ok()) != Some(end) {
                here.push(n);
                continue;
            }
            let mut open: Vec<NodeId> = vec![];
            for t in here.drain(..) {
                let word = resolver.member(t)?;
                words.push(word);
                let cuts = word.is_some_and(|(_, w)| self.cuts.rows.contains(&w));
                if cuts && !open.is_empty() {
                    clauses.push(Clause {
                        tokens: std::mem::take(&mut open),
                    });
                }
                open.push(t);
            }
            if !open.is_empty() {
                clauses.push(Clause { tokens: open });
            }
        }
        Ok(Cut {
            clauses,
            words,
            here,
        })
    }

    /// The earlier uses of each linking word of the current sentence, addressed through its form.
    fn shared(
        &self,
        g: &Graph,
        here: &[NodeId],
        clause_of: &BTreeMap<NodeId, usize>,
    ) -> Result<Vec<Shared>, ReadError> {
        let Some(rel) = g.types.get(FORM) else {
            return Ok(vec![]);
        };
        let mut seen = BTreeSet::new();
        let mut out = vec![];
        for &t in here {
            let Some((form, word)) = self.word(g, t)? else {
                continue;
            };
            if !self.data.links[word as usize] || !seen.insert(form) {
                continue;
            }
            let earlier = |n: NodeId| clause_of.get(&n).map(|&c| (n, c));
            let uses = g.arrivals(form).sources(rel);
            let mut witnesses: Vec<_> = uses.filter_map(earlier).collect();
            if !witnesses.is_empty() {
                witnesses.sort_unstable_by_key(|w| (w.1, w.0));
                witnesses.dedup();
                out.push(Shared {
                    word,
                    form,
                    witnesses,
                });
            }
        }
        Ok(out)
    }

    fn members(&self, cut: &Cut) -> Vec<Member> {
        let mut found = crate::cycle::selection::Members::new(self.unknown);
        let tokens = (cut.clauses.iter().enumerate())
            .flat_map(|(clause, c)| c.tokens.iter().map(move |&token| (clause, token)));
        for ((clause, token), word) in tokens.zip(&cut.words) {
            if let Some((form, word)) = *word {
                found.offer(
                    word,
                    clause,
                    || (form, vec![token]),
                    |(_, tokens)| tokens.push(token),
                );
            }
        }
        found
            .eligible()
            .map(|(word, clause, (form, witnesses))| Member {
                word,
                clause,
                form,
                witnesses,
            })
            .collect()
    }

    pub fn read(&self, g: &Graph) -> Result<Reading, ReadError> {
        self.read_placed(g, &own_clause)
    }

    /// [`Self::read`] with the witnesses' clauses given by `place`, for a control. How many clauses hold a word stays
    /// what the text says.
    pub fn read_placed(&self, g: &Graph, place: &Place<'_>) -> Result<Reading, ReadError> {
        let cut = self.cut(g)?;
        let clauses = &cut.clauses;
        if clauses.is_empty() {
            return Ok(Reading::default());
        }
        let clause_of = (clauses.iter().enumerate())
            .flat_map(|(i, c)| c.tokens.iter().map(move |&t| (t, i)))
            .collect();
        let shared = self.shared(g, &cut.here, &clause_of)?;
        let n = clauses.len();
        let link = |s: &Shared| {
            let own: BTreeSet<usize> = s.witnesses.iter().map(|w| w.1).collect();
            let placed: BTreeSet<usize> = (s.witnesses.iter())
                .filter_map(|&(t, c)| place(t, c, n).filter(|&c| c < n))
                .collect();
            Link {
                common: self.data.common[s.word as usize],
                held_by: own.len(),
                clauses: placed.into_iter().collect(),
            }
        };
        let links: Vec<Link> = shared.iter().map(link).collect();
        let types: Vec<_> = (self.clause.iter())
            .map(|w| (w.evidence, w.scale))
            .collect();
        Ok(Reading {
            values: values(n, &links, &types),
            members: self.members(&cut),
            clauses: cut.clauses,
            shared,
        })
    }
}
