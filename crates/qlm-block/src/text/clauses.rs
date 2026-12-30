//! Which Clauses of the text the next word may come from, by where each stands and what the open Sentence repeats of it.
use super::seen::{row_of, Seen};
use crate::clause_read::evidence::{values, Link};
use crate::clause_read::ClauseRead;
use crate::cycle::selection::{Members, Reduction};
use crate::occurrence::reuse::total;
use knotrail::Id;
use std::collections::{BTreeMap, BTreeSet};

/// The evidence of each Clause, one value for each type the read declares. `place` says which Clause a use counts
/// for, given the use's place in the text, its own Clause and how many there are; the read itself says its own.
pub(crate) fn evidence(
    read: &ClauseRead,
    seen: &Seen,
    place: impl Fn(usize, usize, usize) -> Option<usize>,
) -> Vec<Vec<f64>> {
    let at: BTreeMap<Id, usize> = seen
        .tokens
        .iter()
        .enumerate()
        .map(|(i, t)| (t.id, i))
        .collect();
    let mut uses: BTreeMap<Id, Vec<(usize, usize)>> = BTreeMap::new();
    for (clause, (_, tokens)) in seen.clauses.iter().enumerate() {
        for i in tokens.iter().filter_map(|t| at.get(t).copied()) {
            if let Some(form) = seen.tokens[i].form {
                uses.entry(form).or_default().push((i, clause));
            }
        }
    }
    let (mut asked, mut links) = (BTreeSet::new(), vec![]);
    for form in seen.tokens[seen.open..].iter().filter_map(|t| t.form) {
        let Some(word) = row_of(form).map(|w| w as usize) else {
            continue;
        };
        let (true, Some(earlier)) = (read.data.links[word], uses.get(&form)) else {
            continue;
        };
        if !asked.insert(form) {
            continue;
        }
        let n = seen.clauses.len();
        let own: BTreeSet<usize> = earlier.iter().map(|u| u.1).collect();
        let placed = earlier
            .iter()
            .filter_map(|&(i, c)| place(i, c, n).filter(|&c| c < n));
        links.push(Link {
            common: read.data.common[word],
            held_by: own.len(),
            clauses: placed.collect::<BTreeSet<_>>().into_iter().collect(),
        });
    }
    let types: Vec<_> = read.clause.iter().map(|w| (w.evidence, w.scale)).collect();
    values(seen.clauses.len(), &links, &types)
}

/// The words that exactly one Clause holds, each with that Clause's place, in the order of the vocabulary.
pub(crate) fn members(unknown: Option<u32>, seen: &Seen) -> Vec<(u32, usize)> {
    let form: BTreeMap<Id, Option<Id>> = seen.tokens.iter().map(|t| (t.id, t.form)).collect();
    let mut held = Members::new(unknown);
    for (clause, (_, tokens)) in seen.clauses.iter().enumerate() {
        for word in tokens
            .iter()
            .filter_map(|t| form.get(t).copied().flatten().and_then(row_of))
        {
            held.offer(word, clause, || (), |_| {});
        }
    }
    held.eligible()
        .map(|(word, clause, _)| (word, clause))
        .collect()
}

/// How much of the next word comes from each Clause.
pub(crate) fn choose(read: &ClauseRead, seen: &Seen) -> Result<Vec<(Id, f64)>, String> {
    let evidence = evidence(read, seen, |_, own, _| Some(own));
    let scores = evidence.iter().map(|v| total(&read.clause, v)).collect();
    let chosen = Reduction::LogScore.apply(scores, [], None);
    let chosen = chosen.ok_or("the clause scores leave no mass")?;
    let ids = seen.clauses.iter().map(|c| c.0);
    Ok(ids.zip(chosen.into_iter().map(f64::exp)).collect())
}
