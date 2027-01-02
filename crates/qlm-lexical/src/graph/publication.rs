//! Publish the differences against the verified parent. Refitting still uses
//! the entire extended lesson, since even old observations can change split.
use super::*;

pub(super) fn changes(
    g: &Graph,
    corpus: &Corpus,
    fit: &Fit,
    rule: &Rule,
    cancel: Cancel,
) -> Result<Vec<Edit>> {
    let span = &fit.span;
    let mut edits = vec![];
    for (id, body, _) in roots(rule)? {
        if Body::from(g.get(id).map_err(storage)?.record) != body {
            edits.push(Edit::PutNode(id, body));
        }
    }
    edits.push(Edit::PutNode(
        BASE,
        projection::base(&span.marginal, span.trie.root_left())?,
    ));
    // Word contexts keep their slots. Only their counts change, and new ones
    // join at the end.
    let words = &fit.words;
    let starts = projection::word_starts(words.words.root())?;
    if Body::from(g.get(WORDS).map_err(storage)?.record) != starts {
        edits.push(Edit::PutNode(WORDS, starts));
    }
    let kept = g.row(WORDS).map_err(storage)?.uses().len();
    if words.order.len() < kept {
        return Err(rejected("append lost a word context"));
    }
    for (slot, &node) in words.order.iter().enumerate() {
        check(cancel)?;
        let id = context_id(slot);
        let (byte, cells) = words.words.node(node);
        let body = projection::context(id, byte, cells)?;
        let link = projection::extends(id, words.parent_slot[node as usize])?;
        if slot < kept {
            let old = g.get(id).map_err(storage)?.record;
            let row = g.row(id).map_err(storage)?;
            if old.get("byte") != Some(Value::Uint(byte.into()))
                || row.uses().first().map(|u| u.declaration()) != link.first().cloned()
            {
                return Err(rejected("append moved a word context"));
            }
            if Body::from(old) != body {
                edits.push(Edit::PutNode(id, body));
            }
            continue;
        }
        edits.push(Edit::InsertEdge(
            WORDS,
            slot,
            dependency(WORDS, 0, id, "Records")?,
        ));
        edits.push(Edit::PutNode(id, body));
        edits.push(Edit::SetRow(id, link));
    }
    // A source's definition, comparator and standing are stable. Its
    // measurement comes from the refit.
    for (index, e) in fit.sources.iter().enumerate() {
        let id = source_id(index);
        let proof = source_measurement(index, e)?;
        if Body::from(g.get(id + 1).map_err(storage)?.record) != proof {
            edits.push(Edit::PutNode(id + 1, proof));
        }
    }
    let blend = projection::mixture(&fit.mixture, rule)?;
    if Body::from(g.get(MIXTURE).map_err(storage)?.record) != blend {
        edits.push(Edit::PutNode(MIXTURE, blend));
    }
    let start = g.row(FACTS).map_err(storage)?.uses().len();
    if corpus.len() <= start {
        return Err(Error::Request("expected additional stories"));
    }
    for (i, text) in corpus.stories().enumerate().skip(start) {
        check(cancel)?;
        let id = STORY + i as Id;
        edits.push(Edit::PutNode(id, story(id, text)?));
        let edge = dependency(FACTS, 0, id, "Observed")?;
        edits.push(Edit::InsertEdge(FACTS, i, edge));
    }
    // The parent's keys in inventory order, as its links state them. Every retained
    // key keeps its slot, and with it its identity and standing.
    let previous = projection::keys(g, rule, cancel)?;
    if fit.keys.len() < previous.len() {
        return Err(rejected("append lost retained key"));
    }
    if previous.iter().zip(&fit.keys).any(|(a, b)| a != b) {
        return Err(rejected("append moved retained key"));
    }
    let parent = parents(&fit.keys, cancel)?;
    for (slot, key) in fit.keys.iter().enumerate() {
        check(cancel)?;
        let id = span_id(slot);
        let e = span
            .trie
            .evidence(key)
            .ok_or(Error::Request("unknown span"))?;
        let proof = projection::measurement(id, &e, span.trie.stated(key)?)?;
        if slot < previous.len() {
            // Only the measurement can change. Whether the span contributes follows from it.
            if Body::from(g.get(id + 1).map_err(storage)?.record) != proof {
                edits.push(Edit::PutNode(id + 1, proof));
            }
            continue;
        }
        edits.push(Edit::InsertEdge(
            INVENTORY,
            slot,
            dependency(INVENTORY, 0, id, "Records")?,
        ));
        edits.push(Edit::PutNode(id, identity(id, key[0])?));
        edits.push(Edit::PutNode(id + 1, proof));
        edits.push(Edit::SetRow(id + 1, provenance(id, parent[slot])?));
        edits.push(Edit::SetRow(id, span_links(id, false)?));
    }
    Ok(edits)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Model;
    use std::collections::BTreeSet;

    #[test]
    fn append_publishes_only_changed_declarations() -> Result<()> {
        let dir = tempfile::tempdir().map_err(storage)?;
        let path = dir.path().join("db");
        let mut docs: Vec<String> = include_str!("../../fixtures/authority.txt")
            .lines()
            .cycle()
            .take(100)
            .map(str::to_owned)
            .collect();
        let run = &|| false;
        let pin = Model::build(&path, &docs)?;
        let mut parent = Model::set_span(&path, &pin, b"un", false)?;
        // At 101 the fit boundary stays put. Growing to 132 admits new keys
        // and moves previous checks into fit while the withdrawal stays live.
        for (step, extra) in [vec![docs[0].clone()], vec!["xxxxxx".to_owned(); 31]]
            .iter()
            .enumerate()
        {
            docs.extend_from_slice(extra);
            let repo = Repository::open(&path, Durability::Device).map_err(storage)?;
            let store = repo.load(Verify::Now).map_err(storage)?;
            drop(repo);
            let graph = knotrail_learn::replay::reopen(&store, &parent).map_err(storage)?;
            let corpus = Corpus::new(&docs, run)?;
            let rule = read_rule(&graph)?.refit(corpus.len());
            let span = compact::build(&corpus, &rule, run)?;
            let edits = changes(&graph, &corpus, &span, &rule, run)?;
            let mut puts = BTreeSet::new();
            let mut added = 0;
            let prior_len = graph.row(INVENTORY).map_err(storage)?.uses().len();
            let prior_words = graph.row(WORDS).map_err(storage)?.uses().len();
            let mut words_added = 0;
            for edit in &edits {
                match edit {
                    Edit::PutNode(id, body) => {
                        assert!(puts.insert(*id));
                        if let Some(old) = graph.occurrence(*id).map_err(storage)? {
                            assert_ne!(&Body::from(old.record), body);
                        }
                    }
                    Edit::ReplaceEdge(e) => {
                        assert_eq!(e.target, RULE);
                        assert_ne!(graph.edge(e.id).map_err(storage)?.declaration(), *e);
                    }
                    Edit::InsertEdge(INVENTORY, slot, e) => {
                        assert_eq!(*slot, prior_len + added);
                        assert!(graph.occurrence(e.target).map_err(storage)?.is_none());
                        added += 1;
                    }
                    Edit::InsertEdge(WORDS, slot, e) => {
                        // A context joins at the end and keeps that slot.
                        assert_eq!(*slot, prior_words + words_added);
                        assert_eq!(e.target, context_id(*slot));
                        assert!(graph.occurrence(e.target).map_err(storage)?.is_none());
                        words_added += 1;
                    }
                    Edit::InsertEdge(owner, slot, e) => {
                        assert_eq!(*owner, FACTS);
                        assert_eq!(e.target, STORY + *slot as Id);
                        assert!(graph.occurrence(e.target).map_err(storage)?.is_none());
                    }
                    Edit::SetRow(id, _) => {
                        assert!(graph.occurrence(*id).map_err(storage)?.is_none())
                    }
                    _ => panic!("unexpected removal on append"),
                }
            }
            assert_eq!(added > 0, step == 1);
            assert_eq!(prior_len + added, span.keys.len());
            assert_eq!(prior_words + words_added, span.words.order.len());
            assert_eq!(puts.contains(&RULE), step == 1);
            if step == 0 {
                assert!(puts.len() < span.keys.len());
            }
            let next = Model::append(&path, &parent, extra)?;
            let fresh = dir.path().join(format!("fresh-{step}"));
            let clean = Model::build(&fresh, &docs)?;
            let expected = Model::set_span(&fresh, &clean, b"un", false)?;
            let state = |p: &Path, pin: &str| -> Result<_> {
                let db = Repository::open(p, Durability::Device).map_err(storage)?;
                let s = db.load(Verify::Now).map_err(storage)?;
                let g = knotrail_learn::replay::reopen(&s, pin).map_err(storage)?;
                Ok(g.state())
            };
            assert_eq!(state(&path, &next)?, state(&fresh, &expected)?);
            assert_eq!(Model::open(&path, &next)?.withdrawals(), [b"un".to_vec()]);
            parent = next;
        }
        Ok(())
    }
}
