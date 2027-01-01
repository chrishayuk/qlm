//! Only the parentless fit uses a Core import. Include the exact learner
//! version and every ordered story boundary, including empty and NUL text.
use super::*;
use knotrail::ordered2::{Declared, Derived, Piece};

fn source<'a>(docs: impl Iterator<Item = &'a str>, cancel: Cancel) -> Result<knotrail::Pin> {
    let mut input = knotrail::pin(VERSION.as_bytes()).to_vec();
    for text in docs {
        check(cancel)?;
        input.extend(knotrail::pin(text.as_bytes()));
    }
    Ok(knotrail::pin(&input))
}

pub(super) fn initial(
    repo: &mut Repository,
    corpus: &Corpus,
    fit: &Fit,
    rule: &Rule,
    cancel: Cancel,
) -> Result<String> {
    let span = &fit.span;
    let digest = source(corpus.stories(), cancel)?;
    let mut headers = roots(rule)?;
    let observations = (0..corpus.len())
        .map(|i| dependency(FACTS, 0, STORY + i as Id, "Observed"))
        .collect::<Result<Vec<_>>>()?;
    headers.push((FACTS, node(FACTS, "Observations", &[])?, observations));
    let members = members(fit.keys.len())?;
    let parent = parents(&fit.keys, cancel)?;
    check(cancel)?;
    headers.push((INVENTORY, node(INVENTORY, "Inventory", &[])?, members));
    headers.push((BASE, projection::base(&span.marginal)?, vec![]));
    let words = &fit.words;
    headers.push((
        WORDS,
        projection::word_starts(words.words.root())?,
        (0..words.order.len())
            .map(|slot| dependency(WORDS, 0, context_id(slot), "Records"))
            .collect::<Result<_>>()?,
    ));
    headers.extend(source_rows(rule, &fit.sources)?);
    headers.sort_unstable_by_key(|r| r.0);
    let stories = corpus.stories().enumerate().map(|(i, text)| {
        check(cancel)?;
        let id = STORY + i as Id;
        Ok((id, story(id, text)?, vec![]))
    });
    // Inventory order is identity order.
    let spans = fit.keys.iter().enumerate().flat_map(|(slot, key)| {
        let pair = || -> Result<[Declared; 2]> {
            check(cancel)?;
            let id = span_id(slot);
            let e = span
                .trie
                .evidence(key)
                .ok_or(Error::Request("unknown span"))?;
            Ok([
                (id, identity(id, key[0])?, span_links(id, false)?),
                (
                    id + 1,
                    projection::measurement(id, &e, span.trie.counts(key)?)?,
                    provenance(id, parent[slot])?,
                ),
            ])
        };
        match pair() {
            Ok([a, b]) => [Some(Ok(a)), Some(Ok(b))],
            Err(e) => [Some(Err(e)), None],
        }
        .into_iter()
        .flatten()
    });
    let contexts = words.order.iter().enumerate().map(|(slot, &node)| {
        check(cancel)?;
        let id = context_id(slot);
        let (byte, cells) = words.words.node(node);
        Ok((
            id,
            projection::context(id, byte, cells)?,
            projection::extends(id, words.parent_slot[node as usize])?,
        ))
    });
    let rows = headers
        .into_iter()
        .map(Ok)
        .chain(stories)
        .chain(contexts)
        .chain(spans);
    let mut error = None;
    let pieces = rows
        .map(|row| {
            row.map_err(|e| {
                error = Some(e);
                knotrail::Error::Invalid
            })
        })
        .flat_map(|row: std::result::Result<Declared, knotrail::Error>| {
            let (first, uses) = match row {
                Ok((id, body, uses)) => (Ok(Piece::Node(id, body)), uses),
                Err(e) => (Err(e), vec![]),
            };
            std::iter::once(first).chain(uses.into_iter().map(|u| Ok(Piece::Use(u))))
        });
    // Core writes the compact form as the rows arrive, with both of its indexes.
    let imported = repo.import_dense_pieces(LEX, digest, pieces, &Derived::ALL, &[]);
    match imported {
        Ok(pin) => Ok(hex(pin)),
        Err(e) => Err(error.unwrap_or_else(|| storage(e))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Model;
    #[test]
    fn source_boundaries_and_reconstruction() -> Result<()> {
        let run = &|| false;
        let docs = vec![
            "x\0".to_owned(),
            "y".to_owned(),
            String::new(),
            "ab".repeat(10),
            "ab".repeat(5),
        ];
        let mut other = docs.clone();
        other[0] = "x".into();
        other[1] = "\0y".into();
        assert_eq!(docs.join("\0"), other.join("\0"));
        let pins = |d: &[String]| source(d.iter().map(String::as_str), run);
        assert_ne!(pins(&docs)?, pins(&other)?);
        let dir = tempfile::tempdir().map_err(storage)?;
        let path = dir.path().join("a");
        let root = Model::build(&path, &docs)?;
        let appended = Model::append(&path, &root, &other)?;
        let model = Model::open(&path, &root)?;
        let stories: Vec<_> = model.stories().into_iter().map(str::to_owned).collect();
        let copy = Model::build(&dir.path().join("copy"), &stories)?;
        assert_eq!(copy, root);
        let repo = Repository::open(&path, Durability::Device).map_err(storage)?;
        let store = repo.load(Verify::Now).map_err(storage)?;
        let tip = repo.head(LEX).map_err(storage)?.unwrap();
        assert_eq!(hex(tip), appended);
        assert_eq!(
            knotrail::ordered2::verify_history(&store, tip, 2).map_err(storage)?,
            2
        );
        let g = knotrail_learn::replay::reopen(&store, &root).map_err(storage)?;
        // Independent native edit publication of the same public declarations.
        let mut edits = vec![];
        for n in g.nodes().map_err(storage)? {
            edits.push(Edit::PutNode(n.id, Body::from(n.record)));
            let row = g.row(n.id).map_err(storage)?;
            edits.push(Edit::SetRow(
                n.id,
                row.uses().iter().map(|e| e.declaration()).collect(),
            ));
        }
        let mut independent = Store::new();
        let pin = commit(&independent, &[], &edits)
            .map_err(storage)?
            .admit(&mut independent)
            .map_err(storage)?;
        assert_ne!(hex(pin), root);
        assert_eq!(
            Graph::open(&independent, pin).map_err(storage)?.state(),
            g.state()
        );
        Ok(())
    }
}
