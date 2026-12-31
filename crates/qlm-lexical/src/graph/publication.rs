//! Publish the differences against the verified parent. Refitting still uses
//! the entire extended lesson, since even old observations can change split.
use super::*;

pub(super) fn changes(
    prior: Option<&Graph>,
    docs: &[String],
    span: &Span,
    disabled: &[Vec<u8>],
    cancel: Cancel,
) -> Result<Vec<Edit>> {
    let mut edits = vec![];
    for (id, body, edges) in roots(docs.len() * 4 / 5)? {
        if let Some(g) = prior {
            // Only the fit boundary can change on these fixed roots.
            if Body::from(g.get(id).map_err(err)?.record) != body {
                edits.push(Edit::PutNode(id, body));
            }
        } else {
            edits.push(Edit::PutNode(id, body));
            edits.push(Edit::SetRow(id, edges));
        }
    }
    // Each added story adds at least a stop to the marginal.
    edits.push(Edit::PutNode(BASE, projection::base(&span.marginal)?));
    let start = match prior {
        Some(g) => g.row(FACTS).map_err(err)?.uses().len(),
        None => 0,
    };
    if docs.len() <= start {
        return Err("expected additional stories".into());
    }
    let mut observations = Vec::new();
    for (i, text) in docs.iter().enumerate().skip(start) {
        check(cancel)?;
        let id = STORY + i as Id;
        edits.push(Edit::PutNode(id, story(id, text)?));
        let edge = dependency(FACTS, 0, id, "Observed")?;
        if prior.is_some() {
            edits.push(Edit::InsertEdge(FACTS, i, edge));
        } else {
            observations.push(edge);
        }
    }
    if prior.is_none() {
        edits.push(Edit::PutNode(FACTS, node(FACTS, "Observations", &[])?));
        edits.push(Edit::SetRow(FACTS, observations));
        edits.push(Edit::PutNode(INVENTORY, node(INVENTORY, "Inventory", &[])?));
    }
    let membership = checked_keys(span, cancel)?;
    let mut retained = 0;
    for (key, member) in span.keys.iter().zip(&membership) {
        check(cancel)?;
        let id = member.target;
        let e = span.trie.evidence(key).ok_or("missing evidence")?;
        let proof = projection::measurement(id, &e, span.trie.counts(key)?)?;
        if let Some(g) = prior {
            if let Some(old) = g.occurrence(id).map_err(err)? {
                if old.record.get("key") != Some(Value::Bytes(key)) {
                    return Err("span address collision".into());
                }
                retained += 1;
                // The key, shorter comparator, population reference and standing
                // are stable. Recompute the screen only through the refit above.
                if Body::from(g.get(id + 1).map_err(err)?.record) != proof {
                    edits.push(Edit::PutNode(id + 1, proof));
                    let gate = dependency(id, 1, RULE, role(&e))?;
                    if g.edge(gate.id).map_err(err)?.declaration() != gate {
                        edits.push(Edit::ReplaceEdge(gate));
                    }
                }
                continue;
            }
        }
        edits.push(Edit::PutNode(id, identity(id, key)?));
        edits.push(Edit::PutNode(id + 1, proof));
        edits.push(Edit::SetRow(id + 1, provenance(id, key)?));
        edits.push(Edit::SetRow(
            id,
            links(id, role(&e), disabled.binary_search(key).is_ok())?,
        ));
    }
    if let Some(g) = prior {
        // Extending the fit prefix cannot lose any previously retained key.
        if retained != g.row(INVENTORY).map_err(err)?.uses().len() {
            return Err("append lost retained key".into());
        }
    }
    // New keys may be interleaved throughout this ordered row. Replace it
    // once when membership grows, avoiding repeated middle insertions.
    if prior.is_none() || retained != membership.len() {
        edits.push(Edit::SetRow(INVENTORY, membership));
    }
    Ok(edits)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Model;

    #[test]
    fn append_publishes_only_changed_declarations() -> Result<()> {
        let dir = tempfile::tempdir().map_err(err)?;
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
            let repo = Repository::open(&path, Durability::Device).map_err(err)?;
            let store = repo.load(Verify::Now).map_err(err)?;
            drop(repo);
            let graph = knotrail_learn::replay::reopen(&store, &parent).map_err(err)?;
            let span = compact::build(&docs, run)?;
            let edits = changes(Some(&graph), &docs, &span, &[b"un".to_vec()], run)?;
            let mut puts = BTreeSet::new();
            let mut new_membership = false;
            for edit in &edits {
                match edit {
                    Edit::PutNode(id, body) => {
                        assert!(puts.insert(*id));
                        if let Some(old) = graph.occurrence(*id).map_err(err)? {
                            assert_ne!(&Body::from(old.record), body);
                        }
                    }
                    Edit::ReplaceEdge(e) => {
                        assert_eq!(e.target, RULE);
                        assert_ne!(graph.edge(e.id).map_err(err)?.declaration(), *e);
                    }
                    Edit::InsertEdge(owner, slot, e) => {
                        assert_eq!(*owner, FACTS);
                        assert_eq!(e.target, STORY + *slot as Id);
                        assert!(graph.occurrence(e.target).map_err(err)?.is_none());
                    }
                    Edit::SetRow(INVENTORY, row) => {
                        assert!(row.len() > graph.row(INVENTORY).map_err(err)?.uses().len());
                        new_membership = true;
                    }
                    Edit::SetRow(id, _) => assert!(graph.occurrence(*id).map_err(err)?.is_none()),
                    _ => panic!("unexpected removal on append"),
                }
            }
            assert_eq!(new_membership, step == 1);
            assert_eq!(puts.contains(&RULE), step == 1);
            if step == 0 {
                assert!(puts.len() < span.keys.len());
            }
            let next = Model::append(&path, &parent, extra)?;
            let fresh = dir.path().join(format!("fresh-{step}"));
            let clean = Model::build(&fresh, &docs)?;
            let expected = Model::set_span(&fresh, &clean, b"un", false)?;
            let state = |p: &Path, pin: &str| -> Result<_> {
                let db = Repository::open(p, Durability::Device).map_err(err)?;
                let s = db.load(Verify::Now).map_err(err)?;
                let g = knotrail_learn::replay::reopen(&s, pin).map_err(err)?;
                Ok(g.state())
            };
            assert_eq!(state(&path, &next)?, state(&fresh, &expected)?);
            assert_eq!(Model::open(&path, &next)?.withdrawals(), [b"un".to_vec()]);
            parent = next;
        }
        Ok(())
    }
}
