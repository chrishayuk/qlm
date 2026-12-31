use super::{check, err, Cancel, Result};
use knotrail::{
    ordered2::{commit, Body, Durability, EdgeDecl, Edit, Graph, Repository, Store, Value, Verify},
    Id,
};
use std::path::Path;
const STORY: Id = 1000;
fn put(
    edits: &mut Vec<Edit>,
    id: Id,
    label: &str,
    data: &[u8],
    targets: impl IntoIterator<Item = Id>,
) -> Result<()> {
    edits.push(Edit::PutNode(
        id,
        Body::new(label, id, &[("data", Value::Bytes(data))]).map_err(err)?,
    ));
    let mut row = vec![];
    for (index, target) in targets.into_iter().enumerate() {
        if index >= 100000 {
            return Err("edge range exhausted".into());
        }
        row.push(EdgeDecl {
            id: id * 100000 + index as u64 + 1,
            target,
            port: 0,
            weight: 1.,
            body: Body::new("Uses", id, &[]).map_err(err)?,
        })
    }
    edits.push(Edit::SetRow(id, row));
    Ok(())
}
fn get(g: &Graph, id: Id, kind: &str) -> Result<(Vec<u8>, Vec<Id>)> {
    let n = g.get(id).map_err(err)?;
    let Some(Value::Bytes(bytes)) = n.record.get("data") else {
        return Err("missing data".into());
    };
    if n.record.label != kind || n.record.origin != id || n.record.properties().count() != 1 {
        return Err("wrong node kind".into());
    }
    let row = g.row(id).map_err(err)?;
    let mut targets = Vec::with_capacity(row.uses().len());
    for (slot, edge) in row.uses().iter().enumerate() {
        if slot >= 100000
            || edge.id != id * 100000 + slot as u64 + 1
            || edge.owner != id
            || edge.slot != slot
            || edge.port != 0
            || edge.weight != 1.
            || edge.record.origin != id
            || edge.record.label != "Uses"
            || edge.record.properties().next().is_some()
        {
            return Err("changed dependency".into());
        }
        targets.push(edge.target);
    }
    Ok((bytes.to_vec(), targets))
}
fn hex(pin: [u8; 32]) -> String {
    pin.iter().map(|b| format!("{b:02x}")).collect()
}
const LEX: &str = "lexical";
pub(super) fn digest(data: &[u8]) -> String {
    hex(knotrail::pin(data))
}
// Never overlap ordered observation IDs with ledger chunks. Existing 1k pins stay byte-identical.
fn layout(n: usize) -> Result<(Id, &'static [u8])> {
    match n {
        1..=1000 => Ok((10000, b"lexical-v1")),
        1001..=10000 => Ok((20000, b"lexical-ladder-v2")),
        10001..=100000 => Ok((120000, b"lexical-pages-v3")),
        _ => Err("observation capacity".into()),
    }
}
// A page edge plus an ordered local ordinal identifies an occurrence even for equal text.

const PAGE: &[u8] = b"UTF8/pages-v3";
fn pack(docs: &[String]) -> Result<Vec<Vec<u8>>> {
    let mut pages = Vec::new();
    let mut page = Vec::new();
    for s in docs {
        if s.len() > 8192 {
            return Err("page story budget".into());
        }
        if page.len() + 2 + s.len() > 60000 {
            pages.push(std::mem::take(&mut page));
        }
        page.extend((s.len() as u16).to_le_bytes());
        page.extend(s.as_bytes());
    }
    if !page.is_empty() {
        pages.push(page);
    }
    Ok(pages)
}
fn unpack(mut bytes: &[u8], docs: &mut Vec<String>) -> Result<()> {
    if bytes.is_empty() || bytes.len() > 60000 {
        return Err("page size".into());
    }
    while !bytes.is_empty() {
        let [lo, hi, rest @ ..] = bytes else {
            return Err("truncated record".into());
        };
        let size = usize::from(u16::from_le_bytes([*lo, *hi]));
        if size > 8192 || size > rest.len() || docs.len() >= 100000 {
            return Err("page capacity".into());
        }
        docs.push(std::str::from_utf8(&rest[..size]).map_err(err)?.to_owned());
        bytes = &rest[size..];
    }
    Ok(())
}
pub(super) fn raw_save(
    path: &Path,
    docs: &[String],
    ledger: &[u8],
    parent: Option<&str>,
    cancel: Cancel,
) -> Result<String> {
    let (base, version) = layout(docs.len())?;
    check(cancel)?;
    // A cancelled initial build must leave a retryable path. Prepare the
    // complete root commit in memory, creating the repository only at publication.
    let (repo, head, store) = if parent.is_some() {
        let repo = Repository::open(path, Durability::Device).map_err(err)?;
        let head = repo.head(LEX).map_err(err)?;
        if head.map(hex).as_deref() != parent {
            return Err("stale append".into());
        }
        let store = repo.load(Verify::Now).map_err(err)?;
        (Some(repo), head, store)
    } else {
        if path.exists() {
            return Err("destination exists".into());
        }
        (None, None, Store::new())
    };
    let mut edits = vec![];
    let paged = docs.len() > 10000;
    let pages = if paged { pack(docs)? } else { vec![] };
    let count = if paged { pages.len() } else { docs.len() };
    let blocks = ledger.chunks(60000);
    let raw_ids = STORY..STORY + count as Id;
    let evidence_ids = base..base + blocks.len() as Id;
    if let Some(pin) = parent {
        // The parent was verified before acquisition. Knotrail inherits all
        // declarations unless explicitly removed. Retire the *difference* of
        // the two layouts, since an old evidence ID can become a new Raw ID.
        let g = knotrail_learn::replay::reopen(&store, pin).map_err(err)?;
        for node in g.nodes().map_err(err)? {
            check(cancel)?;
            let id = node.id;
            if id > 4 && !raw_ids.contains(&id) && !evidence_ids.contains(&id) {
                edits.push(Edit::SetRow(id, vec![]));
                edits.push(Edit::RemoveNode(id));
            }
        }
    }
    for i in 0..count {
        check(cancel)?;
        let (label, data) = if paged {
            ("RawPage", pages[i].as_slice())
        } else {
            ("Raw", docs[i].as_bytes())
        };
        put(&mut edits, STORY + i as Id, label, data, [])?;
    }
    put(
        &mut edits,
        1,
        "Observations",
        if paged { PAGE } else { b"UTF8" },
        raw_ids,
    )?;
    put(&mut edits, 2, "Definition", version, [1])?;
    put(
        &mut edits,
        3,
        "Qualification",
        digest(ledger).as_bytes(),
        [1, 2].into_iter().chain(evidence_ids),
    )?;
    for (i, b) in blocks.enumerate() {
        check(cancel)?;
        put(&mut edits, base + i as Id, "SpanEvidence", b, [2])?
    }
    put(&mut edits, 4, "Authority", b"", [2, 3])?;
    let c = commit(&store, head.as_slice(), &edits).map_err(err)?;
    check(cancel)?;
    let mut repo = match repo {
        Some(repo) => repo,
        None => Repository::create(path, Durability::Device).map_err(err)?,
    };
    Ok(hex(repo.publish(LEX, &c, &[]).map_err(err)?))
}
pub(super) struct Snapshot {
    pub docs: Vec<String>,
    pub ledger: Vec<u8>,
    pub disabled: Vec<u8>,
}
pub(super) fn raw_open(path: &Path, pin: &str, cancel: Cancel) -> Result<Snapshot> {
    check(cancel)?;
    if !path.is_file() {
        return Err("missing repository".into());
    }
    let r = Repository::open(path, Durability::Device).map_err(err)?;
    r.head(LEX).map_err(err)?.ok_or("missing head")?;
    let store = r.load(Verify::Now).map_err(err)?;
    check(cancel)?;
    let g = knotrail_learn::replay::reopen(&store, pin).map_err(err)?;
    let (name, ids) = get(&g, 1, "Observations")?;
    let paged = name == PAGE;
    let (base, version) = layout(if paged { 100000 } else { ids.len() })?;
    if ids.len() > if paged { 15000 } else { 10000 } {
        return Err("observation page count".into());
    }
    let (sum, refs) = get(&g, 3, "Qualification")?;
    let (disabled, inputs) = get(&g, 4, "Authority")?;
    if (!paged && name != b"UTF8")
        || get(&g, 2, "Definition")? != (version.to_vec(), vec![1])
        || !refs.starts_with(&[1, 2])
        || inputs != [2, 3]
    {
        return Err("incomplete authority".into());
    }
    // The rows below must visit all four roots and disjoint, consecutive
    // observation and evidence ranges. Each block has one back-reference.
    // Comparing both counts therefore excludes unreachable components too.
    let observations = ids.len() as u64;
    let blocks = (refs.len() - 2) as u64;
    if g.counts().map_err(err)? != (4 + observations + blocks, 5 + observations + 2 * blocks) {
        return Err("unreachable or unexpected graph declarations".into());
    }
    let mut docs = vec![];
    for (i, id) in ids.into_iter().enumerate() {
        check(cancel)?;
        if id != STORY + i as Id {
            return Err("changed story address".into());
        }
        let (bytes, deps) = get(&g, id, if paged { "RawPage" } else { "Raw" })?;
        if !deps.is_empty() {
            return Err("changed observation order".into());
        }
        if paged {
            unpack(&bytes, &mut docs)?;
        } else {
            docs.push(String::from_utf8(bytes).map_err(err)?);
        }
    }
    if layout(docs.len())?.0 != base {
        return Err("observation layout".into());
    }
    let mut ledger = vec![];
    for (i, &id) in refs.iter().skip(2).enumerate() {
        check(cancel)?;
        if id != base + i as Id {
            return Err("changed evidence address".into());
        }
        let (bytes, deps) = get(&g, id, "SpanEvidence")?;
        if deps != [2]
            || bytes.is_empty()
            || bytes.len() > 60000
            || (i + 3 < refs.len() && bytes.len() != 60000)
        {
            return Err("changed qualification dependencies".into());
        }
        ledger.extend(bytes);
    }
    if digest(&ledger).as_bytes() != sum {
        return Err("bad evidence digest".into());
    }
    Ok(Snapshot {
        docs,
        ledger,
        disabled,
    })
}

pub(super) fn switch(path: &Path, pin: &str, key: &[u8], cancel: Cancel) -> Result<String> {
    let mut repo = Repository::open(path, Durability::Device).map_err(err)?;
    let tip = repo.head(LEX).map_err(err)?.ok_or("missing head")?;
    if hex(tip) != pin {
        return Err("stale parent".into());
    }
    let store = repo.load(Verify::Now).map_err(err)?;
    let mut edits = vec![];
    put(&mut edits, 4, "Authority", key, [2, 3])?;
    let c = commit(&store, &[tip], &edits).map_err(err)?;
    check(cancel)?;
    Ok(hex(repo.publish(LEX, &c, &[]).map_err(err)?))
}

#[cfg(test)]
mod layout_tests {
    use super::*;
    #[test]
    fn lexical_layout_keeps_story_and_ledger_ids_disjoint() {
        for n in [1, 1000, 1001, 2500, 5000, 10000, 10001, 100000] {
            let (base, _) = layout(n).unwrap();
            assert!(STORY + n as Id <= base);
        }
        assert_eq!(layout(1000).unwrap().0, 10000);
        assert_ne!(layout(1000), layout(1001));
        assert!(layout(0).is_err() && layout(100001).is_err());
    }
}
