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
// Page and evidence addresses are disjoint across the entire story budget.
const EVIDENCE: Id = 120000;
const DEFINITION: &[u8] = b"lexical-pages-v3/log2-libm-0.2.16";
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
    if !(1..=super::MAX_STORIES).contains(&docs.len()) {
        return Err("observation capacity".into());
    }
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
    let pages = pack(docs)?;
    let count = pages.len();
    let blocks = ledger.chunks(60000);
    let raw_ids = STORY..STORY + count as Id;
    let evidence_ids = EVIDENCE..EVIDENCE + blocks.len() as Id;
    if let Some(pin) = parent {
        // Retire any pages and evidence blocks absent from this revision.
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
    for (i, page) in pages.iter().enumerate() {
        check(cancel)?;
        put(&mut edits, STORY + i as Id, "RawPage", page, [])?;
    }
    put(&mut edits, 1, "Observations", PAGE, raw_ids)?;
    put(&mut edits, 2, "Definition", DEFINITION, [1])?;
    put(
        &mut edits,
        3,
        "Qualification",
        digest(ledger).as_bytes(),
        [1, 2].into_iter().chain(evidence_ids),
    )?;
    for (i, b) in blocks.enumerate() {
        check(cancel)?;
        put(&mut edits, EVIDENCE + i as Id, "SpanEvidence", b, [2])?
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
pub(super) fn head(path: &Path) -> Result<String> {
    if !path.is_file() {
        return Err("missing repository".into());
    }
    let r = Repository::open(path, Durability::Device).map_err(err)?;
    r.head(LEX)
        .map_err(err)?
        .map(hex)
        .ok_or_else(|| "missing head".into())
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
    if name != PAGE || ids.is_empty() || ids.len() > 15000 {
        return Err("observation pages".into());
    }
    let (sum, refs) = get(&g, 3, "Qualification")?;
    let (disabled, inputs) = get(&g, 4, "Authority")?;
    if get(&g, 2, "Definition")? != (DEFINITION.to_vec(), vec![1])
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
    let mut previous = 0;
    for (i, id) in ids.into_iter().enumerate() {
        check(cancel)?;
        if id != STORY + i as Id {
            return Err("changed story address".into());
        }
        let (bytes, deps) = get(&g, id, "RawPage")?;
        if !deps.is_empty() {
            return Err("changed observation order".into());
        }
        let start = docs.len();
        unpack(&bytes, &mut docs)?;
        if i > 0 && previous + 2 + docs[start].len() <= 60000 {
            return Err("noncanonical observation page".into());
        }
        previous = bytes.len();
    }
    let mut ledger = vec![];
    for (i, &id) in refs.iter().skip(2).enumerate() {
        check(cancel)?;
        if id != EVIDENCE + i as Id {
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
    fn packed_records_preserve_boundaries_and_reject_truncation() {
        const { assert!(STORY + super::super::MAX_STORIES as Id <= EVIDENCE) };
        let mut docs = vec!["a".repeat(7498); 8];
        docs.push(String::new());
        let pages = pack(&docs).unwrap();
        assert_eq!(pages[0].len(), 60000);
        assert_eq!(pages[1], [0, 0]);
        let mut copy = Vec::new();
        for page in pages {
            unpack(&page, &mut copy).unwrap();
        }
        assert_eq!(copy, docs);
        for bad in [&[][..], &[0], &[2, 0, 1], &[1, 0, 255]] {
            assert!(unpack(bad, &mut vec![]).is_err());
        }
    }
}
