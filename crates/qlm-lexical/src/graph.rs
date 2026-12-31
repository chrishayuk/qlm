//! A language schema over native ordered2 declarations. No secondary model format.
use super::{check, compact, err, Cancel, Counts, Evidence, Result, Span};
use knotrail::{
    ordered2::{commit, Body, Durability, EdgeDecl, Edit, Graph, Repository, Store, Value, Verify},
    Id,
};
use std::{collections::BTreeSet, path::Path};

const LEX: &str = "lexical";
const STORY: Id = 1000;
const FACTS: Id = 1;
const RULE: Id = 2;
const INVENTORY: Id = 3;
const ROOT: Id = 4;
const BASE: Id = 5;
mod bulk;
mod projection;
mod publication;
// The inventory is ordered by fourth fit occurrence. The version also
// participates in the parentless Core import's source digest.
const VERSION: &str = "lexical-native-v2/log2-libm-0.2.16";

fn hex(pin: [u8; 32]) -> String {
    pin.iter().map(|b| format!("{b:02x}")).collect()
}
pub(super) fn digest(bytes: &[u8]) -> String {
    hex(knotrail::pin(bytes))
}

// The full spelling is checked independently. Never alias keys on a collision.
// Two adjacent IDs per key. Each node has space for four stable use identities.
fn address(key: &[u8]) -> Id {
    let prefix = u64::from_be_bytes(knotrail::pin(key)[..8].try_into().unwrap());
    (1 << 60) | ((prefix >> 5) << 1)
}
fn node(id: Id, label: &str, properties: &[(&str, Value)]) -> Result<Body> {
    Body::new(label, id, properties).map_err(err)
}
fn dependency(owner: Id, slot: Id, target: Id, role: &str) -> Result<EdgeDecl> {
    // Membership uses name targets, so insertion never changes a sibling's identity.
    let id = if owner == INVENTORY || owner == FACTS {
        target * 4
    } else {
        owner * 4 + slot + 1
    };
    Ok(EdgeDecl {
        id,
        target,
        port: 0,
        weight: 1.,
        body: node(owner, role, &[])?,
    })
}
fn predictor(split: usize, version: &str) -> Result<Body> {
    node(
        RULE,
        "SuffixPredictor",
        &[
            ("version", Value::Text(version)),
            ("fit_stories", Value::Uint(split as u64)),
            ("minimum_train", Value::Uint(4)),
            ("minimum_checks", Value::Uint(2)),
            ("gain_above_bits", Value::Float(1.)),
            ("maximum_bytes", Value::Uint(super::MAX as u64)),
        ],
    )
}
fn roots(split: usize) -> Result<Vec<(Id, Body, Vec<EdgeDecl>)>> {
    Ok(vec![
        (
            RULE,
            predictor(split, VERSION)?,
            vec![
                dependency(RULE, 0, FACTS, "TrainedOn")?,
                dependency(RULE, 1, BASE, "Background")?,
            ],
        ),
        (
            ROOT,
            node(ROOT, "LexicalModel", &[])?,
            vec![
                dependency(ROOT, 0, RULE, "Predictor")?,
                dependency(ROOT, 1, INVENTORY, "Retained")?,
            ],
        ),
    ])
}
fn story(id: Id, text: &str) -> Result<Body> {
    node(id, "Story", &[("text", Value::Text(text))])
}
fn identity(id: Id, key: &[u8]) -> Result<Body> {
    // Keys can be fragments of a Unicode scalar. These are literal bytes only.
    node(id, "Span", &[("key", Value::Bytes(key))])
}
fn provenance(id: Id, key: &[u8]) -> Result<Vec<EdgeDecl>> {
    let parent = if key.len() == 1 {
        BASE
    } else {
        address(&key[1..]) + 1
    };
    Ok(vec![
        dependency(id + 1, 0, FACTS, "MeasuredOn")?,
        dependency(id + 1, 1, parent, "ComparedWith")?,
    ])
}
fn links(id: Id, role: &str, withdrawn: bool) -> Result<Vec<EdgeDecl>> {
    Ok(vec![
        dependency(id, 0, id + 1, "Evidence")?,
        dependency(id, 1, RULE, role)?,
        dependency(
            id,
            2,
            RULE,
            if withdrawn { "Withdrawn" } else { "Permitted" },
        )?,
    ])
}
fn role(e: &Evidence) -> &'static str {
    if e.passes_screen {
        "Contributes"
    } else {
        "FrequencyOnly"
    }
}
fn exact(g: &Graph, id: Id, body: Body) -> Result<()> {
    if Body::from(g.get(id).map_err(err)?.record) != body {
        return Err(format!("invalid native properties at {id}"));
    }
    Ok(())
}
fn row(g: &Graph, id: Id, expected: &[EdgeDecl]) -> Result<()> {
    let actual = g.row(id).map_err(err)?;
    if actual.uses().len() != expected.len()
        || actual
            .uses()
            .iter()
            .zip(expected)
            .enumerate()
            .any(|(i, (e, want))| e.slot != i || e.owner != id || e.declaration() != *want)
    {
        return Err("changed dependency".into());
    }
    Ok(())
}
fn checked_keys(span: &Span, cancel: Cancel) -> Result<Vec<EdgeDecl>> {
    let mut seen = BTreeSet::new();
    let mut membership = Vec::with_capacity(span.keys.len());
    for key in &span.keys {
        check(cancel)?;
        let id = address(key);
        if !seen.insert(id) {
            return Err("span address collision".into());
        }
        membership.push(dependency(INVENTORY, 0, id, "Records")?);
    }
    Ok(membership)
}
pub(super) fn raw_save(
    path: &Path,
    docs: &[String],
    span: &Span,
    parent: Option<&str>,
    cancel: Cancel,
) -> Result<String> {
    check(cancel)?;
    let (repo, head, store) = if parent.is_some() {
        let r = Repository::open(path, Durability::Device).map_err(err)?;
        let h = r.head(LEX).map_err(err)?;
        if h.map(hex).as_deref() != parent {
            return Err("stale append".into());
        }
        let store = r.load(Verify::Now).map_err(err)?;
        (Some(r), h, store)
    } else {
        if path.exists() {
            return Err("destination exists".into());
        }
        (None, None, Store::new())
    };
    let c = if let Some(pin) = parent {
        let prior = knotrail_learn::replay::reopen(&store, pin).map_err(err)?;
        let edits = publication::changes(&prior, docs, span, cancel)?;
        check(cancel)?;
        commit(&store, head.as_slice(), &edits).map_err(err)?
    } else {
        bulk::initial(&store, docs, span, cancel)?
    };
    check(cancel)?;
    let mut repo = match repo {
        Some(r) => r,
        None => Repository::create(path, Durability::Device).map_err(err)?,
    };
    Ok(hex(repo.publish(LEX, &c, &[]).map_err(err)?))
}
pub(super) fn head(path: &Path) -> Result<String> {
    if !path.is_file() {
        return Err("missing repository".into());
    }
    Repository::open(path, Durability::Device)
        .map_err(err)?
        .head(LEX)
        .map_err(err)?
        .map(hex)
        .ok_or_else(|| "missing head".into())
}
pub(super) struct Snapshot {
    pub docs: Vec<String>,
    pub span: Span,
    pub disabled: Vec<Vec<u8>>,
}
pub(super) fn verified(path: &Path, pin: &str, cancel: Cancel) -> Result<Snapshot> {
    check(cancel)?;
    if !path.is_file() {
        return Err("missing repository".into());
    }
    let r = Repository::open(path, Durability::Device).map_err(err)?;
    r.head(LEX).map_err(err)?.ok_or("missing head")?;
    let store = r.load(Verify::Now).map_err(err)?;
    let g = knotrail_learn::replay::reopen(&store, pin).map_err(err)?;
    check(cancel)?;
    if g.get(RULE).map_err(err)?.record.get("version") != Some(Value::Text(VERSION)) {
        return Err(format!("unsupported lexical format, expected {VERSION}"));
    }
    exact(&g, FACTS, node(FACTS, "Observations", &[])?)?;
    exact(&g, INVENTORY, node(INVENTORY, "Inventory", &[])?)?;
    let observed = g.row(FACTS).map_err(err)?;
    let n = observed.uses().len();
    if !(1..=super::MAX_STORIES).contains(&n) {
        return Err("story budget".into());
    }
    for (id, body, edges) in roots(n * 4 / 5)? {
        exact(&g, id, body)?;
        row(&g, id, &edges)?;
    }
    let mut docs = Vec::with_capacity(n);
    let mut bytes = 0;
    for (i, edge) in observed.uses().iter().enumerate() {
        check(cancel)?;
        let id = STORY + i as Id;
        if edge.owner != FACTS
            || edge.slot != i
            || edge.declaration() != dependency(FACTS, 0, id, "Observed")?
        {
            return Err("changed observation order".into());
        }
        let Some(Value::Text(text)) = g.get(id).map_err(err)?.record.get("text") else {
            return Err("missing text".into());
        };
        bytes += text.len() + 1;
        if text.len() > super::MAX_STORY_BYTES || bytes > 160_000_000 {
            return Err("observation budget".into());
        }
        exact(&g, id, story(id, text)?)?;
        docs.push(text.to_owned());
    }
    super::validate(&docs, cancel)?;
    let (span, disabled) = projection::load(&g, n, cancel)?;
    // Independent verification can reject the revision. Its temporary counts
    // and decisions cannot feed execution.
    projection::audit(&g, &docs, cancel)?;
    Ok(Snapshot {
        docs,
        span,
        disabled,
    })
}
pub(super) fn switch(
    path: &Path,
    pin: &str,
    changes: &[(&[u8], bool)],
    cancel: Cancel,
) -> Result<String> {
    let mut repo = Repository::open(path, Durability::Device).map_err(err)?;
    let tip = repo.head(LEX).map_err(err)?.ok_or("missing head")?;
    if hex(tip) != pin {
        return Err("stale parent".into());
    }
    let store = repo.load(Verify::OnRead).map_err(err)?;
    let g = knotrail_learn::replay::reopen(&store, pin).map_err(err)?;
    let mut edits = vec![];
    for &(key, on) in changes {
        check(cancel)?;
        let id = address(key);
        exact(&g, id, identity(id, key)?)?;
        let before = dependency(id, 2, RULE, if on { "Withdrawn" } else { "Permitted" })?;
        let current = g.edge(before.id).map_err(err)?;
        if current.owner != id || current.slot != 2 || current.declaration() != before {
            return Err("standing mismatch".into());
        }
        edits.push(Edit::ReplaceEdge(dependency(
            id,
            2,
            RULE,
            if on { "Permitted" } else { "Withdrawn" },
        )?));
    }
    check(cancel)?;
    let c = commit(&store, &[tip], &edits).map_err(err)?;
    check(cancel)?;
    Ok(hex(repo.publish(LEX, &c, &[]).map_err(err)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Model;

    #[test]
    fn public_graph_exposes_stable_keys_and_typed_measurements() -> Result<()> {
        let d = tempfile::tempdir().map_err(err)?;
        let path = d.path().join("facts");
        let stories: Vec<_> = include_str!("../fixtures/authority.txt")
            .lines()
            .cycle()
            .take(100)
            .map(str::to_owned)
            .collect();
        let a = Model::build(&path, &stories)?;
        let b = Model::set_span(&path, &a, b"un", false)?;
        let c = Model::set_span(&path, &b, b"un", true)?;
        let next = Model::append(&path, &c, &stories)?;
        let r = Repository::open(&path, Durability::Device).map_err(err)?;
        let store = r.load(Verify::Now).map_err(err)?;
        let mut seen = None;
        for pin in [&a, &b, &c, &next] {
            let g = knotrail_learn::replay::reopen(&store, pin).map_err(err)?;
            let nodes = g.nodes().map_err(err)?;
            let find = |key: &[u8]| {
                nodes
                    .iter()
                    .find(|n| n.record.get("key") == Some(Value::Bytes(key)))
                    .unwrap()
                    .id
            };
            let id = find(b"un");
            let edges = g.row(id).map_err(err)?;
            let [evidence, gate, standing] = edges.uses() else {
                panic!()
            };
            assert_eq!(
                standing.record.label,
                if pin == &b { "Withdrawn" } else { "Permitted" }
            );
            let ids = (id, evidence.target, evidence.id, gate.id);
            assert_eq!(seen.get_or_insert(ids), &ids);
            let proof = g.get(evidence.target).map_err(err)?.record;
            assert_eq!(proof.label, "SpanEvidence");
            let factor = if pin == &next { 2 } else { 1 };
            assert_eq!(proof.get("train"), Some(Value::Uint(40 * factor)));
            assert_eq!(proof.get("checks"), Some(Value::Uint(10 * factor)));
            assert!(matches!(proof.get("gain_bits"),Some(Value::Float(v)) if v>1.));
            let prior = g.row(evidence.target).map_err(err)?.uses()[1].target;
            assert_eq!(prior, g.row(find(b"n")).map_err(err)?.uses()[0].target);
            assert_eq!(
                g.get(STORY).map_err(err)?.record.get("text"),
                Some(Value::Text(&stories[0]))
            );
            assert_eq!(
                g.get(STORY + 10).map_err(err)?.record.get("text"),
                Some(Value::Text(&stories[0]))
            );
        }
        Ok(())
    }
    #[test]
    fn incompatible_format_refuses_reads_and_changes_before_projection() -> Result<()> {
        // Only the declaration changes. Even a graph with a matching inventory
        // and valid evidence cannot stand in for another format.
        let d = tempfile::tempdir().map_err(err)?;
        let path = d.path().join("version");
        let docs = vec!["aaaaa".to_owned(); 20];
        let good = Model::build(&path, &docs)?;
        let expected = "unsupported lexical format, expected lexical-native-v2/log2-libm-0.2.16";
        for version in ["lexical-native-v1/log2-libm-0.2.16", "future", ""] {
            let mut r = Repository::open(&path, Durability::Device).map_err(err)?;
            let store = r.load(Verify::Now).map_err(err)?;
            let edit = Edit::PutNode(RULE, predictor(docs.len() * 4 / 5, version)?);
            let c = commit(&store, &[r.head(LEX).map_err(err)?.unwrap()], &[edit]).map_err(err)?;
            let bad = hex(r.publish(LEX, &c, &[]).map_err(err)?);
            drop(r);
            assert_eq!(Model::open(&path, &bad).err().as_deref(), Some(expected));
            assert_eq!(
                Model::open_head(&path, &|| false).err().as_deref(),
                Some(expected)
            );
            assert_eq!(Model::append(&path, &bad, &docs).unwrap_err(), expected);
            assert_eq!(
                Model::set_span(&path, &bad, b"a", false).unwrap_err(),
                expected
            );
            assert_eq!(head(&path)?, bad);
            assert_eq!(Model::open(&path, &good)?.pin(), good);
        }
        Ok(())
    }
    #[test]
    fn tampered_counts_parents_and_roles_fail_closed() -> Result<()> {
        let docs = vec!["aaaaa".to_owned(); 20];
        let id = address(b"aa");
        let mut wrong = provenance(id, b"aa")?;
        wrong[1].target = RULE;
        for edit in [
            Edit::PutNode(
                id + 1,
                node(
                    id + 1,
                    "SpanEvidence",
                    &[
                        ("checks", Value::Uint(1)),
                        ("train", Value::Uint(4)),
                        ("gain_bits", Value::Float(4.)),
                    ],
                )?,
            ),
            Edit::SetRow(id + 1, wrong),
            Edit::SetRow(id, links(id, "Promoted", false)?),
        ] {
            let d = tempfile::tempdir().map_err(err)?;
            let path = d.path().join("db");
            let good = Model::build(&path, &docs)?;
            let mut r = Repository::open(&path, Durability::Device).map_err(err)?;
            let store = r.load(Verify::Now).map_err(err)?;
            let c = commit(&store, &[r.head(LEX).map_err(err)?.unwrap()], &[edit]).map_err(err)?;
            let bad = hex(r.publish(LEX, &c, &[]).map_err(err)?);
            drop(r);
            assert!(Model::open(&path, &bad).is_err());
            Model::open(&path, &good)?;
        }
        Ok(())
    }
}
