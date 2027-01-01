//! A language schema over native ordered2 declarations. No secondary model format.
use super::{
    check, compact, probability::source_name, rejected, storage, Cancel, Counts, Error, Evidence,
    Result, Rule, SourceEvidence, Span,
};
use compact::{Corpus, Fit};
use knotrail::{
    ordered2::{
        commit, Body, Durability, EdgeDecl, Edit, Graph, Outgoing, Record, Repository, Store,
        Value, Verify, Visited,
    },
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
const SOURCES: Id = 6;
// Two adjacent IDs per word source: its definition, then its evidence.
const SOURCE: Id = 100;
// Every span identity has this bit set. No other identity reaches it.
const SPANS: Id = 1 << 60;
mod bulk;
mod projection;
mod publication;
// The screen compares each key with the shorter suffixes that passed, the
// predictor node carries every supplied parameter, and each word and prompt
// source is a definition with its own measured evidence and standing.
// The version also participates in the parentless Core import's source digest.
const VERSION: &str = "lexical-native-v4/log2-libm-0.2.16";

fn hex(pin: [u8; 32]) -> String {
    pin.iter().map(|b| format!("{b:02x}")).collect()
}
pub(super) fn digest(bytes: &[u8]) -> String {
    hex(knotrail::pin(bytes))
}

// The full spelling is checked independently. Never alias keys on a collision.
// Two adjacent IDs per key. Each node has space for four stable use identities.
fn address(key: &[u8]) -> Id {
    let pin = knotrail::pin(key);
    let prefix = u64::from_be_bytes([
        pin[0], pin[1], pin[2], pin[3], pin[4], pin[5], pin[6], pin[7],
    ]);
    SPANS | ((prefix >> 5) << 1)
}
fn node(id: Id, label: &str, properties: &[(&str, Value)]) -> Result<Body> {
    Body::new(label, id, properties).map_err(storage)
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
fn predictor(rule: &Rule, version: &str) -> Result<Body> {
    node(
        RULE,
        "SuffixPredictor",
        &[
            ("version", Value::Text(version)),
            ("fit_numerator", Value::Uint(rule.fit_numerator)),
            ("fit_denominator", Value::Uint(rule.fit_denominator)),
            ("fit_stories", Value::Uint(rule.fit_stories as u64)),
            ("minimum_train", Value::Uint(rule.minimum_train.into())),
            ("minimum_checks", Value::Uint(rule.minimum_checks.into())),
            ("gain_above_bits", Value::Float(rule.gain_above_bits)),
            ("maximum_bytes", Value::Uint(rule.maximum_bytes as u64)),
            ("smoothing", Value::Float(rule.smoothing)),
            ("floor", Value::Float(rule.floor)),
            ("span_weight", Value::Float(rule.span_weight)),
            ("word_contexts", Value::Uint(rule.word_contexts as u64)),
            (
                "word_lookup_bytes",
                Value::Uint(rule.word_lookup_bytes as u64),
            ),
            (
                "source_check_stories",
                Value::Uint(rule.source_check_stories as u64),
            ),
        ],
    )
}
// The declared parameters are the ones every computation uses.
fn read_rule(g: &Graph) -> Result<Rule> {
    let record = g.get(RULE).map_err(storage)?.record;
    if record.get("version") != Some(Value::Text(VERSION)) {
        return Err(Error::Unsupported { expected: VERSION });
    }
    let invalid = || rejected("invalid predictor rule");
    let uint = |name| match record.get(name) {
        Some(Value::Uint(v)) => Ok(v),
        _ => Err(invalid()),
    };
    let float = |name| match record.get(name) {
        Some(Value::Float(v)) => Ok(v),
        _ => Err(invalid()),
    };
    let size = |name| usize::try_from(uint(name)?).map_err(|_| invalid());
    let count = |name| u32::try_from(uint(name)?).map_err(|_| invalid());
    let rule = Rule {
        fit_numerator: uint("fit_numerator")?,
        fit_denominator: uint("fit_denominator")?,
        fit_stories: size("fit_stories")?,
        minimum_train: count("minimum_train")?,
        minimum_checks: count("minimum_checks")?,
        gain_above_bits: float("gain_above_bits")?,
        maximum_bytes: size("maximum_bytes")?,
        smoothing: float("smoothing")?,
        floor: float("floor")?,
        span_weight: float("span_weight")?,
        word_contexts: size("word_contexts")?,
        word_lookup_bytes: size("word_lookup_bytes")?,
        source_check_stories: size("source_check_stories")?,
    };
    exact(g, RULE, predictor(&rule, VERSION)?)?;
    Ok(rule)
}
fn roots(rule: &Rule) -> Result<Vec<(Id, Body, Vec<EdgeDecl>)>> {
    Ok(vec![
        (
            RULE,
            predictor(rule, VERSION)?,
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
                dependency(ROOT, 2, SOURCES, "WordEvidence")?,
            ],
        ),
        (
            SOURCES,
            node(SOURCES, "WordSources", &[])?,
            (0..=rule.word_contexts)
                .map(|i| dependency(SOURCES, i as Id, source_id(i), "Blends"))
                .collect::<Result<_>>()?,
        ),
    ])
}
fn source_id(index: usize) -> Id {
    SOURCE + 2 * index as Id
}
// A history source addresses the partial word with some preceding whole
// words. The prompt source repeats what followed the longest such address.
fn source(index: usize, rule: &Rule) -> Result<Body> {
    let id = source_id(index);
    if index == rule.word_contexts {
        node(id, "WordSource", &[("kind", Value::Text("prompt"))])
    } else {
        node(
            id,
            "WordSource",
            &[
                ("kind", Value::Text("history")),
                ("preceding_words", Value::Uint(index as u64)),
            ],
        )
    }
}
fn source_measurement(index: usize, e: &SourceEvidence) -> Result<Body> {
    node(
        source_id(index) + 1,
        "SourceEvidence",
        &[
            ("stories", Value::Uint(e.stories.into())),
            ("checks", Value::Uint(e.checks)),
            ("gain_bits", Value::Float(e.gain)),
        ],
    )
}
fn source_provenance(index: usize) -> Result<Vec<EdgeDecl>> {
    let id = source_id(index) + 1;
    let earlier = if index == 0 { BASE } else { id - 2 };
    Ok(vec![
        dependency(id, 0, FACTS, "MeasuredOn")?,
        dependency(id, 1, earlier, "ComparedWith")?,
    ])
}
// These sources are supplied. None has yet been selected by a learner.
const SUPPLIED: &str = "Supplied";
/// Every declaration of the word sources, in increasing native ID order.
fn source_rows(rule: &Rule, found: &[SourceEvidence]) -> Result<Vec<(Id, Body, Vec<EdgeDecl>)>> {
    let mut rows = vec![];
    for (i, e) in found.iter().enumerate() {
        let id = source_id(i);
        rows.push((id, source(i, rule)?, links(id, SUPPLIED, false)?));
        rows.push((id + 1, source_measurement(i, e)?, source_provenance(i)?));
    }
    Ok(rows)
}
fn story(id: Id, text: &str) -> Result<Body> {
    node(id, "Story", &[("text", Value::Text(text))])
}
fn identity(id: Id, key: &[u8]) -> Result<Body> {
    // Keys can be fragments of a Unicode scalar. These are literal bytes only.
    node(id, "Span", &[("key", Value::Bytes(key))])
}
// The evidence that a key was compared with: its next shorter suffix, or the marginal.
fn comparator(key: &[u8]) -> Id {
    if key.len() == 1 {
        BASE
    } else {
        address(&key[1..]) + 1
    }
}
fn provenance(id: Id, key: &[u8]) -> Result<Vec<EdgeDecl>> {
    let parent = comparator(key);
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
    if Body::from(g.get(id).map_err(storage)?.record) != body {
        return Err(rejected(format!("invalid native properties at {id}")));
    }
    Ok(())
}
fn row(g: &Graph, id: Id, expected: &[EdgeDecl]) -> Result<()> {
    let actual = g.row(id).map_err(storage)?;
    if actual.uses().len() != expected.len()
        || actual
            .uses()
            .iter()
            .zip(expected)
            .enumerate()
            .any(|(i, (e, want))| e.slot != i || e.owner != id || e.declaration() != *want)
    {
        return Err(rejected("changed dependency"));
    }
    Ok(())
}
fn checked_keys(keys: &[Vec<u8>], cancel: Cancel) -> Result<Vec<EdgeDecl>> {
    let mut seen = BTreeSet::new();
    let mut membership = Vec::with_capacity(keys.len());
    for key in keys {
        check(cancel)?;
        let id = address(key);
        if !seen.insert(id) {
            return Err(rejected("span address collision"));
        }
        membership.push(dependency(INVENTORY, 0, id, "Records")?);
    }
    Ok(membership)
}
fn publish(repo: &mut Repository, c: &knotrail::ordered2::Commit) -> Result<String> {
    Ok(hex(repo.publish(LEX, c, &[]).map_err(storage)?))
}
pub(super) fn create(
    path: &Path,
    corpus: &Corpus,
    fit: &Fit,
    rule: &Rule,
    cancel: Cancel,
) -> Result<String> {
    check(cancel)?;
    let c = bulk::initial(&Store::new(), corpus, fit, rule, cancel)?;
    // The repository appears only after the last cancellation check.
    check(cancel)?;
    if path.exists() {
        return Err(Error::Request("destination exists"));
    }
    let mut repo = Repository::create(path, Durability::Device).map_err(storage)?;
    publish(&mut repo, &c)
}
fn repository(path: &Path) -> Result<(Repository, knotrail::Pin)> {
    if !path.is_file() {
        return Err(Error::Request("missing repository"));
    }
    let repo = Repository::open(path, Durability::Device).map_err(storage)?;
    let head = repo
        .head(LEX)
        .map_err(storage)?
        .ok_or(Error::Request("missing head"))?;
    Ok((repo, head))
}
pub(super) fn head(path: &Path) -> Result<String> {
    Ok(hex(repository(path)?.1))
}
// One load of the repository history for each operation.
fn live(path: &Path, pin: &str) -> Result<(Repository, knotrail::Pin)> {
    let (repo, head) = repository(path)?;
    if hex(head) != pin {
        return Err(Error::Stale);
    }
    Ok((repo, head))
}
pub(super) struct Snapshot {
    pub corpus: Corpus,
    pub span: Span,
    pub disabled: Vec<Vec<u8>>,
    pub sources: Vec<SourceEvidence>,
    pub rule: Rule,
}
// Ordered observations and the declared rule, with every root checked.
fn observations(g: &Graph, cancel: Cancel) -> Result<(Corpus, Rule)> {
    check(cancel)?;
    let rule = read_rule(g)?;
    exact(g, FACTS, node(FACTS, "Observations", &[])?)?;
    exact(g, INVENTORY, node(INVENTORY, "Inventory", &[])?)?;
    let observed = g.row(FACTS).map_err(storage)?;
    let n = observed.uses().len();
    if !(1..=super::MAX_STORIES).contains(&n) {
        return Err(rejected("story budget"));
    }
    rule.check(n)?;
    for (id, body, edges) in roots(&rule)? {
        exact(g, id, body)?;
        row(g, id, &edges)?;
    }
    let mut corpus = Corpus::empty();
    for (i, edge) in observed.uses().iter().enumerate() {
        check(cancel)?;
        let id = STORY + i as Id;
        if edge.owner != FACTS
            || edge.slot != i
            || edge.declaration() != dependency(FACTS, 0, id, "Observed")?
        {
            return Err(rejected("changed observation order"));
        }
        let Some(Value::Text(text)) = g.get(id).map_err(storage)?.record.get("text") else {
            return Err(rejected("missing text"));
        };
        exact(g, id, story(id, text)?)?;
        corpus.push(text)?;
    }
    Ok((corpus, rule))
}
fn snapshot(g: &Graph, cancel: Cancel) -> Result<Snapshot> {
    let (corpus, rule) = observations(g, cancel)?;
    let (span, disabled) = projection::load(g, corpus.len(), &rule, cancel)?;
    let sources = projection::load_sources(g, &rule)?;
    Ok(Snapshot {
        corpus,
        span,
        disabled,
        sources,
        rule,
    })
}
fn pinned<T>(
    path: &Path,
    pin: &str,
    verify: Verify,
    cancel: Cancel,
    read: impl FnOnce(&Graph) -> Result<T>,
) -> Result<T> {
    check(cancel)?;
    let (repo, _) = repository(path)?;
    let store = repo.load(verify).map_err(storage)?;
    let g = knotrail_learn::replay::reopen(&store, pin).map_err(storage)?;
    check(cancel)?;
    read(&g)
}
pub(super) fn open(path: &Path, pin: &str, cancel: Cancel) -> Result<Snapshot> {
    // Core reads and checks each object as the open reaches it, and the span
    // visit keeps none of them. Peak memory is then the predictor's own.
    pinned(path, pin, Verify::OnRead, cancel, |g| snapshot(g, cancel))
}
pub(super) fn verify(path: &Path, pin: &str, cancel: Cancel) -> Result<()> {
    // The replay checks the whole repository first, history and indexes included.
    pinned(path, pin, Verify::Now, cancel, |g| {
        let found = snapshot(g, cancel)?;
        projection::replay(g, &found.corpus, &found.rule, cancel)
    })
}
pub(super) fn append(
    path: &Path,
    pin: &str,
    additional: &[String],
    cancel: Cancel,
) -> Result<String> {
    check(cancel)?;
    let (mut repo, head) = live(path, pin)?;
    let store = repo.load(Verify::Now).map_err(storage)?;
    let g = knotrail_learn::replay::reopen(&store, pin).map_err(storage)?;
    let Snapshot {
        mut corpus, rule, ..
    } = snapshot(&g, cancel)?;
    corpus.extend(additional, cancel)?;
    let rule = rule.refit(corpus.len());
    let fit = compact::build(&corpus, &rule, cancel)?;
    let edits = publication::changes(&g, &corpus, &fit, &rule, cancel)?;
    check(cancel)?;
    let c = commit(&store, &[head], &edits).map_err(storage)?;
    check(cancel)?;
    publish(&mut repo, &c)
}
pub(super) fn switch(
    path: &Path,
    pin: &str,
    changes: &[(&[u8], bool)],
    cancel: Cancel,
) -> Result<String> {
    let (mut repo, tip) = live(path, pin)?;
    let store = repo.load(Verify::OnRead).map_err(storage)?;
    let g = knotrail_learn::replay::reopen(&store, pin).map_err(storage)?;
    read_rule(&g)?;
    let refused = Error::Request("invalid authority change");
    let mut edits = vec![];
    for &(key, on) in changes {
        check(cancel)?;
        let id = address(key);
        let known = g.occurrence(id).map_err(storage)?;
        if known.is_none_or(|n| n.record.get("key") != Some(Value::Bytes(key))) {
            return Err(refused);
        }
        let before = dependency(id, 2, RULE, if on { "Withdrawn" } else { "Permitted" })?;
        let current = g.edge(before.id).map_err(storage)?;
        if current.owner != id || current.slot != 2 || current.declaration() != before {
            return Err(refused);
        }
        edits.push(Edit::ReplaceEdge(dependency(
            id,
            2,
            RULE,
            if on { "Permitted" } else { "Withdrawn" },
        )?));
    }
    check(cancel)?;
    let c = commit(&store, &[tip], &edits).map_err(storage)?;
    check(cancel)?;
    publish(&mut repo, &c)
}
/// Change the standing of word sources in one commit against the live head.
pub(super) fn switch_sources(
    path: &Path,
    pin: &str,
    changes: &[(&str, bool)],
    cancel: Cancel,
) -> Result<String> {
    let (mut repo, tip) = live(path, pin)?;
    let store = repo.load(Verify::OnRead).map_err(storage)?;
    let g = knotrail_learn::replay::reopen(&store, pin).map_err(storage)?;
    let rule = read_rule(&g)?;
    let refused = Error::Request("invalid authority change");
    let mut edits = vec![];
    for &(name, on) in changes {
        check(cancel)?;
        let Some(index) = (0..=rule.word_contexts).find(|&i| source_name(i, &rule) == name) else {
            return Err(refused);
        };
        let id = source_id(index);
        exact(&g, id, source(index, &rule)?)?;
        let before = dependency(id, 2, RULE, if on { "Withdrawn" } else { "Permitted" })?;
        let current = g.edge(before.id).map_err(storage)?;
        if current.owner != id || current.slot != 2 || current.declaration() != before {
            return Err(refused);
        }
        edits.push(Edit::ReplaceEdge(dependency(
            id,
            2,
            RULE,
            if on { "Permitted" } else { "Withdrawn" },
        )?));
    }
    check(cancel)?;
    let c = commit(&store, &[tip], &edits).map_err(storage)?;
    check(cancel)?;
    publish(&mut repo, &c)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Model;

    #[test]
    fn public_graph_exposes_stable_keys_and_typed_measurements() -> Result<()> {
        let d = tempfile::tempdir().map_err(storage)?;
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
        let r = Repository::open(&path, Durability::Device).map_err(storage)?;
        let store = r.load(Verify::Now).map_err(storage)?;
        let mut seen = None;
        for pin in [&a, &b, &c, &next] {
            let g = knotrail_learn::replay::reopen(&store, pin).map_err(storage)?;
            let nodes = g.nodes().map_err(storage)?;
            let find = |key: &[u8]| {
                nodes
                    .iter()
                    .find(|n| n.record.get("key") == Some(Value::Bytes(key)))
                    .unwrap()
                    .id
            };
            let id = find(b"un");
            let edges = g.row(id).map_err(storage)?;
            let [evidence, gate, standing] = edges.uses() else {
                panic!()
            };
            assert_eq!(
                standing.record.label,
                if pin == &b { "Withdrawn" } else { "Permitted" }
            );
            let ids = (id, evidence.target, evidence.id, gate.id);
            assert_eq!(seen.get_or_insert(ids), &ids);
            let proof = g.get(evidence.target).map_err(storage)?.record;
            assert_eq!(proof.label, "SpanEvidence");
            let factor = if pin == &next { 2 } else { 1 };
            assert_eq!(proof.get("train"), Some(Value::Uint(40 * factor)));
            assert_eq!(proof.get("checks"), Some(Value::Uint(10 * factor)));
            assert!(matches!(proof.get("gain_bits"),Some(Value::Float(v)) if v>1.));
            let prior = g.row(evidence.target).map_err(storage)?.uses()[1].target;
            assert_eq!(prior, g.row(find(b"n")).map_err(storage)?.uses()[0].target);
            assert_eq!(
                g.get(STORY).map_err(storage)?.record.get("text"),
                Some(Value::Text(&stories[0]))
            );
            assert_eq!(
                g.get(STORY + 10).map_err(storage)?.record.get("text"),
                Some(Value::Text(&stories[0]))
            );
        }
        Ok(())
    }
    #[test]
    fn incompatible_format_refuses_reads_and_changes_before_projection() -> Result<()> {
        // Only the declaration changes. Even a graph with a matching inventory
        // and valid evidence cannot stand in for another format.
        let d = tempfile::tempdir().map_err(storage)?;
        let path = d.path().join("version");
        let docs = vec!["aaaaa".to_owned(); 20];
        let good = Model::build(&path, &docs)?;
        let expected = Error::Unsupported { expected: VERSION };
        assert_eq!(
            expected.to_string(),
            "unsupported lexical format, expected lexical-native-v4/log2-libm-0.2.16"
        );
        let rule = Rule::standard(docs.len());
        for version in [
            "lexical-native-v3/log2-libm-0.2.16",
            "lexical-native-v2/log2-libm-0.2.16",
            "lexical-native-v1/log2-libm-0.2.16",
            "future",
            "",
        ] {
            let mut r = Repository::open(&path, Durability::Device).map_err(storage)?;
            let store = r.load(Verify::Now).map_err(storage)?;
            let edit = Edit::PutNode(RULE, predictor(&rule, version)?);
            let c = commit(&store, &[r.head(LEX).map_err(storage)?.unwrap()], &[edit])
                .map_err(storage)?;
            let bad = hex(r.publish(LEX, &c, &[]).map_err(storage)?);
            drop(r);
            let run = &|| false;
            assert_eq!(Model::open(&path, &bad).err(), Some(expected.clone()));
            assert_eq!(Model::open_head(&path, run).err(), Some(expected.clone()));
            assert_eq!(Model::verify(&path, &bad, run), Err(expected.clone()));
            assert_eq!(Model::append(&path, &bad, &docs), Err(expected.clone()));
            assert_eq!(
                Model::set_span(&path, &bad, b"a", false),
                Err(expected.clone())
            );
            assert_eq!(head(&path)?, bad);
            assert_eq!(Model::open(&path, &good)?.pin(), good);
        }
        Ok(())
    }
    #[test]
    fn malformed_counts_parents_and_roles_fail_closed() -> Result<()> {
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
            let d = tempfile::tempdir().map_err(storage)?;
            let path = d.path().join("db");
            let good = Model::build(&path, &docs)?;
            let mut r = Repository::open(&path, Durability::Device).map_err(storage)?;
            let store = r.load(Verify::Now).map_err(storage)?;
            let c = commit(&store, &[r.head(LEX).map_err(storage)?.unwrap()], &[edit])
                .map_err(storage)?;
            let bad = hex(r.publish(LEX, &c, &[]).map_err(storage)?);
            drop(r);
            assert!(matches!(Model::open(&path, &bad), Err(Error::Rejected(_))));
            Model::open(&path, &good)?;
        }
        Ok(())
    }
}
