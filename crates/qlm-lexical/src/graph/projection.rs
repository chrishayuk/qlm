//! Only this projection feeds the byte predictor. The replay returns no model data.
use super::*;
use compact::Stated;
use std::{
    cmp::Reverse,
    collections::{binary_heap::PeekMut, BinaryHeap},
};

// Each continuation is a native unsigned property. Event 256 is end of story.
fn histogram(
    id: Id,
    label: &str,
    fields: &[(&str, Value)],
    cells: impl Iterator<Item = (usize, u32)>,
) -> Result<Body> {
    let named: Vec<_> = cells
        .map(|(y, n)| (format!("next_{y}"), Value::Uint(n.into())))
        .collect();
    let mut props = fields.to_vec();
    props.extend(named.iter().map(|(name, v)| (name.as_str(), *v)));
    node(id, label, &props)
}
pub(super) fn base(counts: &Counts) -> Result<Body> {
    histogram(BASE, "Marginal", &[], counts.cells.iter().copied())
}
pub(super) fn measurement(id: Id, e: &Evidence, cells: &[(u16, u32)]) -> Result<Body> {
    histogram(
        id + 1,
        "SpanEvidence",
        &[
            ("train", Value::Uint(e.train.into())),
            ("checks", Value::Uint(e.checks.into())),
            ("gain_bits", Value::Float(e.gain)),
        ],
        cells.iter().map(|&(y, n)| (y as usize, n)),
    )
}
// One native continuation count, or none if the property is something else.
fn read_count(name: &str, value: Value) -> Result<Option<(u16, u32)>> {
    let Some(event) = name.strip_prefix("next_") else {
        return Ok(None);
    };
    let (Ok(y), Value::Uint(n)) = (event.parse::<usize>(), value) else {
        return Err(rejected("invalid count"));
    };
    if y > super::super::EOS || !(1..=super::super::MAX_OBSERVATION_BYTES as u64).contains(&n) {
        return Err(rejected("count range"));
    }
    Ok(Some((y as u16, n as u32)))
}
/// Append the counts of a record and give their total.
fn read_counts(record: Record<'_>, cells: &mut Vec<(u16, u32)>) -> Result<u32> {
    let (from, mut total) = (cells.len(), 0u32);
    for (name, value) in record.properties() {
        if let Some((y, n)) = read_count(name, value)? {
            total = total
                .checked_add(n)
                .ok_or_else(|| rejected("count overflow"))?;
            cells.push((y, n));
        }
    }
    if total == 0
        || total as usize > super::super::MAX_OBSERVATION_BYTES
        || cells.len() - from > 257
    {
        return Err(rejected("invalid histogram"));
    }
    Ok(total)
}
// A visit ends with the engine's error or with a refusal of what it met.
struct Ended(Error);
impl From<knotrail::Error> for Ended {
    fn from(e: knotrail::Error) -> Self {
        Self(storage(e))
    }
}
impl From<Error> for Ended {
    fn from(e: Error) -> Self {
        Self(e)
    }
}
// Declarations met between two polls of cancellation, and the fewest spans
// that are worth a thread of their own.
const POLL: usize = if cfg!(test) { 64 } else { 1 << 16 };
const SHARE: usize = if cfg!(test) { 64 } else { 1 << 14 };
const READERS: usize = 8;
/// The spans that one reader met, in the order of the suffix index.
#[derive(Default)]
struct Part {
    rows: Vec<Stated>,
    cells: Vec<(u16, u32)>,
}
/// The same as comparing its declaration with `dependency`, without a copy of either.
fn depends(e: &Outgoing<'_>, owner: Id, slot: usize, target: Id, role: &str) -> Result<()> {
    let same = e.owner == owner
        && e.slot == slot
        && e.id == owner * 4 + slot as Id + 1
        && e.target == target
        && e.port == 0
        && e.weight == 1.
        && e.record.origin == owner
        && e.record.label == role
        && e.record.properties().next().is_none();
    #[cfg(test)]
    assert_eq!(
        same,
        e.owner == owner
            && e.slot == slot
            && e.declaration() == dependency(owner, slot as Id, target, role)?
    );
    same.then_some(())
        .ok_or_else(|| rejected("changed dependency"))
}
// Every span is two adjacent nodes above every other identity: the key with
// three uses, then its evidence with two. One ordered visit meets all seven
// declarations of each span in turn. Nothing else may lie in the range.
fn visit(
    g: &Graph,
    ids: &[Id],
    range: std::ops::RangeInclusive<Id>,
    rule: &Rule,
    poll: impl Fn() -> Result<()>,
) -> Result<Part> {
    let mut out = Part::default();
    out.rows.reserve_exact(ids.len());
    let (mut step, mut met, mut parent) = (0, 0usize, 0);
    g.visit(range, |item| -> std::result::Result<(), Ended> {
        if met % POLL == 0 {
            poll()?;
        }
        met += 1;
        let at = out.rows.len() - usize::from(step > 0);
        let id = *ids
            .get(at)
            .ok_or_else(|| rejected("unexpected span declaration"))?;
        match (step, item) {
            (0, Visited::Node(node)) if node.id == id => {
                let r = node.record;
                let Some(Value::Bytes(key)) = r.get("key") else {
                    return Err(rejected("missing key").into());
                };
                if key.is_empty() || key.len() > rule.maximum_bytes || id != address(key) {
                    return Err(rejected("invalid key").into());
                }
                if r.label != "Span" || r.origin != id || r.properties().count() != 1 {
                    return Err(rejected(format!("invalid native properties at {id}")).into());
                }
                parent = comparator(key);
                out.rows.push(Stated::new(key));
            }
            (1, Visited::Use(e)) => depends(&e, id, 0, id + 1, "Evidence")?,
            (2, Visited::Use(e)) => {
                let passes = match e.record.label {
                    "Contributes" => true,
                    "FrequencyOnly" => false,
                    _ => return Err(rejected("invalid contribution").into()),
                };
                out.rows[at].passes_screen = passes;
                depends(&e, id, 1, RULE, e.record.label)?
            }
            (3, Visited::Use(e)) => {
                out.rows[at].withheld = match e.record.label {
                    "Withdrawn" => true,
                    "Permitted" => false,
                    _ => return Err(rejected("invalid standing").into()),
                };
                depends(&e, id, 2, RULE, e.record.label)?
            }
            (4, Visited::Node(node)) if node.id == id + 1 => {
                evidence(node.record, rule, &mut out, at)?
            }
            (5, Visited::Use(e)) => depends(&e, id + 1, 0, FACTS, "MeasuredOn")?,
            (6, Visited::Use(e)) => depends(&e, id + 1, 1, parent, "ComparedWith")?,
            _ => return Err(rejected("missing span inputs").into()),
        }
        step = (step + 1) % 7;
        Ok(())
    })
    .map_err(|ended| ended.0)?;
    if step != 0 || out.rows.len() != ids.len() {
        return Err(rejected("missing span"));
    }
    out.rows.sort_unstable_by_key(Stated::order);
    Ok(out)
}
fn evidence(r: Record<'_>, rule: &Rule, out: &mut Part, at: usize) -> Result<()> {
    let (mut train, mut checks, mut gain, mut formed) = (None, None, None, true);
    for (name, value) in r.properties() {
        match (name, value) {
            ("train", Value::Uint(v)) => train = Some(v),
            ("checks", Value::Uint(v)) => checks = Some(v),
            ("gain_bits", Value::Float(v)) => gain = Some(v),
            _ => formed &= name.starts_with("next_"),
        }
    }
    let (Some(train), Some(checks), Some(gain)) = (train, checks, gain) else {
        return Err(rejected("untyped evidence"));
    };
    // The form of the node, apart from what it measures.
    if r.label != "SpanEvidence" || !formed {
        return Err(rejected("invalid evidence form"));
    }
    let offset = out.cells.len();
    let total = read_counts(r, &mut out.cells)?;
    if train.checked_add(checks) != Some(total.into())
        || train < rule.minimum_train.into()
        || !gain.is_finite()
    {
        return Err(rejected("invalid totals"));
    }
    let row = &mut out.rows[at];
    row.train = train as u32;
    row.total = total;
    row.gain = gain;
    row.offset = offset.try_into().map_err(storage)?;
    row.bins = (out.cells.len() - offset) as u16;
    Ok(())
}
/// Read the spans in adjoining ranges of identities, one to a thread. The
/// ranges leave no gap, so a stray declaration lies in one of them. The
/// answer is that of the first range that was refused, as if one reader had
/// gone through all. Only this thread asks the caller about cancellation.
fn spans(g: &Graph, ids: &[Id], rule: &Rule, cancel: Cancel) -> Result<Vec<Part>> {
    let processors = std::thread::available_parallelism().map_or(1, |n| n.get());
    let readers = processors.min(READERS).min(ids.len() / SHARE).max(1);
    let stopped = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|scope| {
        let (ask, asked) = std::sync::mpsc::channel();
        let bound = |i: usize| i * ids.len() / readers;
        let parts: Vec<_> = (0..readers)
            .map(|i| {
                let from = if i == 0 { SPANS } else { ids[bound(i)] };
                let to = if i + 1 == readers {
                    Id::MAX
                } else {
                    ids[bound(i + 1)] - 1
                };
                let (ids, ask, stopped) = (&ids[bound(i)..bound(i + 1)], ask.clone(), &stopped);
                scope.spawn(move || {
                    visit(g, ids, from..=to, rule, || {
                        if stopped.load(std::sync::atomic::Ordering::Relaxed)
                            || ask.send(()).is_err()
                        {
                            return Err(Error::Cancelled);
                        }
                        Ok(())
                    })
                })
            })
            .collect();
        drop(ask);
        for () in asked {
            if let Err(e) = check(cancel) {
                stopped.store(true, std::sync::atomic::Ordering::Relaxed);
                return Err(e);
            }
        }
        parts
            .into_iter()
            .map(|part| part.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
            .collect()
    })
}
// The targets of the inventory, without keeping the uses that name them.
fn members(g: &Graph) -> Result<Vec<Id>> {
    let mut ids = vec![];
    g.visit(INVENTORY..=INVENTORY, |item| {
        if let Visited::Use(e) = item {
            if ids.len() >= super::super::MAX_TRIE_NODES {
                return Err(Ended(rejected(
                    "unreachable or unexpected graph declarations",
                )));
            }
            ids.push(e.target);
        }
        Ok(())
    })
    .map_err(|ended| ended.0)?;
    Ok(ids)
}
/// The only source of the byte predictor: stated counts, contribution and standing.
pub(super) fn load(
    g: &Graph,
    n: usize,
    rule: &Rule,
    cancel: Cancel,
) -> Result<(Span, Vec<Vec<u8>>)> {
    let mut ids = members(g)?;
    let k = ids.len() as Id;
    let s = rule.word_contexts as Id + 1;
    if k >= super::super::MAX_TRIE_NODES as Id
        || g.counts().map_err(storage)?
            != (6 + n as Id + 2 * k + 2 * s, 5 + n as Id + 6 * k + 6 * s)
    {
        return Err(rejected("unreachable or unexpected graph declarations"));
    }
    let mut marginal = vec![];
    let n = read_counts(g.get(BASE).map_err(storage)?.record, &mut marginal)?;
    let marginal = Counts {
        cells: marginal.into_iter().map(|(y, n)| (y.into(), n)).collect(),
        n,
    };
    let mut probabilities = [1. / 257.; 257];
    marginal.blend(&mut probabilities, rule.smoothing);
    // Members in identity order, which is the order the visit meets them in.
    ids.sort_unstable();
    if ids.windows(2).any(|w| w[0] == w[1]) || ids.first().is_some_and(|&id| id < SPANS) {
        return Err(rejected("invalid inventory member"));
    }
    let parts = spans(g, &ids, rule, cancel)?;
    // The disposable trie groups sorted siblings by their reversed parent
    // path. Its node indices stay identical to those of the fit traversal.
    let cells = parts.iter().map(|p| p.cells.len()).sum();
    let mut trie = compact::Trie::from_graph(ids.len(), cells);
    drop(ids);
    let mut disabled = vec![];
    let mut next = vec![0; parts.len()];
    let mut heads: BinaryHeap<_> = parts
        .iter()
        .enumerate()
        .filter_map(|(i, p)| Some(Reverse((p.rows.first()?.order(), i))))
        .collect();
    while let Some(mut head) = heads.peek_mut() {
        check(cancel)?;
        let i = head.0 .1;
        let row = &parts[i].rows[next[i]];
        next[i] += 1;
        match parts[i].rows.get(next[i]) {
            Some(after) => head.0 .0 = after.order(),
            None => drop(PeekMut::pop(head)),
        }
        if row.withheld {
            disabled.push(row.key());
        }
        trie.add(row, &parts[i].cells)?;
    }
    disabled.sort_unstable();
    Ok((
        Span {
            trie,
            base: probabilities,
            marginal,
        },
        disabled,
    ))
}

/// The word sources as stated: definition, typed evidence, contribution and standing.
pub(super) fn load_sources(g: &Graph, rule: &Rule) -> Result<Vec<SourceEvidence>> {
    let mut found = vec![];
    for index in 0..=rule.word_contexts {
        let id = source_id(index);
        exact(g, id, source(index, rule)?)?;
        let uses = g.row(id).map_err(storage)?;
        let [_, _, standing] = uses.uses() else {
            return Err(rejected("missing source inputs"));
        };
        let withheld = match standing.record.label {
            "Withdrawn" => true,
            "Permitted" => false,
            _ => return Err(rejected("invalid standing")),
        };
        row(g, id, &links(id, SUPPLIED, withheld)?)?;
        row(g, id + 1, &source_provenance(index)?)?;
        let r = g.get(id + 1).map_err(storage)?.record;
        let (Some(Value::Uint(stories)), Some(Value::Uint(checks)), Some(Value::Float(gain))) =
            (r.get("stories"), r.get("checks"), r.get("gain_bits"))
        else {
            return Err(rejected("untyped source evidence"));
        };
        let e = SourceEvidence {
            name: source_name(index, rule),
            preceding_words: (index < rule.word_contexts).then_some(index),
            stories: u32::try_from(stories).map_err(|_| rejected("source story count"))?,
            checks,
            gain,
            contributes: !withheld,
        };
        if !gain.is_finite() || stories > rule.source_check_stories as u64 {
            return Err(rejected("invalid source evidence"));
        }
        exact(g, id + 1, source_measurement(index, &e)?)?;
        found.push(e);
    }
    Ok(found)
}

/// Refit the observations under the declared rule and compare every
/// measurement. The refit is discarded and never feeds a predictor.
pub(super) fn replay(g: &Graph, corpus: &Corpus, rule: &Rule, cancel: Cancel) -> Result<()> {
    let differs = |what: &str| rejected(format!("replay mismatch: {what}"));
    let rebuilt = compact::build(corpus, rule, cancel)?;
    exact(g, BASE, base(&rebuilt.span.marginal)?).map_err(|_| differs("marginal counts"))?;
    let members = checked_keys(&rebuilt.keys, cancel)?;
    row(g, INVENTORY, &members).map_err(|_| differs("inventory"))?;
    for (key, member) in rebuilt.keys.iter().zip(members) {
        check(cancel)?;
        let id = member.target;
        let trie = &rebuilt.span.trie;
        let e = trie.evidence(key).ok_or_else(|| differs("inventory"))?;
        let named = |what: &str| differs(&format!("{what} of key {}", hex_key(key)));
        exact(g, id + 1, measurement(id, &e, trie.counts(key)?)?).map_err(|_| named("evidence"))?;
        let stated = g.row(id).map_err(storage)?;
        if stated.uses().get(1).map(|u| u.record.label) != Some(role(&e)) {
            return Err(named("contribution"));
        }
    }
    for (index, e) in rebuilt.sources.iter().enumerate() {
        let id = source_id(index);
        let named = |what: &str| differs(&format!("{what} of source {}", e.name));
        exact(g, id + 1, source_measurement(index, e)?).map_err(|_| named("evidence"))?;
    }
    Ok(())
}
fn hex_key(key: &[u8]) -> String {
    key.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Model;
    // Stated counts, contribution and rule parameters drive the public
    // predictor. Each edit is an ordinary Core commit and is reversible.
    #[test]
    fn stated_evidence_and_rule_cause_the_prediction_and_replay_reports_edits() -> Result<()> {
        let run = &|| false;
        let docs: Vec<_> = include_str!("../../fixtures/authority.txt")
            .lines()
            .cycle()
            .take(100)
            .map(str::to_owned)
            .collect();
        let id = address(b"un");
        for case in 0..4 {
            let d = tempfile::tempdir().map_err(storage)?;
            let path = d.path().join("counterfactual");
            let pin = Model::build(&path, &docs)?;
            Model::verify(&path, &pin, run)?;
            let original = Model::open(&path, &pin)?;
            let before = original.predict(b"un")?.map(f64::to_bits);
            let sham = original.predict(b"n")?.map(f64::to_bits);
            let e = original.evidence(b"un").unwrap();
            assert!(e.contributes);
            let mut rule = *original.rule();
            let stated = original.span.trie.counts(b"un")?;
            // The edit, its inverse, whether an unrelated prefix moves and
            // whether a replay under the declared rule still agrees.
            let (edit, inverse, local, replays) = match case {
                0 => (
                    Edit::PutNode(
                        id + 1,
                        measurement(id, &e, &[(b'Z' as u16, e.train + e.checks)])?,
                    ),
                    Edit::PutNode(id + 1, measurement(id, &e, stated)?),
                    true,
                    false,
                ),
                1 => (
                    Edit::SetRow(id, links(id, "FrequencyOnly", false)?),
                    Edit::SetRow(id, links(id, "Contributes", false)?),
                    true,
                    false,
                ),
                2 => {
                    rule.span_weight = 0.25;
                    (
                        Edit::PutNode(RULE, predictor(&rule, VERSION)?),
                        Edit::PutNode(RULE, predictor(original.rule(), VERSION)?),
                        false,
                        true,
                    )
                }
                _ => {
                    rule.gain_above_bits = 1e6;
                    (
                        Edit::PutNode(RULE, predictor(&rule, VERSION)?),
                        Edit::PutNode(RULE, predictor(original.rule(), VERSION)?),
                        false,
                        false,
                    )
                }
            };
            let publish = |edit: Edit| -> Result<String> {
                let mut r = Repository::open(&path, Durability::Device).map_err(storage)?;
                let store = r.load(Verify::Now).map_err(storage)?;
                let head = r.head(LEX).map_err(storage)?.unwrap();
                let c = commit(&store, &[head], &[edit]).map_err(storage)?;
                Ok(hex(r.publish(LEX, &c, &[]).map_err(storage)?))
            };
            let changed = publish(edit)?;
            let m = Model::open(&path, &changed)?;
            assert_eq!(m.rule(), &rule);
            // A declared threshold describes the fit. It does not rescreen.
            assert_eq!(m.predict(b"un")?.map(f64::to_bits) != before, case != 3);
            assert_eq!(
                m.predict(b"n")?.map(f64::to_bits) == sham,
                local || case == 3
            );
            let verdict = Model::verify(&path, &changed, run);
            assert_eq!(verdict.is_ok(), replays, "{verdict:?}");
            if !replays {
                assert!(matches!(verdict, Err(Error::Rejected(_))));
            }
            let restored = publish(inverse)?;
            Model::verify(&path, &restored, run)?;
            let back = Model::open(&path, &restored)?;
            assert_eq!(back.predict(b"un")?.map(f64::to_bits), before);
            assert_eq!(back.predict(b"n")?.map(f64::to_bits), sham);
            assert_eq!(
                Model::open(&path, &pin)?.predict(b"un")?.map(f64::to_bits),
                before
            );
        }
        Ok(())
    }
    // A source's stated measurement is reported as stated. Only the replay
    // compares it with the observations.
    #[test]
    fn edited_source_evidence_opens_as_stated_and_fails_replay() -> Result<()> {
        let run = &|| false;
        let docs: Vec<_> = include_str!("../../fixtures/authority.txt")
            .lines()
            .cycle()
            .take(100)
            .map(str::to_owned)
            .collect();
        let d = tempfile::tempdir().map_err(storage)?;
        let path = d.path().join("sources");
        let pin = Model::build(&path, &docs)?;
        let found = Model::open(&path, &pin)?.sources().to_vec();
        let mut edited = found[1].clone();
        edited.gain = 7.5;
        let commit_one = |parent: &str, e: &SourceEvidence| -> Result<String> {
            let mut repo = Repository::open(&path, Durability::Device).map_err(storage)?;
            let store = repo.load(Verify::Now).map_err(storage)?;
            let tip = repo.head(LEX).map_err(storage)?.ok_or("missing head")?;
            assert_eq!(hex(tip), parent);
            let c = commit(
                &store,
                &[tip],
                &[Edit::PutNode(source_id(1) + 1, source_measurement(1, e)?)],
            )
            .map_err(storage)?;
            publish(&mut repo, &c)
        };
        let changed = commit_one(&pin, &edited)?;
        assert_eq!(Model::open(&path, &changed)?.sources()[1].gain, 7.5);
        assert_eq!(
            Model::verify(&path, &changed, run),
            Err(rejected("replay mismatch: evidence of source history-1"))
        );
        let restored = commit_one(&changed, &found[1])?;
        assert_eq!(Model::open(&path, &restored)?.sources(), &found[..]);
        Model::verify(&path, &restored, run)
    }
    // A use moved from one span to another keeps every total. The visit
    // meets the seven declarations of a span in turn and refuses the gap.
    #[test]
    fn a_use_moved_between_spans_is_refused_on_open_and_cancel_stops_the_visit() -> Result<()> {
        let docs: Vec<_> = include_str!("../../fixtures/authority.txt")
            .lines()
            .cycle()
            .take(100)
            .map(str::to_owned)
            .collect();
        let d = tempfile::tempdir().map_err(storage)?;
        let path = d.path().join("moved");
        let pin = Model::build(&path, &docs)?;
        let (a, b) = (address(b"un"), address(b"n"));
        let edit = |parent: &str, edits: &[Edit]| -> Result<String> {
            let mut repo = Repository::open(&path, Durability::Device).map_err(storage)?;
            let store = repo.load(Verify::Now).map_err(storage)?;
            let tip = repo.head(LEX).map_err(storage)?.ok_or("missing head")?;
            assert_eq!(hex(tip), parent);
            publish(&mut repo, &commit(&store, &[tip], edits).map_err(storage)?)
        };
        let whole = |id: Id| links(id, "Contributes", false);
        let mut short = whole(a)?;
        short.pop();
        let mut long = whole(b)?;
        long.push(dependency(b, 3, RULE, "Permitted")?);
        let moved = edit(&pin, &[Edit::SetRow(a, short), Edit::SetRow(b, long)])?;
        assert!(matches!(
            Model::open(&path, &moved),
            Err(Error::Rejected(_))
        ));
        let restored = edit(
            &moved,
            &[Edit::SetRow(a, whole(a)?), Edit::SetRow(b, whole(b)?)],
        )?;
        // Faults of form in an evidence node: a wrong label, then an extra property.
        let stated = Model::open(&path, &pin)?;
        let e = stated.evidence(b"un").unwrap();
        let good = measurement(a, &e, stated.span.trie.counts(b"un")?)?;
        let mut fields = vec![
            ("train", Value::Uint(e.train.into())),
            ("checks", Value::Uint(e.checks.into())),
            ("gain_bits", Value::Float(e.gain)),
            ("next_104", Value::Uint((e.train + e.checks).into())),
        ];
        let mislabelled = node(a + 1, "Evidence", &fields)?;
        fields.push(("note", Value::Uint(1)));
        let overfull = node(a + 1, "SpanEvidence", &fields)?;
        let mut restored = restored;
        for bad in [mislabelled, overfull] {
            let damaged = edit(&restored, &[Edit::PutNode(a + 1, bad)])?;
            assert_eq!(
                Model::open(&path, &damaged).err(),
                Some(rejected("invalid evidence form"))
            );
            restored = edit(&damaged, &[Edit::PutNode(a + 1, good.clone())])?;
            Model::verify(&path, &restored, &|| false)?;
        }
        let polls = std::cell::Cell::new(0usize);
        let count = || {
            polls.set(polls.get() + 1);
            false
        };
        let clean = Model::open_with(&path, &restored, &count)?;
        assert_eq!(
            clean.predict(b"un")?,
            Model::open(&path, &pin)?.predict(b"un")?
        );
        // More declarations than one poll interval, so the visit itself is interrupted.
        assert!(clean.evidence(b"un").is_some() && polls.get() > 8);
        // A sample of poll points across the whole open, the last included.
        let last = polls.get();
        for stop_at in (1..last).step_by((last / 24).max(1)).chain([last]) {
            let seen = std::cell::Cell::new(0usize);
            let stop = || {
                seen.set(seen.get() + 1);
                seen.get() >= stop_at
            };
            assert!(matches!(
                Model::open_with(&path, &restored, &stop),
                Err(Error::Cancelled)
            ));
            assert_eq!(seen.get(), stop_at);
        }
        Ok(())
    }
}
