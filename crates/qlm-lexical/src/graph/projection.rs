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
/// The spans that one reader met, in identity order, with their counts beside them.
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
/// The inventory slot of the span whose evidence this is, if it is one admitted
/// before `before`. The marginal is no span.
fn earlier(evidence: Id, before: usize) -> Option<usize> {
    let offset = evidence.checked_sub(SPANS + 1)?;
    let slot = usize::try_from(offset / 2).ok()?;
    (offset % 2 == 0 && slot < before).then_some(slot)
}
// Every span is two adjacent nodes above every other identity: the span with its
// byte and two uses, then its evidence with two. One ordered visit meets all six
// declarations of each span in turn. Nothing else may lie in the range.
fn visit(
    g: &Graph,
    slots: std::ops::Range<usize>,
    range: std::ops::RangeInclusive<Id>,
    rule: &Rule,
    poll: impl Fn() -> Result<()>,
) -> Result<Part> {
    let mut out = Part::default();
    out.rows.reserve_exact(slots.len());
    let (mut step, mut met) = (0, 0usize);
    g.visit(range, |item| -> std::result::Result<(), Ended> {
        if met % POLL == 0 {
            poll()?;
        }
        met += 1;
        let at = out.rows.len() - usize::from(step > 0);
        let slot = slots.start + at;
        if slot >= slots.end {
            return Err(rejected("unexpected span declaration").into());
        }
        let id = span_id(slot);
        match (step, item) {
            (0, Visited::Node(node)) if node.id == id => {
                let r = node.record;
                let byte = match r.get("byte") {
                    Some(Value::Uint(b)) if b <= u8::MAX.into() => b as u8,
                    _ => return Err(rejected("missing byte").into()),
                };
                if r.label != "Span" || r.origin != id || r.properties().count() != 1 {
                    return Err(rejected(format!("invalid native properties at {id}")).into());
                }
                out.rows.push(Stated::of_byte(byte));
            }
            (1, Visited::Use(e)) => depends(&e, id, 0, id + 1, "Evidence")?,
            (2, Visited::Use(e)) => {
                out.rows[at].withheld = match e.record.label {
                    "Withdrawn" => true,
                    "Permitted" => false,
                    _ => return Err(rejected("invalid standing").into()),
                };
                depends(&e, id, 1, RULE, e.record.label)?
            }
            (3, Visited::Node(node)) if node.id == id + 1 => {
                evidence(node.record, rule, &mut out, at)?
            }
            (4, Visited::Use(e)) => depends(&e, id + 1, 0, FACTS, "MeasuredOn")?,
            (5, Visited::Use(e)) => {
                // The span's parent is what this names. A single byte names the marginal.
                let parent = if e.target == BASE {
                    None
                } else {
                    Some(earlier(e.target, slot).ok_or_else(|| rejected("invalid comparator"))?)
                };
                depends(&e, id + 1, 1, e.target, "ComparedWith")?;
                out.rows[at].parent = parent.map_or(compact::ROOT, |p| p as u32);
            }
            _ => return Err(rejected("missing span inputs").into()),
        }
        step = (step + 1) % 6;
        Ok(())
    })
    .map_err(|ended| ended.0)?;
    if step != 0 || out.rows.len() != slots.len() {
        return Err(rejected("missing span"));
    }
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
    // The stated evidence decides under the stated rule, as the fit decided.
    row.passes_screen = checks >= rule.minimum_checks.into() && gain > rule.gain_above_bits;
    row.offset = offset.try_into().map_err(storage)?;
    row.bins = (out.cells.len() - offset) as u16;
    Ok(())
}
/// Read the spans in adjoining ranges of identities, one to a thread. The
/// ranges leave no gap, so a stray declaration lies in one of them. The
/// answer is that of the first range that was refused, as if one reader had
/// gone through all. Only this thread asks the caller about cancellation.
/// Then every key is read off its parent's, in identity order.
fn spans(g: &Graph, count: usize, rule: &Rule, cancel: Cancel) -> Result<Vec<Part>> {
    let processors = std::thread::available_parallelism().map_or(1, |n| n.get());
    let readers = processors.min(READERS).min(count / SHARE).max(1);
    let stopped = std::sync::atomic::AtomicBool::new(false);
    let bound = |i: usize| i * count / readers;
    let mut parts: Vec<Part> = std::thread::scope(|scope| {
        let (ask, asked) = std::sync::mpsc::channel();
        let parts: Vec<_> = (0..readers)
            .map(|i| {
                let from = if i == 0 { SPANS } else { span_id(bound(i)) };
                let to = if i + 1 == readers {
                    Id::MAX
                } else {
                    span_id(bound(i + 1)) - 1
                };
                let (ask, stopped) = (ask.clone(), &stopped);
                scope.spawn(move || {
                    visit(g, bound(i)..bound(i + 1), from..=to, rule, || {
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
            .collect::<Result<_>>()
    })?;
    // A parent always has the lower slot, so one pass in slot order reaches it first.
    let place = |slot: usize| {
        let part = (0..readers).rfind(|&i| bound(i) <= slot).unwrap_or(0);
        (part, slot - bound(part))
    };
    for slot in 0..count {
        if slot % POLL == 0 {
            check(cancel)?;
        }
        let (i, at) = place(slot);
        let parent = parts[i].rows[at].parent;
        if parent != compact::ROOT {
            let (pi, pat) = place(parent as usize);
            let above = parts[pi].rows[pat].clone_key();
            if !parts[i].rows[at].below(&above, rule.maximum_bytes) {
                return Err(rejected("invalid key"));
            }
        }
    }
    Ok(parts)
}
// The inventory names every span once, in slot order, and nothing else.
fn members(g: &Graph) -> Result<usize> {
    let mut slot = 0;
    g.visit(INVENTORY..=INVENTORY, |item| {
        if let Visited::Use(e) = item {
            if slot >= super::super::MAX_TRIE_NODES
                || e.slot != slot
                || dependency(INVENTORY, 0, span_id(slot), "Records")
                    .is_ok_and(|want| e.declaration() != want)
            {
                return Err(Ended(rejected("invalid inventory member")));
            }
            slot += 1;
        }
        Ok(())
    })
    .map_err(|ended| ended.0)?;
    Ok(slot)
}
/// Every key as the graph states it, in inventory order.
pub(super) fn keys(g: &Graph, rule: &Rule, cancel: Cancel) -> Result<Vec<Vec<u8>>> {
    let count = members(g)?;
    Ok(spans(g, count, rule, cancel)?
        .iter()
        .flat_map(|p| p.rows.iter().map(Stated::key))
        .collect())
}
/// The identity of each of these keys, if it is a span. A key is found by
/// following ComparedWith backwards through Core's incoming index: from the
/// marginal to the span of its last byte, then to the extension that adds each
/// earlier byte. Only the spans on that path and their siblings are read.
pub(super) fn find<'a>(
    g: &Graph,
    rule: &Rule,
    wanted: impl Iterator<Item = &'a [u8]>,
    cancel: Cancel,
) -> Result<Vec<Option<Id>>> {
    let mut found = vec![];
    for key in wanted {
        check(cancel)?;
        if !(1..=rule.maximum_bytes).contains(&key.len()) {
            found.push(None);
            continue;
        }
        // The evidence this step compares with: the marginal, then each span's evidence.
        let mut at = Some(BASE);
        for &byte in key.iter().rev() {
            let Some(parent) = at else { break };
            at = None;
            for user in g.incoming(parent).map_err(storage)? {
                // Only a span's evidence uses ComparedWith, in its second slot.
                let evidence = user.owner;
                if earlier(evidence, usize::MAX).is_none() || user.edge != evidence * 4 + 2 {
                    continue;
                }
                let stated = g.get(evidence - 1).map_err(storage)?.record.get("byte");
                if stated == Some(Value::Uint(byte.into())) {
                    at = Some(evidence);
                    break;
                }
            }
        }
        // Read forwards again, so a found span is one whose links spell the key.
        found.push(match at {
            Some(evidence) if spelled(g, evidence - 1, rule)? == key => Some(evidence - 1),
            _ => None,
        });
    }
    Ok(found)
}
/// A span's key, read forwards by ComparedWith. Refuses a chain that is not a span's.
fn spelled(g: &Graph, span: Id, rule: &Rule) -> Result<Vec<u8>> {
    let mut key = vec![];
    let mut at = span;
    loop {
        if key.len() >= rule.maximum_bytes || earlier(at + 1, usize::MAX).is_none() {
            return Err(rejected("invalid key"));
        }
        match g.get(at).map_err(storage)?.record.get("byte") {
            Some(Value::Uint(b)) if b <= u8::MAX.into() => key.push(b as u8),
            _ => return Err(rejected("missing byte")),
        }
        let row = g.row(at + 1).map_err(storage)?;
        let parent = row
            .uses()
            .get(1)
            .ok_or_else(|| rejected("missing span inputs"))?
            .target;
        if parent == BASE {
            return Ok(key);
        }
        at = parent - 1;
    }
}
/// The only source of the byte predictor: stated counts and standing, and the
/// contribution that the stated evidence gives under the stated rule.
pub(super) fn load(
    g: &Graph,
    n: usize,
    rule: &Rule,
    cancel: Cancel,
) -> Result<(Span, Vec<Vec<u8>>)> {
    let k = members(g)? as Id;
    let s = rule.word_contexts as Id + 1;
    if k >= super::super::MAX_TRIE_NODES as Id
        || g.counts().map_err(storage)?
            != (6 + n as Id + 2 * k + 2 * s, 5 + n as Id + 5 * k + 6 * s)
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
    let mut parts = spans(g, k as usize, rule, cancel)?;
    // The disposable trie groups sorted siblings by their reversed parent
    // path. Its node indices stay identical to those of the fit traversal.
    std::thread::scope(|scope| {
        for part in &mut parts {
            scope.spawn(|| part.rows.sort_unstable_by_key(Stated::order));
        }
    });
    let cells = parts.iter().map(|p| p.cells.len()).sum();
    let mut trie = compact::Trie::from_graph(k as usize, cells);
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
        row(g, id, &source_links(id, withheld)?)?;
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
    if keys(g, rule, cancel)? != rebuilt.keys {
        return Err(differs("inventory"));
    }
    for (slot, key) in rebuilt.keys.iter().enumerate() {
        if slot % 65536 == 0 {
            check(cancel)?;
        }
        let id = span_id(slot);
        let trie = &rebuilt.span.trie;
        let e = trie.evidence(key).ok_or_else(|| differs("inventory"))?;
        let named = |what: &str| differs(&format!("{what} of key {}", hex_key(key)));
        exact(g, id + 1, measurement(id, &e, trie.counts(key)?)?).map_err(|_| named("evidence"))?;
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
    // The backward lookup and the full ordered read name the same span for every key.
    #[test]
    fn lookup_by_incoming_links_agrees_with_the_full_read() -> Result<()> {
        let docs: Vec<_> = include_str!("../../fixtures/authority.txt")
            .lines()
            .cycle()
            .take(100)
            .map(str::to_owned)
            .collect();
        let d = tempfile::tempdir().map_err(storage)?;
        let path = d.path().join("db");
        let pin = Model::build(&path, &docs)?;
        let repo = Repository::open(&path, Durability::Device).map_err(storage)?;
        let store = repo.load(Verify::Now).map_err(storage)?;
        let g = knotrail_learn::replay::reopen(&store, &pin).map_err(storage)?;
        let rule = read_rule(&g)?;
        let run = &|| false;
        let all = keys(&g, &rule, run)?;
        assert!(all.len() > 100);
        let found = find(&g, &rule, all.iter().map(Vec::as_slice), run)?;
        for (slot, id) in found.into_iter().enumerate() {
            assert_eq!(id, Some(span_id(slot)), "{:?}", all[slot]);
        }
        let absent: Vec<Vec<u8>> = vec![
            b"\xff\xfe".to_vec(),
            vec![],
            vec![b'a'; 17],
            b"zzzzzzun".to_vec(),
        ];
        let none = find(&g, &rule, absent.iter().map(Vec::as_slice), run)?;
        assert!(none.iter().all(Option::is_none));
        Ok(())
    }
    // Stated counts, evidence and rule parameters drive the public predictor.
    // Contribution follows from the stated evidence under the stated rule, so
    // an edit to either moves it. Each edit is an ordinary, reversible Core commit.
    #[test]
    fn stated_evidence_and_rule_cause_the_prediction_and_replay_reports_edits() -> Result<()> {
        let run = &|| false;
        let docs: Vec<_> = include_str!("../../fixtures/authority.txt")
            .lines()
            .cycle()
            .take(100)
            .map(str::to_owned)
            .collect();
        for case in 0..5 {
            let d = tempfile::tempdir().map_err(storage)?;
            let path = d.path().join("counterfactual");
            let pin = Model::build(&path, &docs)?;
            let id = crate::graph::span_of(&path, &pin, b"un")?;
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
                // Stated gain below the threshold: the span stops contributing.
                1 => {
                    let mut low = e.clone();
                    low.gain = rule.gain_above_bits;
                    (
                        Edit::PutNode(id + 1, measurement(id, &low, stated)?),
                        Edit::PutNode(id + 1, measurement(id, &e, stated)?),
                        true,
                        false,
                    )
                }
                // Stated checks below the minimum: the same.
                4 => {
                    let mut few = e.clone();
                    few.checks = rule.minimum_checks - 1;
                    few.train = e.train + e.checks - few.checks;
                    (
                        Edit::PutNode(id + 1, measurement(id, &few, stated)?),
                        Edit::PutNode(id + 1, measurement(id, &e, stated)?),
                        true,
                        false,
                    )
                }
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
            // A stated threshold decides with the stated evidence. Under a
            // threshold no gain reaches, no span contributes.
            assert_ne!(m.predict(b"un")?.map(f64::to_bits), before);
            assert_eq!(m.predict(b"n")?.map(f64::to_bits) == sham, local);
            assert_eq!(
                m.evidence(b"un").unwrap().contributes,
                case == 0 || case == 2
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
    // meets the six declarations of a span in turn and refuses the gap.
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
        let (a, b) = (
            crate::graph::span_of(&path, &pin, b"un")?,
            crate::graph::span_of(&path, &pin, b"n")?,
        );
        let edit = |parent: &str, edits: &[Edit]| -> Result<String> {
            let mut repo = Repository::open(&path, Durability::Device).map_err(storage)?;
            let store = repo.load(Verify::Now).map_err(storage)?;
            let tip = repo.head(LEX).map_err(storage)?.ok_or("missing head")?;
            assert_eq!(hex(tip), parent);
            publish(&mut repo, &commit(&store, &[tip], edits).map_err(storage)?)
        };
        let whole = |id: Id| span_links(id, false);
        let mut short = whole(a)?;
        short.pop();
        let mut long = whole(b)?;
        long.push(dependency(b, 2, RULE, "Permitted")?);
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
