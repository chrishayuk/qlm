//! Disposable, exact indexes over ordered observations. The ordinary learner stays the control.
use super::*;

pub(super) const STOP: u8 = 255; // Impossible inside valid UTF-8, including embedded NULs.

/// The ordered observations, held once. Each story is followed by one separator.
pub(super) struct Corpus {
    text: Vec<u8>,
    bounds: Vec<u32>,
    words: usize,
}
impl Corpus {
    pub(super) fn empty() -> Self {
        Self {
            text: vec![],
            bounds: vec![0],
            words: 0,
        }
    }
    pub(super) fn new(stories: &[String], cancel: Cancel) -> Result<Self> {
        let mut corpus = Self::empty();
        corpus.extend(stories, cancel)?;
        Ok(corpus)
    }
    pub(super) fn extend(&mut self, stories: &[String], cancel: Cancel) -> Result<()> {
        check(cancel)?;
        if stories.is_empty() {
            return Err(Error::Budget("story count budget"));
        }
        for story in stories {
            check(cancel)?;
            self.push(story)?;
        }
        Ok(())
    }
    pub(super) fn push(&mut self, story: &str) -> Result<()> {
        if self.len() >= MAX_STORIES {
            return Err(Error::Budget("story count budget"));
        }
        if story.len() > MAX_STORY_BYTES {
            return Err(Error::Budget("story byte budget"));
        }
        self.words += story.split_ascii_whitespace().count();
        if self.text.len() + story.len() + 1 > MAX_OBSERVATION_BYTES || self.words > MAX_WORDS {
            return Err(Error::Budget("observation budget"));
        }
        self.text.extend_from_slice(story.as_bytes());
        self.text.push(STOP);
        self.bounds.push(self.text.len() as u32);
        Ok(())
    }
    pub(super) fn len(&self) -> usize {
        self.bounds.len() - 1
    }
    /// A copy of the first stories, for measurements that must not see the rest.
    pub(super) fn prefix(&self, stories: usize) -> Self {
        Self {
            text: self.text[..self.offset(stories)].to_vec(),
            bounds: self.bounds[..=stories].to_vec(),
            words: self.words,
        }
    }
    pub(super) fn text(&self) -> &[u8] {
        &self.text
    }
    /// Flattened offset of a story boundary. The count itself names the end.
    pub(super) fn offset(&self, story: usize) -> usize {
        self.bounds[story] as usize
    }
    pub(super) fn bytes(&self, story: usize) -> Option<&[u8]> {
        let end = *self.bounds.get(story.checked_add(1)?)? as usize;
        Some(&self.text[self.bounds[story] as usize..end - 1])
    }
    pub(super) fn stories(&self) -> impl ExactSizeIterator<Item = &str> + Clone {
        (0..self.len()).map(|i| {
            std::str::from_utf8(self.bytes(i).unwrap_or_default()).expect("stories are UTF-8")
        })
    }
}
fn symbol(b: u8) -> usize {
    if b == STOP {
        EOS
    } else {
        b as usize
    }
}

#[derive(Default, Clone)]
struct Node {
    first: u32,
    offset: u32,
    total: u32,
    children: u16,
    bins: u16,
    byte: u8,
    active: bool,
    disabled: bool,
    train: u32,
    gain: f64,
    /// Where the node's continuation counts lie in [`Trie::left`].
    left_offset: u32,
    left_bins: u16,
}
#[derive(Default)]
pub(super) struct Trie {
    nodes: Vec<Node>,
    cells: Vec<(u16, u32)>,
    /// For each event after a span, how many distinct bytes came just before
    /// the span on the occasions it was followed by that event.
    left: Vec<(u16, u32)>,
    /// The same for the empty context: distinct bytes before each event.
    root_left: Vec<(u16, u32)>,
    /// The suffix that was added last, and its node.
    last: Option<(u128, usize)>,
}
/// One span as its declarations state it. Its counts lie beside it.
pub(super) struct Stated {
    // All but the first byte, from the last one on, and then how many there are.
    suffix: u128,
    byte: u8,
    /// The inventory slot of the span this one extends, or [`ROOT`].
    pub(super) parent: u32,
    pub(super) passes_screen: bool,
    pub(super) withheld: bool,
    pub(super) bins: u16,
    pub(super) offset: u32,
    pub(super) train: u32,
    pub(super) total: u32,
    pub(super) gain: f64,
    pub(super) left_offset: u32,
    pub(super) left_bins: u16,
}
/// A span's counts and its continuation counts.
pub(super) type Counted<'a> = (&'a [(u16, u32)], &'a [(u16, u32)]);
/// A span of one byte extends the marginal, and no span.
pub(super) const ROOT: u32 = u32::MAX;
// A suffix takes 15 bytes of its word, and the last one has its length.
const _: () = assert!(super::MAX_SPAN_BYTES == 16);
impl Stated {
    /// A key of 1 to 16 bytes, which the caller has checked.
    pub(super) fn new(key: &[u8]) -> Self {
        let mut word = [0; 16];
        for (to, from) in word.iter_mut().zip(key[1..].iter().rev()) {
            *to = *from;
        }
        word[15] = key.len() as u8 - 1;
        Self {
            suffix: u128::from_be_bytes(word),
            byte: key[0],
            parent: ROOT,
            passes_screen: false,
            withheld: false,
            bins: 0,
            offset: 0,
            train: 0,
            total: 0,
            gain: 0.,
            left_offset: 0,
            left_bins: 0,
        }
    }
    /// A span of one byte. [`Self::below`] extends it to its parent's key.
    pub(super) fn of_byte(byte: u8) -> Self {
        Self::new(&[byte])
    }
    /// The key of this span and its byte, without its counts.
    pub(super) fn clone_key(&self) -> (u128, u8) {
        (self.suffix, self.byte)
    }
    /// Put this span's byte before its parent's key. False if that is longer than allowed.
    pub(super) fn below(&mut self, (suffix, byte): &(u128, u8), longest: usize) -> bool {
        let mut word = suffix.to_be_bytes();
        let len = usize::from(word[15]) + 1;
        if len >= longest.min(super::MAX_SPAN_BYTES) {
            return false;
        }
        word[len - 1] = *byte;
        word[15] = len as u8;
        self.suffix = u128::from_be_bytes(word);
        true
    }
    pub(super) fn key(&self) -> Vec<u8> {
        let word = self.suffix.to_be_bytes();
        let rest = word[..word[15].into()].iter().rev();
        std::iter::once(&self.byte).chain(rest).copied().collect()
    }
    /// Siblings together and in order of their byte, parents by their reversed bytes.
    /// A suffix that begins another comes first.
    pub(super) fn order(&self) -> (u128, u8) {
        (self.suffix, self.byte)
    }
}
impl Trie {
    fn blend(&self, node: &Node, d: &mut Distribution, smoothing: f64) {
        let den = node.total as f64 + f64::from(node.bins) * smoothing;
        let base = 1. - node.total as f64 / den;
        for p in d.iter_mut() {
            *p *= base;
        }
        let off = node.offset as usize;
        for &(i, n) in &self.cells[off..off + node.bins as usize] {
            d[i as usize] += n as f64 / den;
        }
    }
    pub(super) fn apply(
        &self,
        p: &[u8],
        d: &mut Distribution,
        select: Select,
        mask: Option<&[bool]>,
        rule: &Rule,
    ) {
        let mut node = &self.nodes[0];
        let mut last = None;
        for &b in p.iter().rev().take(rule.maximum_bytes) {
            let start = node.first as usize;
            let children = &self.nodes[start..start + node.children as usize];
            let Ok(i) = children.binary_search_by_key(&b, |x| x.byte) else {
                break;
            };
            node = &children[i];
            if !node.disabled
                && (select == Select::Recorded || mask.map_or(node.active, |v| v[start + i]))
            {
                if select == Select::Longest {
                    last = Some(node);
                } else {
                    self.blend(node, d, rule.smoothing);
                }
            }
        }
        if let Some(v) = last {
            self.blend(v, d, rule.smoothing);
        }
    }
}
/// The discount of a count under the rule: one, two, or three and more.
fn discount(rule: &Rule, c: u32) -> f64 {
    match c {
        0 => 0.,
        1 => rule.discount_one,
        2 => rule.discount_two,
        _ => rule.discount_more,
    }
}
/// `d` becomes the interpolated Kneser-Ney estimate of one context from the
/// estimate of the context one byte shorter, which `d` holds.
fn interpolate(d: &mut Distribution, cells: &[(u16, u32)], rule: &Rule) {
    let (mut n, mut kept) = (0., 0.);
    for &(_, c) in cells {
        n += f64::from(c);
        kept += discount(rule, c);
    }
    if n == 0. {
        return;
    }
    let escape = kept / n;
    for p in d.iter_mut() {
        *p *= escape;
    }
    for &(y, c) in cells {
        d[y as usize] += (f64::from(c) - discount(rule, c)) / n;
    }
}
impl Trie {
    /// Interpolated modified Kneser-Ney along the path of `p`, from the empty
    /// context up. The longest context the prefix and rule allow uses its
    /// counts. Every shorter one uses its continuation counts, which say in
    /// how many contexts one byte longer an event was seen. A withdrawn span,
    /// or one the mask leaves out, does not vote. Returns, for each length
    /// of context, the total count of the span that voted there, or 0.
    pub(super) fn kneser_ney(
        &self,
        p: &[u8],
        d: &mut Distribution,
        marginal: &[(u16, u32)],
        voting: Vote<'_>,
        rule: &Rule,
    ) -> Vec<u32> {
        let top = p.len().min(rule.maximum_bytes);
        let mut totals = vec![0; top + 1];
        let root = if top == 0 {
            marginal
        } else {
            &self.root_left[..]
        };
        interpolate(d, root, rule);
        let mask = match voting {
            Vote::None => return totals,
            Vote::Mask(mask) => mask,
        };
        let mut node = &self.nodes[0];
        for (depth, &b) in (1..).zip(p.iter().rev().take(top)) {
            let start = node.first as usize;
            let children = &self.nodes[start..start + node.children as usize];
            let Ok(i) = children.binary_search_by_key(&b, |x| x.byte) else {
                break;
            };
            node = &children[i];
            if node.disabled || mask.is_some_and(|v| !v[start + i]) {
                continue;
            }
            totals[depth] = node.total;
            let cells = if depth == top {
                &self.cells[node.offset as usize..node.offset as usize + node.bins as usize]
            } else {
                let o = node.left_offset as usize;
                &self.left[o..o + node.left_bins as usize]
            };
            interpolate(d, cells, rule);
        }
        totals
    }
}
/// Which spans vote in the Kneser-Ney estimate: every permitted one, or those
/// a mask keeps, or none, which leaves the empty context alone.
#[derive(Clone, Copy)]
pub(super) enum Vote<'a> {
    Mask(Option<&'a [bool]>),
    None,
}
/// Which permitted suffixes vote along one path.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Select {
    /// Every recorded key.
    Recorded,
    /// Keys that passed the screen.
    Screened,
    /// Only the longest key that passed.
    Longest,
}
struct Record {
    entered: u32,
    start: u32,
    len: u8,
}
impl Record {
    fn key<'a>(&self, text: &'a [u8]) -> &'a [u8] {
        &text[self.start as usize..self.start as usize + self.len as usize]
    }
}
struct Build<'a> {
    text: &'a [u8],
    cancel: Cancel<'a>,
    rule: &'a Rule,
    split: usize,
    prior: Vec<f64>,
    trie: Trie,
    records: Vec<Record>,
}
// Stable bucketing by preceding byte keeps a group's original event order.
// A check inherits the estimate of the shorter suffixes that passed, which
// is the chain deployment blends. A failed key leaves that estimate alone.
impl Build<'_> {
    fn descend(
        &mut self,
        id: usize,
        k: usize,
        events: &mut [u32],
        scratch: &mut [u32],
    ) -> Result<()> {
        if events.len() >= 4096 || self.records.len().is_multiple_of(4096) {
            check(self.cancel)?;
        }
        if k > 0 {
            let n = events.partition_point(|&pos| (pos as usize) < self.split);
            let mut counts = Counts::default();
            for (i, &p) in events[..n].iter().enumerate() {
                if i > 0 && i.is_multiple_of(65536) {
                    check(self.cancel)?;
                }
                counts.add(symbol(self.text[p as usize]));
            }
            let smoothing = self.rule.smoothing;
            let mut gain = 0.;
            for (i, &p) in events[n..].iter().enumerate() {
                if i > 0 && i.is_multiple_of(65536) {
                    check(self.cancel)?;
                }
                let old = self.prior[p as usize - self.split];
                let new = counts.one(old, symbol(self.text[p as usize]), smoothing);
                gain += libm::log2(new / old);
            }
            let checks = events.len() - n;
            let active =
                checks >= self.rule.minimum_checks as usize && gain > self.rule.gain_above_bits;
            if active {
                for (i, &p) in events[n..].iter().enumerate() {
                    if i > 0 && i.is_multiple_of(65536) {
                        check(self.cancel)?;
                    }
                    let old = &mut self.prior[p as usize - self.split];
                    *old = counts.one(*old, symbol(self.text[p as usize]), smoothing);
                }
            }
            let node = &mut self.trie.nodes[id];
            node.train = n as u32;
            node.gain = gain;
            node.active = active;
            self.records.push(Record {
                entered: events[self.rule.minimum_train as usize - 1],
                start: events[0] - k as u32,
                len: k as u8,
            });
            for (i, &p) in events[n..].iter().enumerate() {
                if i > 0 && i.is_multiple_of(65536) {
                    check(self.cancel)?;
                }
                counts.add(symbol(self.text[p as usize]));
            }
            node.offset = self.trie.cells.len().try_into().map_err(storage)?;
            node.total = counts.n;
            node.bins = counts.cells.len() as u16;
            self.trie
                .cells
                .extend(counts.cells.iter().map(|&(y, c)| (y as u16, c)));
            let left = continuations(
                events.iter().map(|&p| {
                    let before = (p as usize > k).then(|| self.text[p as usize - k - 1]);
                    (symbol(self.text[p as usize]), before)
                }),
                self.cancel,
            )?;
            let node = &mut self.trie.nodes[id];
            node.left_offset = self.trie.left.len().try_into().map_err(storage)?;
            node.left_bins = left.len() as u16;
            self.trie.left.extend(left);
        }
        if k == self.rule.maximum_bytes {
            return Ok(());
        }
        let byte = |p: u32| {
            if p as usize <= k {
                STOP
            } else {
                self.text[p as usize - k - 1]
            }
        };
        let mut train = [0u32; 256];
        let mut size = [0u32; 256];
        let mut labels = [0u8; 256];
        let mut count = 0;
        for (i, &p) in events.iter().enumerate() {
            if i > 0 && i.is_multiple_of(65536) {
                check(self.cancel)?;
            }
            let b = byte(p) as usize;
            if b == STOP as usize {
                continue;
            }
            size[b] += 1;
            if (p as usize) < self.split {
                train[b] += 1;
                if train[b] == self.rule.minimum_train {
                    labels[count] = b as u8;
                    count += 1;
                }
            }
        }
        if count == 0 {
            return Ok(());
        }
        labels[..count].sort_unstable();
        let first = self.trie.nodes.len();
        if first + count > MAX_TRIE_NODES {
            return Err(Error::Budget("compact span capacity"));
        }
        self.trie.nodes[id].first = first as u32;
        self.trie.nodes[id].children = count as u16;
        let mut cursors = [0u32; 256];
        let mut off = 0;
        for &b in &labels[..count] {
            self.trie.nodes.push(Node {
                byte: b,
                ..Node::default()
            });
            cursors[b as usize] = off;
            off += size[b as usize];
        }
        for (i, &p) in events.iter().enumerate() {
            if i > 0 && i.is_multiple_of(65536) {
                check(self.cancel)?;
            }
            let b = byte(p) as usize;
            if train[b] >= self.rule.minimum_train {
                scratch[cursors[b] as usize] = p;
                cursors[b] += 1;
            }
        }
        let mut start = 0;
        for (j, &b) in labels[..count].iter().enumerate() {
            let end = cursors[b as usize] as usize;
            self.descend(
                first + j,
                k + 1,
                &mut scratch[start..end],
                &mut events[start..end],
            )?;
            start = end;
        }
        Ok(())
    }
}
/// For each event, the number of distinct bytes that preceded the context
/// when it was followed by that event. A story start or separator before the
/// context counts as no byte. Sorted by event.
pub(super) fn continuations(
    events: impl Iterator<Item = (usize, Option<u8>)>,
    cancel: Cancel,
) -> Result<Vec<(u16, u32)>> {
    let mut pairs = vec![];
    for (i, (y, before)) in events.enumerate() {
        if i > 0 && i.is_multiple_of(65536) {
            check(cancel)?;
        }
        if let Some(a) = before.filter(|&a| a != STOP) {
            pairs.push(y as u32 * 256 + u32::from(a));
        }
    }
    pairs.sort_unstable();
    pairs.dedup();
    let mut out: Vec<(u16, u32)> = vec![];
    for q in pairs {
        let y = (q / 256) as u16;
        match out.last_mut() {
            Some(last) if last.0 == y => last.1 += 1,
            _ => out.push((y, 1)),
        }
    }
    Ok(out)
}
/// A fit's disposable index and its keys in inventory order.
pub(super) struct Fit {
    pub(super) span: Span,
    pub(super) keys: Vec<Vec<u8>>,
    /// The word and prompt sources, in blending order.
    pub(super) sources: Vec<SourceEvidence>,
    /// Every word context the whole corpus gives, in admission order.
    pub(super) words: crate::words::Fit,
    /// How the halves are blended, measured on the check stories.
    pub(super) mixture: crate::probability::Mixture,
}
/// The counts, the screen and the word sources, then the blend measured on them.
pub(super) fn build(corpus: &Corpus, rule: &Rule, cancel: Cancel) -> Result<Fit> {
    let mut fit = fit(corpus, rule, cancel)?;
    fit.mixture = probability::calibrate(corpus, rule, cancel)?;
    Ok(fit)
}
/// Everything but the blend, which keeps the supplied weight.
pub(super) fn fit(corpus: &Corpus, rule: &Rule, cancel: Cancel) -> Result<Fit> {
    rule.check(corpus.len())?;
    let text = corpus.text();
    let split = corpus.offset(rule.fit_stories);
    let mut uni = Counts::default();
    for (i, &b) in text[..split].iter().enumerate() {
        if i.is_multiple_of(65536) {
            check(cancel)?;
        }
        uni.add(symbol(b));
    }
    let mut base = [1. / 257.; 257];
    uni.blend(&mut base, rule.smoothing);
    let prior = text[split..].iter().map(|&b| base[symbol(b)]).collect();
    let mut builder = Build {
        cancel,
        text,
        rule,
        split,
        prior,
        trie: Trie::default(),
        records: vec![],
    };
    builder.trie.nodes.push(Node::default());
    builder.trie.root_left = continuations(
        (0..text.len()).map(|i| (symbol(text[i]), i.checked_sub(1).map(|j| text[j]))),
        cancel,
    )?;
    {
        let mut events: Vec<u32> = (0..text.len() as u32).collect();
        let mut scratch = vec![0; events.len()];
        builder.descend(0, 0, &mut events, &mut scratch)?;
    }
    check(cancel)?;
    drop(builder.prior);
    let sources = probability::measure_sources(corpus, rule, &base, cancel)?;
    for (i, &b) in text[split..].iter().enumerate() {
        if i.is_multiple_of(65536) {
            check(cancel)?;
        }
        uni.add(symbol(b));
    }
    base = [1. / 257.; 257];
    uni.blend(&mut base, rule.smoothing);
    check(cancel)?;
    // A key enters the inventory at the fit event that completes its minimum
    // support. Growth can only add later events. Ties at one event are nested suffixes.
    builder.records.sort_unstable_by_key(|x| (x.entered, x.len));
    check(cancel)?;
    let mut keys = Vec::with_capacity(builder.records.len());
    for (i, r) in builder.records.into_iter().enumerate() {
        if i.is_multiple_of(4096) {
            check(cancel)?;
        }
        keys.push(r.key(text).to_vec());
    }
    let words = crate::words::Words::build(corpus, rule, true, cancel)?;
    Ok(Fit {
        mixture: crate::probability::Mixture::supplied(rule),
        keys,
        sources,
        words,
        span: Span {
            base,
            marginal: uni,
            trie: builder.trie,
        },
    })
}
impl Trie {
    fn find(&self, key: &[u8]) -> Option<usize> {
        let mut current = 0;
        for &byte in key.iter().rev() {
            let node = &self.nodes[current];
            let start = node.first as usize;
            current = start
                + self.nodes[start..start + node.children as usize]
                    .binary_search_by_key(&byte, |x| x.byte)
                    .ok()?;
        }
        Some(current)
    }

    /// Rebuild the disposable suffix index from ordered, typed graph data only.
    /// Sibling byte labels are contiguous and sorted, as required by find().
    pub(super) fn from_graph(spans: usize, cells: usize) -> Self {
        let mut nodes = Vec::with_capacity(spans + 1);
        nodes.push(Node::default());
        Self {
            nodes,
            cells: Vec::with_capacity(cells),
            left: Vec::with_capacity(cells),
            root_left: vec![],
            last: None,
        }
    }
    /// The continuation counts of the empty context, as the marginal states them.
    pub(super) fn set_root_left(&mut self, left: Vec<(u16, u32)>) {
        self.root_left = left;
    }
    pub(super) fn root_left(&self) -> &[(u16, u32)] {
        &self.root_left
    }
    /// A span's counts and its continuation counts.
    pub(super) fn stated(&self, key: &[u8]) -> Result<Counted<'_>> {
        let n = &self.nodes[self.find(key).ok_or(Error::Request("unknown span"))?];
        Ok((
            &self.cells[n.offset as usize..n.offset as usize + n.bins as usize],
            &self.left[n.left_offset as usize..n.left_offset as usize + n.left_bins as usize],
        ))
    }
    /// Spans come in the order of [`Stated::order`], with their counts in
    /// `cells` and their continuation counts in `left`.
    pub(super) fn add(
        &mut self,
        e: &Stated,
        cells: &[(u16, u32)],
        left: &[(u16, u32)],
    ) -> Result<()> {
        let pos = self.nodes.len() as u32;
        // Siblings follow each other, so only the first of them looks for the parent.
        let parent = match self.last {
            Some((suffix, parent)) if suffix == e.suffix => parent,
            _ => self
                .find(&e.key()[1..])
                .ok_or_else(|| rejected("absent shorter suffix"))?,
        };
        self.last = Some((e.suffix, parent));
        let last = self.nodes.last().unwrap().byte;
        let n = &mut self.nodes[parent];
        if n.children == 0 {
            n.first = pos
        } else if n.first + u32::from(n.children) != pos || e.byte <= last {
            return Err(rejected("invalid suffix order"));
        }
        n.children += 1;
        self.nodes.push(Node {
            byte: e.byte,
            train: e.train,
            gain: e.gain,
            active: e.passes_screen,
            disabled: e.withheld,
            total: e.total,
            bins: e.bins,
            offset: self.cells.len().try_into().map_err(storage)?,
            left_offset: self.left.len().try_into().map_err(storage)?,
            left_bins: e.left_bins,
            ..Node::default()
        });
        let from = e.offset as usize;
        self.cells
            .extend_from_slice(&cells[from..from + usize::from(e.bins)]);
        let from = e.left_offset as usize;
        self.left
            .extend_from_slice(&left[from..from + usize::from(e.left_bins)]);
        Ok(())
    }
    pub(super) fn evidence(&self, key: &[u8]) -> Option<Evidence> {
        let n = &self.nodes[self.find(key)?];
        Some(Evidence {
            key: key.to_vec(),
            train: n.train,
            checks: n.total - n.train,
            gain: n.gain,
            passes_screen: n.active,
            contributes: n.active && !n.disabled,
        })
    }
}

impl Model {
    /// Number of recorded keys and keys passing the screen, independent of current authority.
    pub fn inventory(&self) -> (usize, usize) {
        let nodes = &self.span.trie.nodes[1..];
        (nodes.len(), nodes.iter().filter(|n| n.active).count())
    }
}

// Diagnostic only. Permute predictive flags within length and
// floor(log2(fit support)) strata. Neither the observations nor the fitted
// node weights change. The caller never gets a mutable execution mask.
impl Trie {
    pub(super) fn shuffled(&self, mut seed: u64, cancel: Cancel) -> Result<Vec<bool>> {
        check(cancel)?;
        let mut bins = BTreeMap::<(u8, u32), Vec<u32>>::new();
        let mut depth = vec![0u8; self.nodes.len()];
        let mut flags = Vec::with_capacity(self.nodes.len());
        for (i, n) in self.nodes.iter().enumerate() {
            if i.is_multiple_of(65536) {
                check(cancel)?;
            }
            flags.push(n.active);
            if i > 0 {
                bins.entry((depth[i], n.train.ilog2()))
                    .or_default()
                    .push(i as u32);
            }
            let child_depth = depth[i] + 1;
            let start = n.first as usize;
            depth[start..start + n.children as usize].fill(child_depth);
        }
        for group in bins.values() {
            for i in (1..group.len()).rev() {
                if i.is_multiple_of(65536) {
                    check(cancel)?;
                }
                seed = seed.wrapping_add(0x9e3779b97f4a7c15);
                let mut v = seed;
                v = (v ^ (v >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                v = (v ^ (v >> 27)).wrapping_mul(0x94d049bb133111eb);
                let j = (((v ^ (v >> 31)) as u128 * (i + 1) as u128) >> 64) as usize;
                flags.swap(group[i] as usize, group[j] as usize);
            }
        }
        Ok(flags)
    }
}

impl Trie {
    // Diagnostic defined before the independent lexical confirmation.
    // A count penalty is not an estimate of false discovery probability.
    // Recorded gains are relative to the chain the original screen admitted.
    pub(super) fn charged(&self, rule: &Rule, cancel: Cancel) -> Result<Vec<bool>> {
        let threshold = rule.gain_above_bits + libm::log2((self.nodes.len() - 1).max(1) as f64);
        let mut flags = Vec::with_capacity(self.nodes.len());
        for (i, n) in self.nodes.iter().enumerate() {
            if i.is_multiple_of(65536) {
                check(cancel)?;
            }
            flags.push(n.total - n.train >= rule.minimum_checks && n.gain > threshold);
        }
        Ok(flags)
    }
}

#[cfg(test)]
mod tests {
    use super::Stated;
    /// The packed order is that of the fit: reversed suffixes, a shorter one
    /// before those it begins, then the first byte. Zero bytes must not tie.
    #[test]
    fn packed_spans_keep_their_key_and_order() {
        let mut keys = vec![vec![]];
        for byte in [0, 1, 97, 255] {
            for at in 0..keys.len().min(341) {
                let mut longer: Vec<u8> = keys[at].clone();
                longer.push(byte);
                keys.push(longer);
            }
        }
        for n in 1..=16 {
            for byte in [0, 7, 255] {
                keys.push(vec![byte; n]);
                keys.push((0..n).map(|i| if i == n / 2 { 9 } else { byte }).collect());
            }
        }
        keys.retain(|key| !key.is_empty());
        for a in &keys {
            assert_eq!(Stated::new(a).key(), *a);
            for b in &keys {
                let plain = a[1..]
                    .iter()
                    .rev()
                    .cmp(b[1..].iter().rev())
                    .then(a[0].cmp(&b[0]));
                let packed = Stated::new(a).order().cmp(&Stated::new(b).order());
                assert_eq!(packed, plain, "{a:?} {b:?}");
            }
            if a.len() > 1 {
                let mut child = Stated::of_byte(a[0]);
                assert!(child.below(&Stated::new(&a[1..]).clone_key(), 16));
                assert_eq!(child.order(), Stated::new(a).order(), "{a:?}");
            }
        }
    }
}
