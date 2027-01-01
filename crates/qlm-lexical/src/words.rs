//! The word half's contexts: each byte string that starts at a word start at
//! least `minimum_word_count` times, with the symbols that followed it. The
//! graph states them. This forward trie is a disposable index over them.
use super::{
    check,
    compact::{Corpus, STOP},
    probability::Distribution,
    rejected, Cancel, Error, Result, Rule,
};

/// One context. The root is the empty context, every word start.
#[derive(Default, Clone)]
struct Node {
    first: u32,
    children: u16,
    byte: u8,
    total: u32,
    offset: u32,
    bins: u16,
}
/// Every stored context, grouped so that the children of a context are
/// contiguous and sorted by byte.
pub(super) struct Words {
    nodes: Vec<Node>,
    cells: Vec<(u16, u32)>,
}
/// A context as the graph states it: its byte, the slot of the context it
/// extends, or [`ROOT`], and its counts.
pub(super) struct Stated<'a> {
    pub(super) byte: u8,
    pub(super) parent: u32,
    pub(super) cells: &'a [(u16, u32)],
}
/// A context of one byte extends the empty context.
pub(super) const ROOT: u32 = u32::MAX;
/// At most this many contexts, whatever the corpus.
pub(super) const MAX_CONTEXTS: usize = 40_000_000;

/// How many runs of whitespace a context holds once it ends in `byte`, after
/// a context with `runs` of them that ended in `last`, or `None` if no word
/// key can spell it. A key lies inside one line and holds the partial word
/// with up to `word_contexts - 1` whole words before it, so it never holds a
/// newline and holds at most that many runs. Only such contexts are stored.
pub(super) fn runs_after(runs: usize, last: Option<u8>, byte: u8, rule: &Rule) -> Option<usize> {
    let opens = byte.is_ascii_whitespace() && !last.is_some_and(|l| l.is_ascii_whitespace());
    let runs = runs + usize::from(opens);
    (byte != b'\n' && byte != STOP && runs < rule.word_contexts).then_some(runs)
}

/// A fit's contexts in admission order: the event that completes the minimum
/// count, shorter first. Growth only adds later events, so a context keeps
/// its slot. A context is admitted no earlier than the one it extends.
pub(super) struct Fit {
    pub(super) words: Words,
    /// Trie node of each slot.
    pub(super) order: Vec<u32>,
    /// Slot of each trie node's parent, or [`ROOT`]. Index 0 is the root.
    pub(super) parent_slot: Vec<u32>,
}

impl Words {
    fn symbol(b: u8) -> u16 {
        if b == STOP {
            super::EOS as u16
        } else {
            b.into()
        }
    }
    /// Blend what followed this context, if it is stored. False otherwise.
    pub(super) fn apply(&self, key: &[u8], d: &mut Distribution, rule: &Rule) -> bool {
        if key.len() > rule.word_lookup_bytes {
            return false;
        }
        let mut node = &self.nodes[0];
        for &b in key {
            let start = node.first as usize;
            let children = &self.nodes[start..start + node.children as usize];
            let Ok(i) = children.binary_search_by_key(&b, |x| x.byte) else {
                return false;
            };
            node = &children[i];
        }
        if node.total < rule.minimum_word_count {
            return false;
        }
        let den = node.total as f64 + f64::from(node.bins) * rule.smoothing;
        let base = 1. - node.total as f64 / den;
        for p in d.iter_mut() {
            *p *= base;
        }
        let off = node.offset as usize;
        for &(i, n) in &self.cells[off..off + node.bins as usize] {
            d[i as usize] += n as f64 / den;
        }
        true
    }
    /// The counts of the empty context.
    pub(super) fn root(&self) -> &[(u16, u32)] {
        self.counts(0)
    }
    fn counts(&self, node: usize) -> &[(u16, u32)] {
        let n = &self.nodes[node];
        &self.cells[n.offset as usize..n.offset as usize + n.bins as usize]
    }
    /// The byte and counts of a trie node.
    pub(super) fn node(&self, node: u32) -> (u8, &[(u16, u32)]) {
        (self.nodes[node as usize].byte, self.counts(node as usize))
    }

    /// Count every context in the corpus. `order` is only needed to publish.
    pub(super) fn build(corpus: &Corpus, rule: &Rule, order: bool, cancel: Cancel) -> Result<Fit> {
        let text = corpus.text();
        let mut starts: Vec<u32> = (0..text.len())
            .filter(|&i| i == 0 || text[i - 1] == STOP || text[i - 1].is_ascii_whitespace())
            .map(|i| i as u32)
            .collect();
        check(cancel)?;
        let mut scratch = vec![0; starts.len()];
        let mut b = Build {
            text,
            rule,
            cancel,
            words: Words {
                nodes: vec![Node::default()],
                cells: vec![],
            },
            parent: vec![0],
            entered: vec![0],
            order,
        };
        b.descend(0, 0, 0, &mut starts, &mut scratch)?;
        drop(scratch);
        let Build {
            words,
            parent,
            entered,
            ..
        } = b;
        if !order {
            return Ok(Fit {
                words,
                order: vec![],
                parent_slot: vec![],
            });
        }
        let mut depth = vec![0u8; words.nodes.len()];
        for i in 1..words.nodes.len() {
            depth[i] = depth[parent[i] as usize] + 1;
        }
        let mut slots: Vec<u32> = (1..words.nodes.len() as u32).collect();
        check(cancel)?;
        slots.sort_unstable_by_key(|&i| (entered[i as usize], depth[i as usize]));
        check(cancel)?;
        let mut slot_of = vec![ROOT; words.nodes.len()];
        for (s, &i) in slots.iter().enumerate() {
            slot_of[i as usize] = s as u32;
        }
        let parent_slot = (0..words.nodes.len())
            .map(|i| {
                if i == 0 {
                    ROOT
                } else {
                    slot_of[parent[i] as usize]
                }
            })
            .collect();
        Ok(Fit {
            words,
            order: slots,
            parent_slot,
        })
    }

    /// Rebuild the index from stated contexts in slot order, each after the
    /// context it extends. Siblings must differ, and a context must be seen
    /// exactly as often as its parent saw its byte. A context seen fewer times
    /// than the stated minimum is kept and does not vote.
    pub(super) fn from_graph(
        root: Vec<(u16, u32)>,
        stated: &[Stated<'_>],
        rule: &Rule,
    ) -> Result<Self> {
        let n = stated.len();
        let mut total = Vec::with_capacity(n + 1);
        let mut depth = Vec::with_capacity(n + 1);
        let mut runs = Vec::with_capacity(n + 1);
        total.push(root.iter().map(|c| c.1).sum::<u32>());
        depth.push(0usize);
        runs.push(0usize);
        // Children counted per node: index 0 is the root, slot s is node s + 1.
        let mut count = vec![0u32; n + 2];
        for (s, c) in stated.iter().enumerate() {
            let p = if c.parent == ROOT {
                0
            } else if (c.parent as usize) < s {
                c.parent as usize + 1
            } else {
                return Err(rejected("a context extends a later one"));
            };
            let t: u32 = c.cells.iter().map(|x| x.1).sum();
            let parent_cells: &[(u16, u32)] = if p == 0 { &root } else { stated[p - 1].cells };
            let seen = parent_cells
                .iter()
                .find(|x| x.0 == u16::from(c.byte))
                .map_or(0, |x| x.1);
            let last = (p > 0).then(|| stated[p - 1].byte);
            let Some(r) = runs_after(runs[p], last, c.byte, rule) else {
                return Err(rejected("invalid word context"));
            };
            if t != seen || depth[p] >= rule.word_lookup_bytes {
                return Err(rejected("invalid word context"));
            }
            total.push(t);
            runs.push(r);
            depth.push(depth[p] + 1);
            count[p] += 1;
        }
        // Children of each node, then sorted by byte, in breadth-first order.
        let mut first = vec![0u32; n + 2];
        for i in 0..=n {
            first[i + 1] = first[i] + count[i];
        }
        let mut fill = first.clone();
        let mut kids = vec![0u32; n];
        for (s, c) in stated.iter().enumerate() {
            let p = if c.parent == ROOT {
                0
            } else {
                c.parent as usize + 1
            };
            kids[fill[p] as usize] = s as u32 + 1;
            fill[p] += 1;
        }
        let byte = |x: u32| stated[x as usize - 1].byte;
        for i in 0..=n {
            let group = &mut kids[first[i] as usize..first[i + 1] as usize];
            group.sort_unstable_by_key(|&x| byte(x));
            if group.windows(2).any(|w| byte(w[0]) == byte(w[1])) {
                return Err(rejected("repeated word context"));
            }
        }
        let cells_len = root.len() + stated.iter().map(|c| c.cells.len()).sum::<usize>();
        let mut words = Words {
            nodes: Vec::with_capacity(n + 1),
            cells: Vec::with_capacity(cells_len),
        };
        let push = |words: &mut Words, byte: u8, cells: &[(u16, u32)], t: u32| {
            let offset = words.cells.len() as u32;
            let mut sorted = cells.to_vec();
            sorted.sort_unstable();
            words.cells.extend_from_slice(&sorted);
            words.nodes.push(Node {
                first: 0,
                children: 0,
                byte,
                total: t,
                offset,
                bins: cells.len() as u16,
            });
        };
        push(&mut words, 0, &root, total[0]);
        let mut queue = std::collections::VecDeque::from([(0usize, 0usize)]);
        while let Some((graph, at)) = queue.pop_front() {
            let group = &kids[first[graph] as usize..first[graph + 1] as usize];
            words.nodes[at].first = words.nodes.len() as u32;
            words.nodes[at].children =
                u16::try_from(group.len()).map_err(|_| rejected("too many children"))?;
            for &x in group {
                let c = &stated[x as usize - 1];
                queue.push_back((x as usize, words.nodes.len()));
                push(&mut words, c.byte, c.cells, total[x as usize]);
            }
        }
        Ok(words)
    }
}

struct Build<'a> {
    text: &'a [u8],
    rule: &'a Rule,
    cancel: Cancel<'a>,
    words: Words,
    parent: Vec<u32>,
    entered: Vec<u32>,
    order: bool,
}
impl Build<'_> {
    // Starts stay in increasing order through every stable partition, so the
    // second one of a group is the event that gives it its second occurrence.
    fn descend(
        &mut self,
        id: usize,
        depth: usize,
        runs: usize,
        starts: &mut [u32],
        scratch: &mut [u32],
    ) -> Result<()> {
        if starts.len() >= 4096 || self.words.nodes.len().is_multiple_of(4096) {
            check(self.cancel)?;
        }
        let next = |s: u32| self.text[s as usize + depth];
        let mut size = [0u32; 256];
        for (i, &s) in starts.iter().enumerate() {
            if i > 0 && i.is_multiple_of(65536) {
                check(self.cancel)?;
            }
            size[next(s) as usize] += 1;
        }
        let offset = self.words.cells.len() as u32;
        let mut cells: Vec<(u16, u32)> = (0..256)
            .filter(|&b| size[b] > 0)
            .map(|b| (Words::symbol(b as u8), size[b]))
            .collect();
        cells.sort_unstable();
        let node = &mut self.words.nodes[id];
        node.total = starts.len() as u32;
        node.offset = offset;
        node.bins = cells.len() as u16;
        self.words.cells.extend_from_slice(&cells);
        if depth == self.rule.word_lookup_bytes {
            return Ok(());
        }
        let least = self.rule.minimum_word_count.max(1);
        let last = (depth > 0).then(|| self.words.nodes[id].byte);
        let labels: Vec<u8> = (0..=254u8)
            .filter(|&b| {
                size[b as usize] >= least && runs_after(runs, last, b, self.rule).is_some()
            })
            .collect();
        if labels.is_empty() {
            return Ok(());
        }
        let first = self.words.nodes.len();
        if first + labels.len() > MAX_CONTEXTS + 1 {
            return Err(Error::Budget("word context capacity"));
        }
        self.words.nodes[id].first = first as u32;
        self.words.nodes[id].children = labels.len() as u16;
        let mut cursor = [0u32; 256];
        let mut off = 0;
        for &b in &labels {
            self.words.nodes.push(Node {
                byte: b,
                ..Node::default()
            });
            cursor[b as usize] = off;
            off += size[b as usize];
        }
        let begin = cursor;
        let mut kept = [false; 256];
        for &b in &labels {
            kept[b as usize] = true;
        }
        for &s in starts.iter() {
            let b = next(s) as usize;
            if kept[b] {
                scratch[cursor[b] as usize] = s;
                cursor[b] += 1;
            }
        }
        // Each child's parent and admitting event, in the order its node was added:
        // the start that completes its minimum count, since starts stay in order.
        if self.order {
            for &b in &labels {
                self.parent.push(id as u32);
                self.entered
                    .push(scratch[begin[b as usize] as usize + least as usize - 1]);
            }
        }
        let mut from = 0;
        for (j, &b) in labels.iter().enumerate() {
            let to = cursor[b as usize] as usize;
            let child = first + j;
            let runs = runs_after(runs, last, b, self.rule).expect("a stored label");
            self.descend(
                child,
                depth + 1,
                runs,
                &mut scratch[from..to],
                &mut starts[from..to],
            )?;
            from = to;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::probability::word_keys;

    // Every key the predictor can ask for finds, in the stored contexts and in
    // the contexts rebuilt from their statements, exactly the counts that a
    // scan of the story text gives, and only when it was seen the least count.
    #[test]
    fn stored_contexts_answer_every_word_key_as_the_text_does() -> Result<()> {
        let stories: Vec<String> = [
            "the cat sat on the mat\nthe cat sat on the hat",
            "the cat  sat\ton the mat. the dog sat on the log",
            "a b c d e f a b c d e g\n\nthe cat sat on the mat",
            "the cat sat on the mat",
            "",
            "the dog sat on the log\r\nthe cat sat on the mat",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let corpus = Corpus::new(&stories, &|| false)?;
        let text = corpus.text();
        let mut rule = Rule::standard(stories.len());
        for least in [1, 2, 3] {
            rule.minimum_word_count = least;
            let fit = Words::build(&corpus, &rule, true, &|| false)?;
            let stated: Vec<_> = fit
                .order
                .iter()
                .map(|&node| {
                    let (byte, cells) = fit.words.node(node);
                    Stated {
                        byte,
                        parent: fit.parent_slot[node as usize],
                        cells,
                    }
                })
                .collect();
            let reread = Words::from_graph(fit.words.root().to_vec(), &stated, &rule)?;
            let starts: Vec<usize> = (0..text.len())
                .filter(|&i| i == 0 || text[i - 1] == STOP || text[i - 1].is_ascii_whitespace())
                .collect();
            let mut asked = 0;
            for story in &stories {
                let s = story.as_bytes();
                for end in 0..=s.len() {
                    for key in word_keys(&s[..end], rule.word_contexts) {
                        let mut counts = [0u32; 257];
                        let mut n = 0u32;
                        for &at in &starts {
                            if text[at..].starts_with(key) && at + key.len() < text.len() {
                                counts[Words::symbol(text[at + key.len()]) as usize] += 1;
                                n += 1;
                            }
                        }
                        let bins = counts.iter().filter(|&&c| c > 0).count();
                        let mut expected = [1. / 257.; 257];
                        let votes = n >= least.max(1);
                        if votes {
                            let den = f64::from(n) + bins as f64 * rule.smoothing;
                            for (p, &c) in expected.iter_mut().zip(&counts) {
                                *p = *p * (1. - f64::from(n) / den) + f64::from(c) / den;
                            }
                        }
                        for words in [&fit.words, &reread] {
                            let mut d = [1. / 257.; 257];
                            assert_eq!(words.apply(key, &mut d, &rule), votes, "{key:?}");
                            assert_eq!(d.map(f64::to_bits), expected.map(f64::to_bits), "{key:?}");
                        }
                        asked += 1;
                    }
                }
            }
            assert!(asked > 500);
            // No stored context crosses a line or holds more words than a key can.
            assert!(fit.order.len() < fit.words.nodes.len());
            for node in &fit.words.nodes[1..] {
                assert_ne!(node.byte, b'\n');
            }
        }
        Ok(())
    }
}
