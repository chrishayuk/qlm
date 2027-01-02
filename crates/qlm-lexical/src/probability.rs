use super::*;
use compact::{Corpus, Select, Vote};
use std::collections::HashMap;
pub const EOS: usize = 256;
pub type Distribution = [f64; 257];

#[derive(Default)]
pub(super) struct Counts {
    pub(super) cells: Vec<(usize, u32)>,
    pub(super) n: u32,
}
impl Counts {
    pub(super) fn add(&mut self, id: usize) {
        self.n += 1;
        if let Some((_, v)) = self.cells.iter_mut().find(|(i, _)| *i == id) {
            *v += 1
        } else {
            self.cells.push((id, 1))
        }
    }
    fn den(&self, smoothing: f64) -> f64 {
        self.n as f64 + self.cells.len() as f64 * smoothing
    }
    pub(super) fn blend(&self, d: &mut Distribution, smoothing: f64) {
        if self.n == 0 {
            return;
        }
        let den = self.den(smoothing);
        let base = 1. - self.n as f64 / den;
        for p in d.iter_mut() {
            *p *= base
        }
        for &(i, n) in &self.cells {
            d[i] += n as f64 / den
        }
    }
    pub(super) fn one(&self, p: f64, y: usize, smoothing: f64) -> f64 {
        let den = self.den(smoothing);
        let hits = self.cells.iter().find(|(i, _)| *i == y).map_or(0, |x| x.1);
        (1. - self.n as f64 / den) * p + hits as f64 / den
    }
}
// Only the last incomplete scalar can constrain the next legal byte.
fn legal(p: &[u8]) -> impl Fn(usize) -> bool {
    let mut range = None;
    for (j, &b) in p.iter().rev().take(3).enumerate() {
        if (128..192).contains(&b) {
            continue;
        }
        let width = match b {
            0..=127 => 1,
            192..=223 => 2,
            224..=239 => 3,
            _ => 4,
        };
        if j + 1 < width {
            range = Some(match (b, j) {
                (0xe0, 0) => 160..=191,
                (0xed, 0) => 128..=159,
                (0xf0, 0) => 144..=191,
                (0xf4, 0) => 128..=143,
                _ => 128..=191,
            });
        }
        break;
    }
    move |i| match &range {
        None => i < 128 || (194..=244).contains(&i) || i == EOS,
        Some(r) => r.contains(&i),
    }
}
fn project(p: &[u8], d: &mut Distribution, floor: f64) {
    let ok = legal(p);
    let mut z = 0.;
    for (i, x) in d.iter_mut().enumerate() {
        // A fixed positive floor gives every valid continuation and stop support.
        *x = if ok(i) { *x + floor } else { 0. };
        z += *x;
    }
    for x in d {
        *x /= z;
    }
}

// Return the partial word, then its suffixes with the preceding whole-word
// addresses. No delimiter beyond the current prefix is visible.
pub(super) fn word_keys(p: &[u8], contexts: usize) -> impl Iterator<Item = &[u8]> {
    let mut end = p.len();
    let mut done = false;
    std::iter::from_fn(move || {
        if done {
            return None;
        }
        while end > 0 && !p[end - 1].is_ascii_whitespace() {
            end -= 1
        }
        let start = end;
        while end > 0 && p[end - 1].is_ascii_whitespace() && p[end - 1] != b'\n' {
            end -= 1
        }
        done = end == 0 || p[end - 1] == b'\n';
        Some(&p[start..])
    })
    .take(contexts)
}
/// For each length of context up to the rule's longest, what followed the
/// last that many bytes of the prefix at its earlier occurrences in the prefix,
/// in the order they occurred. Lengths below `story_shortest` count nothing.
fn story_counts(p: &[u8], rule: &Rule) -> Vec<Counts> {
    let n = p.len();
    let longest = n.min(rule.maximum_bytes);
    let mut counts: Vec<Counts> = (0..=longest).map(|_| Counts::default()).collect();
    for j in 1..n {
        // How many bytes before position j equal the last bytes of the prefix.
        let same = (0..j.min(longest))
            .take_while(|&t| p[j - 1 - t] == p[n - 1 - t])
            .count();
        for c in counts.iter_mut().take(same + 1).skip(rule.story_shortest) {
            c.add(p[j] as usize);
        }
    }
    counts
}
/// The story so far. For each context, shortest first, that occurred earlier
/// in the prefix, its counts are a draw around the estimate `d` holds, with
/// prior weight `story_weight` × (1 + the span's total)^`story_power`. A
/// context the training text knows well resists what the story repeats, and
/// a rare one, such as a name, follows it.
fn apply_story(d: &mut Distribution, story: &[Counts], totals: &[u32], rule: &Rule) {
    for (o, c) in story.iter().enumerate() {
        if c.n == 0 {
            continue;
        }
        let total = totals.get(o).copied().unwrap_or(0);
        let prior = rule.story_weight * libm::pow(1. + f64::from(total), rule.story_power);
        let n = f64::from(c.n);
        let escape = (prior + rule.story_discount * c.cells.len() as f64) / (n + prior);
        for p in d.iter_mut() {
            *p *= escape;
        }
        for &(y, k) in &c.cells {
            d[y] += (f64::from(k) - rule.story_discount).max(0.) / (n + prior);
        }
    }
}
/// How the word and span halves are blended. Each event falls in a cell by
/// the largest probability of each half. Each cell has an exponent for each
/// half, and the blend is the normalised product of the halves raised to
/// them: log-linear interpolation (Klakow, 1998). The exponents are measured
/// on the check stories.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Mixture {
    /// The exponent of the word half and of the span half, in each cell.
    pub(crate) exponents: Vec<[f64; 2]>,
    /// Check events measured in each cell. Cells with fewer than the rule's
    /// minimum keep the supplied exponents.
    pub(crate) events: Vec<u64>,
}
impl Mixture {
    /// Every cell at the supplied exponents, as before any measurement: the
    /// word half at 1 − `span_weight` and the span half at `span_weight`.
    pub(crate) fn supplied(rule: &Rule) -> Self {
        let n = rule.mixture_levels * rule.mixture_levels;
        Self {
            exponents: vec![[1. - rule.span_weight, rule.span_weight]; n],
            events: vec![0; n],
        }
    }
    fn cell(rule: &Rule, words: &Distribution, spans: &Distribution) -> usize {
        let l = rule.mixture_levels;
        let level = |d: &Distribution| {
            let top = d.iter().copied().fold(0., f64::max);
            ((top * l as f64) as usize).min(l - 1)
        };
        level(words) * l + level(spans)
    }
    /// The blend of two projected halves. An outcome either half rules out
    /// stays out, and the floor keeps every legal one positive.
    fn blend(&self, rule: &Rule, w: &Distribution, s: &Distribution) -> Distribution {
        let [a, b] = self.exponents[Self::cell(rule, w, s)];
        let mut d = [0.; 257];
        let mut z = 0.;
        let mut top = f64::NEG_INFINITY;
        for y in 0..257 {
            if w[y] > 0. && s[y] > 0. {
                d[y] = a * libm::log(w[y]) + b * libm::log(s[y]);
                top = top.max(d[y]);
            }
        }
        for y in 0..257 {
            if w[y] > 0. && s[y] > 0. {
                d[y] = libm::exp(d[y] - top);
                z += d[y];
            }
        }
        for x in &mut d {
            *x /= z;
        }
        d
    }
}
/// For each cell, the log-likelihood of its check events under the current
/// exponents, its gradient, its Hessian and its events, in the order ll, ga,
/// gb, haa, hbb, hab, n.
type Sums = Vec<[f64; 7]>;
fn measure_story(m: &Predictor<'_>, text: &str, mixture: &Mixture) -> Result<Sums> {
    let rule = m.rule;
    let mut out = vec![[0.; 7]; mixture.events.len()];
    let b = text.as_bytes();
    let mut cursor = Cursor::new(m, &[], &|| false)?;
    for i in 0..=b.len() {
        let (keys, prompt) = cursor.parts();
        let (w, s) = m.halves(&cursor.text, &keys, &prompt, &cursor.story());
        let y = b.get(i).map_or(EOS, |&c| c as usize);
        let c = Mixture::cell(rule, &w, &s);
        let p = mixture.blend(rule, &w, &s);
        // Moments of the two log-probabilities under the blend.
        let (mut ew, mut es, mut eww, mut ess, mut ews) = (0., 0., 0., 0., 0.);
        for x in 0..257 {
            if p[x] > 0. {
                let (lw, ls) = (libm::log(w[x]), libm::log(s[x]));
                ew += p[x] * lw;
                es += p[x] * ls;
                eww += p[x] * lw * lw;
                ess += p[x] * ls * ls;
                ews += p[x] * lw * ls;
            }
        }
        let (lw, ls) = (libm::log(w[y]), libm::log(s[y]));
        let o = &mut out[c];
        o[0] += libm::log(p[y]);
        o[1] += lw - ew;
        o[2] += ls - es;
        o[3] -= eww - ew * ew;
        o[4] -= ess - es * es;
        o[5] -= ews - ew * es;
        o[6] += 1.;
        if i < b.len() {
            cursor.push(b[i]);
        }
    }
    Ok(out)
}
/// Held-out estimation of the blend. A model counted on the fit stories
/// alone, under the same rule with its own boundary, predicts at most
/// `mixture_stories` check stories. Newton's method then takes each cell with
/// enough events `mixture_iterations` steps towards the exponents that
/// maximise the likelihood of its events, which is concave in them. The
/// final model counts every story, so the exponents are measured one step
/// away from where they are used, as in deleted interpolation.
pub(super) fn calibrate(corpus: &Corpus, rule: &Rule, cancel: Cancel) -> Result<Mixture> {
    let mut mixture = Mixture::supplied(rule);
    let n = rule.fit_stories;
    if n == 0 || n >= corpus.len() {
        return Ok(mixture);
    }
    let sub = corpus.prefix(n);
    let inner = Rule {
        fit_stories: (n as u128 * u128::from(rule.fit_numerator) / u128::from(rule.fit_denominator))
            as usize,
        ..*rule
    };
    let fit = compact::fit(&sub, &inner, cancel)?;
    let active: Vec<bool> = fit.sources.iter().map(|s| s.contributes).collect();
    let supplied = Mixture::supplied(rule);
    let m = Predictor {
        span: &fit.span,
        words: &fit.words.words,
        rule: &inner,
        mode: Mode::Joint,
        mask: None,
        sources: &active,
        mixture: &supplied,
    };
    let held: Vec<&str> = corpus
        .stories()
        .skip(n)
        .take(rule.mixture_stories)
        .collect();
    // Stories are independent, so threads score them apart and their sums are
    // added in story order: the result does not depend on the threads.
    let threads = std::thread::available_parallelism().map_or(1, |x| x.get().min(8));
    let chunk = held.len().div_ceil(threads).max(1);
    let minimum = u64::from(rule.mixture_minimum);
    for step in 0..=rule.mixture_iterations {
        check(cancel)?;
        let current = &mixture;
        let parts: Vec<Result<Vec<Sums>>> = std::thread::scope(|scope| {
            let m = &m;
            let jobs: Vec<_> = held
                .chunks(chunk)
                .map(|c| {
                    scope.spawn(move || {
                        c.iter()
                            .map(|text| measure_story(m, text, current))
                            .collect()
                    })
                })
                .collect();
            jobs.into_iter()
                .map(|j| {
                    j.join()
                        .unwrap_or(Err(Error::Request("calibration failed")))
                })
                .collect()
        });
        let mut total = vec![[0.; 7]; mixture.events.len()];
        for part in parts {
            for story in part? {
                for (t, x) in total.iter_mut().zip(story) {
                    for k in 0..7 {
                        t[k] += x[k];
                    }
                }
            }
        }
        if step == 0 {
            // The cell of an event does not depend on the exponents.
            for (e, t) in mixture.events.iter_mut().zip(&total) {
                *e = t[6] as u64;
            }
        }
        if step == rule.mixture_iterations {
            break;
        }
        for (c, t) in total.iter().enumerate() {
            if mixture.events[c] < minimum {
                continue;
            }
            // Solve H · step = g, then project on the bounds. A Hessian that
            // is not negative definite leaves the cell where it is.
            let (ga, gb, haa, hbb, hab) = (t[1], t[2], t[3], t[4], t[5]);
            let det = haa * hbb - hab * hab;
            if !(haa < 0. && det > 0.) {
                continue;
            }
            let da = (hbb * ga - hab * gb) / det;
            let db = (haa * gb - hab * ga) / det;
            let [a, b] = mixture.exponents[c];
            let mut next = [(a - da).max(0.), (b - db).max(0.)];
            let sum = next[0] + next[1];
            if !sum.is_finite() {
                continue;
            }
            if sum > rule.mixture_sharpest {
                next = next.map(|x| x * rule.mixture_sharpest / sum);
            }
            mixture.exponents[c] = next;
        }
    }
    Ok(mixture)
}
/// No measured exponent may exceed this.
pub(crate) const MAX_EXPONENT: f64 = 8.;
// Only earlier observations can contribute. A repeated spelling can have
// multiple witnesses. A single longest matching key is used for local votes.
fn local(p: &[u8], keys: &[&[u8]]) -> Counts {
    let mut selected = Counts::default();
    for key in keys {
        if key.is_empty() {
            continue;
        }
        let mut c = Counts::default();
        for i in 0..p.len() - key.len() {
            if (i == 0 || p[i - 1].is_ascii_whitespace()) && p[i..].starts_with(key) {
                c.add(p[i + key.len()] as usize)
            }
        }
        if c.n > 0 {
            selected = c
        }
    }
    selected
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Uniform,
    Marginal,
    Fourgram,
    Words,
    Prompt,
    Frequency,
    Utility,
    Longest,
    Joint,
    Disabled,
    All,
}
impl Mode {
    fn reads_words(self) -> bool {
        matches!(
            self,
            Self::Words | Self::Prompt | Self::Joint | Self::Disabled | Self::All
        )
    }
    fn reads_prompt(self) -> bool {
        self.reads_words() && self != Self::Words
    }
}
struct Predictor<'a> {
    span: &'a Span,
    words: &'a crate::words::Words,
    rule: &'a Rule,
    mode: Mode,
    mask: Option<&'a [bool]>,
    /// Which word sources vote, in blending order. The last is the prompt.
    sources: &'a [bool],
    mixture: &'a Mixture,
}
impl Predictor<'_> {
    /// Stateless reference. Each call rereads the whole prefix.
    fn predict(&self, p: &[u8]) -> Distribution {
        let story = if self.mode == Mode::Joint {
            story_counts(p, self.rule)
        } else {
            vec![]
        };
        self.combine_with_story(p, &story)
    }
    fn combine_with_story(&self, p: &[u8], story: &[Counts]) -> Distribution {
        if !self.mode.reads_words() {
            return self.combine(p, &[], &Counts::default(), story);
        }
        let keys: Vec<_> = word_keys(p, self.rule.word_contexts).collect();
        let prompt = if self.mode.reads_prompt() {
            local(p, &keys)
        } else {
            Counts::default()
        };
        self.combine(p, &keys, &prompt, story)
    }
    /// The word half and the span half, each projected, for the modes that blend them.
    fn halves(
        &self,
        p: &[u8],
        keys: &[&[u8]],
        prompt: &Counts,
        story: &[Counts],
    ) -> (Distribution, Distribution) {
        let rule = self.rule;
        let trie = &self.span.trie;
        let mut d = self.span.base;
        for (key, _) in keys.iter().zip(self.sources).filter(|x| *x.1) {
            self.words.apply(key, &mut d, rule);
        }
        if self.sources[rule.word_contexts] {
            prompt.blend(&mut d, rule.smoothing);
        }
        let mut s = self.span.base;
        match self.mode {
            Mode::All => trie.apply(p, &mut s, Select::Recorded, None, rule),
            // Without spans the estimate is that of the empty context alone.
            _ => {
                s.fill(1. / 257.);
                let marginal: Vec<(u16, u32)> = self
                    .span
                    .marginal
                    .cells
                    .iter()
                    .map(|&(y, n)| (y as u16, n))
                    .collect();
                let voting = if self.mode == Mode::Joint {
                    Vote::Mask(self.mask)
                } else {
                    Vote::None
                };
                let totals = trie.kneser_ney(p, &mut s, &marginal, voting, rule);
                apply_story(&mut s, story, &totals, rule);
            }
        }
        project(p, &mut d, rule.floor);
        project(p, &mut s, rule.floor);
        (d, s)
    }
    fn combine(&self, p: &[u8], keys: &[&[u8]], prompt: &Counts, story: &[Counts]) -> Distribution {
        let rule = self.rule;
        let trie = &self.span.trie;
        let mut d = self.span.base;
        match self.mode {
            Mode::Uniform => d.fill(1. / 257.),
            Mode::Marginal => (),
            Mode::Fourgram => trie.apply(
                &p[p.len().saturating_sub(3)..],
                &mut d,
                Select::Recorded,
                None,
                rule,
            ),
            Mode::Frequency => trie.apply(p, &mut d, Select::Recorded, None, rule),
            Mode::Utility => trie.apply(p, &mut d, Select::Screened, None, rule),
            Mode::Longest => trie.apply(p, &mut d, Select::Longest, None, rule),
            Mode::Words | Mode::Prompt => {
                for (key, _) in keys.iter().zip(self.sources).filter(|x| *x.1) {
                    self.words.apply(key, &mut d, rule);
                }
                if self.sources[rule.word_contexts] {
                    prompt.blend(&mut d, rule.smoothing);
                }
            }
            // The blend can be sharper than either half, so the floor is
            // applied to it too: no legal outcome falls below it.
            Mode::Joint | Mode::Disabled | Mode::All => {
                let (w, s) = self.halves(p, keys, prompt, story);
                d = self.mixture.blend(rule, &w, &s);
                // A fixed share of the linear blend, which survives one half
                // being confidently wrong where the product does not.
                let (g, l) = (rule.mixture_guard, rule.span_weight);
                for ((x, a), b) in d.iter_mut().zip(w).zip(s) {
                    *x = (1. - g) * *x + g * (a * (1. - l) + b * l);
                }
            }
        }
        project(p, &mut d, rule.floor);
        d
    }
}

/// One growing prefix. Equal to the stateless predictor at every length,
/// without rereading the prefix for each byte.
struct Cursor<'a> {
    m: &'a Predictor<'a>,
    text: Vec<u8>,
    /// Word-key starts, shortest key first, each with the earlier word
    /// starts whose following bytes still equal the key.
    keys: Vec<(usize, Vec<u32>)>,
    starts: Vec<u32>,
    /// What followed each context of the prefix, by context, for the story layer.
    seen: HashMap<Vec<u8>, Counts>,
}
impl<'a> Cursor<'a> {
    fn new(m: &'a Predictor<'a>, prefix: &[u8], cancel: Cancel) -> Result<Self> {
        let mut cursor = Self {
            m,
            text: Vec::with_capacity(prefix.len()),
            keys: vec![(0, vec![])],
            starts: vec![0],
            seen: HashMap::new(),
        };
        cursor.keys.truncate(m.rule.word_contexts);
        for &b in prefix {
            check(cancel)?;
            cursor.push(b);
        }
        Ok(cursor)
    }
    fn push(&mut self, b: u8) {
        let pos = self.text.len();
        if self.m.mode == Mode::Joint {
            let rule = self.m.rule;
            for o in rule.story_shortest..=pos.min(rule.maximum_bytes) {
                self.seen
                    .entry(self.text[pos - o..].to_vec())
                    .or_default()
                    .add(b as usize);
            }
        }
        if !self.m.mode.reads_words() {
            self.text.push(b);
            return;
        }
        for (start, matches) in &mut self.keys {
            let n = pos - *start;
            matches.retain(|&s| self.text[s as usize + n] == b);
        }
        if b.is_ascii_whitespace() {
            if b == b'\n' {
                self.keys.clear();
            } else if self.text.last().is_none_or(u8::is_ascii_whitespace) && !self.keys.is_empty()
            {
                self.keys.remove(0);
            }
            self.keys.insert(0, (pos + 1, self.starts.clone()));
            self.keys.truncate(self.m.rule.word_contexts);
            self.starts.push(pos as u32 + 1);
        }
        self.text.push(b);
    }
    fn predict(&self) -> Distribution {
        let (keys, prompt) = self.parts();
        self.m.combine(&self.text, &keys, &prompt, &self.story())
    }
    /// The story layer's counts at this prefix, as [`story_counts`] gives them.
    fn story(&self) -> Vec<Counts> {
        let rule = self.m.rule;
        if self.m.mode != Mode::Joint {
            return vec![];
        }
        let n = self.text.len();
        (0..=n.min(rule.maximum_bytes))
            .map(|o| {
                if o < rule.story_shortest {
                    return Counts::default();
                }
                self.seen
                    .get(&self.text[n - o..])
                    .map_or_else(Counts::default, |c| Counts {
                        cells: c.cells.clone(),
                        n: c.n,
                    })
            })
            .collect()
    }
    /// The word keys at this prefix, shortest first, and the prompt's own votes.
    fn parts(&self) -> (Vec<&[u8]>, Counts) {
        let p = &self.text;
        let keys: Vec<_> = self.keys.iter().map(|(start, _)| &p[*start..]).collect();
        let mut prompt = Counts::default();
        if self.m.mode.reads_prompt() {
            let longest = self
                .keys
                .iter()
                .rev()
                .find(|(start, matches)| *start < p.len() && !matches.is_empty());
            if let Some((start, matches)) = longest {
                for &s in matches {
                    prompt.add(p[s as usize + p.len() - start] as usize);
                }
            }
        }
        (keys, prompt)
    }
}

/// A word source and what was measured for it. History source `n` addresses
/// the partial word with `n` preceding whole words. The prompt source counts
/// what followed the longest such address earlier in the same prefix.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SourceEvidence {
    pub name: String,
    pub preceding_words: Option<usize>,
    /// Held-out stories scored.
    pub stories: u32,
    /// Held-out events at which the source had an earlier observation.
    pub checks: u64,
    /// Bits saved at those events over the earlier sources, in the word
    /// estimate alone. A measurement, not the reason the source votes.
    pub gain: f64,
    /// Supplied sources vote unless their standing is withdrawn.
    pub contributes: bool,
}
pub(super) fn source_name(index: usize, rule: &Rule) -> String {
    if index == rule.word_contexts {
        "prompt".into()
    } else {
        format!("history-{index}")
    }
}
/// Measure each source on stories after the fit boundary, counting only the
/// fit stories. A source is compared with the earlier sources, which is the
/// order deployment blends them in. The span estimate takes no part, so this
/// does not say what a source is worth inside the joint prediction.
pub(super) fn measure_sources(
    corpus: &Corpus,
    rule: &Rule,
    base: &Distribution,
    cancel: Cancel,
) -> Result<Vec<SourceEvidence>> {
    let fit = rule.fit_stories;
    let panel = fit..corpus.len().min(fit + rule.source_check_stories);
    let head = corpus.prefix(fit);
    let words = crate::words::Words::build(&head, rule, false, cancel)?.words;
    let span = Span {
        trie: compact::Trie::from_graph(0, 0),
        base: *base,
        marginal: Counts::default(),
    };
    let every = vec![true; rule.word_contexts + 1];
    let reader = Predictor {
        span: &span,
        words: &words,
        rule,
        mode: Mode::Prompt,
        mask: None,
        sources: &every,
        mixture: &Mixture::supplied(rule),
    };
    let mut out = vec![];
    for candidate in 0..=rule.word_contexts {
        let (mut checks, mut gain) = (0u64, 0.);
        for story in panel.clone() {
            check(cancel)?;
            let bytes = corpus.bytes(story).unwrap_or_default();
            let mut cursor = Cursor::new(&reader, &[], cancel)?;
            for i in 0..=bytes.len() {
                if i > 0 && i.is_multiple_of(4096) {
                    check(cancel)?;
                }
                let (keys, prompt) = cursor.parts();
                let mut without = *base;
                for key in keys.iter().take(candidate) {
                    words.apply(key, &mut without, rule);
                }
                let mut with = without;
                let seen = if candidate == rule.word_contexts {
                    prompt.blend(&mut with, rule.smoothing);
                    prompt.n > 0
                } else {
                    keys.get(candidate)
                        .is_some_and(|key| words.apply(key, &mut with, rule))
                };
                if seen {
                    let y = bytes.get(i).map_or(EOS, |&b| b as usize);
                    project(&bytes[..i], &mut without, rule.floor);
                    project(&bytes[..i], &mut with, rule.floor);
                    gain += libm::log2(with[y] / without[y]);
                    checks += 1;
                }
                if let Some(&b) = bytes.get(i) {
                    cursor.push(b);
                }
            }
        }
        out.push(SourceEvidence {
            name: source_name(candidate, rule),
            preceding_words: (candidate < rule.word_contexts).then_some(candidate),
            stories: panel.len() as u32,
            checks,
            gain,
            contributes: true,
        });
    }
    Ok(out)
}
const PROPOSERS: [(Mode, Source); 6] = [
    (Mode::Words, Source::Words),
    (Mode::Prompt, Source::Prompt),
    (Mode::Frequency, Source::Frequency),
    (Mode::Utility, Source::Utility),
    (Mode::Longest, Source::Longest),
    (Mode::Joint, Source::Joint),
];
const PROPOSAL_BYTES: usize = 128;
const SPELLING_BRANCHES: usize = 5;
fn argmax(d: &Distribution) -> usize {
    (0..=EOS)
        .reduce(|a, b| if d[b] > d[a] { b } else { a })
        .unwrap()
}
fn alternatives(p: &Predictor<'_>, prefix: &[u8], cancel: Cancel) -> Result<Vec<String>> {
    let mut text = prefix.to_vec();
    for _ in 0..PROPOSAL_BYTES {
        check(cancel)?;
        let d = p.predict(&text);
        let id = argmax(&d);
        if id == EOS {
            return Ok(vec![]);
        }
        if !(id as u8).is_ascii_whitespace() {
            if text.len() == prefix.len() {
                return Ok(vec![]);
            }
            let mut ids: Vec<_> = (0..256)
                .filter(|&i| d[i] > 0. && !(i as u8).is_ascii_whitespace())
                .collect();
            ids.sort_by(|&i, &j| d[j].total_cmp(&d[i]));
            let start = text.len();
            let mut words = vec![];
            for b in ids.into_iter().take(SPELLING_BRANCHES) {
                text.truncate(start);
                text.push(b as u8);
                while text.len() - prefix.len() < PROPOSAL_BYTES {
                    check(cancel)?;
                    let i = argmax(&p.predict(&text));
                    if i == EOS || (i as u8).is_ascii_whitespace() {
                        // Stop and whitespace are legal only at a scalar boundary.
                        if let Ok(word) = std::str::from_utf8(&text[start..]) {
                            words.push(word.to_owned());
                        }
                        break;
                    }
                    text.push(i as u8);
                }
            }
            return Ok(words);
        }
        text.push(id as u8);
    }
    Ok(vec![])
}
pub(super) fn boundary(d: &Distribution) -> f64 {
    d[EOS] + d[9] + d[10] + d[12] + d[13] + d[32]
}
pub(super) fn word_mass(d: &Distribution) -> f64 {
    d.iter()
        .take(256)
        .enumerate()
        .filter(|(i, _)| !(*i as u8).is_ascii_whitespace())
        .map(|(_, p)| p)
        .sum()
}
// Conditional on a word beginning after exactly one space. Sum all word endings.
fn spelling(
    m: &Predictor<'_>,
    prefix: &mut Vec<u8>,
    w: &str,
    first: &Distribution,
    cancel: Cancel,
) -> Result<f64> {
    let start = prefix.len();
    let mut p = first[w.as_bytes()[0] as usize] / word_mass(first);
    prefix.push(w.as_bytes()[0]);
    for b in w.bytes().skip(1) {
        check(cancel)?;
        p *= m.predict(prefix)[b as usize];
        prefix.push(b);
    }
    check(cancel)?;
    p *= boundary(&m.predict(prefix));
    prefix.truncate(start);
    Ok(p)
}
fn candidate(m: &Predictor<'_>, prefix: &[u8], cancel: Cancel) -> Result<Option<String>> {
    let mut p = prefix.to_vec();
    let mut start = None;
    for _ in 0..PROPOSAL_BYTES {
        check(cancel)?;
        let b = argmax(&m.predict(&p));
        if b == EOS || (b as u8).is_ascii_whitespace() {
            if let Some(i) = start {
                return Ok(String::from_utf8(p[i..].to_vec()).ok());
            }
            if b == EOS {
                return Ok(None);
            }
        } else if p.len() == prefix.len() {
            return Ok(None);
        } else {
            start.get_or_insert(p.len());
        }
        p.push(b as u8);
    }
    Ok(None)
}
fn validate_prefix(prefix: &[u8]) -> Result<()> {
    if prefix.len() > MAX_PREFIX_BYTES {
        return Err(Error::Budget("prefix byte budget"));
    }
    if std::str::from_utf8(prefix).is_err_and(|e| e.error_len().is_some()) {
        return Err(Error::Request("invalid UTF-8 prefix"));
    }
    Ok(())
}
impl Model {
    fn predictor(&self, mode: Mode) -> Predictor<'_> {
        Predictor {
            span: &self.span,
            words: &self.words,
            rule: &self.rule,
            mode,
            mask: None,
            sources: &self.active_sources,
            mixture: &self.mixture,
        }
    }
    /// Byte events 0..255 plus EOS. An unfinished scalar permits only legal continuations.
    pub fn predict(&self, prefix: &[u8]) -> Result<Distribution> {
        validate_prefix(prefix)?;
        Ok(self.predictor(Mode::Joint).predict(prefix))
    }
    pub fn score(&self, text: &str) -> Result<Score> {
        self.score_with(text, &|| false)
    }
    /// Score every byte and exactly one stop. The empty story has no byte denominator.
    pub fn score_with(&self, text: &str, cancel: Cancel) -> Result<Score> {
        self.score_arm(text, Mode::Joint, None, cancel)
    }
    fn score_arm(
        &self,
        text: &str,
        mode: Mode,
        mask: Option<&[bool]>,
        cancel: Cancel,
    ) -> Result<Score> {
        let p = text.as_bytes();
        validate_prefix(p)?;
        let mut m = self.predictor(mode);
        m.mask = mask;
        let mut cursor = Cursor::new(&m, &[], cancel)?;
        let mut bits = 0.;
        for &b in p {
            check(cancel)?;
            bits -= libm::log2(cursor.predict()[b as usize]);
            cursor.push(b);
        }
        check(cancel)?;
        let stop_bits = -libm::log2(cursor.predict()[EOS]);
        bits += stop_bits;
        Ok(Score {
            bytes: p.len(),
            bits,
            stop_bits,
            bits_per_byte: if p.is_empty() {
                None
            } else {
                Some(bits / p.len() as f64)
            },
        })
    }
    /// Conditional word masses after one supplied space and a word start.
    /// Duplicated routes share one outcome. The shortlist is never renormalised.
    pub fn proposals(&self, prompt: &str) -> Result<Vec<Proposal>> {
        self.proposals_with(prompt, &|| false)
    }
    pub fn proposals_with(&self, prompt: &str, cancel: Cancel) -> Result<Vec<Proposal>> {
        let p = prompt.as_bytes();
        validate_prefix(p)?;
        // Reserve space for the delimiter, spelling and final boundary read.
        if p.len() > MAX_PREFIX_BYTES - PROPOSAL_BYTES {
            return Err(Error::Budget("proposal prefix byte budget"));
        }
        let mut forms: BTreeMap<String, Vec<Source>> = BTreeMap::new();
        for (mode, source) in PROPOSERS {
            check(cancel)?;
            if let Some(form) = candidate(&self.predictor(mode), p, cancel)? {
                forms.entry(form).or_default().push(source);
            }
        }
        let joint = self.predictor(Mode::Joint);
        for form in alternatives(&joint, p, cancel)? {
            forms.entry(form).or_default().push(Source::Spelling);
        }
        let mut prefix = p.to_vec();
        prefix.push(b' ');
        let first = joint.predict(&prefix);
        let prompt_identity = graph::digest(p);
        let mut out = Vec::new();
        for (form, sources) in forms {
            check(cancel)?;
            let prompt_ranges = byte_ranges(p)
                .filter(|&(i, j)| &p[i..j] == form.as_bytes())
                .collect();
            let probability = spelling(&joint, &mut prefix, &form, &first, cancel)?;
            out.push(Proposal {
                identity: graph::digest(form.as_bytes()),
                pin: self.pin.clone(),
                prompt_identity: prompt_identity.clone(),
                form,
                probability,
                sources,
                prompt_ranges,
            });
        }
        Ok(out)
    }
    pub fn generate(
        &self,
        prompt: &str,
        max_bytes: usize,
        seed: Option<u64>,
    ) -> Result<Generation> {
        self.generate_with(prompt, max_bytes, seed, &|| false)
    }
    /// Return only new text. A truncated scalar is not emitted and is never counted as a stop.
    pub fn generate_with(
        &self,
        prompt: &str,
        max_bytes: usize,
        mut seed: Option<u64>,
        cancel: Cancel,
    ) -> Result<Generation> {
        if max_bytes > MAX_GENERATED_BYTES || prompt.len() > MAX_PREFIX_BYTES - max_bytes {
            return Err(Error::Budget("generation byte budget"));
        }
        check(cancel)?;
        let m = self.predictor(Mode::Joint);
        let mut cursor = Cursor::new(&m, prompt.as_bytes(), cancel)?;
        let mut stop = Stop::ByteLimit;
        for _ in 0..max_bytes {
            check(cancel)?;
            let dist = cursor.predict();
            let b = if let Some(s) = seed.as_mut() {
                *s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let mut draw = (*s >> 11) as f64 / (1u64 << 53) as f64;
                dist.iter()
                    .position(|&q| {
                        draw -= q;
                        draw < 0.
                    })
                    .or_else(|| dist.iter().rposition(|&q| q > 0.))
                    .unwrap_or(EOS)
            } else {
                argmax(&dist)
            };
            if b == EOS {
                stop = Stop::EndStory;
                break;
            }
            cursor.push(b as u8);
        }
        let tail = &cursor.text[prompt.len()..];
        let text = match std::str::from_utf8(tail) {
            Ok(t) => t,
            // Only a byte limit can leave a scalar unfinished.
            Err(e) => std::str::from_utf8(&tail[..e.valid_up_to()]).map_err(storage)?,
        };
        Ok(Generation {
            text: text.to_owned(),
            stop,
        })
    }
}

/// Read-only scoring contrasts. Each row is a complete story including stop.
#[derive(Debug, Serialize)]
pub struct ControlScores {
    pub uniform: Score,
    pub marginal: Score,
    pub fourgram: Score,
    pub disabled: Score,
    pub prompt: Score,
    pub all: Score,
    pub shuffled: Score,
    pub charged: Score,
    pub charged_keys: usize,
    pub full: Score,
}

impl Model {
    /// One seeded permutation per panel. No scoring intervention changes authority.
    pub fn score_controls(
        &self,
        texts: &[String],
        seed: u64,
        cancel: Cancel,
    ) -> Result<Vec<ControlScores>> {
        if !self.disabled.is_empty() {
            return Err(Error::Request(
                "controls need a revision with no withdrawal",
            ));
        }
        if texts.is_empty() || texts.len() > MAX_STORIES {
            return Err(Error::Budget("control panel story count"));
        }
        let flags = self.span.trie.shuffled(seed, cancel)?;
        let charged = self.span.trie.charged(&self.rule, cancel)?;
        let charged_keys = charged.iter().filter(|&&active| active).count();
        texts
            .iter()
            .map(|text| {
                let score = |mode| self.score_arm(text, mode, None, cancel);
                Ok(ControlScores {
                    uniform: score(Mode::Uniform)?,
                    marginal: score(Mode::Marginal)?,
                    fourgram: score(Mode::Fourgram)?,
                    disabled: score(Mode::Disabled)?,
                    prompt: score(Mode::Prompt)?,
                    all: score(Mode::All)?,
                    shuffled: self.score_arm(text, Mode::Joint, Some(&flags), cancel)?,
                    charged: self.score_arm(text, Mode::Joint, Some(&charged), cancel)?,
                    charged_keys,
                    full: self.score_with(text, cancel)?,
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_support_tracks_utf8_and_stop() {
        for (prefix, count) in [
            (&[][..], 180),
            (b"A", 180),
            ("茶".as_bytes(), 180),
            (&[0xc2], 64),
            (&[0xe0], 32),
            (&[0xed], 32),
            (&[0xf0], 48),
            (&[0xf4], 16),
            (&[0xf4, 0x80], 64),
        ] {
            let mut row = [1. / 257.; 257];
            project(prefix, &mut row, 1e-8);
            assert_eq!(row[EOS] > 0., count == 180);
            let support: Vec<_> = row.iter().filter(|&&p| p > 0.).collect();
            assert_eq!(support.len(), count);
            assert!(support.iter().all(|p| *p == support[0]));
        }
    }

    // The cursor and the stateless predictor are declared equivalent paths.
    #[test]
    fn cursor_equals_stateless_prediction_in_every_mode() -> Result<()> {
        let dir = tempfile::tempdir().map_err(storage)?;
        let path = dir.path().join("db");
        let docs: Vec<String> = include_str!("../fixtures/teaching.txt")
            .lines()
            .map(str::to_owned)
            .chain(["a  b\tb a\r\nb a  b".to_owned(), " \n\n a a".to_owned()])
            .collect();
        let model = Model::open(&path, &Model::build(&path, &docs)?)?;
        let mut texts = docs.clone();
        texts.extend(
            [
                "",
                " ",
                "\n",
                "  a  a \n a a\ta\x0ca  a",
                "the the the\nthe the  the 🫖 the 🫖 t",
                "a b c d e a b c d e a b c d x a b c d",
                "x\r\n\r\nx x\r\nx",
            ]
            .map(str::to_owned),
        );
        for mode in [
            Mode::Uniform,
            Mode::Marginal,
            Mode::Fourgram,
            Mode::Words,
            Mode::Prompt,
            Mode::Frequency,
            Mode::Utility,
            Mode::Longest,
            Mode::Joint,
            Mode::Disabled,
            Mode::All,
        ] {
            let m = model.predictor(mode);
            for text in &texts {
                let mut cursor = Cursor::new(&m, &[], &|| false)?;
                for i in 0..=text.len() {
                    let p = &text.as_bytes()[..i];
                    assert_eq!(
                        cursor.predict().map(f64::to_bits),
                        m.predict(p).map(f64::to_bits),
                        "{text:?} at {i}"
                    );
                    let resumed = Cursor::new(&m, p, &|| false)?;
                    assert_eq!(resumed.keys, cursor.keys);
                    if let Some(&b) = text.as_bytes().get(i) {
                        cursor.push(b);
                    }
                }
            }
        }
        Ok(())
    }
}
