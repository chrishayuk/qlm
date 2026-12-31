use super::*;
pub const EOS: usize = 256;
pub(super) const MAX: usize = 16;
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
    pub(super) fn blend(&self, d: &mut Distribution) {
        if self.n == 0 {
            return;
        }
        let den = (self.n + self.cells.len() as u32 * 2) as f64;
        let base = 1. - self.n as f64 / den;
        for p in d.iter_mut() {
            *p *= base
        }
        for &(i, n) in &self.cells {
            d[i] += n as f64 / den
        }
    }
    pub(super) fn one(&self, p: f64, y: usize) -> f64 {
        let den = (self.n + self.cells.len() as u32 * 2) as f64;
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
fn project(p: &[u8], d: &mut Distribution) {
    let ok = legal(p);
    let mut z = 0.;
    for (i, x) in d.iter_mut().enumerate() {
        // A fixed positive floor gives every valid continuation and stop support.
        *x = if ok(i) { *x + 1e-8 } else { 0. };
        z += *x;
    }
    for x in d {
        *x /= z;
    }
}

// Return the partial word, then its suffixes with up to three preceding
// whole-word addresses. No delimiter beyond the current prefix is visible.
fn word_keys(p: &[u8]) -> impl Iterator<Item = &[u8]> {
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
    .take(4)
}
// Only earlier observations can contribute. A repeated spelling can have
// multiple witnesses. A single longest matching key is used for local votes.
fn local(p: &[u8], d: &mut Distribution) {
    let mut selected = Counts::default();
    for key in word_keys(p) {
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
    selected.blend(d)
}

struct Predictor<'a> {
    span: &'a Span,
    words: &'a compact::Starts,
    mode: &'a str,
    mask: Option<&'a [bool]>,
}
impl Predictor<'_> {
    fn predict(&self, p: &[u8]) -> Distribution {
        let mut d = self.span.base;
        match self.mode {
            "uniform" => d.fill(1. / 257.),
            "marginal" => (),
            "fourgram" => {
                self.span
                    .trie
                    .apply(&p[p.len().saturating_sub(3)..], &mut d, "frequency", None)
            }
            "words" | "prompt" | "joint" | "disabled" | "all" => {
                for key in word_keys(p) {
                    self.words.apply(key, &mut d);
                }
                if self.mode != "words" {
                    local(p, &mut d)
                }
                if matches!(self.mode, "joint" | "disabled" | "all") {
                    let mut s = self.span.base;
                    if self.mode == "all" {
                        self.span.trie.apply(p, &mut s, "frequency", None);
                    } else if self.mode == "joint" {
                        self.span.trie.apply(p, &mut s, "utility", self.mask);
                    }
                    for (x, q) in d.iter_mut().zip(s) {
                        *x = (*x + q) * 0.5
                    }
                }
            }
            _ => self.span.trie.apply(p, &mut d, self.mode, None),
        }
        project(p, &mut d);
        d
    }
}
const MODES: [&str; 6] = [
    "words",
    "prompt",
    "frequency",
    "utility",
    "longest",
    "joint",
];
fn argmax(d: &Distribution) -> usize {
    (0..=EOS)
        .reduce(|a, b| if d[b] > d[a] { b } else { a })
        .unwrap()
}
fn alternatives(p: &Predictor<'_>, prefix: &[u8], cancel: Cancel) -> Result<Vec<String>> {
    let mut text = prefix.to_vec();
    for _ in 0..128 {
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
            for b in ids.into_iter().take(5) {
                text.truncate(start);
                text.push(b as u8);
                while text.len() - prefix.len() < 128 {
                    check(cancel)?;
                    let i = argmax(&p.predict(&text));
                    if i == EOS || (i as u8).is_ascii_whitespace() {
                        words.push(std::str::from_utf8(&text[start..]).unwrap().to_owned());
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
    for _ in 0..128 {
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
        return Err("prefix byte budget".into());
    }
    if std::str::from_utf8(prefix).is_err_and(|e| e.error_len().is_some()) {
        return Err("invalid UTF-8 prefix".into());
    }
    Ok(())
}
impl Model {
    fn predictor(&self, mode: &'static str) -> Predictor<'_> {
        Predictor {
            span: &self.span,
            words: &self.words,
            mode,
            mask: None,
        }
    }
    /// Byte events 0..255 plus EOS. An unfinished scalar permits only legal continuations.
    pub fn predict(&self, prefix: &[u8]) -> Result<Distribution> {
        validate_prefix(prefix)?;
        Ok(self.predictor("joint").predict(prefix))
    }
    pub fn score(&self, text: &str) -> Result<Score> {
        self.score_with(text, &|| false)
    }
    /// Score every byte and exactly one stop. The empty story has no byte denominator.
    pub fn score_with(&self, text: &str, cancel: Cancel) -> Result<Score> {
        self.score_arm(text, "joint", None, cancel)
    }
    fn score_arm(
        &self,
        text: &str,
        mode: &'static str,
        mask: Option<&[bool]>,
        cancel: Cancel,
    ) -> Result<Score> {
        let p = text.as_bytes();
        validate_prefix(p)?;
        let mut m = self.predictor(mode);
        m.mask = mask;
        let mut bits = 0.;
        for (i, &b) in p.iter().enumerate() {
            check(cancel)?;
            bits -= libm::log2(m.predict(&p[..i])[b as usize]);
        }
        check(cancel)?;
        let stop_bits = -libm::log2(m.predict(p)[EOS]);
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
        if p.len() > MAX_PREFIX_BYTES - 128 {
            return Err("proposal prefix byte budget".into());
        }
        let mut forms: BTreeMap<String, Vec<Source>> = BTreeMap::new();
        for (mode, source) in MODES.into_iter().zip([
            Source::Words,
            Source::Prompt,
            Source::Frequency,
            Source::Utility,
            Source::Longest,
            Source::Joint,
        ]) {
            check(cancel)?;
            if let Some(form) = candidate(&self.predictor(mode), p, cancel)? {
                forms.entry(form).or_default().push(source);
            }
        }
        let joint = self.predictor("joint");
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
            return Err("generation byte budget".into());
        }
        check(cancel)?;
        let mut p = prompt.as_bytes().to_vec();
        let m = self.predictor("joint");
        let mut stop = Stop::ByteLimit;
        for _ in 0..max_bytes {
            check(cancel)?;
            let dist = m.predict(&p);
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
                    .ok_or("empty distribution")?
            } else {
                argmax(&dist)
            };
            if b == EOS {
                stop = Stop::EndStory;
                break;
            }
            p.push(b as u8);
        }
        let tail = &p[prompt.len()..];
        let text = match std::str::from_utf8(tail) {
            Ok(t) => t.to_owned(),
            Err(e) if e.error_len().is_none() && stop == Stop::ByteLimit => {
                std::str::from_utf8(&tail[..e.valid_up_to()])
                    .map_err(err)?
                    .to_owned()
            }
            Err(e) => return Err(err(e)),
        };
        Ok(Generation { text, stop })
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
        if self.withdrawn().is_some() || texts.is_empty() || texts.len() > MAX_STORIES {
            return Err("expected intact revision and bounded nonempty panel".into());
        }
        let flags = self.span.trie.shuffled(seed, cancel)?;
        let charged = self.span.trie.charged(cancel)?;
        let charged_keys = charged.iter().filter(|&&active| active).count();
        texts
            .iter()
            .map(|text| {
                let score = |mode| self.score_arm(text, mode, None, cancel);
                Ok(ControlScores {
                    uniform: score("uniform")?,
                    marginal: score("marginal")?,
                    fourgram: score("fourgram")?,
                    disabled: score("disabled")?,
                    prompt: score("prompt")?,
                    all: score("all")?,
                    shuffled: self.score_arm(text, "joint", Some(&flags), cancel)?,
                    charged: self.score_arm(text, "joint", Some(&charged), cancel)?,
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
            project(prefix, &mut row);
            assert_eq!(row[EOS] > 0., count == 180);
            let support: Vec<_> = row.iter().filter(|&&p| p > 0.).collect();
            assert_eq!(support.len(), count);
            assert!(support.iter().all(|p| *p == support[0]));
        }
    }
}
