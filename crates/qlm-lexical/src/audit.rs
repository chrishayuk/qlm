//! Independent, bounded remeasurement of one screening result from ordered graph facts.
//! The training hot path avoids allocating per-observation strings for every key.
use super::*;

#[derive(Debug, Serialize)]
pub struct Witness {
    pub occurrence: Occurrence,
    pub next: usize,
    pub prior: f64,
    pub candidate: f64,
}
#[derive(Debug, Serialize)]
pub struct Audit {
    pub evidence: Evidence,
    pub witnesses: Vec<Witness>,
    pub matched: Option<knotrail_learn::Matched<f64>>,
}
impl Model {
    /// Recompute one suffix's incremental gain over the shorter suffixes the
    /// revision states as passing, the chain deployment blends. The check
    /// population is exhaustive or the request fails visibly.
    /// Standing has no effect on this historical measurement.
    pub fn audit(&self, key: &[u8], limit: usize) -> Result<Audit> {
        self.audit_with(key, limit, &|| false)
    }
    pub fn audit_with(&self, key: &[u8], limit: usize, cancel: Cancel) -> Result<Audit> {
        check(cancel)?;
        let evidence = self.evidence(key).ok_or(Error::Request("unknown span"))?;
        if limit > MAX_AUDIT_WITNESSES || evidence.checks as usize > limit {
            return Err(Error::Budget("audit witness budget"));
        }
        let smoothing = self.rule.smoothing;
        let split = self.rule.fit_stories;
        let mut uni = Counts::default();
        let mut counts: Vec<_> = (0..key.len()).map(|_| Counts::default()).collect();
        for doc in self.corpus.stories().take(split) {
            check(cancel)?;
            let bytes = doc.as_bytes();
            for (i, y) in doc.bytes().map(usize::from).chain([EOS]).enumerate() {
                uni.add(y);
                for ((row, k), b) in counts
                    .iter_mut()
                    .zip(key.iter().rev())
                    .zip(bytes[..i].iter().rev())
                {
                    if k != b {
                        break;
                    }
                    row.add(y)
                }
            }
        }
        let Some((last, shorter)) = counts.split_last() else {
            return Err(Error::Request("unknown span"));
        };
        if last.n != evidence.train {
            return Err(rejected("discovery support mismatch"));
        }
        // The comparator is the deployed chain: shorter suffixes that passed.
        let chain: Vec<_> = shorter
            .iter()
            .enumerate()
            .filter(|(i, _)| {
                self.evidence(&key[key.len() - i - 1..])
                    .is_some_and(|e| e.passes_screen)
            })
            .map(|(_, c)| c)
            .collect();
        let mut base = [1. / 257.; 257];
        uni.blend(&mut base, smoothing);
        let mut witnesses = Vec::new();
        let mut control = Vec::new();
        let mut proposal = Vec::new();
        for (story, doc) in self.corpus.stories().enumerate().skip(split) {
            check(cancel)?;
            let doc = doc.as_bytes();
            for (start, slice) in doc.windows(key.len()).enumerate() {
                if slice != key {
                    continue;
                }
                let end = start + key.len();
                let next = doc.get(end).map_or(EOS, |&b| usize::from(b));
                let prior = chain
                    .iter()
                    .fold(base[next], |p, c| c.one(p, next, smoothing));
                let candidate = last.one(prior, next, smoothing);
                let id = format!("{}:{story}:{start}:{end}", self.pin);
                // Centre each pair at its own control to preserve the exact
                // log ratio arithmetic of the predictive screen.
                control.push((id.clone(), Some(0.)));
                proposal.push((id, Some(libm::log2(candidate / prior))));
                witnesses.push(Witness {
                    occurrence: self.occurrence(story, start, end)?,
                    next,
                    prior,
                    candidate,
                });
            }
        }
        check(cancel)?;
        let matched = if control.is_empty() {
            None
        } else {
            Some(knotrail_learn::qualify_scores(&control, &proposal).map_err(storage)?)
        };
        if witnesses.len() != evidence.checks as usize
            || matched.as_ref().map_or(0., |m| m.net).to_bits() != evidence.gain.to_bits()
        {
            return Err(rejected("screen audit mismatch"));
        }
        Ok(Audit {
            evidence,
            witnesses,
            matched,
        })
    }
}
