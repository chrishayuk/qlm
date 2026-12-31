//! Independent, bounded remeasurement of one qualification from ordered graph facts.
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
    /// Recompute one suffix's incremental gain over its shorter suffixes. The
    /// qualification population is exhaustive or the request fails visibly.
    /// Execution authority has no effect on this historical measurement.
    pub fn audit(&self, key: &[u8], limit: usize) -> Result<Audit> {
        self.audit_with(key, limit, &|| false)
    }
    pub fn audit_with(&self, key: &[u8], limit: usize, cancel: Cancel) -> Result<Audit> {
        check(cancel)?;
        let evidence = self.evidence(key).ok_or("unknown span")?;
        if limit > 65536 || evidence.checks as usize > limit {
            return Err("audit witness budget".into());
        }
        let split = self.docs.len() * 4 / 5;
        let mut uni = Counts::default();
        let mut counts: Vec<_> = (0..key.len()).map(|_| Counts::default()).collect();
        for doc in &self.docs[..split] {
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
        let Some((last, prior_counts)) = counts.split_last() else {
            return Err("missing suffix".into());
        };
        if last.n != evidence.train {
            return Err("discovery support mismatch".into());
        }
        let mut base = [1. / 257.; 257];
        uni.blend(&mut base);
        let mut witnesses = Vec::new();
        let mut control = Vec::new();
        let mut proposal = Vec::new();
        for story in split..self.docs.len() {
            check(cancel)?;
            let doc = self.docs[story].as_bytes();
            for (start, slice) in doc.windows(key.len()).enumerate() {
                if slice != key {
                    continue;
                }
                let end = start + key.len();
                let next = doc.get(end).map_or(EOS, |&b| usize::from(b));
                let prior = prior_counts.iter().fold(base[next], |p, c| c.one(p, next));
                let candidate = last.one(prior, next);
                let id = format!("{}:{story}:{start}:{end}", self.pin);
                // Centre each pair at its own control to preserve the exact
                // log ratio arithmetic of the original compact ledger.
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
            Some(knotrail_learn::qualify_scores(&control, &proposal).map_err(err)?)
        };
        if witnesses.len() != evidence.checks as usize
            || matched.as_ref().map_or(0., |m| m.net).to_bits() != evidence.gain.to_bits()
        {
            return Err("qualification audit mismatch".into());
        }
        Ok(Audit {
            evidence,
            witnesses,
            matched,
        })
    }
}
