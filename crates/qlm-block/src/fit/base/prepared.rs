//! The verified text of a request, before any fit.
use super::super::corpus;
use super::request::Split;
use super::{Refusal, Request};
use serde_json::{json, Value};

/// The verified text of a request, encoded over one vocabulary.
pub struct Prepared {
    pub(super) request: Request,
    pub(super) request_sha256: String,
    pub(super) base: corpus::ReadoutCorpus,
    pub(super) exact: corpus::ExactCorpus,
}

pub(super) fn positions(docs: &[Vec<Vec<u32>>]) -> usize {
    docs.iter().flatten().map(|s| s.len() + 1).sum()
}

impl Prepared {
    /// Read the request, then read and check every split, before any fit. All three are disjoint by document.
    pub fn new(request: &[u8], cancel: &dyn Fn() -> bool) -> Result<Self, Refusal> {
        let (request, request_sha256) = Request::read(request)?;
        let [s, r, h] =
            [&request.statistics, &request.readout, &request.heldout].map(Split::source);
        let sentences = request.readout_fit.sentences;
        let base = corpus::readout(&s, &r, request.min_count, None, sentences, cancel)?;
        let held = request.mixture.limits.positions;
        let exact = corpus::exact(&s, &r, &h, request.min_count, held, cancel)?;
        if exact.vocab != base.vocab {
            return Err(Refusal::Vocabulary);
        }
        Ok(Self {
            request,
            request_sha256,
            base,
            exact,
        })
    }

    /// The sizes the budgets must cover.
    pub fn summary(&self) -> Value {
        json!({
            "vocabulary": self.base.vocab.len(),
            "statistics_sentences": self.base.statistics.len(),
            "statistics_unknown": self.statistics_unknown(),
            "readout_positions": positions(&self.base.readout),
            "exact_memory_documents": self.exact.memory.len(),
            "exact_memory_tokens": self.exact.memory.iter().map(Vec::len).sum::<usize>(),
            "mixture_positions": positions(&self.exact.train),
            "mixture_check_positions": positions(&self.exact.check),
        })
    }

    /// How many statistics tokens estimate the unknown row. At zero that row has no evidence of its own.
    fn statistics_unknown(&self) -> usize {
        let unknown = self.base.vocab.iter().position(|w| w == corpus::UNKNOWN);
        let ids = self.base.statistics.iter().flatten();
        ids.filter(|&&t| Some(t as usize) == unknown).count()
    }
}
