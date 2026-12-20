//! Materialize the finite part of the spelling prior visible in one observed
//! prefix. Never inspect continuations, append to the checkpoint or share a
//! name table across documents. Training IDs stay fixed.
use super::{Read, ReadError, ARM, RESIDUAL};
use crate::{
    embed::Embeddings,
    sections::{CompositionStage, Sections},
    Composition, Model, TextLayer,
};

// WRRU-004-D prior gives half the mass to counts and splits the
// balance equally between END and a byte code. Beyond 120 bytes
// the per-form mass underflows binary64 and binding must refuse.
pub(crate) const EMPIRICAL: f64 = 0.5;
pub(crate) const SPELLING: f64 = 0.25;
pub(crate) const END_MASS: f64 = 0.25;
const BYTE_BITS: i32 = 9;
const ZERO_AT_BYTES: usize = 120;
pub(crate) fn spelling_mass(word: &str) -> f64 {
    SPELLING * 2f64.powi(-BYTE_BITS * word.len().min(ZERO_AT_BYTES) as i32)
}
/// A per-document vocabulary binding. The model still executes through the
/// ordinary composition and session. Record the vocabulary with its rows.
pub struct Binding {
    pub model: Model,
    pub composition: Composition,
    pub text: TextLayer,
    pub read: Read,
}

impl Read {
    pub(crate) fn check_vocab(&self, vocab: &[String]) -> Result<(), ReadError> {
        self.check(vocab.len() + 1)?;
        if self.text == crate::spell::SENTENCES_1 {
            if vocab.iter().any(String::is_empty)
                || vocab
                    .iter()
                    .collect::<std::collections::BTreeSet<_>>()
                    .len()
                    != vocab.len()
            {
                return Err("invalid vocabulary".into());
            }
            return Ok(());
        }
        let Some((last, known)) = vocab.split_last() else {
            return Err("empty occurrence vocabulary".into());
        };
        if last != RESIDUAL
            || known.iter().any(|s| s.is_empty() || s == RESIDUAL)
            || known
                .iter()
                .collect::<std::collections::BTreeSet<_>>()
                .len()
                != known.len()
        {
            return Err("invalid occurrence vocabulary".into());
        }
        Ok(())
    }

    /// Codec 1 partitions the finite residual class by spelling. It has no
    /// vocabulary-specific features beyond the frozen bias row.
    pub fn bind_prefix(
        &self,
        m: &Model,
        text: &TextLayer,
        prompt: &str,
    ) -> Result<Option<Binding>, ReadError> {
        self.check(text.n_ids())?;
        if text.name() != self.text {
            return Err("wrong text policy".into());
        }
        if text.name() == crate::spell::SENTENCES_1 {
            if text
                .tokens(prompt)
                .iter()
                .any(|word| text.id(word).is_none())
            {
                return Err(ReadError::UnboundSurface);
            }
            return Ok(None);
        }
        if text.vocab().last().map(String::as_str) != Some(RESIDUAL) {
            return Err("wrong text policy".into());
        }
        let words = text.tokens(prompt);
        if words.len() > self.max_tokens {
            return Err(ReadError::TokenLimit);
        }
        let novel: std::collections::BTreeSet<_> =
            words.into_iter().filter(|w| text.id(w).is_none()).collect();
        let known = self.width - 2;
        let r = &m.readout;
        if m.v + 1 != self.width
            || m.arm.name() != ARM
            || m.values.is_some()
            || r.din != 1
            || r.v1 != self.width
            || r.w.len() != 2 * self.width
            || r.w[..self.width].iter().any(|&x| x != 0.)
            || m.address.q1 != 1
            || m.address.eq1.iter().any(|&x| x != 0.)
            || !matches!(&m.embed,Embeddings::Dense{d:1,data} if data.iter().all(|&x|x==0.))
        {
            return Err("unsupported occurrence vocabulary expansion".into());
        }
        let bias = &r.w[self.width..];
        let mut vocab = text.vocab()[..known].to_vec();
        let mut rest = SPELLING;
        for w in &vocab {
            rest -= spelling_mass(w)
        }
        if rest.ln().to_bits() != bias[known].to_bits() {
            return Err("inconsistent residual mass".into());
        }
        if novel.is_empty() {
            return Ok(None);
        }
        let width = self.width + novel.len();
        let mut w = vec![0.; width];
        w.extend_from_slice(&bias[..known]);
        for word in novel {
            let mass = spelling_mass(&word);
            rest -= mass;
            if mass <= 0. || rest <= 0. {
                return Err("unrepresentable spelling mass".into());
            }
            w.push(mass.ln());
            vocab.push(word);
        }
        w.extend([rest.ln(), bias[known + 1]]);
        vocab.push(RESIDUAL.into());
        let mut expanded = m.clone();
        expanded.v = width - 1;
        expanded.embed = Embeddings::dense(1, vec![0.; width + 1]);
        expanded.address.eq1.resize(width + 1, 0.);
        expanded.readout.w = w;
        expanded.readout.v1 = width;
        let model = expanded.derived_from(m);
        let read = Read {
            width,
            ..self.clone()
        };
        let sections = Sections {
            occurrences: Some(read.clone()),
            composition: vec![CompositionStage::Occurrences],
            ..Default::default()
        };
        let composition = Composition::from_sections(sections, &vocab)?.of_checkpoint(&m.id);
        Ok(Some(Binding {
            model,
            composition,
            text: TextLayer::closed_named(vocab, &self.text)?,
            read,
        }))
    }
}
