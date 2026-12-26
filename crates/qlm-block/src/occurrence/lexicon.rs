//! Materialize the finite part of the spelling prior visible in one observed
//! prefix. Never inspect continuations, append to the checkpoint or share a
//! name table across documents. Training IDs stay fixed.
use super::{Form, ReadError, ARM, RESIDUAL};
use crate::{
    embed::Embeddings,
    sections::{CompositionStage, Sections},
    Composition, Model, TextLayer,
};

// WRRU-004-D prior gives half the mass to counts and splits the
// balance equally between END and a byte code. From 120 bytes
// the per-form mass underflows binary64 and binding must refuse.
pub(crate) const EMPIRICAL: f64 = 0.5;
pub(crate) const SPELLING: f64 = 0.25;
pub(crate) const END_MASS: f64 = 0.25;
const BYTE_BITS: i32 = 9;
const ZERO_AT_BYTES: usize = 120;
pub(crate) fn spelling_mass(word: &str) -> f64 {
    // powi can form the overflowing positive power before taking its
    // reciprocal. exp2 computes the negative exponent directly.
    let bits = BYTE_BITS * word.len().min(ZERO_AT_BYTES) as i32;
    SPELLING * f64::from(-bits).exp2()
}
/// A per-document vocabulary binding. The model still executes through the
/// ordinary composition and session. Record the vocabulary with its rows.
pub struct Binding {
    pub model: Model,
    pub composition: Composition,
    pub text: TextLayer,
    pub read: Form,
}

/// The vocabulary of a form that binds each prompt's surfaces, under text policy `text`.
pub(super) fn check_vocab(text: &str, vocab: &[String]) -> Result<(), ReadError> {
    qlm_format::text::check_unique_vocabulary(vocab)
        .map_err(|_| ReadError::Invalid("duplicate vocabulary word"))?;
    if text == crate::spell::SENTENCES_1 {
        if vocab.iter().any(String::is_empty) {
            return Err("invalid vocabulary".into());
        }
        return Ok(());
    }
    let Some((last, known)) = vocab.split_last() else {
        return Err("empty occurrence vocabulary".into());
    };
    if last != RESIDUAL || known.iter().any(String::is_empty) {
        return Err("invalid occurrence vocabulary".into());
    }
    Ok(())
}

impl Form {
    fn widened(&self, width: usize) -> Self {
        let mut form = self.clone();
        match &mut form {
            Form::Rules(r) => r.width = width,
            Form::Reuse(r) => r.width = width,
            Form::Program(r) => r.width = width,
        }
        form
    }

    /// Codec 1 partitions the finite residual class by spelling. It has no
    /// vocabulary-specific features beyond the frozen bias row. Nothing to bind for a form that leaves a new surface
    /// unresolved.
    pub fn bind_prefix(
        &self,
        m: &Model,
        text: &TextLayer,
        prompt: &str,
    ) -> Result<Option<Binding>, ReadError> {
        if !self.binds() {
            return Ok(None);
        }
        self.check(text.n_ids())?;
        if text.name() != self.text() {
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
        if words.len() > self.max_tokens() {
            return Err(ReadError::TokenLimit);
        }
        let novel: std::collections::BTreeSet<_> =
            words.into_iter().filter(|w| text.id(w).is_none()).collect();
        let base = self.width();
        let known = base - 2;
        let r = &m.readout;
        if m.v + 1 != base
            || m.arm.name() != ARM
            || m.values.is_some()
            || r.din != 1
            || r.v1 != base
            || r.w.len() != 2 * base
            || r.w[..base].iter().any(|&x| x != 0.)
            || m.address.q1 != 1
            || m.address.eq1.iter().any(|&x| x != 0.)
            || !matches!(&m.embed,Embeddings::Dense{d:1,data} if data.iter().all(|&x|x==0.))
        {
            return Err("unsupported occurrence vocabulary expansion".into());
        }
        let bias = &r.w[base..];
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
        let width = base + novel.len();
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
        let mut sections = Sections {
            occurrences: Some(self.widened(width)),
            composition: vec![CompositionStage::Occurrences],
            capabilities: match self {
                Form::Program(p) => p.library().cloned(),
                Form::Rules(_) | Form::Reuse(_) => None,
            },
            ..Default::default()
        };
        (sections.attach_rows(&vocab)).map_err(|e| ReadError::Composition(e.to_string()))?;
        let read = (sections.occurrences.clone()).ok_or("no occurrence policy")?;
        let composition = Composition::from_sections(sections, &vocab)?.of_checkpoint(&m.id);
        Ok(Some(Binding {
            model,
            composition,
            text: TextLayer::closed_named(vocab, self.text())?,
            read,
        }))
    }
}
#[test]
fn representable_spelling_mass_survives_subnormal_range() {
    for n in 0..=113 {
        assert_eq!(
            spelling_mass(&"a".repeat(n)),
            SPELLING * 2f64.powi(-9 * n as i32)
        );
    }
    for n in 114..=119 {
        assert_eq!(
            spelling_mass(&"a".repeat(n)).to_bits(),
            1u64 << (1072 - 9 * n)
        );
    }
    assert_eq!(spelling_mass(&"π".repeat(60)), 0.);
}
