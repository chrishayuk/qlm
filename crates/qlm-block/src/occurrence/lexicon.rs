//! Materialize the finite part of the spelling prior visible in one observed
//! prefix. Never inspect continuations, append to the checkpoint or share a
//! name table across documents. Training IDs stay fixed.
use super::{tokens, Read};
use crate::{
    embed::Embeddings,
    sections::{CompositionStage, Sections},
    Composition, Model, TextLayer,
};

pub(crate) fn spelling_mass(word: &str) -> f64 {
    0.25 * 2f64.powi(-9 * word.len().min(120) as i32)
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
    /// Codec 1 partitions the finite residual class by spelling. It has no
    /// vocabulary-specific features beyond the frozen bias row.
    pub fn bind_prefix(
        &self,
        m: &Model,
        text: &TextLayer,
        prompt: &str,
    ) -> Result<Option<Binding>, String> {
        self.check(text.n_ids())?;
        let words = tokens(prompt);
        if words.len() > self.max_tokens {
            return Err("occurrence token budget".into());
        }
        let novel: std::collections::BTreeSet<_> =
            words.into_iter().filter(|w| text.id(w).is_none()).collect();
        if novel.is_empty() {
            return Ok(None);
        }
        let known = self.width - 2;
        let r = &m.readout;
        if text.vocab().last().map(String::as_str) != Some("<other>")
            || m.v + 1 != self.width
            || m.arm.name() != "F0"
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
        let mut rest = 0.25;
        for w in &vocab {
            rest -= spelling_mass(w)
        }
        if rest.ln().to_bits() != bias[known].to_bits() {
            return Err("inconsistent residual mass".into());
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
        vocab.push("<other>".into());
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
            text: TextLayer::closed(vocab)?,
            read,
        }))
    }
}
