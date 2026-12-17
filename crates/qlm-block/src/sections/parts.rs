//! Reading the sections from a checkpoint, and the parts they are written as (config sections, features, arrays).

use super::fields::Out;
use super::*;
use qlm_format::{Checkpoint, Result};
use serde_json::Value;

impl Sections {
    /// The checkpoint's sections over its V + 1 outcomes (vocabulary and END). Refuses a section
    /// without its feature in `config.requires` and a feature without its section.
    pub fn from_checkpoint(ck: &Checkpoint) -> Result<Sections> {
        model::check_features(ck, FEATURES)?;
        model::check_features(ck, TEXT_FEATURES)?;
        let v1 = ck.vocab.len() + 1;
        let get = |n: &str| ck.config(n);
        let capabilities = get(capabilities::NAME)
            .map(capabilities::from_section)
            .transpose()?;
        let execution_contracts = get(execution_contracts::NAME)
            .map(|v| execution_contracts::from_section(v, capabilities.as_ref()))
            .transpose()?;
        let s = Sections {
            exact: get(exact::NAME)
                .map(|v| exact::from_section(ck, v, v1).map(std::sync::Arc::new))
                .transpose()?,
            mixture: get(mixture::NAME)
                .map(|v| mixture::from_section(ck, v, v1))
                .transpose()?,
            slots: get(slots::NAME)
                .map(|v| slots::from_section(ck, v, v1))
                .transpose()?,
            spell: get(spell::NAME)
                .map(|v| spell::from_section(ck, v, v1))
                .transpose()?,
            numeric: get(numeric::NAME)
                .map(|v| numeric::from_section(ck, v, v1, capabilities.as_ref()))
                .transpose()?,
            read_policy: get(policy::NAME)
                .map(|v| policy::from_section(ck, v))
                .transpose()?,
            read_templates: get(read_templates::NAME)
                .map(read_templates::from_section)
                .transpose()?,
            capabilities,
            capability_address: get(capability_address::NAME)
                .map(capability_address::from_section)
                .transpose()?,
            execution_contracts,
            composition: Vec::new(),
            exact_prefix: Vec::new(),
            slot_rules: None,
            steps: get(steps::NAME)
                .map(|v| steps::from_section(ck, v))
                .transpose()?
                .unwrap_or_default(),
            model: ModelSections::from_checkpoint(ck)?,
            segmentation: get(segmentation::NAME)
                .map(segmentation::from_section)
                .transpose()?,
        };
        let mut s = s;
        if let Some(v) = get(COMPOSITION) {
            composition::read(v, v1, &mut s)?;
        }
        s.check()?;
        Ok(s)
    }

    /// Put the sections `new` has in place of this one's; returns the ones that were replaced.
    pub(super) fn take_replaced(&mut self, new: &Sections) -> Sections {
        let mut old = Sections::default();
        macro_rules! swap {
            ($($($f:ident).+),*) => {$(
                if new.$($f).+.is_some() {
                    old.$($f).+ = std::mem::replace(&mut self.$($f).+, new.$($f).+.clone());
                }
            )*};
        }
        swap!(
            exact,
            mixture,
            slots,
            spell,
            numeric,
            read_policy,
            read_templates,
            capabilities,
            capability_address,
            execution_contracts,
            segmentation,
            model.readout,
            model.story_read,
            model.interaction,
            model.story_params,
            model.readout_rows
        );
        if !new.steps.is_empty() {
            old.steps = std::mem::replace(&mut self.steps, new.steps.clone());
        }
        if !new.composition.is_empty() {
            let c = |s: &mut Sections, o: &Sections| {
                s.composition = o.composition.clone();
                s.exact_prefix = o.exact_prefix.clone();
                s.slot_rules = o.slot_rules.clone();
            };
            c(&mut old, self);
            c(self, new);
        }
        old
    }

    /// The config sections, their features, and the arrays they add.
    pub(super) fn to_parts(&self, vocab: &[String]) -> Result<(Vec<(&'static str, Value)>, Out)> {
        let mut out = Out::default();
        let mut secs = Vec::new();
        let ms = &self.model;
        if let Some(r) = &ms.readout {
            secs.push((readout_refit::NAME, readout_refit::to_section(r, &mut out)));
        }
        if let Some(r) = &ms.story_read {
            secs.push((story_read::NAME, story_read::to_section(r, &mut out)));
        }
        if let Some(b) = &ms.interaction {
            secs.push((interaction::NAME, interaction::to_section(b, &mut out)));
        }
        if let Some(p) = &ms.story_params {
            secs.push((story_params::NAME, story_params::to_section(p)));
        }
        if let Some(r) = &ms.readout_rows {
            secs.push((readout_rows::NAME, readout_rows::to_section(r, &mut out)));
        }
        if let Some(m) = &self.exact {
            secs.push((exact::NAME, exact::to_section(m, &mut out)));
        }
        if let Some(m) = &self.mixture {
            secs.push((mixture::NAME, mixture::to_section(m, &mut out)));
        }
        if let Some(s) = &self.slots {
            secs.push((slots::NAME, slots::to_section(s, &mut out)));
        }
        if let Some(s) = &self.spell {
            secs.push((spell::NAME, spell::to_section(s, &mut out)));
        }
        if let Some(n) = &self.numeric {
            secs.push((numeric::NAME, numeric::to_section(n, vocab, &mut out)));
        }
        if let Some(p) = &self.read_policy {
            secs.push((policy::NAME, policy::to_section(p, &mut out)));
        }
        if let Some(t) = &self.read_templates {
            secs.push((read_templates::NAME, read_templates::to_section(t)?));
        }
        if let Some(l) = &self.capabilities {
            secs.push((capabilities::NAME, capabilities::to_section(l)?));
        }
        if let Some(a) = &self.capability_address {
            secs.push((capability_address::NAME, capability_address::to_section(a)));
        }
        if let Some(c) = &self.execution_contracts {
            secs.push((
                execution_contracts::NAME,
                execution_contracts::to_section(c),
            ));
        }
        if let Some(s) = &self.segmentation {
            secs.push((segmentation::NAME, segmentation::to_section(s)));
        }
        if !self.steps.is_empty() {
            secs.push((steps::NAME, steps::to_section(&self.steps, &mut out)));
        }
        if !self.composition.is_empty() {
            secs.push((COMPOSITION, composition::write(self)));
        }
        Ok((secs, out))
    }
}

/// The feature of section `name` (empty for an unknown name).
pub(super) fn feature_of(name: &str) -> &'static str {
    FEATURES
        .iter()
        .chain(MODEL_FEATURES)
        .chain(TEXT_FEATURES)
        .find(|(n, _)| *n == name)
        .map(|(_, f)| *f)
        .unwrap_or_default()
}
