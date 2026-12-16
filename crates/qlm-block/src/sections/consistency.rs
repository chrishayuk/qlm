//! The sections' consistency with each other and with the composition ([`Sections::check`]).

use super::fields::bad;
use super::stage::STAGES;
use super::{CompositionStage, Sections, StepPlace};
use crate::model_library::ModelLibrary;
use qlm_format::Result;

impl Sections {
    /// Each section's consistency with the others and with the composition.
    pub fn check(&self) -> Result<()> {
        let has = |s: CompositionStage| match s {
            CompositionStage::ExactMemory => self.exact.is_some(),
            CompositionStage::MaskTerms => self
                .mixture
                .as_ref()
                .is_some_and(|m| !m.mask_terms.is_empty()),
            CompositionStage::Slots => self.slots.is_some(),
            CompositionStage::Spell => self.spell.is_some(),
            CompositionStage::NumericRead => self.numeric.is_some(),
        };
        if self.exact.is_some() != self.mixture.as_ref().is_some_and(|m| m.exact.is_some()) {
            return bad(
                "an exact memory section and the mixture's exact composition come together",
            );
        }
        if self
            .mixture
            .as_ref()
            .is_some_and(|m| m.exact.is_none() && m.mask_terms.is_empty())
        {
            return bad("an empty mixture section");
        }
        for s in STAGES {
            let listed = self.composition.iter().filter(|&&x| x == s).count();
            if listed > 1 || (listed == 1) != has(s) {
                return bad(format!(
                    "config.composition lists stage {:?} {listed} time(s); its section is {}",
                    s.name(),
                    if has(s) { "present" } else { "absent" }
                ));
            }
        }
        let spell_at = self
            .composition
            .iter()
            .position(|&s| s == CompositionStage::Spell);
        let above = |s: CompositionStage| s == CompositionStage::NumericRead;
        if let Some(i) = spell_at {
            if self.composition[..i].iter().any(|&s| above(s))
                || self.composition[i + 1..].iter().any(|&s| !above(s))
            {
                return bad(
                    "the spell stage extends the vocabulary: it is the outermost stage (only numeric_read sits above it)",
                );
            }
        } else if self.composition.iter().any(|&s| above(s)) {
            return bad("numeric_read sits above the open vocabulary: it needs the spell stage");
        }
        if self.composition.is_empty()
            && (!self.exact_prefix.is_empty() || self.slot_rules.is_some())
        {
            return bad("the exact prefix and slot rules are part of the composition section");
        }
        if !self.exact_prefix.is_empty() && self.exact.is_none() {
            return bad("an exact prefix without the exact memory");
        }
        if self.slot_rules.is_some() && self.slots.is_none() {
            return bad("slot rules without the slots section");
        }
        if let Some(r) = &self.slot_rules {
            if r.label.is_some() && r.label == r.question {
                return bad("slot rules: the label and question tokens must differ");
            }
        }
        if self.read_policy.is_some() && self.numeric.is_none() {
            return bad("a read policy without the numeric read");
        }
        if let Some(p) = &self.read_policy {
            p.check()?;
        }
        if self.read_templates.is_some() && self.read_policy.is_none() {
            return bad("read templates without the read policy's parameters");
        }
        if self
            .capabilities
            .as_ref()
            .is_some_and(ModelLibrary::is_empty)
        {
            return bad("an empty capabilities section");
        }
        if let Some(a) = &self.capability_address {
            let Some(l) = &self.capabilities else {
                return bad("a capability address without the capabilities section");
            };
            if let Some((id, _)) = a.capabilities().find(|(id, _)| l.get(*id).is_none()) {
                return bad(format!(
                    "the capability address names capability {id}, which is not in the capabilities section"
                ));
            }
        }
        if self.execution_contracts.is_some() && self.capabilities.is_none() {
            return bad("execution contracts without the capabilities section");
        }
        if let (Some(c), Some(l)) = (&self.execution_contracts, &self.capabilities) {
            // the contracts were checked against a library: it must be this one
            if let Some(p) = c.top().keys().find(|p| l.get(**p).is_none()) {
                return bad(format!(
                    "execution contracts name program {p}, which is not in the capabilities section"
                ));
            }
        }
        if let Some(n) = &self.numeric {
            for c in &n.config.derive.capabilities {
                if self
                    .capabilities
                    .as_ref()
                    .and_then(|l| l.get(c.id))
                    .is_none()
                {
                    return bad(format!(
                        "numeric_read names capability {} ({}), which is not in the capabilities section",
                        c.id, c.name
                    ));
                }
            }
        }
        for step in &self.steps {
            // a step follows the base model or a stage the composition lists below the open vocabulary
            let below = |at: &StepPlace| match at {
                StepPlace::Stage(a) => (self.composition.iter())
                    .take_while(|&&c| c != CompositionStage::Spell)
                    .any(|c| c == a),
                StepPlace::Base => true,
                StepPlace::End => false,
            };
            // a kept distribution is one below the open vocabulary; the step itself may also stand at the end
            let placed = step.after == StepPlace::End || below(&step.after);
            let reads = step.reads.iter().all(|r| below(&r.0));
            if self.composition.is_empty() || !placed || !reads {
                return bad(format!(
                    "step {:?} follows a stage the composition does not list below the open vocabulary",
                    step.name
                ));
            }
        }
        Ok(())
    }
}
