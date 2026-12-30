//! Whether the sections of a model fit together.
use super::{bad, steps, CompositionStage, Result, Sections, StepPlace, StepRead, STAGES};
use crate::model_library::ModelLibrary;

const INVALID_CLAUSES: &str = "invalid clause read policy";
const INVALID_SELECTED: &str = "invalid selected read policy";

impl Sections {
    /// Whether a composition leaves the model's programs unused: neither its occurrence read nor its numeric read runs
    /// one, and there is no fitted address by which a caller chooses one. Programs with no composition are what graph
    /// calls are composed over ([`crate::invoke::scoped::language::compose`]).
    fn has_idle_programs(&self) -> bool {
        let offers = |n: &super::NumericSection| !n.config.derive.capabilities.is_empty();
        self.capabilities.is_some()
            && !self.composition.is_empty()
            && !matches!(self.occurrences, Some(crate::occurrence::Form::Program(_)))
            && !self.numeric.as_ref().is_some_and(offers)
            && self.capability_address.is_none()
    }

    /// Each section's consistency with the others and with the composition.
    pub fn check(&self) -> Result<()> {
        if let Some(body) = &self.graph_calls {
            if !self.steps.is_empty()
                || !self.composition.is_empty()
                || self.capabilities.is_none()
                || self.capability_address.is_some()
                || self.execution_contracts.is_some()
                || self.read_policy.is_some()
                || self.read_templates.is_some()
                || self.occurrences.is_some()
                || self.clauses.is_some()
                || self.selected.is_some()
                || self.exact.is_some()
                || self.mixture.is_some()
                || self.slots.is_some()
                || self.spell.is_some()
                || self.numeric.is_some()
                || !body.payload().is_object()
            {
                return bad("graph calls require only the declared capability library and base");
            }
        }
        // Spelling extends the result of the complete base-word chain.
        let stages = match self.composition.as_slice() {
            [words @ .., CompositionStage::Spell] => words,
            words => words,
        };
        let below = match stages {
            [below @ .., CompositionStage::Clauses, CompositionStage::Selected] => below,
            [below @ .., CompositionStage::Clauses] => below,
            all => all,
        };
        if let Some(s) = &self.selected {
            let over = self.clauses.as_ref().is_some_and(|c| {
                c.width == s.width && c.unknown == s.unknown && c.max_tokens <= s.max_tokens
            });
            if s.check(s.width).is_err() || !over {
                return Err(INVALID_SELECTED.into());
            }
        }
        if let Some(r) = &self.clauses {
            r.check(r.width).map_err(|_| INVALID_CLAUSES)?;
            let admitted = matches!(
                below,
                [] | [CompositionStage::ExactMemory]
                    | [CompositionStage::Occurrences]
                    | [CompositionStage::ExactMemory, CompositionStage::Occurrences]
            );
            // a form that binds its vocabulary to each prompt changes the rows, which this read's tables do not follow
            let rebound = self.occurrences.as_ref().is_some_and(|f| f.binds());
            if !admitted || rebound || !self.steps.is_empty() {
                return Err(INVALID_CLAUSES.into());
            }
        }
        if let Some(r) = &self.occurrences {
            r.check_self()
                .map_err(|_| crate::occurrence::INVALID_POLICY.to_string())?;
            let admitted = match below {
                [CompositionStage::Occurrences] => true,
                [CompositionStage::ExactMemory, CompositionStage::Occurrences] => {
                    r.text() == crate::spell::SENTENCES_1
                }
                _ => false,
            };
            if !admitted || !self.steps.is_empty() || (self.spell.is_some() && r.binds()) {
                return Err(crate::occurrence::INVALID_POLICY.to_string());
            }
            if let crate::occurrence::Form::Program(p) = r {
                (p.operation(self.capabilities.as_ref())).map_err(|e| e.to_string())?;
            }
        }
        let has = |s: CompositionStage| match s {
            CompositionStage::Occurrences => self.occurrences.is_some(),
            CompositionStage::Clauses => self.clauses.is_some(),
            CompositionStage::Selected => self.selected.is_some(),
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
                    "the composition lists stage {:?} {listed} time(s); its content is {}",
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
        if let Some(s) = &self.spell {
            crate::spell::kernel::check(&s.vocab, &s.ngram, &s.params)?;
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
            if r.max_versions == 0 {
                return bad(crate::compose::NONPOSITIVE_MAX_VERSIONS);
            }
            if r.label.is_some() && r.label == r.question {
                return bad("slot rules: the label and question tokens must differ");
            }
            r.identity.check().map_err(|e| e.to_string())?;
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
        if self.has_idle_programs() {
            return bad("a library of programs that nothing in the composition uses");
        }
        if let Some(a) = &self.capability_address {
            let Some(l) = &self.capabilities else {
                return bad("a capability address without the capabilities section");
            };
            if let Some((id, _)) = a.capabilities().find(|(id, _)| l.get(*id).is_none()) {
                return bad(format!(
                    "the capability address names capability {id}, which the model does not have"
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
                    "execution contracts name program {p}, which the model does not have"
                ));
            }
        }
        if let Some(n) = &self.numeric {
            n.data.end_prior.check_total(n.config.post_n)?;
            for c in &n.config.derive.capabilities {
                if self
                    .capabilities
                    .as_ref()
                    .and_then(|l| l.get(c.id))
                    .is_none()
                {
                    return bad(format!(
                        "numeric_read names capability {} ({}), which the model does not have",
                        c.id, c.name
                    ));
                }
            }
        }
        if let Err(why) = steps::bindings(
            self.steps
                .iter()
                .map(|s| (s.from.as_str(), s.to.as_str(), s.reads.as_slice())),
            |i, producer, alias| {
                // Only the first operator at this placement receives the
                // stage output. Other operators consume their predecessor.
                self.steps[i].after == *producer
                    && !self.steps[..i].iter().any(|step| step.after == *producer)
                    && !self.steps[i..].iter().any(|step| {
                        step.after == *producer && step.reads.iter().any(|(_, name)| name == alias)
                    })
            },
        ) {
            return bad(why);
        }
        for step in &self.steps {
            let inputs = match &step.read {
                StepRead::Copy(p) => {
                    steps::check_inputs(&step.name, &step.reads, p.position_inputs())
                }
                StepRead::Evidence(p) => {
                    steps::check_inputs(&step.name, &step.reads, p.position_inputs())
                }
            };
            if let Err(why) = inputs {
                return bad(why);
            }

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
