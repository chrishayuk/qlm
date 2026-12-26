//! A composition and the checkpoint's sections, both ways: [`Composition::from_sections`]
//! builds the composition a checkpoint describes (the composition section's stage order,
//! exact prefix and slot rules over the data sections, with the capability library), and [`Composition::to_sections`] gives
//! the sections that persist a composition. One configuration ([`ComposeConfig`]) and one
//! mask term ([`crate::MaskTerm`]) serve both.

use super::evidence::evidence_config;
use super::{
    ComposeConfig, ComposeData, Composition, Entry, ExactMixConfig, PlacedStep, SlotData,
    SlotStageConfig, SpellStageConfig, StageConfig, StepOperator, TopStageConfig,
};
use crate::lexical::Lexicon;
use crate::mix::{ExactMix, MaskTerm};
use crate::sections::{
    CompositionStage, Mixture, NumericSection, Sections, SlotRead, SlotSection, SpellSection,
};
use crate::slots::SlotConfig;
use std::sync::Arc;

/// The spell stage listed with no spell section.
pub const SPELL_STAGE_WITHOUT_SECTION: &str = "the spell stage needs the spell section";

impl Composition {
    /// The composition the sections describe, over a checkpoint vocabulary of `vocab.len()`
    /// words (the end token is the id after them). The model sections are not used (they are
    /// part of the base model). Refuses sections that do not make a complete composition: a
    /// stage the composed session does not run (span copy, a linear exact mixture, the slot
    /// boost, more than one mask term), the slot stage without its decision rules, or the spell stage
    /// without its section. A composition without the open vocabulary has no unknown token.
    pub fn from_sections(s: Sections, vocab: &[String]) -> Result<Composition, String> {
        if s.graph_calls.is_some() {
            s.check().map_err(|e| e.to_string())?;
        }
        if s.occurrences.is_some() || s.clauses.is_some() || s.selected.is_some() {
            s.check().map_err(|e| e.to_string())?;
            let expected = s.rows_for(vocab).map_err(|e| e.to_string())?;
            let mut indexes = Vec::new();
            if let Some(crate::occurrence::Form::Reuse(r)) = &s.occurrences {
                indexes.push(&r.rows);
            }
            if let Some(crate::occurrence::Form::Program(p)) = &s.occurrences {
                let bound = p.bound.as_ref();
                indexes.push(
                    &bound
                        .ok_or("the program read is not bound to its checkpoint")?
                        .rows,
                );
            }
            if let Some(r) = &s.clauses {
                indexes.push(&r.rows);
            }
            if let Some(r) = &s.selected {
                indexes.push(&r.rows);
            }
            if indexes.into_iter().any(|rows| rows != &expected) {
                return Err("row index does not match the composition vocabulary".into());
            }
        }
        let v1 = vocab.len() + 1;
        let end = vocab.len() as u32;
        let lexicon = Lexicon::for_sections(vocab, &s).map_err(|e| e.to_string())?;
        let Sections {
            occurrences,
            clauses,
            selected,
            exact,
            mixture,
            slots,
            spell,
            numeric,
            read_policy,
            read_templates,
            capabilities,
            execution_contracts,
            composition,
            exact_prefix,
            slot_rules,
            steps,
            ..
        } = s;
        let graph_calls = s.graph_calls;
        let declared = graph_calls.is_some();
        if composition.is_empty() && !declared {
            return Err("the checkpoint has no composition section".into());
        }
        let mut stages: Vec<StageConfig> = Vec::new();
        // per listed stage: how many composed stages there are once it is in place
        let mut placed: Vec<(CompositionStage, usize)> = Vec::new();
        let mut data = ComposeData::default();
        // the reads of the graph above the stages, each over the row the one before it made
        let mut reads: Vec<(Option<usize>, PlacedStep)> = Vec::new();
        let below = |stages: &[StageConfig], reads: &[(Option<usize>, PlacedStep)]| {
            if let Some((_, read)) = reads.last() {
                return Ok(read.to.clone());
            }
            match stages {
                [] => Ok(super::STEPS_BASE.into()),
                [stage @ StageConfig::Exact(_)] => Ok(Self::stage_output(stage.kind())),
                _ => Err("a read of the graph requires the base or exact stage".to_string()),
            }
        };
        let mut cfg_spell = None;
        let mut top = Vec::new();
        let mut exact = exact;
        let mut numeric = numeric;
        for st in &composition {
            match st {
                CompositionStage::Occurrences => {
                    let read = occurrences.as_ref().ok_or("missing occurrence policy")?;
                    read.check_vocab(vocab)?;
                    let step = PlacedStep {
                        rows: false,
                        reads: vec![],
                        name: crate::occurrence::NAME.into(),
                        from: below(&stages, &reads)?,
                        to: "prediction/occurrence".into(),
                        op: StepOperator::Occurrences(Arc::new(read.clone())),
                    };
                    reads.push((Some(stages.len()), step));
                    data.order = super::order_of(stages.len(), reads.clone())?;
                }
                CompositionStage::Clauses => {
                    let read = clauses.as_ref().ok_or("missing clause policy")?;
                    read.check_vocab(vocab)?;
                    let step = PlacedStep {
                        rows: false,
                        reads: vec![],
                        name: crate::clause_read::NAME.into(),
                        from: below(&stages, &reads)?,
                        to: "prediction/clause".into(),
                        op: StepOperator::Clauses(Arc::new(read.clone())),
                    };
                    reads.push((Some(stages.len()), step));
                    data.order = super::order_of(stages.len(), reads.clone())?;
                }
                CompositionStage::Selected => {
                    let read = selected.as_ref().ok_or("missing selected read policy")?;
                    read.check(v1).map_err(|e| e.to_string())?;
                    let step = PlacedStep {
                        rows: false,
                        reads: vec![],
                        name: crate::selected_read::NAME.into(),
                        from: below(&stages, &reads)?,
                        to: "prediction/selected".into(),
                        op: StepOperator::Selected(Arc::new(read.clone())),
                    };
                    reads.push((Some(stages.len()), step));
                    data.order = super::order_of(stages.len(), reads.clone())?;
                }
                CompositionStage::ExactMemory => {
                    let Some(ExactMix::LogLinear { k_base, w, floor }) =
                        mixture.as_ref().and_then(|m| m.exact.clone())
                    else {
                        return Err(
                            "the composed session mixes the exact memory log-linearly".into()
                        );
                    };
                    stages.push(StageConfig::Exact(ExactMixConfig {
                        k_base,
                        w,
                        floor,
                        prefix: exact_prefix.clone(),
                    }));
                    placed.push((CompositionStage::ExactMemory, stages.len()));
                    data.exact = Some(exact.take().ok_or("no exact memory")?);
                }
                CompositionStage::MaskTerms => {
                    let terms = &mixture.as_ref().ok_or("no mixture")?.mask_terms;
                    let [t] = terms.as_slice() else {
                        return Err(format!(
                            "the composed session has one mask term; the mixture has {}",
                            terms.len()
                        ));
                    };
                    stages.push(StageConfig::Evidence(evidence_config(t, end)?));
                    placed.push((CompositionStage::MaskTerms, stages.len()));
                    data.evidence_mask = Some(Arc::new(t.mask.clone()));
                }
                CompositionStage::Slots => {
                    let sl = slots.as_ref().ok_or("no slots section")?;
                    let SlotRead::Learned(tables) = &sl.read else {
                        return Err(
                            "the composed session reads the slots with the learned read".into()
                        );
                    };
                    if sl.end != end {
                        return Err(format!("the slots' end token {} is not {end}", sl.end));
                    }
                    let rules = slot_rules.clone().ok_or(
                        "the slot stage needs its decision rules (composition.slot_rules)",
                    )?;
                    let c = &sl.config;
                    stages.push(StageConfig::Slots(SlotStageConfig {
                        recency: c.recency,
                        rho: c.rho,
                        carry: c.carry,
                        consume: c.consume,
                        rules,
                    }));
                    placed.push((CompositionStage::Slots, stages.len()));
                    data.slots = Some(SlotData {
                        slots: c.clone(),
                        tables: Arc::clone(tables),
                    });
                }
                CompositionStage::Spell => {
                    let spell = spell.as_ref().ok_or(SPELL_STAGE_WITHOUT_SECTION)?;
                    cfg_spell = Some(SpellStageConfig {
                        symbols: spell.vocab.symbols.clone(),
                        fallback: spell.vocab.fallback,
                        params: spell.params,
                        max_words: spell.max_words.map(|n| n as usize),
                    });
                    data.char_ngram = Some(Arc::clone(&spell.ngram));
                }
                CompositionStage::NumericRead => {
                    let n = numeric.take().ok_or("no numeric_read section")?;
                    let mut words = vocab.to_vec();
                    words.push(n.config.end_word.clone());
                    data.words = Some(Arc::new(words));
                    if let (Some(t), Some(p)) = (&read_templates, &read_policy) {
                        let s = t.scorer(p, vocab, n.data.lexicon.number_words.keys())?;
                        data.scorer = Some(Arc::new(s));
                    }
                    data.numeric = Some(n.data);
                    top.push(TopStageConfig::Numeric(n.config));
                }
            }
        }
        // The steps section names each step's place (the base model, a stage, the end): translated into the one
        // order. Steps at the same place keep the section's order.
        let stage_at = |a: CompositionStage, name: &str| {
            (placed.iter().find(|p| p.0 == a).map(|p| p.1 - 1))
                .ok_or_else(|| format!("step {name:?} follows a stage that is not composed"))
        };
        let mut listed: Vec<(Option<usize>, PlacedStep)> = Vec::new();
        for st in steps {
            use crate::sections::{StepPlace, StepRead};
            let after = match st.after {
                StepPlace::Base => Some(0),
                StepPlace::End => None,
                StepPlace::Stage(a) => Some(stage_at(a, &st.name)? + 1),
            };
            let reads = (st.reads.iter())
                .map(|r| {
                    let made = match r.0 {
                        StepPlace::Base => super::STEPS_BASE.to_string(),
                        StepPlace::End => {
                            return Err(format!(
                                "step {:?} reads the distribution at the end: it is not kept",
                                st.name
                            ))
                        }
                        StepPlace::Stage(a) => {
                            Composition::stage_output(stages[stage_at(a, &st.name)?].kind())
                        }
                    };
                    Ok((made, r.1.clone()))
                })
                .collect::<Result<Vec<_>, String>>()?;
            let op = match st.read {
                StepRead::Evidence(p) => StepOperator::EvidenceRead(Arc::new(
                    crate::evidence_read::EvidenceRead::new(p)?,
                )),
                StepRead::Copy(p) => {
                    StepOperator::CopyRead(Arc::new(crate::copy_read::CopyRead::new(p)?))
                }
            };
            let step = PlacedStep {
                rows: true,
                reads,
                name: st.name,
                from: st.from,
                to: st.to,
                op,
            };
            // The section lists its steps in the order they are applied: a step listed before one that stands
            // below it is refused, by name (nothing is reordered behind the author's back, and the steps settle
            // in the order declared).
            let place = |a: Option<usize>| a.unwrap_or(usize::MAX);
            if let Some((before, earlier)) = listed.last() {
                if place(*before) > place(after) {
                    return Err(format!(
                        "step {:?} is out of place: the steps section lists it after step {:?}, which stands above it",
                        step.name, earlier.name
                    ));
                }
            }
            listed.push((after, step));
        }
        if !listed.is_empty() {
            data.order = super::order_of(stages.len(), listed)?;
        }
        let config = ComposeConfig {
            end,
            // the open vocabulary's unknown token, exactly when the composition has the open vocabulary
            unk: spell
                .as_ref()
                .filter(|_| cfg_spell.is_some())
                .map(|s| s.vocab.unk),
            stages,
            spell: cfg_spell,
            top,
        };
        let graph_calls = graph_calls
            .map(|body| {
                let (graph, order) =
                    crate::invoke::scoped::language::bind(&body, vocab, capabilities.as_ref())?;
                data.order = order;
                Ok::<_, String>(graph)
            })
            .transpose()?;
        let mut c = Composition::new_with(config, data, v1, capabilities.map(Arc::new))?;
        c.graph_calls = graph_calls;
        c.lexicon = lexicon;
        match execution_contracts {
            Some(x) => c.with_execution_contracts(x),
            None => Ok(c),
        }
    }

    /// The sections that persist this composition (no model sections), over a checkpoint
    /// vocabulary `vocab` (the base words, the end token after them); `text` names the open
    /// vocabulary's text layer (e.g. "sentences/1").
    pub fn to_sections(&self, vocab: &[String], text: &str) -> Result<Sections, String> {
        let (c, d) = (&self.config, &self.data);
        if vocab.len() + 1 != self.v1 || c.end as usize != vocab.len() {
            return Err(format!(
                "a composition over {} ids (end {}) for a vocabulary of {} words",
                self.v1,
                c.end,
                vocab.len()
            ));
        }
        let mut s = Sections::default();
        let mut mixture = Mixture {
            exact: None,
            mask_terms: Vec::new(),
        };
        for st in &c.stages {
            match st {
                StageConfig::Exact(e) => {
                    let m = d.exact.as_ref().expect("checked by new");
                    s.exact = Some(Arc::clone(m));
                    mixture.exact = Some(ExactMix::LogLinear {
                        k_base: e.k_base,
                        w: e.w,
                        floor: e.floor,
                    });
                    s.exact_prefix = e.prefix.clone();
                    s.composition.push(CompositionStage::ExactMemory);
                }
                StageConfig::Evidence(_) => {
                    let t: &MaskTerm = self.evidence.as_ref().expect("checked by new").term();
                    mixture.mask_terms.push(t.clone());
                    s.composition.push(CompositionStage::MaskTerms);
                }
                StageConfig::Slots(sc) => {
                    let sd = d.slots.as_ref().expect("checked by new");
                    s.slots = Some(SlotSection {
                        config: SlotConfig {
                            recency: sc.recency,
                            rho: sc.rho,
                            carry: sc.carry,
                            consume: sc.consume,
                            ..sd.slots.clone()
                        },
                        end: c.end,
                        read: SlotRead::Learned(Arc::clone(&sd.tables)),
                    });
                    s.slot_rules = Some(sc.rules.clone());
                    s.composition.push(CompositionStage::Slots);
                }
            }
        }
        if mixture.exact.is_some() || !mixture.mask_terms.is_empty() {
            s.mixture = Some(mixture);
        }
        if let (Some(sp), Some(v)) = (&c.spell, &self.vocab) {
            s.spell = Some(SpellSection {
                vocab: v.clone(),
                ngram: Arc::clone(d.char_ngram.as_ref().expect("checked by new")),
                params: sp.params,
                text: text.into(),
                max_words: sp.max_words.map(|n| n as u64),
            });
            s.composition.push(CompositionStage::Spell);
        }
        for t in &c.top {
            let TopStageConfig::Numeric(nc) = t;
            let words = d.words.as_ref().expect("checked by new");
            let want = vocab.iter().chain(std::iter::once(&nc.end_word));
            if !words.iter().eq(want) {
                return Err(
                    "the composition's base words are not the checkpoint vocabulary and the end word"
                        .into(),
                );
            }
            s.numeric = Some(NumericSection {
                config: nc.clone(),
                data: d.numeric.clone().expect("checked by new"),
            });
            s.composition.push(CompositionStage::NumericRead);
        }
        // the order's steps, each with the place the section names: the stage it follows, the base model, or
        // the end (above the open vocabulary)
        let kind = |sc: &StageConfig| match sc {
            StageConfig::Exact(_) => CompositionStage::ExactMemory,
            StageConfig::Evidence(_) => CompositionStage::MaskTerms,
            StageConfig::Slots(_) => CompositionStage::Slots,
        };
        let mut here = crate::sections::StepPlace::Base;
        if let Some(graph) = &self.graph_calls {
            graph.check_vocabulary(vocab)?;
            s.graph_calls = Some(graph.declaration.clone());
        }
        for e in &d.order {
            use crate::sections::{StepPlace, StepRead};
            let st = match e {
                Entry::Stage(i) => {
                    here = StepPlace::Stage(kind(&c.stages[*i]));
                    continue;
                }
                Entry::OpenVocabulary => {
                    here = StepPlace::End;
                    continue;
                }
                Entry::Step(st) => st,
            };
            if self.graph_calls.is_some() {
                if !matches!(&st.op, StepOperator::Invocation(_)) {
                    return Err("unexpected mixed graph order".into());
                }
                continue;
            }
            if let StepOperator::Occurrences(r) = &st.op {
                r.check(self.v1)?;
                s.occurrences = Some((**r).clone());
                s.composition.push(CompositionStage::Occurrences);
                continue;
            }
            if let StepOperator::Clauses(r) = &st.op {
                r.check(self.v1)?;
                s.clauses = Some((**r).clone());
                s.composition.push(CompositionStage::Clauses);
                continue;
            }
            if let StepOperator::Selected(r) = &st.op {
                r.check(self.v1).map_err(|e| e.to_string())?;
                s.selected = Some((**r).clone());
                s.composition.push(CompositionStage::Selected);
                continue;
            }
            let made = |name: &str| {
                if name == super::STEPS_BASE {
                    return Ok(StepPlace::Base);
                }
                (c.stages.iter())
                    .find(|sc| Composition::stage_output(sc.kind()) == name)
                    .map(|sc| StepPlace::Stage(kind(sc)))
                    .ok_or_else(|| {
                        format!("step {:?} reads {name}: a checkpoint keeps a stage's distribution or the base's", st.name)
                    })
            };
            s.steps.push(crate::sections::StepSection {
                name: st.name.clone(),
                after: here,
                reads: (st.reads.iter())
                    .map(|r| Ok((made(&r.0)?, r.1.clone())))
                    .collect::<Result<Vec<_>, String>>()?,
                from: st.from.clone(),
                to: st.to.clone(),
                read: match &st.op {
                    StepOperator::EvidenceRead(r) => {
                        StepRead::Evidence(Arc::new(r.params().clone()))
                    }
                    StepOperator::CopyRead(r) => StepRead::Copy(Arc::new(r.params().clone())),
                    StepOperator::Invocation(_) => return Err("detached invocation".into()),
                    StepOperator::ExactMix(_)
                    | StepOperator::MaskEvidence(_)
                    | StepOperator::Slots(_)
                    | StepOperator::Spell(_)
                    | StepOperator::Numeric(_)
                    | StepOperator::Occurrences(_)
                    | StepOperator::Clauses(_)
                    | StepOperator::Selected(_)
                    | StepOperator::Other(_) => {
                        return Err("a stage of the composition's order is not a placed step".into())
                    }
                },
            });
        }
        // Distribution reads in data.order run before the vocabulary extension.
        if s.spell.is_some() && (s.occurrences.is_some() || s.clauses.is_some()) {
            if let Some(at) = s
                .composition
                .iter()
                .position(|x| *x == CompositionStage::Spell)
            {
                s.composition[at..].rotate_left(1);
            }
        }
        s.capabilities = self.capabilities.as_ref().map(|l| (**l).clone());
        s.execution_contracts = self.execution_contracts().map(|c| (**c).clone());
        s.check().map_err(|e| e.to_string())?;
        Ok(s)
    }
}
