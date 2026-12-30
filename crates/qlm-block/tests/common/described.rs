//! The sections that describe a composition built in memory, for tests that save it or read it back.
use qlm_block::compose::{mask_term, Composition, Entry, StageConfig, StepOperator, STEPS_BASE};
use qlm_block::mix::ExactMix;
use qlm_block::sections::{
    CompositionStage as St, Mixture, NumericSection, SlotRead, SlotSection, SpellSection,
    StepPlace, StepRead, StepSection,
};
use qlm_block::slots::SlotConfig;
use qlm_block::Sections;
use std::sync::Arc;

fn stage(s: &StageConfig) -> St {
    match s {
        StageConfig::Exact(_) => St::ExactMemory,
        StageConfig::Evidence(_) => St::MaskTerms,
        StageConfig::Slots(_) => St::Slots,
    }
}

/// `text` is the text layer of the spelling.
pub fn sections_of(c: &Composition, text: &str) -> Sections {
    let (config, data) = (c.config(), c.data());
    let mut s = Sections {
        composition: config.stages.iter().map(stage).collect(),
        capabilities: c.capabilities().map(|l| (**l).clone()),
        execution_contracts: c.execution_contracts().map(|x| (**x).clone()),
        ..Sections::default()
    };
    let mut mixture = Mixture {
        exact: None,
        mask_terms: vec![],
    };
    for st in &config.stages {
        match st {
            StageConfig::Exact(e) => {
                s.exact = data.exact.clone();
                s.exact_prefix = e.prefix.clone();
                mixture.exact = Some(ExactMix::LogLinear {
                    k_base: e.k_base,
                    w: e.w,
                    floor: e.floor,
                });
            }
            StageConfig::Evidence(e) => {
                let mask = data.evidence_mask.as_ref().unwrap().to_vec();
                mixture
                    .mask_terms
                    .push(mask_term(e, mask, config.end).unwrap());
            }
            StageConfig::Slots(sc) => {
                let learned = data.slots.as_ref().unwrap();
                s.slots = Some(SlotSection {
                    config: SlotConfig {
                        recency: sc.recency,
                        rho: sc.rho,
                        carry: sc.carry,
                        consume: sc.consume,
                        ..learned.slots.clone()
                    },
                    end: config.end,
                    read: SlotRead::Learned(Arc::clone(&learned.tables)),
                });
                s.slot_rules = Some(sc.rules.clone());
            }
        }
    }
    s.mixture = (mixture.exact.is_some() || !mixture.mask_terms.is_empty()).then_some(mixture);
    if let Some(spell) = &config.spell {
        s.spell = Some(SpellSection {
            vocab: c.vocab().unwrap().clone(),
            ngram: data.char_ngram.clone().unwrap(),
            params: spell.params,
            text: text.into(),
            max_words: spell.max_words.map(|n| n as u64),
        });
        s.composition.push(St::Spell);
    }
    if let Some(read) = &config.numeric {
        s.numeric = Some(NumericSection {
            config: read.clone(),
            data: data.numeric.clone().unwrap(),
        });
        s.composition.push(St::NumericRead);
    }
    let mut after = StepPlace::Base;
    for e in &data.order {
        match e {
            Entry::Stage(i) => after = StepPlace::Stage(stage(&config.stages[*i])),
            Entry::OpenVocabulary => after = StepPlace::End,
            Entry::Step(step) => {
                let made = |name: &str| {
                    let of = |x: &&StageConfig| Composition::stage_output(x.kind()) == name;
                    match config.stages.iter().find(of) {
                        Some(x) => StepPlace::Stage(stage(x)),
                        None if name == STEPS_BASE => StepPlace::Base,
                        None => panic!("no stage makes {name}"),
                    }
                };
                let reads = step.reads.iter().map(|r| (made(&r.0), r.1.clone()));
                s.steps.push(StepSection {
                    name: step.name.clone(),
                    after,
                    reads: reads.collect(),
                    from: step.from.clone(),
                    to: step.to.clone(),
                    read: match &step.op {
                        StepOperator::EvidenceRead(r) => {
                            StepRead::Evidence(Arc::new(r.params().clone()))
                        }
                        StepOperator::CopyRead(r) => StepRead::Copy(Arc::new(r.params().clone())),
                        _ => panic!("{} is not a step that a saved model names", step.name),
                    },
                });
            }
        }
    }
    s.check().unwrap();
    s
}
