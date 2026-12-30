//! Every section of a model comes back with equal tables and distributions, and what is one content has one name.
use super::{made::*, reopen};
use crate::tools::provenance;
use qlm_block::{
    compose,
    saved::{self, Parts},
    sections::CompositionStage as St,
    *,
};
use sha2::{Digest, Sha256};
use std::sync::Arc;

#[test]
fn every_section_comes_back_with_identical_tables_and_distributions() {
    let want = all(false);
    let got = reopen(&want).unwrap();
    assert_eq!(got, want);
    // identical distributions, from the read tables
    let (a, b) = (want.exact.as_ref().unwrap(), got.exact.as_ref().unwrap());
    let mix = want.mixture.as_ref().unwrap().exact.clone().unwrap();
    for h in [vec![], vec![3], vec![1, 2], vec![6, 0, 5], vec![7, 7, 7, 7]] {
        let (pa, pb) = (a.dist(&h).unwrap(), b.dist(&h).unwrap());
        assert_eq!(pa, pb);
        assert_eq!(
            mix.apply(&lp(h.len()), a, &h).unwrap(),
            mix.apply(&lp(h.len()), b, &h).unwrap()
        );
    }
    // Isolate the real composition stage. Exercise both the declared
    // section and its reopened copy against distributions frozen before.
    let (m, vocab) = (Arc::new(model()), words());
    let slot_rows = |section: SlotSection, rules: Option<compose::SlotRulesConfig>| {
        let c = compose::Composition::from_sections(
            Sections {
                slots: Some(section),
                slot_rules: rules,
                composition: vec![St::Slots],
                ..Default::default()
            },
            &vocab,
        )
        .unwrap();
        let mut s = c.session(m.clone(), Policy::Threshold, 100).unwrap();
        let mut hash = Sha256::new();
        for tok in [4u32, 3, 1, END, 4, 3, 5, END, 4, 1, END, 2, 5, 3] {
            for p in s.next_log_probs().unwrap() {
                hash.update(p.to_le_bytes());
            }
            s.push_unscored(tok).unwrap();
        }
        assert!(!s.slot_entries().unwrap().unwrap().is_empty());
        format!("{:x}", hash.finalize())
    };
    let original = slot_rows(want.slots.unwrap(), want.slot_rules);
    assert_eq!(original, slot_rows(got.slots.unwrap(), got.slot_rules));
    assert_eq!(
        original,
        "421f2c2cd547d654c5d14ac865513aacbb19e8bd40d53f9657f2c290f1d28582"
    );
    let (pa, pb) = (want.spell.unwrap(), got.spell.unwrap());
    for pre in [&[][..], &[0], &[2, 0], &[1, 1, 2]] {
        assert_eq!(pa.ngram.cond(pre), pb.ngram.cond(pre));
    }
}

#[test]
fn a_model_is_named_by_its_content_and_not_by_the_order_of_its_tables() {
    let (model, words) = (model(), words());
    let name = |sections: &Sections| {
        let provenance = &provenance(sections);
        let parts = Parts {
            model: &model,
            sections,
            words: &words,
            provenance,
        };
        saved::commit(parts).unwrap().pin()
    };
    let first = name(&all(false));
    assert_eq!(first, name(&all(true)));
    let mut other = all(false);
    other.slots.as_mut().unwrap().config.recency = 0.25;
    assert_ne!(first, name(&other));
}

#[test]
fn mixture_terms_contracts() {
    let m = MaskTerm {
        mask: mask(|w| w == 3),
        g_unseen: -1.0,
        g_seen: 2.0,
        after_end: Some(END),
    };
    let l = lp(0);
    let mut seen = vec![false; V1];
    assert_eq!(m.apply(&l, &seen).unwrap(), l, "off before the first end");
    seen[END as usize] = true;
    let a = m.apply(&l, &seen).unwrap();
    seen[3] = true;
    let b = m.apply(&l, &seen).unwrap();
    let z = |x: &[f64]| x.iter().map(|v| v.exp()).sum::<f64>();
    assert!((z(&a) - 1.0).abs() < 1e-12 && (z(&b) - 1.0).abs() < 1e-12);
    assert!((a[3] - a[0] - (l[3] - l[0] - 1.0)).abs() < 1e-12);
    assert!((b[3] - b[0] - (l[3] - l[0] + 2.0)).abs() < 1e-12);
    assert!(m.apply(&l[1..], &seen).is_err());
    let mem = exact();
    let g = GateFeature::LogTotal(2).value(&mem.evidence(&[1, 2]));
    let ev = mem.evidence(&[1, 2]);
    let tot = ev.iter().find(|e| e.length == 2).map_or(0, |e| e.total);
    assert_eq!(g, (tot as f64).ln_1p());
    let bad = ExactMix::Linear {
        floor: 1e-30,
        gate: Gate {
            bias: 0.0,
            coef: vec![1.0],
        },
        features: vec![],
    };
    assert!(bad.check().is_err());
}
