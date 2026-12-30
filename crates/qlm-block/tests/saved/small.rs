//! A model of five words that nobody fitted, small enough to read by eye.
use super::tools::provenance;
use qlm_block::{
    saved::{self, Parts, Provenance},
    Addressing, Arm, AttentionConfig, Embeddings, Model, Readout, Relevance, Sections,
};
use std::{path::Path, sync::LazyLock};

pub const WORDS: [&str; 5] = ["a", "cat", "sat", "?", "."];
pub const D: usize = 2;

pub fn words() -> Vec<String> {
    WORDS.map(String::from).to_vec()
}
pub fn some(n: usize) -> Vec<f64> {
    (0..n).map(|i| ((i * 37 % 19) as f64 - 9.) / 8.).collect()
}
/// Its embedding holds a negative zero and the smallest numbers, which text would lose.
pub fn model() -> Model {
    model_over(WORDS.len())
}
/// The same over `v` words.
pub fn model_over(v: usize) -> Model {
    let arm = Arm {
        attention: true,
        memory: false,
    };
    let din = D * arm.blocks();
    let mut embedding = some((v + 2) * D);
    (embedding[0], embedding[1], embedding[2]) = (-0.0, f64::MIN_POSITIVE, 5e-324);
    Model {
        id: "small".into(),
        derivation: None,
        arm,
        v,
        embed: Embeddings::dense(D, embedding),
        values: None,
        address: Addressing {
            q1: D,
            eq1: some((v + 2) * D),
            bands: [1, 3, 7],
        },
        relevance: Relevance {
            m: some(D * D),
            bb: [0.5, 0.25, -0.0, -1.],
            qb: None,
        },
        top: 4,
        attention: AttentionConfig::damped_top(4),
        memory: None,
        readout: Readout {
            din,
            v1: v + 1,
            w: some((din + 1) * (v + 1)),
        },
    }
}
/// Every number of a model's tables, as bits.
pub fn bits(m: &Model) -> Vec<u64> {
    let memory = m.memory.iter().flat_map(|k| {
        let support = k.support.iter().flat_map(|s| s.counts.clone());
        let head = [k.tau, f64::from(k.semantics)].into_iter();
        (head.chain(k.keys.clone()))
            .chain(k.vals.clone())
            .chain(support)
    });
    let values = m.values.iter().flat_map(|v| v.table().into_owned());
    let bands = m.relevance.qb.iter().flatten().copied();
    (m.embed.table().iter().copied())
        .chain(m.address.eq1.clone())
        .chain(m.relevance.m.clone())
        .chain(m.relevance.bb)
        .chain(m.readout.w.clone())
        .chain(values)
        .chain(bands)
        .chain(memory)
        .map(f64::to_bits)
        .collect()
}
/// This model alone, with the words above.
pub fn parts<'a>(provenance: &'a Provenance, model: &'a Model) -> Parts<'a> {
    static ALONE: LazyLock<(Sections, Vec<String>)> =
        LazyLock::new(|| (Sections::default(), words()));
    Parts {
        model,
        sections: &ALONE.0,
        words: &ALONE.1,
        provenance,
    }
}
/// Publishes the small model alone.
pub fn publish(to: &Path) -> knotrail::Pin {
    saved::save(parts(&provenance(&Sections::default()), &model()), to).unwrap()
}
