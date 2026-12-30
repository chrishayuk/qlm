//! The base model: every number comes back bit for bit, with each of its optional tables, and answers alike.
use super::{
    common::with_fresh_readout,
    small::{bits, model, words},
    tools::{open, provenance, revision, stored},
};
use qlm_block::{
    memory::Support,
    saved::{self, Parts},
    Embeddings, Model, Policy, Sections,
};

const TEXT: [usize; 6] = [0, 3, 1, 4, 1, 2];

fn said(m: &Model) -> Vec<u64> {
    let run = m.run(&TEXT, &Policy::Threshold);
    run.logp.iter().map(|x| x.to_bits()).collect()
}
fn numbered(n: usize) -> Vec<String> {
    (0..n).map(|i| format!("w{i}")).collect()
}

#[test]
fn a_model_comes_back_bit_for_bit_whatever_the_size_of_its_blocks() {
    let sections = Sections::default();
    let parts = Parts {
        model: &model(),
        sections: &sections,
        words: &words(),
        provenance: &provenance(&sections),
    };
    for block_bytes in [1, 40, 1000, saved::BLOCK_BYTES] {
        let back = saved::of_commit(saved::commit_in(parts, block_bytes).unwrap()).unwrap();
        assert_eq!(bits(&back.model), bits(&model()), "blocks of {block_bytes}");
        assert_eq!(back.words, words());
        assert!(back.sections.is_empty());
    }
}

#[test]
fn a_table_of_read_values_and_one_of_query_bands_come_back() {
    let mut m = with_fresh_readout(false, 11);
    let plain = said(&m);
    let more = |n: usize| (0..n).map(|i| (i as f64 * 0.7).sin()).collect::<Vec<_>>();
    m.values = Some(Embeddings::dense(m.d(), more(m.embed.rows() * m.d())));
    m.relevance.qb = Some(more(m.address.q1 * m.relevance.bb.len()));
    let (store, at) = stored(&m, &Sections::default(), &numbered(m.v));
    let back = open(&store, at).unwrap().model;
    assert_eq!(bits(&back), bits(&m));
    assert_eq!(said(&back), said(&m));
    assert_ne!(said(&back), plain, "the two tables act");
}

#[test]
fn a_key_value_memory_comes_back_with_the_support_of_its_keys() {
    let mut m = with_fresh_readout(true, 12);
    let was = m.memory.take().unwrap();
    let keys = was.len();
    let support = Support {
        counts: vec![2.0; keys],
        positions: 2.0 * keys as f64,
    };
    m.memory = Some(was.v2().supported(support).unwrap());
    let (store, at) = stored(&m, &Sections::default(), &numbered(m.v));
    let back = open(&store, at).unwrap().model;
    assert_eq!(bits(&back), bits(&m));
    let support = |m: &Model| m.memory.as_ref().unwrap().support.clone();
    assert!(support(&back).is_some() && support(&back) == support(&m));
    assert_eq!(said(&back), said(&m));
}

#[test]
fn equal_models_have_one_content_and_a_changed_number_another() {
    let state = |m: &Model| {
        let (store, at) = stored(m, &Sections::default(), &words());
        let state = revision(&store, at).graph.state();
        state
    };
    let mut other = model();
    other.relevance.bb[2] = 0.0; // it was negative zero
    assert_eq!(state(&model()), state(&model()));
    assert_ne!(state(&model()), state(&other));
}
