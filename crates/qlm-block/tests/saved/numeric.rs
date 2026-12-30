//! The numeric read's typed settings, the programs it offers and its address table.
use super::{
    sections::made::numeric_read,
    small::{model, words},
    tools::{open, provenance, stored},
};
use qlm_block::{
    compose::{numeric_read_max_work, AddressTable, EndPrior, NumericData},
    quantity::Domain,
    saved::{self, Parts},
    sections::{CompositionStage, NumericSection, SpellSection},
    CharNgram, CountedGate, GateParams, ModelLibrary, QuantityLexicon, Sections, SpellParams,
    SpellVocab, TextLayer,
};
use serde_json::json;
use std::sync::Arc;

fn library() -> (ModelLibrary, qlm_program::capability::Id) {
    let add = qlm_program::capability::json::operation_from_json(&json!({
        "frame": {"data": 4, "constants": [0, 1]},
        "nodes": [["ADD", 0, 1, 2, 4, 4, [1, 1, 1]]], "operations": [],
        "interface": {"inputs": [1, 2], "output": 0, "memory": "none",
                      "steps": {"base": 6, "per_unit": 4, "max": 16384}}}))
    .unwrap();
    let mut all = qlm_program::capability::Library::new();
    let id = all.insert(&add).unwrap();
    (ModelLibrary::new(all).unwrap(), id)
}
fn gate() -> Arc<CountedGate> {
    let p = GateParams {
        a: 0.1,
        b: 20.0,
        s: 2.0,
        width: 3,
        coarse_len: 2,
        min_lam: 0.1,
    };
    let rows = vec![
        (vec![Some("cat"), Some("2"), None], 10, 4),
        (vec![Some("cat"), Some("sat"), Some("c4")], 6, 1),
        (vec![Some("a"), None, Some("")], 3, 3),
    ];
    Arc::new(CountedGate::from_counts(&words(), rows, p).unwrap())
}
fn spelling() -> SpellSection {
    let vocab = SpellVocab::new(words_and_end(), 3, "abc?".chars().collect(), 3).unwrap();
    let letters = |w: &str| w.chars().map(|c| vocab.symbol(c).unwrap() as u16).collect();
    let seen: Vec<(Vec<u16>, f64)> = ["ab", "cab", "a", "bbc"]
        .iter()
        .map(|w| (letters(w), 1.0))
        .collect();
    let ngram = CharNgram::count(&seen, 3, vocab.n_sym()).unwrap();
    let params = SpellParams {
        lam: 0.3,
        half: 40.0,
        beta: 1.5,
        max_len: 12,
    };
    SpellSection {
        vocab,
        ngram: Arc::new(ngram),
        params,
        text: TextLayer::DOCUMENT_1.into(),
        max_words: None,
    }
}
fn words_and_end() -> usize {
    words().len() + 1
}
pub fn sections(offer: bool, address: bool) -> Sections {
    let (library, add) = library();
    let mut config = numeric_read();
    config.derive.max_abs = Some("1/3".parse().unwrap());
    config.tokens.decimal_sep = None;
    if offer {
        let plus = library.invocable(add, "plus", Domain::Any, 500, 4096);
        config.derive.capabilities = vec![plus.unwrap()];
        config.derive.max_work = numeric_read_max_work(&config.derive).unwrap();
        config.max_offered = Some(7);
    }
    let families = ["R", "Q", "c1"].map(String::from).to_vec();
    let bins = vec![vec![0, 1, 2], vec![0, 1, 2], vec![]];
    let classes = Arc::new((0..=words().len() as u32).collect());
    let table = AddressTable::new(
        families,
        bins,
        classes,
        gate(),
        Some(gate()),
        words().len() + 1,
    )
    .unwrap();
    let data = NumericData {
        lexicon: Arc::new(QuantityLexicon {
            max_chars: 9,
            label_sep: ":".into(),
            ..QuantityLexicon::default()
        }),
        value_gate: gate(),
        end_prior: EndPrior::new(0.1, 20.0).unwrap(),
        boolean: None,
        address: address.then_some(table),
    };
    Sections {
        numeric: Some(NumericSection { config, data }),
        capabilities: offer.then_some(library),
        composition: vec![CompositionStage::Spell, CompositionStage::NumericRead],
        spell: Some(spelling()),
        ..Sections::default()
    }
}

#[test]
fn a_numeric_read_comes_back_with_its_offers_and_its_address_table() {
    for (offer, address) in [(false, false), (true, false), (false, true), (true, true)] {
        let was = sections(offer, address);
        let (store, at) = stored(&model(), &was, &words());
        let back = open(&store, at).unwrap().sections;
        let (a, b) = (
            was.numeric.as_ref().unwrap(),
            back.numeric.as_ref().unwrap(),
        );
        assert_eq!(a.config.derive.capabilities.len(), usize::from(offer));
        assert_eq!(a.config, b.config);
        assert_eq!(a.data.address, b.data.address);
        assert!(was == back, "offer {offer}, address {address}");
    }
}
#[test]
fn an_offer_of_a_program_that_the_model_does_not_have_is_refused() {
    let without = Sections {
        capabilities: None,
        ..sections(true, false)
    };
    let parts = Parts {
        model: &model(),
        sections: &without,
        words: &words(),
        provenance: &provenance(&without),
    };
    let said = saved::commit(parts).err().unwrap().to_string();
    assert!(said.contains("which the model does not have"), "{said}");
}
