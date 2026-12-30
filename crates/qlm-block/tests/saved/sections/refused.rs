//! What a model with these sections cannot be: combinations that do not fit are refused before anything is saved, and
//! values that no writer of the engine makes when the model is opened.
use super::{made::*, reopen};
use crate::{
    composed::stage,
    library::{address, library},
    tools::{edited, open, plus, revision, stored, way, with_property},
};
use knotrail::{
    ordered2::{Edit, Value},
    Id,
};
use qlm_block::{
    saved::{
        revision::Revision,
        schema::{name, role, MODEL_ID},
    },
    sections::CompositionStage as St,
    *,
};
use serde_json::json;
use std::collections::BTreeMap;

const CONTENT: &str = "content";

#[test]
fn sections_that_do_not_fit_together_are_refused() {
    let refused = |want: &str, change: &dyn Fn(&mut Sections)| {
        let mut s = all(false);
        change(&mut s);
        let said = reopen(&s).unwrap_err().to_string();
        assert!(said.contains(want), "{want}: {said}");
    };
    use St::{ExactMemory, MaskTerms, NumericRead, Slots, Spell};
    refused("slots", &|s| {
        s.composition = vec![ExactMemory, MaskTerms, Spell, NumericRead]
    });
    refused("spell", &|s| s.spell = None);
    refused("outermost", &|s| {
        s.composition = vec![Spell, ExactMemory, MaskTerms, Slots, NumericRead]
    });
    refused("outermost", &|s| {
        s.composition = vec![ExactMemory, MaskTerms, Slots, NumericRead, Spell]
    });
    refused("no word's row", &|s| s.exact_prefix = vec![V1 as u32]);
    refused("label and question tokens must differ", &|s| {
        let rules = s.slot_rules.as_mut().unwrap();
        rules.label = rules.question;
    });
    refused("come together", &|s| {
        s.mixture.as_mut().unwrap().exact = None
    });
    refused("holds a real", &|s| {
        s.read_policy.as_mut().unwrap().description = json!({"x": 0.5})
    });
    refused("does not fill its shape", &|s| {
        s.read_policy.as_mut().unwrap().params[0].1.shape = vec![4]
    });
    // slots over a vocabulary with one word more
    refused("rows", &|s| {
        let c = &mut s.slots.as_mut().unwrap().config;
        c.slot_of.push(0);
        c.value.push(false);
        c.addressable.push(false);
    });
    refused("an empty capabilities section", &|s| {
        let none = qlm_program::capability::Library::new();
        s.capabilities = Some(ModelLibrary::new(none).unwrap());
        (s.capability_address, s.execution_contracts) = (None, None);
    });
    refused("without the capabilities section", &|s| {
        s.capabilities = None
    });
}

#[test]
fn an_address_names_only_programs_that_the_model_has() {
    let (all, add, _) = library();
    let mut alone = qlm_program::capability::Library::new();
    alone.insert(&all.library().get(add).unwrap()).unwrap();
    let s = Sections {
        capabilities: Some(ModelLibrary::new(alone).unwrap()),
        capability_address: Some(address()),
        ..Sections::default()
    };
    let said = reopen(&s).unwrap_err().to_string();
    assert!(said.contains("which the model does not have"), "{said}");
}

#[test]
fn a_record_of_a_promotion_is_about_its_program() {
    let (library, _, promoted) = library();
    let record = library.provenance(promoted).unwrap();
    let plain = ModelLibrary::new(library.library().clone()).unwrap();
    let refused = |id, record, want: &str| {
        let records = BTreeMap::from([(id, record)]);
        let said = plain.clone().with_provenance(records).unwrap_err();
        assert!(said.to_string().contains(want), "{want}: {said}");
    };
    let mut other = record.clone();
    other["composed_from"] = json!(["ab".repeat(32)]);
    refused(promoted, other, "not one of its dependencies");
    let nobody = qlm_program::capability::Id::from_bytes([0xcd; 32]);
    refused(nobody, record.clone(), "not in the library");
    let mut less = record.clone();
    less.as_object_mut().unwrap().remove("constants");
    refused(promoted, less, "constants");
}

#[test]
fn a_library_beside_a_read_that_runs_no_program_is_refused_when_saving_and_when_opening() {
    const SAYS: &str = "nothing in the composition uses";
    let chosen = Sections {
        capabilities: Some(library().0),
        capability_address: Some(address()),
        ..crate::numeric::sections(false, false)
    };
    // saved with the address that chooses from it, which an edit then takes away
    let said = after(&chosen, |s| {
        let programs = s.one(MODEL_ID, role::CAPABILITIES).unwrap();
        let row = s.graph.row(programs).unwrap();
        let mut uses = row.uses().iter();
        Edit::RemoveEdge(uses.find(|u| u.record.label == "address").unwrap().id)
    });
    assert!(said.contains(SAYS), "{said}");
    let idle = Sections {
        capability_address: None,
        ..chosen
    };
    let said = reopen(&idle).unwrap_err().to_string();
    assert!(said.contains(SAYS), "{said}");
}

/// What opening says when this edit has changed the saved model with these sections.
fn after(sections: &Sections, edit: impl Fn(&Revision<'_>) -> Edit) -> String {
    let (mut store, at) = stored(&model(), sections, &words());
    let edit = edit(&revision(&store, at));
    let next = edited(&mut store, at, &[edit]);
    assert!(open(&store, at).is_ok(), "the first revision still opens");
    open(&store, next).map_or_else(|e| e.to_string(), |_| "it opened".into())
}
fn numeric(s: &Revision<'_>) -> Id {
    way(s, stage(s, "numeric_read"), &[CONTENT])
}

#[test]
fn values_that_no_writer_makes_are_refused() {
    let refused = |want: &str, edit: &dyn Fn(&Revision<'_>) -> Edit| {
        let said = after(&all(false), edit);
        assert!(said.contains(want), "{want}: {said}");
    };
    refused("END needs", &|s| {
        with_property(s, numeric(s), "end_prior_a", Value::Float(-1.))
    });
    refused("POW?", &|s| {
        let operations = way(s, numeric(s), &[role::SETTINGS, "operations"]);
        with_property(s, operations, "at_000001", Value::Text("POW?"))
    });
    refused("no comparison gives maybe", &|s| {
        let counts = way(s, numeric(s), &["answers", "counts"]);
        let unknown = way(s, counts, &["unknown"]);
        let edge = s.graph.row(counts).unwrap();
        let edge = edge.uses().iter().find(|u| u.target == unknown).unwrap();
        crate::tools::renamed(edge, "maybe")
    });
    // a gate that has lost the words of its own, which its keys name
    refused("outside the pool", &|s| {
        let gate = way(s, numeric(s), &["value_gate"]);
        with_property(s, gate, "vocabulary_words", Value::Uint(0))
    });
    // a parameter of the policy with another number of rows
    refused("numbers in 4 rows", &|s| {
        let policy = way(s, numeric(s), &["policy"]);
        let theta = s.uses(policy, "parameter").unwrap()[0];
        with_property(s, way(s, theta, &["values"]), name::ROWS, Value::Uint(4))
    });
    refused("max_versions", &|s| {
        let rules = way(s, stage(s, "slots"), &[CONTENT, "rules"]);
        with_property(s, rules, "max_versions", Value::Uint(0))
    });
    refused("max_versions cannot be 4294967296", &|s| {
        let rules = way(s, stage(s, "slots"), &[CONTENT, "rules"]);
        with_property(s, rules, "max_versions", Value::Uint(1 << 32))
    });
    let mask = |s: &Revision<'_>| {
        let term = way(s, stage(s, "mask_terms"), &["term"]);
        way(s, term, &["mask"])
    };
    refused("a mask holds 0 or 1", &|s| {
        let two = [2; V1];
        let block = way(s, mask(s), &[role::BLOCK]);
        with_property(s, block, name::VALUES, Value::Bytes(&two))
    });
    refused("is no", &|s| {
        with_property(s, mask(s), name::ELEMENT, Value::Text("f64_le"))
    });
    refused("not the table's content id", &|s| {
        let address = way(s, MODEL_ID, &[role::CAPABILITIES, "address"]);
        plus(s, address, "smoothing", Value::Text("0.25"))
    });
}

#[test]
fn an_end_whose_total_is_no_number_is_refused_when_the_model_is_opened() {
    let mut most = all(false);
    let quarter = f64::MAX / 4.;
    let n = most.numeric.as_mut().unwrap();
    n.data.end_prior = compose::EndPrior::new(0., quarter).unwrap();
    let said = after(&most, |s| {
        let settings = way(s, numeric(s), &[role::SETTINGS]);
        with_property(s, settings, "end_after", Value::Float(f64::MAX))
    });
    assert!(said.contains("finite post_n + a + b"), "{said}");
}

#[test]
fn an_offer_says_a_domain_and_bounds_that_the_engine_knows() {
    let offering = crate::numeric::sections(true, false);
    let (model, words) = (crate::small::model(), crate::small::words());
    let (mut store, at) = stored(&model, &offering, &words);
    for (want, name, value) in [
        ("no program works on reals", "domain", Value::Text("reals")),
        ("work", "work", Value::Int(-1)),
        ("nobody reads", "teacher", Value::Uint(1)),
    ] {
        let edit = {
            let s = revision(&store, at);
            let offer = way(&s, numeric(&s), &["offers"]);
            plus(&s, offer, name, value)
        };
        let next = edited(&mut store, at, &[edit]);
        let Err(refusal) = open(&store, next) else {
            panic!("{name} = {value:?} opened")
        };
        let said = refusal.to_string();
        assert!(said.contains(want), "{want}: {said}");
    }
}
