//! What a model that a command made says of its making: the entry point's own name, and the model it was made from.
use super::{
    small::{model, words},
    tools::provenance,
};
use qlm_block::{
    saved::{name_of, EntryPoint, Made, Maker},
    Sections,
};
use std::collections::BTreeSet;

const EVERY: [EntryPoint; 8] = [
    EntryPoint::ReuseTask,
    EntryPoint::ClauseTask,
    EntryPoint::SelectedTask,
    EntryPoint::FitCommand,
    EntryPoint::RecountCommand,
    EntryPoint::AcquireCommand,
    EntryPoint::AcquisitionApi,
    EntryPoint::GraphCalls,
];
fn maker(by: EntryPoint) -> Maker<'static> {
    Maker {
        by,
        engine: [7; 32],
        created: "2026-12-30T00:00:00Z",
    }
}
#[test]
fn a_model_names_the_entry_point_that_made_it_and_the_model_it_came_from() {
    let p = provenance(&Sections::default());
    let made = Made {
        model: model(),
        sections: Sections::default(),
        words: words(),
        records: p.records,
        population: p.population,
        label: None,
        earlier: vec![],
    };
    let names: BTreeSet<_> = EVERY.iter().map(|by| by.name()).collect();
    assert_eq!(names.len(), EVERY.len());
    let all: Vec<_> = (EVERY.into_iter())
        .map(|by| made.unsaved(maker(by)).unwrap())
        .collect();
    let ids: BTreeSet<_> = all.iter().map(|o| o.model.id.clone()).collect();
    assert_eq!(ids.len(), EVERY.len(), "another maker, another revision");
    for (by, o) in EVERY.iter().zip(&all) {
        assert_eq!(o.provenance.entry_point, by.name());
        assert_eq!(o.provenance.engine, [7; 32]);
        assert!(o.provenance.earlier.is_empty());
    }
    let first = &all[3];
    let again = Made::over(first)
        .unsaved(maker(EntryPoint::RecountCommand))
        .unwrap();
    assert_eq!(
        again.provenance.entry_point,
        EntryPoint::RecountCommand.name()
    );
    let [step] = &again.provenance.earlier[..] else {
        panic!("one step")
    };
    assert_eq!(step["model"], first.model.id);
    assert_eq!(step["entry_point"], EntryPoint::FitCommand.name());
    assert_eq!(step["engine_sha256"], name_of(&[7; 32]));
}
