//! A model as a revision of a Knotrail repository (`qlm_block::saved`): each part of a freshly made model comes back
//! with the same content and the same probabilities, a change in the saved graph changes what the model says, and what
//! is damaged, foreign, incomplete or unknown is refused by name.
#[path = "../common/mod.rs"]
mod common;

mod base;
mod broken;
mod cold;
mod composed;
mod damage;
mod extremes;
mod forms;
mod history;
mod leftovers;
mod library;
mod made;
mod meanings;
mod numeric;
mod occurrences;
mod programs;
mod provenance;
mod refusals;
mod sections;
mod settings;
mod small;
mod steps;
mod tools;
