//! A model with every section: what comes back, and which combinations and values are refused.
pub mod made;
mod numeric;
mod refused;
mod slots;
mod whole;

use crate::common::reopened;
use qlm_block::{saved, Sections};

/// These sections after saving and opening the model that has them.
fn reopen(sections: &Sections) -> saved::Result<Sections> {
    let opened = reopened::reopened(&made::model(), sections, &made::words())?;
    Ok(opened.sections)
}
