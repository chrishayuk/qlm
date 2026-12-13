//! `config.execution_contracts` (version 1, feature `execution-contracts/1`): the execution contracts of the
//! checkpoint's acquired programs and their evidence, exactly [`crate::execution_contracts::ExecutionContracts`]'s
//! JSON form (documented there). It needs the `capabilities` section: every program it names must be in the
//! library, and every contract must resolve against the program it is for. A checkpoint without the section
//! loads exactly as before.

use crate::execution_contracts::ExecutionContracts;
use crate::model_library::ModelLibrary;
use qlm_format::{Error, Result};
use serde_json::Value;

pub(super) const NAME: &str = "execution_contracts";

pub(super) fn to_section(c: &ExecutionContracts) -> Value {
    c.to_json()
}

pub(super) fn from_section(
    v: &Value,
    library: Option<&ModelLibrary>,
) -> Result<ExecutionContracts> {
    let e = |e: String| Error::Format(format!("config.{NAME}: {e}"));
    let library = library.ok_or_else(|| e("needs the capabilities section".into()))?;
    ExecutionContracts::from_json(v, library).map_err(e)
}
