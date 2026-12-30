//! What a word that cannot be spelled raises in Python.

use crate::args::err;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use qlm_block as b;

pyo3::create_exception!(qlm.block, UnsupportedCharacter, PyValueError);

pub(crate) fn encode_error(e: b::spell::EncodeError) -> PyErr {
    match e {
        b::spell::EncodeError::UnsupportedCharacter(_) => {
            UnsupportedCharacter::new_err(e.to_string())
        }
        b::spell::EncodeError::MissingUnknown(_) => err(e),
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add(
        "UnsupportedCharacter",
        m.py().get_type::<UnsupportedCharacter>(),
    )?;
    Ok(())
}
