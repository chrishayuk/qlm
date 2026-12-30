//! Bindings for the open vocabulary (qlm_block::spell): `SpellVocab`.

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

/// The extended vocabulary: the base's ids, then SPELL, EOW and one id per character symbol
/// (`symbols`, a string; characters outside it are refused).
#[pyclass(name = "SpellVocab", module = "qlm", frozen, skip_from_py_object)]
#[derive(Clone)]
pub struct PySpellVocab {
    pub(crate) inner: b::SpellVocab,
}

#[pymethods]
impl PySpellVocab {
    #[new]
    fn new(base: usize, unk: u32, symbols: &str, fallback: usize) -> PyResult<Self> {
        if symbols.contains('^') {
            return Err(PyValueError::new_err(
                "'^' marks the start of a word in n-gram contexts; it cannot be a symbol",
            ));
        }
        Ok(PySpellVocab {
            inner: b::SpellVocab::new(base, unk, symbols.chars().collect(), fallback)
                .map_err(err)?,
        })
    }
    /// [SPELL, c1, ..., ck, EOW] for a word.
    fn spell(&self, word: &str) -> PyResult<Vec<u32>> {
        self.inner.spell(word).map_err(encode_error)
    }
    /// The words spelled in a sequence of extended ids.
    fn spelled_words(&self, ids: Vec<u32>) -> Vec<String> {
        self.inner.spelled_words(&ids)
    }
    /// The symbol index of a character.
    fn symbol(&self, c: char) -> PyResult<usize> {
        self.inner.symbol(c).map_err(encode_error)
    }
    #[getter]
    fn spell_id(&self) -> u32 {
        self.inner.spell_id()
    }
    #[getter]
    fn eow_id(&self) -> u32 {
        self.inner.eow_id()
    }
    #[getter]
    fn first_char_id(&self) -> u32 {
        self.inner.first_char_id()
    }
    #[getter]
    fn n_vocab(&self) -> usize {
        self.inner.len()
    }
    /// Character symbols plus end-of-word.
    #[getter]
    fn n_sym(&self) -> usize {
        self.inner.n_sym()
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add(
        "UnsupportedCharacter",
        m.py().get_type::<UnsupportedCharacter>(),
    )?;
    m.add_class::<PySpellVocab>()?;
    Ok(())
}
