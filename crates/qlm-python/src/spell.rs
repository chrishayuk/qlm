//! Bindings for the open vocabulary (qlm_block::spell): `SpellVocab`, `CharNgram`,
//! `SpellSession`.

use crate::args::err;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use qlm_block as b;
use std::collections::HashMap;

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

fn context(v: &b::SpellVocab, s: &str) -> PyResult<Vec<u16>> {
    s.chars()
        .map(|c| {
            if c == '^' {
                Ok(b::CharNgram::BOW)
            } else {
                v.symbol(c).map(|k| k as u16).map_err(encode_error)
            }
        })
        .collect()
}

/// Witten-Bell character n-gram tables over a vocabulary's symbols.
#[pyclass(name = "CharNgram", module = "qlm", frozen, skip_from_py_object)]
#[derive(Clone)]
pub struct PyCharNgram {
    pub(crate) inner: b::CharNgram,
    pub(crate) vocab: b::SpellVocab,
}

#[pymethods]
impl PyCharNgram {
    /// Count the tables from word spellings (each with weight 1 unless `weights` is given).
    #[staticmethod]
    #[pyo3(signature = (words, order, vocab, weights=None))]
    fn count(
        words: Vec<String>,
        order: usize,
        vocab: &PySpellVocab,
        weights: Option<Vec<f64>>,
    ) -> PyResult<Self> {
        let w = weights.unwrap_or_else(|| vec![1.0; words.len()]);
        if w.len() != words.len() {
            return Err(PyValueError::new_err("one weight per word"));
        }
        let v = &vocab.inner;
        let ws: Vec<(Vec<u16>, f64)> = words
            .iter()
            .zip(w)
            .map(|(s, n)| {
                Ok((
                    s.chars()
                        .map(|c| v.symbol(c).map(|k| k as u16))
                        .collect::<Result<_, _>>()
                        .map_err(encode_error)?,
                    n,
                ))
            })
            .collect::<PyResult<_>>()?;
        Ok(PyCharNgram {
            inner: b::CharNgram::count(&ws, order, v.n_sym()).map_err(err)?,
            vocab: v.clone(),
        })
    }

    /// Tables as given: {context string ('^' starts a word): counts over n_sym symbols}.
    #[staticmethod]
    fn from_tables(
        order: usize,
        vocab: &PySpellVocab,
        tables: HashMap<String, PyReadonlyArray1<'_, f64>>,
    ) -> PyResult<Self> {
        let v = &vocab.inner;
        let mut entries = Vec::with_capacity(tables.len());
        for (k, c) in tables {
            entries.push((context(v, &k)?, c.as_array().to_vec()));
        }
        Ok(PyCharNgram {
            inner: b::CharNgram::from_tables(order, v.n_sym(), entries).map_err(err)?,
            vocab: v.clone(),
        })
    }

    /// P(symbol | start of word + prefix) over the n_sym symbols (end-of-word last).
    fn cond<'py>(&self, py: Python<'py>, prefix: &str) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let p: Vec<u16> = prefix
            .chars()
            .map(|c| self.vocab.symbol(c).map(|k| k as u16))
            .collect::<Result<_, _>>()
            .map_err(encode_error)?;
        Ok(self.inner.cond(&p).into_pyarray(py))
    }

    /// {context string: counts}.
    fn tables<'py>(&self, py: Python<'py>) -> HashMap<String, Bound<'py, PyArray1<f64>>> {
        self.inner
            .entries()
            .map(|(k, c)| {
                let s: String = k
                    .iter()
                    .map(|&x| {
                        if x == b::CharNgram::BOW {
                            '^'
                        } else {
                            self.vocab.symbols[x as usize]
                        }
                    })
                    .collect();
                (s, c.clone().into_pyarray(py))
            })
            .collect()
    }

    #[getter]
    fn nbytes(&self) -> usize {
        self.inner.nbytes()
    }
    fn __len__(&self) -> usize {
        self.inner.len()
    }
}

/// A document's open-vocabulary session over a base model: word mode (pass base
/// log-probabilities to next_log_probs) and spelling mode; push returns the token to push to
/// the base model, or None. max_tokens counts extended ids, including SPELL and EOW.
#[pyclass(name = "SpellSession", module = "qlm", unsendable)]
pub struct PySpellSession {
    pub(crate) inner: b::SpellSession,
}

#[pymethods]
impl PySpellSession {
    #[new]
    #[pyo3(signature = (vocab, ngram, *, lam, half, beta, max_len, max_tokens))]
    fn new(
        vocab: &PySpellVocab,
        ngram: &PyCharNgram,
        lam: f64,
        half: f64,
        beta: f64,
        max_len: usize,
        max_tokens: usize,
    ) -> PyResult<Self> {
        let p = b::SpellParams {
            lam,
            half,
            beta,
            max_len,
        };
        Ok(PySpellSession {
            inner: b::SpellSession::new(vocab.inner.clone(), ngram.inner.clone(), p, max_tokens)
                .map_err(err)?,
        })
    }

    #[pyo3(signature = (base_lp=None))]
    fn next_log_probs<'py>(
        &mut self,
        py: Python<'py>,
        base_lp: Option<PyReadonlyArray1<'_, f64>>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let lp = match &base_lp {
            Some(a) => Some(a.as_slice().map_err(err)?),
            None => None,
        };
        Ok(self.inner.next_log_probs(lp).map_err(err)?.into_pyarray(py))
    }

    #[pyo3(signature = (tok, base_lp=None))]
    fn push(
        &mut self,
        tok: u32,
        base_lp: Option<PyReadonlyArray1<'_, f64>>,
    ) -> PyResult<Option<u32>> {
        let lp = match &base_lp {
            Some(a) => Some(a.as_slice().map_err(err)?),
            None => None,
        };
        self.inner.push(tok, lp).map_err(err)
    }

    #[getter]
    fn spelling(&self) -> bool {
        self.inner.spelling()
    }
    /// [(spelling, occurrences)] remembered in this document.
    #[getter]
    fn remembered(&self) -> Vec<(String, usize)> {
        self.inner.remembered()
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add(
        "UnsupportedCharacter",
        m.py().get_type::<UnsupportedCharacter>(),
    )?;
    m.add_class::<PySpellVocab>()?;
    m.add_class::<PyCharNgram>()?;
    m.add_class::<PySpellSession>()?;
    Ok(())
}
