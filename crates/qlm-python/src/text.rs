//! Bindings for the text layer (qlm_block::spell::TextLayer): `TextLayer`, a checkpoint's text
//! to ids and back ("sentences/1"), closed or open (a checkpoint with a spell section).

use crate::args::err;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use qlm_block as b;

/// Text to ids and back over a base vocabulary (ids 0..V-1; END = V): closed (a word outside it is `<unk>`) or, for a
/// checkpoint with a spell section, open (a word outside it is spelled).
#[pyclass(name = "TextLayer", module = "qlm", frozen)]
pub struct PyTextLayer {
    pub(crate) inner: b::TextLayer,
}

#[pymethods]
impl PyTextLayer {
    /// A closed layer. An open one comes from a checkpoint.
    #[new]
    fn new(vocab: Vec<String>) -> PyResult<Self> {
        Ok(PyTextLayer {
            inner: b::TextLayer::closed(vocab).map_err(err)?,
        })
    }
    /// The tokens of `text` (ts_prep's tokenizer; no sentence ends).
    fn tokens(&self, text: &str) -> Vec<String> {
        self.inner.tokens(text)
    }
    /// The words of `text`, None at each sentence end.
    fn words(&self, text: &str) -> Vec<Option<String>> {
        self.inner
            .words(text)
            .into_iter()
            .map(|w| match w {
                b::TextWord::Word(w) => Some(w),
                b::TextWord::End => None,
            })
            .collect()
    }
    /// Base ids of words (no spelling, no sentence ends): a word outside the vocabulary is
    /// `<unk>`, refused without one.
    fn ids(&self, words: Vec<String>) -> PyResult<Vec<u32>> {
        self.inner.ids(&words).map_err(err)
    }
    /// Text to ids: END after each sentence; a word outside the vocabulary spelled (open) or
    /// `<unk>` (closed).
    fn encode(&self, py: Python<'_>, text: &str) -> PyResult<Vec<u32>> {
        py.detach(|| self.inner.encode(text))
            .map_err(crate::spell::encode_error)
    }
    /// Ids to text: END a line break, spelled words reassembled. An id that names nothing is refused.
    fn decode(&self, py: Python<'_>, ids: Vec<i64>) -> PyResult<String> {
        let one = |t: i64| {
            u32::try_from(t).map_err(|_| {
                let size = self.inner.n_ids();
                PyValueError::new_err(format!(
                    "ids [{t}] are outside 0..{size} (END = {})",
                    self.end()
                ))
            })
        };
        let ids = ids.into_iter().map(one).collect::<PyResult<Vec<u32>>>()?;
        py.detach(|| self.inner.decode(&ids)).map_err(err)
    }
    /// The base id of a word, or None.
    fn id(&self, word: &str) -> Option<u32> {
        self.inner.id(word)
    }
    /// The layer's name ("sentences/1").
    #[getter]
    fn name(&self) -> &str {
        self.inner.name()
    }
    /// The base vocabulary, in id order.
    #[getter]
    fn vocab(&self) -> Vec<String> {
        self.inner.vocab().to_vec()
    }
    /// The sentence end id (V).
    #[getter]
    fn end(&self) -> u32 {
        self.inner.end()
    }
    /// The base's unknown token, or None.
    #[getter]
    fn unk(&self) -> Option<u32> {
        self.inner.unk()
    }
    /// Ids the layer encodes to (V + 1, or the extended vocabulary's size when open).
    #[getter]
    fn n_ids(&self) -> usize {
        self.inner.n_ids()
    }
    /// True with a spell section (an open vocabulary).
    #[getter]
    fn open(&self) -> bool {
        self.inner.spell_vocab().is_some()
    }
    fn __repr__(&self) -> String {
        format!(
            "qlm.block.TextLayer({:?}, {} words, {})",
            self.inner.name(),
            self.inner.vocab().len(),
            if self.open() { "open" } else { "closed" }
        )
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTextLayer>()?;
    Ok(())
}
