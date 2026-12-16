//! Bindings for the text layer (qlm_block::spell::TextLayer): `TextLayer`, a checkpoint's text
//! to ids and back ("sentences/1"), closed or open (with a spell section's `SpellVocab`).

use crate::args::err;
use crate::spell::PySpellVocab;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use qlm_block as b;

/// Text to ids and back over a base vocabulary (`vocab`, ids 0..V-1; END = V): closed (a word
/// outside it is `<unk>`) or, with `spell` (the spell section's token extension), open (a word
/// outside it is spelled). `text` names the layer (the spell section's `text`).
#[pyclass(name = "TextLayer", module = "qlm", frozen)]
pub struct PyTextLayer {
    pub(crate) inner: b::TextLayer,
}

/// A `segmentation` section's JSON (a dict) read and checked (qlm_block::sections::segmentation::from_section).
pub(crate) fn segmentation_of(
    py: Python<'_>,
    d: &Bound<'_, PyAny>,
) -> PyResult<b::sections::SegmentationSection> {
    let v = crate::from_py_json(py, d)?;
    b::sections::segmentation::from_section(&v).map_err(err)
}

#[pymethods]
impl PyTextLayer {
    /// `segmentation` (a `segmentation` section's JSON) sets how text is cut into tokens; `text/1` without it.
    #[new]
    #[pyo3(signature = (vocab, spell=None, text=b::spell::SENTENCES_1, segmentation=None))]
    fn new(
        py: Python<'_>,
        vocab: Vec<String>,
        spell: Option<PyRef<'_, PySpellVocab>>,
        text: &str,
        segmentation: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let inner = match spell {
            Some(s) => b::TextLayer::open(vocab, s.inner.clone(), text),
            None if text == b::spell::SENTENCES_1 => b::TextLayer::closed(vocab),
            None => Err(format!(
                "text layer {text:?}: a closed vocabulary is \"sentences/1\""
            )),
        }
        .map_err(err)?;
        let inner = match segmentation {
            Some(d) => inner
                .with_segmentation(segmentation_of(py, d)?)
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
            None => inner,
        };
        Ok(PyTextLayer { inner })
    }
    /// How the layer cuts text into tokens: the checkpoint's `segmentation` section (its JSON), `text/1` without one.
    #[getter]
    fn segmentation(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::to_py_json(
            py,
            &b::sections::segmentation::to_section(self.inner.segmentation()),
        )
    }
    /// The tokens of `text` (the layer's segmentation; no sentence ends).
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
        py.detach(|| self.inner.encode(text)).map_err(err)
    }
    /// Ids to text: END a line break, spelled words reassembled. Closed: every id in 0..=END.
    /// Open: ids that are neither base ids nor part of a spelled word are skipped; negative
    /// ids are refused.
    fn decode(&self, py: Python<'_>, ids: Vec<i64>) -> PyResult<String> {
        let end = self.inner.end() as i64;
        let ids: Vec<u32> = if self.inner.spell_vocab().is_some() {
            if let Some(t) = ids.iter().find(|&&t| t < 0) {
                return Err(PyValueError::new_err(format!("id {t} is negative")));
            }
            ids.iter().filter_map(|&t| u32::try_from(t).ok()).collect()
        } else {
            let bad: Vec<i64> = ids
                .iter()
                .copied()
                .filter(|&t| !(0..=end).contains(&t))
                .take(5)
                .collect();
            if !bad.is_empty() {
                return Err(PyValueError::new_err(format!(
                    "ids {bad:?} are outside 0..{end} (END = {end})"
                )));
            }
            ids.iter().map(|&t| t as u32).collect()
        };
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
            "qlm.TextLayer({:?}, {} words, {})",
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
