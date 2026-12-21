//! The word associations as a stage over a finished checkpoint: what a request declares of them, the text they count, and
//! what provenance says. [`word_associations`] counts them.
use super::super::corpus::{self, encoded};
use super::super::word_associations;
use super::record::{recorded, section};
use super::recount::COUNTED_DOCUMENTS;
use super::request::Split;
use super::{Observer, Refusal, Stage};
use crate::spell::TextLayer;
use crate::WordAssociations;
use encoded::{Encoded, SplitText};
use qlm_format::Checkpoint;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashSet;
use std::sync::Arc;

pub(super) use crate::sections::word_associations::NAME;

/// What the classes are made of, as provenance states it.
const CLASSES_FROM: &str = "the parent's embedding, by k-means";

/// What to count. Every field is required.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Associations {
    /// The splits to count, whole.
    pub text: Vec<Split>,
    pub settings: word_associations::Settings,
    /// The splits a read over the table is fitted on. A document of theirs that `text` also holds is refused: the read
    /// would be fitted on a story its own table counted.
    pub read_text: Vec<Split>,
}

/// Documents of the read's text that the counted text holds too.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Overlap {
    /// By document id.
    pub ids: usize,
    /// By their words, whatever the id. A word outside the vocabulary is the unknown word.
    pub texts: usize,
}

impl std::fmt::Display for Overlap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self { ids, texts } = self;
        write!(
            f,
            "it holds documents a read is fitted on: {ids} by id, {texts} by their words"
        )
    }
}

/// Splits as read, with their documents' ids.
pub(super) struct Text {
    pub encoded: Arc<Encoded>,
    ids: HashSet<u64>,
}

impl Text {
    /// Read `splits`, which may hold none of the documents of `apart`.
    pub fn read(
        splits: &[Split],
        layer: &TextLayer,
        apart: &HashSet<u64>,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Self, Refusal> {
        let sources: Vec<corpus::Source> = splits.iter().map(Split::source).collect();
        let mut ids = apart.clone();
        let encoded = Arc::new(encoded::read(&sources, layer, &mut ids, cancel)?);
        ids.retain(|id| !apart.contains(id));
        Ok(Self { encoded, ids })
    }

    fn overlap(&self, other: &Self) -> Overlap {
        let words: HashSet<&[u32]> = other.encoded.documents.iter().collect();
        let documents = self.encoded.documents.iter();
        Overlap {
            ids: other.ids.intersection(&self.ids).count(),
            texts: documents.filter(|d| words.contains(d)).count(),
        }
    }
}

/// The stage, read and checked.
pub(super) struct Prepared {
    asked: Associations,
    text: Arc<Encoded>,
}

impl Prepared {
    pub fn new(
        asked: Associations,
        text: Text,
        layer: &TextLayer,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Self, Refusal> {
        let overlap = text.overlap(&Text::read(
            &asked.read_text,
            layer,
            &HashSet::new(),
            cancel,
        )?);
        if overlap != Overlap::default() {
            return Err(Refusal::Overlap(overlap));
        }
        Ok(Self {
            asked,
            text: text.encoded,
        })
    }

    pub fn splits(&self) -> &[SplitText] {
        &self.text.splits
    }

    /// The table and its provenance.
    pub fn fit(
        self,
        parent: &Checkpoint,
        observer: Observer,
    ) -> Result<(WordAssociations, Value), Refusal> {
        observer.start(Stage::WordAssociations)?;
        let docs: Vec<&[u32]> = self.text.documents.iter().collect();
        let settings = &self.asked.settings;
        let counted = word_associations::fit(parent, &docs, settings, observer.cancel)?;
        let records = |splits: &[Split]| splits.iter().map(Split::record).collect::<Value>();
        let made = json!({
            "settings": recorded(settings), "identity": crate::lexical::FORM, "classes_from": CLASSES_FROM,
            "counted": {"rule": COUNTED_DOCUMENTS, "documents": docs.len(), "splits": self.text.splits},
            "measured": counted.measured(), "read_text": records(&self.asked.read_text),
        });
        observer.done(Stage::WordAssociations, counted.measured());
        Ok((counted.table, section(&records(&self.asked.text), made)))
    }
}
