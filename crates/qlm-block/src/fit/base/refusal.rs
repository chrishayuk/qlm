//! Why a base-model fit was refused.
use super::super::{
    corpus, embed::EmbedError, native, relevance::RelevanceError, word_associations,
};
use super::associations::Overlap;
use super::parent::Unfit;
use super::recount::{Fixed, Undeclared};
use super::request::Unbuildable;
use super::Stage;
use crate::exact::DocumentError;

#[derive(Debug)]
pub enum Refusal {
    /// The request is not the declared form: a field is missing, unknown or of the wrong kind.
    Request(serde_json::Error),
    Shape(Unbuildable),
    /// The named checkpoint cannot be the parent this request needs.
    Parent(Unfit),
    /// The parent's exact memory cannot be replaced.
    Fixed(Fixed),
    /// The request over a parent is not whole.
    Undeclared(Undeclared),
    /// The text to count holds documents a read is fitted on.
    Overlap(Overlap),
    /// The caller asked to stop. Nothing is written.
    Cancelled(Stage),
    Corpus(corpus::Refusal),
    /// The two readings of the sources disagree on the vocabulary.
    Vocabulary,
    Embedding(EmbedError),
    Relevance(RelevanceError),
    Memory(DocumentError),
    WordAssociations(word_associations::Refusal),
    Fit(Stage, native::Refusal),
    Format(qlm_format::Error),
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Request(e) => write!(f, "request: {e}"),
            Self::Shape(e) => write!(f, "model: {e}"),
            Self::Parent(e) => write!(f, "parent: {e}"),
            Self::Fixed(e) => write!(f, "the parent's exact memory: {e}"),
            Self::Undeclared(e) => write!(f, "request: {e}"),
            Self::Overlap(e) => write!(f, "the counted text: {e}"),
            Self::Cancelled(stage) => write!(f, "cancelled during {}", stage.name()),
            Self::Corpus(e) => write!(f, "corpus: {e:?}"),
            Self::Vocabulary => write!(f, "corpus: the sources changed between two readings"),
            Self::Embedding(e) => write!(f, "embedding: {e}"),
            Self::Relevance(e) => write!(f, "relevance: {e}"),
            Self::Memory(e) => write!(f, "exact memory: {e}"),
            Self::WordAssociations(e) => write!(f, "word associations: {e}"),
            Self::Fit(stage, e) => write!(f, "{}: {e:?}", stage.name()),
            Self::Format(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for Refusal {}

impl Refusal {
    /// A refusal of an optimised stage. Every cancellation has one form, whichever stage it reaches.
    pub(super) fn of(stage: Stage) -> impl Fn(native::Refusal) -> Self {
        move |e| match e {
            native::Refusal::Cancelled => Self::Cancelled(stage),
            e => Self::Fit(stage, e),
        }
    }
}

impl From<corpus::Refusal> for Refusal {
    fn from(e: corpus::Refusal) -> Self {
        match e {
            corpus::Refusal::Cancelled => Self::Cancelled(Stage::Corpus),
            e => Self::Corpus(e),
        }
    }
}

impl From<EmbedError> for Refusal {
    fn from(e: EmbedError) -> Self {
        Self::Embedding(e)
    }
}

impl From<RelevanceError> for Refusal {
    fn from(e: RelevanceError) -> Self {
        Self::Relevance(e)
    }
}

impl From<DocumentError> for Refusal {
    fn from(e: DocumentError) -> Self {
        match e {
            DocumentError::Cancelled => Self::Cancelled(Stage::ExactMemory),
            e => Self::Memory(e),
        }
    }
}

impl From<word_associations::Refusal> for Refusal {
    fn from(e: word_associations::Refusal) -> Self {
        match e {
            word_associations::Refusal::Cancelled => Self::Cancelled(Stage::WordAssociations),
            e => Self::WordAssociations(e),
        }
    }
}

impl From<qlm_format::Error> for Refusal {
    fn from(e: qlm_format::Error) -> Self {
        Self::Format(e)
    }
}
