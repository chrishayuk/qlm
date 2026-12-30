//! Why a model was not saved or not opened.
use super::schema::label;
use knotrail::ordered2::Failure;
use std::path::PathBuf;

/// The reasons a caller can tell apart. Anything the storage found wrong comes as it said it: a damaged, missing or
/// foreign file, an unknown revision, a branch that has moved on.
#[derive(Debug)]
pub enum Refusal {
    /// The repository, which verifies every byte before the model is read.
    Repository(Failure),
    /// There is something where a new repository was to go. It is left as it was.
    Taken(PathBuf),
    /// A graph operation on an open revision.
    Graph(knotrail::Error),
    /// The revision holds a graph whose first node is this, and no model.
    NotAModel(String),
    /// A part was saved under another meaning than this engine's.
    Meaning {
        part: String,
        saved: String,
        engine: String,
    },
    /// What a part learned from is not recorded, or is recorded for a part the model does not have.
    Provenance(String),
    /// The content does not make a model.
    Content(String),
}

pub type Result<T, E = Refusal> = std::result::Result<T, E>;

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Repository(e) => write!(f, "the repository: {e}"),
            Self::Taken(path) => write!(f, "{} already exists", path.display()),
            Self::Graph(e) => write!(f, "the graph: {e}"),
            Self::NotAModel(found) => {
                write!(f, "the revision holds a {found} and no {}", label::MODEL)
            }
            Self::Meaning {
                part,
                saved,
                engine,
            } => write!(
                f,
                "{part} was saved as {saved}, and this engine runs {engine}"
            ),
            Self::Provenance(e) => write!(f, "provenance: {e}"),
            Self::Content(e) => write!(f, "{e}"),
        }
    }
}
impl std::error::Error for Refusal {}

impl From<Failure> for Refusal {
    fn from(e: Failure) -> Self {
        Self::Repository(e)
    }
}
impl From<knotrail::Error> for Refusal {
    fn from(e: knotrail::Error) -> Self {
        Self::Graph(e)
    }
}
macro_rules! content {
    ($($e:ty),*) => {$(impl From<$e> for Refusal {
        fn from(e: $e) -> Self { Self::Content(e.to_string()) }
    })*};
}
content!(String, &str, serde_json::Error);

/// `n` as the kind of number that `what` holds, or a refusal that names both.
pub fn narrowed<N: Copy + std::fmt::Display, T: TryFrom<N>>(what: &str, n: N) -> Result<T> {
    T::try_from(n).map_err(|_| Refusal::Content(format!("{what} cannot be {n}")))
}
