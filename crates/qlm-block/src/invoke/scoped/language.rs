//! Bind one explicit program graph section to its model.
use super::*;
use crate::saved::{digest_of, name_of, Made, Opened};
use crate::{ModelLibrary, TextLayer};
use qlm_format::Checkpoint;
use serde_json::{json, Value as Json};

const WRITER: &str = "graph composition/1";

/// Keep the verified source with the immutable declaration. Never infer it
/// from the session's caller-supplied reporting label. A new declaration
/// can execute only after it has been saved and reopened.
#[derive(Clone, Debug, PartialEq)]
pub struct Declaration {
    payload: Json,
    origin: Option<String>,
    library: String,
}
impl Declaration {
    pub(crate) fn loaded(payload: &Json, ck: &Checkpoint) -> qlm_format::Result<Self> {
        // The source is a declaration about provenance, not a signature.
        // Require the same recorded source for the base, library and wiring.
        let required = ck.requires()?;
        if required.len() != 2
            || !required.iter().any(|r| r == "capabilities/1")
            || !required.iter().any(|r| r == "graph-calls/1")
        {
            return Err(qlm_format::Error::Format(
                "unexpected graph feature set".into(),
            ));
        }
        let p = ck.provenance();
        let model = &p["model"];
        let graph = &p["sections"]["graph_calls"];
        let source = &model["sources"][0];
        let digest = |s: &str| {
            s.len() == 64
                && s.bytes()
                    .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
        };
        let writer = WRITER;
        if p["entry_point"] != writer
            || model["writer"] != writer
            || graph["writer"] != writer
            || !p["sections_base"].as_str().is_some_and(digest)
            || p["sections"]["capabilities"] != *graph
            || model["sources"] != graph["sources"]
            || !model["sources"].as_array().is_some_and(|s| s.len() == 1)
            || !source["sha256"].as_str().is_some_and(digest)
            || !source["path"]
                .as_str()
                .and_then(|s| s.strip_suffix("/manifest.json"))
                .is_some_and(digest)
            || source["path"]
                .as_str()
                .and_then(|s| s.strip_suffix("/manifest.json"))
                != p["sections_base"].as_str()
            || !p["engine_revision"].as_str().is_some_and(|s| !s.is_empty())
            || graph["engine_revision"] != p["engine_revision"]
        {
            return Err(qlm_format::Error::Format(
                "incomplete or inconsistent graph provenance".into(),
            ));
        }
        Self::from_parent(payload, ck, Some(ck.id.clone()))
    }
    fn from_parent(
        payload: &Json,
        ck: &Checkpoint,
        origin: Option<String>,
    ) -> qlm_format::Result<Self> {
        let library = ck
            .config("capabilities")
            .ok_or_else(|| qlm_format::Error::Format("missing graph library".into()))?;
        let identity = qlm_format::sha256_hex(qlm_format::canonical(library)?.as_bytes());
        Ok(Self {
            payload: payload.clone(),
            origin,
            library: identity,
        })
    }
    /// The declaration as a saved model holds it: what it says, the library it is wired over, and the saved model
    /// (`origin`) it came from. A declaration that is not saved yet has none.
    pub(crate) fn over(
        payload: Json,
        library: &ModelLibrary,
        origin: Option<String>,
    ) -> qlm_format::Result<Self> {
        Ok(Self {
            payload,
            origin,
            library: crate::sections::library_identity(library)?,
        })
    }
    pub(crate) fn payload(&self) -> &Json {
        &self.payload
    }
    pub(crate) fn origin(&self) -> Option<&str> {
        self.origin.as_deref()
    }
}

#[derive(Clone, Debug)]
pub(crate) struct GraphCalls {
    pub(crate) declaration: Declaration,
    pub(crate) limit: usize,
}
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Calls {
    version: u32,
    input: String,
    vocabulary: String,
    text: String,
    ordinal: feedback::Map,
    wiring: wiring::Declaration,
    views: Vec<wiring::View>,
    select: Option<choice::Select>,
}
fn vocabulary_id(vocab: &[String]) -> String {
    let mut h = ContentHasher::new("graph-vocabulary/1");
    h.n(vocab.len() as u64);
    for word in vocab {
        h.text(word)
    }
    h.finish().to_string()
}
impl GraphCalls {
    pub(crate) fn check_vocabulary(&self, vocab: &[String]) -> Result<(), String> {
        if self.declaration.payload["vocabulary"] != vocabulary_id(vocab) {
            return Err("graph vocabulary mismatch".into());
        }
        Ok(())
    }
}
pub(crate) fn bind(
    declaration: &Declaration,
    vocab: &[String],
    library: Option<&ModelLibrary>,
) -> Result<(GraphCalls, Vec<Entry>), String> {
    let library = library.ok_or("missing graph library")?;
    let body = declaration.payload();
    if crate::sections::library_identity(library).map_err(|e| e.to_string())? != declaration.library
    {
        return Err("graph library differs from its source".into());
    }
    if library.execution_contracts().is_some()
        || !body["wiring"].is_object()
        || body.get("select").is_some_and(Json::is_null)
    {
        return Err("unsupported graph declaration".into());
    }
    let mut data = body.clone();
    opening::Opening::decode(&mut data)?;
    let cfg: Calls = serde_json::from_value(data).map_err(|e| e.to_string())?;
    let offset = cfg.ordinal.opening;
    let layout = &cfg.wiring.layout;
    // At gain one the other outcomes have -infinity log probability.
    // The ordinary JSON response encodes non-finite floats as null.
    if cfg.wiring.gain_per_mille == 1000 {
        return Err("graph output requires finite log probabilities".into());
    }
    if cfg.version != 1
        || cfg.input != "observed-word-pairs-and-one-output/1"
        || cfg.text != TextLayer::DOCUMENT_1
        || cfg.views.is_empty()
        || !(2..=256).contains(&vocab.len())
        || vocab.last().unwrap() != crate::occurrence::RESIDUAL
        || cfg.vocabulary != vocabulary_id(vocab)
        || offset.token as usize >= vocab.len() - 1
        || layout.start as usize >= vocab.len() - 1
    {
        return Err("invalid graph text, views or anchor".into());
    }
    let graph = GraphCalls {
        declaration: declaration.clone(),
        limit: layout.limit,
    };
    let ops = wiring::lower(
        cfg.wiring,
        library,
        &cfg.views,
        cfg.select,
        cfg.ordinal,
        (vocab.len() - 1) as u32,
    )?;
    Ok((graph, observed::placed(ops)?))
}

/// A supplied composition over a finished model that has programs. The programs, the base and the vocabulary stay as
/// they are. Replacing the wiring makes a new model, never an edit of a live session. The parent has programs alone, or
/// an earlier composition of them, which the new one replaces.
pub fn compose(parent: &Opened, declaration: &Json) -> crate::saved::Result<Made> {
    let mut made = Made::over(parent);
    let sections = &mut made.sections;
    let library =
        (sections.capabilities.as_ref()).ok_or("graph calls need a model with programs")?;
    let calls = Declaration::over(declaration.clone(), library, None)?;
    sections.graph_calls = Some(calls);
    sections.check()?;
    let text = TextLayer::for_sections(made.words.clone(), sections)?;
    crate::compose::Composition::from_sections(sections.clone(), text.vocab())?;
    let sha256 = name_of(&digest_of(qlm_format::canonical(declaration)?.as_bytes()));
    let record = json!({"writer": WRITER, "sources": [{"path": "declaration", "sha256": sha256}]});
    made.learned(crate::saved::schema::role::GRAPH_CALLS, &record)?;
    made.population = digest_of(
        json!([name_of(&made.population), sha256])
            .to_string()
            .as_bytes(),
    );
    Ok(made)
}
