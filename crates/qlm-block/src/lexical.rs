//! **Lexical identity**: what makes two occurrences the same word.
//!
//! Every Token whose word is known has exactly one [`FORM`] edge, to a node of [`NodeKind::Form`]. A word of the
//! vocabulary has a form that names its entry in the model graph; a surface outside the vocabulary has a form of the
//! session's own graph that carries the surface. Readers compare form nodes ([`form_of`], [`same_form`]). They never
//! compare word ids, so two different words that share the unknown id never match, and no reader asks which class a
//! form is of.
//!
//! - **One resolver.** [`TextLayer::lexical`] (a segmented word) and [`TextLayer::lexical_of_ids`] (what encoding made
//!   of one) give the identity. The checkpoint's own text policy ([`TextLayer::tokens`], used for acquisition and for
//!   live text) is the only canonicalisation: under `sentences/1` case variants share a form, under `document/1` they do
//!   not. A surface the policy did not produce is refused, never folded a second way here.
//! - **One writer.** [`write_occurrence`] finds or adds the form and links the Token, or moves the link when the word
//!   changed, in one write list. No other writer can add a form or touch the edge.
//! - **Unresolved is an outcome.** An occurrence known only as the shared unknown row has no identity
//!   ([`Unresolved::SharedUnknown`]) and gets no edge. That row stays what it is: a statistical prior.
//! - **A form is not a referent.** Two people of one name share a form and stay two mentions: a form is not a kind an
//!   identity candidate can have ([`crate::cycle::identity::CANDIDATE_KINDS`]).
//! - **No map.** Forms are addressed as the set of Form nodes on the graph; nothing beside the graph holds them.

use crate::cycle::{write_occurrence_lists, GraphWrite, Place, WriteRefusal};
use crate::sections::Sections;
use crate::spell::TextLayer;
use qlm_alu::Value;
use qlm_program::template::ContentHasher;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Graph, Mode, ModelRef, NodeKind, Provenance};
use std::sync::Arc;

/// The relation from an occurrence (Token) to its form.
pub const FORM: &str = "lexical.form";
/// The attribute saying whether a form is in use: absent until it is first retired ([`retirement`]).
pub const FORM_STATE: &str = "lexical.state";
const IN_USE: u64 = 0;
/// The attribute of a Token written without a form: why its word had no identity ([`cause`]).
pub const CAUSE: &str = "lexical.unresolved";
/// The domain of a vocabulary entry's content name.
const ENTRY_DOMAIN: &str = "qlm-vocabulary-entry/1";

/// The identity of a word: its vocabulary entry, or its surface when the vocabulary has none. Made only by the text
/// layer's resolver or from an entry's id.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LexicalIdentity(Class);

#[derive(Clone, Debug, PartialEq, Eq)]
enum Class {
    Entry(ModelRef),
    Surface(String),
}

impl LexicalIdentity {
    /// The word of vocabulary entry `id`. The caller knows it is not the shared unknown row.
    pub(crate) fn entry(id: u32) -> Self {
        Self(Class::Entry(vocabulary_entry(id)))
    }
    /// A surface no text layer has checked.
    #[cfg(test)]
    pub(crate) fn unchecked_surface(word: &str) -> Self {
        Self(Class::Surface(word.into()))
    }
    pub(crate) fn model_ref(&self) -> Option<ModelRef> {
        match &self.0 {
            Class::Entry(r) => Some(*r),
            Class::Surface(_) => None,
        }
    }
    pub(crate) fn surface(&self) -> Option<&str> {
        match &self.0 {
            Class::Entry(_) => None,
            Class::Surface(s) => Some(s),
        }
    }
    fn is_of(&self, g: &Graph, form: NodeId) -> bool {
        g.model_ref(form) == self.model_ref() && g.surface(form) == self.surface()
    }
}

/// The model-graph name of vocabulary entry `id`: row `id` of the frozen model the graph was made for (the
/// checkpoint's own hash names the model).
pub fn vocabulary_entry(id: u32) -> ModelRef {
    let mut h = ContentHasher::new(ENTRY_DOMAIN);
    h.n(id.into());
    ModelRef(h.finish().bytes())
}

/// Which row of the vocabulary each entry's form names: the frozen index a reader turns a form into an outcome with.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Rows(std::collections::BTreeMap<ModelRef, u32>);

impl Rows {
    /// The index of a vocabulary of `width` rows.
    pub fn of(width: usize) -> Self {
        Self(
            (0..width as u32)
                .map(|id| (vocabulary_entry(id), id))
                .collect(),
        )
    }
    pub fn len(&self) -> usize {
        self.0.len()
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    /// The row of `form`; none for a word outside the vocabulary.
    pub fn row(&self, g: &Graph, form: NodeId) -> Option<u32> {
        self.0.get(&g.model_ref(form)?).copied()
    }
}

/// How a session resolves the words it writes: the checkpoint's text layer, or the entry ids alone where a
/// composition was made without a vocabulary.
#[derive(Clone, Debug)]
pub enum Lexicon {
    Text(Arc<TextLayer>),
    Entries { unknown: Option<u32> },
}

/// Why a checkpoint gives no lexicon: it is refused at load.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LexiconError {
    /// The checkpoint's configured unknown id is not the row its vocabulary shares among unknown words
    /// (`vocabulary`; `None`: it names none).
    UnknownRow {
        configured: u32,
        vocabulary: Option<u32>,
    },
    /// The vocabulary and the sections make no text layer (the layer's own refusal).
    TextLayer(String),
}

impl std::fmt::Display for LexiconError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownRow {
                configured,
                vocabulary: Some(row),
            } => write!(
                f,
                "the configured unknown id is {configured}, the vocabulary's shared unknown row is {row}"
            ),
            Self::UnknownRow { configured, .. } => write!(
                f,
                "the configured unknown id is {configured}, the vocabulary names no shared unknown row"
            ),
            Self::TextLayer(e) => f.write_str(e),
        }
    }
}

impl std::error::Error for LexiconError {}

impl Lexicon {
    /// The lexicon of a checkpoint. Its configured unknown id and its vocabulary must name the same row: under two
    /// definitions of it, unknown words would take one identity and match.
    pub fn for_sections(vocab: &[String], s: &Sections) -> Result<Self, LexiconError> {
        if let Some(configured) = s.spell.as_ref().map(|s| s.vocab.unk) {
            let vocabulary = crate::spell::unknown_row(vocab);
            if vocabulary != Some(configured) {
                return Err(LexiconError::UnknownRow {
                    configured,
                    vocabulary,
                });
            }
        }
        let layer = TextLayer::for_sections(vocab.to_vec(), s).map_err(LexiconError::TextLayer)?;
        Ok(Self::Text(Arc::new(layer)))
    }

    /// The identity of base id `id`.
    pub fn of_id(&self, id: u32) -> Result<LexicalIdentity, Unresolved> {
        match self {
            Self::Text(layer) => layer.lexical_of_ids(&[id]),
            Self::Entries { unknown } if *unknown == Some(id) => Err(Unresolved::SharedUnknown),
            Self::Entries { .. } => Ok(LexicalIdentity::entry(id)),
        }
    }

    /// The identity of a spelled word.
    pub fn of_surface(&self, word: &str) -> Result<LexicalIdentity, Unresolved> {
        match self {
            Self::Text(layer) => layer.lexical(word),
            Self::Entries { .. } => Err(Unresolved::NoTextPolicy),
        }
    }
}

/// Why an occurrence, a word or its ids have no lexical identity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Unresolved {
    /// Only the shared unknown row is known: which word it was is not.
    SharedUnknown,
    /// A surface the checkpoint's text policy does not produce.
    NotCanonical(String),
    /// A spelled word where the composition has no vocabulary or text policy to resolve it with.
    NoTextPolicy,
    /// Ids that are not one base word and not one whole spelled word.
    NotOneWord,
    /// The node is not a Token.
    NotAnOccurrence(NodeId),
    /// The Token has no form edge.
    NoForm(NodeId),
    /// The Token's form edges are not one edge to a Form node.
    Malformed(NodeId),
}

impl std::fmt::Display for Unresolved {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::SharedUnknown => write!(f, "only the shared unknown row is known"),
            Self::NotCanonical(s) => write!(f, "{s:?} is not a surface of the text policy"),
            Self::NoTextPolicy => write!(f, "no text policy to resolve a spelled word with"),
            Self::NotOneWord => write!(f, "the ids are not one word"),
            Self::NotAnOccurrence(n) => write!(f, "node {n} is not a Token"),
            Self::NoForm(n) => write!(f, "Token {n} has no lexical form"),
            Self::Malformed(n) => write!(f, "Token {n} does not have exactly one lexical form"),
        }
    }
}

impl std::error::Error for Unresolved {}

/// The caller's bounds on a graph's forms, beside its node and edge budgets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FormLimits {
    pub max_forms: usize,
    /// UTF-8 bytes of every form's surface together.
    pub max_surface_bytes: usize,
}

/// UTF-8 bytes one pushed id can add to a surface: a spelled word takes an id per character.
const BYTES_PER_ID: usize = char::MAX.len_utf8();
/// Edges a Token holds for its form.
pub const FORM_EDGES: usize = 1;

impl FormLimits {
    /// The most a document of `max_tokens` pushed ids can need: one form per id.
    pub fn for_document(max_tokens: usize) -> Self {
        Self {
            max_forms: max_tokens,
            max_surface_bytes: max_tokens.saturating_mul(BYTES_PER_ID),
        }
    }
}

/// Why an occurrence was not linked (nothing was written).
#[derive(Clone, Debug, PartialEq)]
pub enum FormRefusal {
    Forms {
        limit: usize,
    },
    SurfaceBytes {
        limit: usize,
    },
    NotAnOccurrence(NodeId),
    /// The Token's existing form edges are malformed.
    Unresolved(Unresolved),
    Write(WriteRefusal),
}

impl std::fmt::Display for FormRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Forms { limit } => write!(f, "budget: more than {limit} lexical forms"),
            Self::SurfaceBytes { limit } => {
                write!(f, "budget: more than {limit} bytes of lexical surfaces")
            }
            Self::NotAnOccurrence(n) => write!(f, "node {n} is not a Token"),
            Self::Unresolved(e) => write!(f, "{e}"),
            Self::Write(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for FormRefusal {}

/// Why a form is retired. It stays on the graph, readable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FormRetirement {
    /// An edit moved its last occurrence to another word.
    NoOccurrence,
}

impl FormRetirement {
    const ALL: [Self; 1] = [Self::NoOccurrence];
    const fn code(self) -> u64 {
        match self {
            Self::NoOccurrence => 1,
        }
    }
}

impl TextLayer {
    /// The identity of one word as this layer segments it ([`TextLayer::tokens`]).
    pub fn lexical(&self, word: &str) -> Result<LexicalIdentity, Unresolved> {
        if let Some(id) = self.id(word) {
            return match self.shared_unknown() == Some(id) {
                true => Err(Unresolved::SharedUnknown),
                false => Ok(LexicalIdentity::entry(id)),
            };
        }
        // the policy's own output is unchanged by the policy; whether a word is one segment is its caller's
        if word.is_empty() || self.tokens(word).concat() != word {
            return Err(Unresolved::NotCanonical(word.into()));
        }
        Ok(LexicalIdentity(Class::Surface(word.into())))
    }

    /// The identity of the word that `ids` encode: one base id, or one whole spelled word. A spelled vocabulary word
    /// is that entry's.
    pub fn lexical_of_ids(&self, ids: &[u32]) -> Result<LexicalIdentity, Unresolved> {
        if let [id] = *ids {
            if id == self.end() {
                return Ok(LexicalIdentity::entry(id));
            }
            if let Some(word) = self.vocab().get(id as usize) {
                return self.lexical(word);
            }
        }
        let v = self.spell_vocab().ok_or(Unresolved::NotOneWord)?;
        match v.spelled_words(ids).as_slice() {
            [word] if v.spell(word).is_ok_and(|whole| whole == ids) => self.lexical(word),
            _ => Err(Unresolved::NotOneWord),
        }
    }
}

/// The form of occurrence `token`: the one function a reader takes a word's identity from.
pub fn form_of(g: &Graph, token: NodeId) -> Result<NodeId, Unresolved> {
    if g.kind(token) != Some(NodeKind::Token) {
        return Err(Unresolved::NotAnOccurrence(token));
    }
    let edges = (g.types.get(FORM)).map_or(vec![], |rel| g.edges(token, rel));
    match edges.as_slice() {
        [] => Err(Unresolved::NoForm(token)),
        [e] if g.kind(e.dst) == Some(NodeKind::Form) => Ok(e.dst),
        _ => Err(Unresolved::Malformed(token)),
    }
}

/// Why a Token could be written without a form. Every other cause is a fault, and the word is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FormlessCause {
    /// Only the shared unknown row is known.
    SharedUnknown,
    /// The composition was made without a vocabulary to resolve a spelled word with.
    NoTextPolicy,
}

impl FormlessCause {
    pub const ALL: [Self; 2] = [Self::SharedUnknown, Self::NoTextPolicy];
    const fn code(self) -> u64 {
        match self {
            Self::SharedUnknown => 0,
            Self::NoTextPolicy => 1,
        }
    }
}

/// Which causes leave an occurrence without a form; any other is returned as the fault it is.
impl TryFrom<Unresolved> for FormlessCause {
    type Error = Unresolved;
    fn try_from(e: Unresolved) -> Result<Self, Unresolved> {
        match e {
            Unresolved::SharedUnknown => Ok(Self::SharedUnknown),
            Unresolved::NoTextPolicy => Ok(Self::NoTextPolicy),
            fault => Err(fault),
        }
    }
}

/// Why occurrence `token` was written without a form; `None`: it has one, or an edit took the one it had.
pub fn cause(g: &Graph, token: NodeId) -> Option<FormlessCause> {
    if form_of(g, token).is_ok() {
        return None;
    }
    let held = g.attr(token, g.types.get(CAUSE)?)?;
    (FormlessCause::ALL.into_iter()).find(|c| *held == Value::int(c.code()))
}

/// The write that records why occurrence `token` has no form.
pub(crate) fn formless_writes(token: NodeId, cause: FormlessCause) -> Vec<GraphWrite> {
    vec![GraphWrite::Attr {
        at: Place::Node(token),
        name: CAUSE.into(),
        value: Value::int(cause.code()),
    }]
}

/// Whether two occurrences are the same word. An unresolved one is an outcome, never a match.
pub fn same_form(g: &Graph, a: NodeId, b: NodeId) -> Result<bool, Unresolved> {
    Ok(form_of(g, a)? == form_of(g, b)?)
}

/// Why `form` is retired; `None`: it is in use.
pub fn retirement(g: &Graph, form: NodeId) -> Option<FormRetirement> {
    let state = g.attr(form, g.types.get(FORM_STATE)?)?;
    (FormRetirement::ALL.into_iter()).find(|r| *state == Value::int(r.code()))
}

/// The provenance of every form: the text said its surface.
pub(crate) fn provenance() -> Provenance {
    Provenance {
        mode: Mode::Observed,
        by: None,
        op: FORM.into(),
    }
}

/// The writes that link occurrence `token` to the form of `identity`, adding the form if the graph has none (none:
/// it is linked). A Token linked to another form is moved; the form it leaves is retired when no occurrence remains,
/// and a retired form that is found again is in use again. Applied with the Token's other occurrence writes.
pub(crate) fn occurrence_writes(
    g: &Graph,
    token: NodeId,
    identity: &LexicalIdentity,
    limits: FormLimits,
) -> Result<Vec<GraphWrite>, FormRefusal> {
    let old = match form_of(g, token) {
        Ok(form) if identity.is_of(g, form) => return Ok(vec![]),
        Ok(form) => Some(form),
        Err(Unresolved::NoForm(_)) => None,
        Err(Unresolved::NotAnOccurrence(n)) => return Err(FormRefusal::NotAnOccurrence(n)),
        Err(e) => return Err(FormRefusal::Unresolved(e)),
    };
    let forms = g.nodes_of(NodeKind::Form);
    let found = forms.iter().copied().find(|&n| identity.is_of(g, n));
    let state = |form, code: u64| GraphWrite::Attr {
        at: Place::Node(form),
        name: FORM_STATE.into(),
        value: Value::int(code),
    };
    let mut writes = vec![];
    if let Some(old) = old {
        writes.push(GraphWrite::RemoveEdges {
            from: Place::Node(token),
            relation: FORM.into(),
        });
        let rel = g.types.get(FORM).expect("a form was read by it");
        if g.incoming(old, rel).iter().all(|&n| n == token) {
            writes.push(state(old, FormRetirement::NoOccurrence.code()));
        }
    }
    let to = match found {
        Some(form) => {
            if retirement(g, form).is_some() {
                writes.push(state(form, IN_USE));
            }
            Place::Node(form)
        }
        None => {
            if forms.len() >= limits.max_forms {
                return Err(FormRefusal::Forms {
                    limit: limits.max_forms,
                });
            }
            let held: usize = forms
                .iter()
                .filter_map(|&n| g.surface(n))
                .map(str::len)
                .sum();
            let new = identity.surface().map_or(0, str::len);
            if new > 0 && held.saturating_add(new) > limits.max_surface_bytes {
                return Err(FormRefusal::SurfaceBytes {
                    limit: limits.max_surface_bytes,
                });
            }
            writes.push(GraphWrite::Form(identity.clone()));
            Place::New(0)
        }
    };
    writes.push(GraphWrite::Edge {
        from: Place::Node(token),
        relation: FORM.into(),
        to,
        weight: 1.0,
    });
    Ok(writes)
}

/// Links occurrence `token` to the form of `identity` and returns the form. All or nothing.
pub fn write_occurrence(
    g: &mut Graph,
    token: NodeId,
    identity: &LexicalIdentity,
    limits: FormLimits,
) -> Result<NodeId, FormRefusal> {
    let writes = occurrence_writes(g, token, identity, limits)?;
    write_occurrence_lists(g, &[writes]).map_err(FormRefusal::Write)?;
    form_of(g, token).map_err(FormRefusal::Unresolved)
}

#[cfg(test)]
#[path = "lexical_tests.rs"]
mod tests;
