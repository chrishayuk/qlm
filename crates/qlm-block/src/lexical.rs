//! **Lexical identity**: what makes two occurrences the same word.
//!
//! Every Token whose word is known has exactly one [`FORM`] edge, to a node of [`NodeKind::Form`], which carries the
//! word's surface and its content name. Readers compare form nodes ([`form_of`], [`same_form`]). They never
//! compare word ids, so two different words that share the unknown id never match.
//!
//! - **What a name binds to.** The name of a form ([`word_name`], the node's `ModelRef`) is the hash of the canonical
//!   word's text, and of nothing else: no row number, no vocabulary, no checkpoint. The same word has the same name
//!   under two vocabularies; row 5 of two vocabularies does not. Whether a word has a row is a fact about the frozen
//!   model, asked of its text layer ([`TextLayer::id`]), never of the form. Two things are not words and are named in
//!   domains of their own: the sentence end ([`end_name`]) and, only in a composition made without a vocabulary
//!   (never a checkpoint's), a bare row ([`row_name`]), comparable within that composition alone.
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
/// The relation from an occurrence to the form an identity edit took from it ([`link_writes`]). No read addresses it.
pub const DETACHED: &str = "lexical.detached";
/// The graph names only this module writes: no other writer, in Rust or Python, may use one.
pub const RESERVED: [&str; 4] = [FORM, FORM_STATE, CAUSE, DETACHED];
/// The domains of the content names.
const WORD_DOMAIN: &str = "qlm-lexical-word/1";
const END_DOMAIN: &str = "qlm-lexical-end/1";
const ROW_DOMAIN: &str = "qlm-lexical-row/1";

/// The identity of a word: its content name, and its surface where it is text. Made only by the text layer's resolver
/// or a [`Lexicon`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LexicalIdentity {
    name: ModelRef,
    surface: Option<String>,
}

impl LexicalIdentity {
    pub(crate) fn word(surface: &str) -> Self {
        Self {
            name: word_name(surface),
            surface: Some(surface.into()),
        }
    }
    pub(crate) fn end() -> Self {
        Self {
            name: end_name(),
            surface: None,
        }
    }
    fn row(id: u32) -> Self {
        Self {
            name: row_name(id),
            surface: None,
        }
    }
    pub(crate) fn name(&self) -> ModelRef {
        self.name
    }
    pub(crate) fn surface(&self) -> Option<&str> {
        self.surface.as_deref()
    }
    fn is_of(&self, g: &Graph, form: NodeId) -> bool {
        g.model_ref(form) == Some(self.name) && g.surface(form) == self.surface()
    }
}

/// The name of the word written `surface`, as the text policy writes it.
pub fn word_name(surface: &str) -> ModelRef {
    let mut h = ContentHasher::new(WORD_DOMAIN);
    h.text(surface);
    ModelRef(h.finish().bytes())
}

/// The name of the sentence end.
pub fn end_name() -> ModelRef {
    ModelRef(ContentHasher::new(END_DOMAIN).finish().bytes())
}

/// The name of row `id` where a composition has no vocabulary to say which word it is.
pub fn row_name(id: u32) -> ModelRef {
    let mut h = ContentHasher::new(ROW_DOMAIN);
    h.n(id.into());
    ModelRef(h.finish().bytes())
}

/// Which row of the frozen model each form names: the resolver's answer ([`Lexicon::of_id`]) for every row, indexed
/// once by the form's name. A reader turns a form into an outcome with it and resolves nothing a second way. A word
/// outside the vocabulary (a spelled one) names no row.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Rows {
    width: usize,
    by_name: std::collections::BTreeMap<ModelRef, u32>,
}

/// Two rows of one model resolve to one form: a reader could not say which outcome the form is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SharedForm {
    pub rows: [u32; 2],
}

impl std::fmt::Display for SharedForm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let [a, b] = self.rows;
        write!(f, "rows {a} and {b} resolve to one form")
    }
}

impl std::error::Error for SharedForm {}

impl Rows {
    /// The index of the `width` rows of a model (its words and END) under `lexicon`. A row without an identity (the
    /// shared unknown row) names no form.
    pub fn of(lexicon: &Lexicon, width: usize) -> Result<Self, SharedForm> {
        let mut by_name = std::collections::BTreeMap::new();
        for id in 0..width as u32 {
            let Ok(word) = lexicon.of_id(id) else {
                continue;
            };
            if let Some(first) = by_name.insert(word.name(), id) {
                return Err(SharedForm { rows: [first, id] });
            }
        }
        Ok(Self { width, by_name })
    }
    /// How many rows the index was made for.
    pub fn width(&self) -> usize {
        self.width
    }
    /// The index, if it was made for `width` rows: a read refuses to turn a form into an outcome without it.
    pub fn checked(&self, width: usize) -> Option<&Self> {
        (self.width == width && width > 0).then_some(self)
    }
    /// The row `form` names; none for a word outside the vocabulary.
    pub fn row(&self, g: &Graph, form: NodeId) -> Option<u32> {
        self.by_name.get(&g.model_ref(form)?).copied()
    }
}

/// The row index of a closed vocabulary (its words and END), as a test's composition resolves it.
#[cfg(test)]
pub(crate) fn closed_rows(vocab: Vec<String>) -> Arc<Rows> {
    let width = vocab.len() + 1;
    let layer = crate::spell::TextLayer::closed(vocab).expect("a closed vocabulary");
    Arc::new(Rows::of(&Lexicon::Text(Arc::new(layer)), width).expect("one form per row"))
}

/// How a session resolves the words it writes: the checkpoint's text layer, or the row ids alone where a
/// composition was made without a vocabulary.
#[derive(Clone, Debug)]
pub enum Lexicon {
    Text(Arc<TextLayer>),
    Rows { unknown: Option<u32> },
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
            Self::Rows { unknown } if *unknown == Some(id) => Err(Unresolved::SharedUnknown),
            Self::Rows { .. } => Ok(LexicalIdentity::row(id)),
        }
    }

    /// The identity of a spelled word.
    pub fn of_surface(&self, word: &str) -> Result<LexicalIdentity, Unresolved> {
        match self {
            Self::Text(layer) => layer.lexical(word),
            Self::Rows { .. } => Err(Unresolved::NoTextPolicy),
        }
    }

    /// UTF-8 bytes of the vocabulary's longest word.
    pub(crate) fn longest_word(&self) -> usize {
        match self {
            Self::Text(layer) => layer.vocab().iter().map(String::len).max().unwrap_or(0),
            Self::Rows { .. } => 0,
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

/// Forms one pushed id is given room for: its word, and a word an edit replaced.
const FORMS_PER_ID: usize = 2;
/// UTF-8 bytes one pushed id can add to a spelled surface: a spelled word takes an id per character.
const BYTES_PER_ID: usize = char::MAX.len_utf8();
/// Edges a Token holds for its form.
pub const FORM_EDGES: usize = 1;

impl FormLimits {
    /// For a document of `max_tokens` pushed ids over a vocabulary whose longest word has `longest_word` bytes: the
    /// forms of the words pushed, and as many again for words that edits replaced.
    pub fn for_document(max_tokens: usize, longest_word: usize) -> Self {
        let max_forms = max_tokens.saturating_mul(FORMS_PER_ID);
        Self {
            max_forms,
            max_surface_bytes: max_forms.saturating_mul(longest_word.max(BYTES_PER_ID)),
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
                false => Ok(LexicalIdentity::word(word)),
            };
        }
        // the policy's own output is unchanged by the policy; whether a word is one segment is its caller's
        if word.is_empty() || self.tokens(word).concat() != word {
            return Err(Unresolved::NotCanonical(word.into()));
        }
        Ok(LexicalIdentity::word(word))
    }

    /// The identity of the word that `ids` encode: one base id, or one whole spelled word. Both
    /// give one identity to one word.
    pub fn lexical_of_ids(&self, ids: &[u32]) -> Result<LexicalIdentity, Unresolved> {
        if let [id] = *ids {
            if id == self.end() {
                return Ok(LexicalIdentity::end());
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

/// A detached or unresolved occurrence carries no usable form. Malformed
/// edges and non-token handles are graph errors for every reader.
pub(crate) fn attached(g: &Graph, token: NodeId) -> Result<Option<NodeId>, Unresolved> {
    match form_of(g, token) {
        Ok(form) => Ok(Some(form)),
        Err(Unresolved::NoForm(_)) => Ok(None),
        Err(e) => Err(e),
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

fn state(at: Place, code: u64) -> GraphWrite {
    GraphWrite::Attr {
        at,
        name: FORM_STATE.into(),
        value: Value::int(code),
    }
}

/// Whether `limits` admit one more form beside `forms`.
fn room(
    g: &Graph,
    forms: &[NodeId],
    identity: &LexicalIdentity,
    limits: FormLimits,
) -> Result<(), FormRefusal> {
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
    Ok(())
}

/// Leaves the form of `identity`, a word an edit replaced, retired and readable if no occurrence of it remains. A
/// reconstruction writes the document as edited, so the form may not be on its graph: it is added. A form in use is
/// not touched.
pub(crate) fn retire_unused(
    g: &mut Graph,
    identity: &LexicalIdentity,
    limits: FormLimits,
) -> Result<(), FormRefusal> {
    let forms = g.nodes_of(NodeKind::Form);
    let retired = FormRetirement::NoOccurrence.code();
    let writes = match forms.iter().copied().find(|&n| identity.is_of(g, n)) {
        Some(form) => {
            let used = (g.types.get(FORM)).is_some_and(|r| !g.incoming(form, r).is_empty());
            if used || retirement(g, form).is_some() {
                return Ok(());
            }
            vec![state(Place::Node(form), retired)]
        }
        None => {
            room(g, &forms, identity, limits)?;
            vec![
                GraphWrite::Form(identity.clone()),
                state(Place::New(0), retired),
            ]
        }
    };
    write_occurrence_lists(g, &[writes]).map_err(FormRefusal::Write)?;
    Ok(())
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
    let mut writes = vec![];
    if let Some(old) = old {
        writes.push(GraphWrite::RemoveEdges {
            from: Place::Node(token),
            relation: FORM.into(),
        });
        writes.extend(usage_change(g, token, old, false));
    }
    let to = match found {
        Some(form) => {
            writes.extend(usage_change(g, token, form, true));
            Place::Node(form)
        }
        None => {
            room(g, &forms, identity, limits)?;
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

fn usage_change(g: &Graph, token: NodeId, form: NodeId, attached: bool) -> Option<GraphWrite> {
    let code = if attached {
        retirement(g, form)?;
        IN_USE
    } else {
        let rel = g.types.get(FORM)?;
        if g.incoming(form, rel).iter().any(|&n| n != token) {
            return None;
        }
        FormRetirement::NoOccurrence.code()
    };
    Some(state(Place::Node(form), code))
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

/// Compare the prefixes ending immediately before a witness and a pending
/// occurrence. The resolver distinguishes unknown identity from a match.
/// Each comparison contributes its boundary flag in the same traversal.
pub(crate) fn preceding_run(
    witness: usize,
    pending: usize,
    limit: usize,
    compare: impl Fn(usize, usize) -> Option<bool>,
) -> (usize, bool) {
    let mut length = 0;
    let mut crosses_end = false;
    for k in 1..=witness.min(pending).min(limit) {
        let Some(boundary) = compare(witness - k, pending - k) else {
            break;
        };
        length += 1;
        crosses_end |= boundary;
    }
    (length, crosses_end)
}

#[cfg(test)]
#[path = "lexical_tests.rs"]
mod tests;

/// The form an identity edit took from Token `token` ([`link_writes`]).
pub fn detached_form(g: &Graph, token: NodeId) -> Option<NodeId> {
    let edges = g.edges(token, g.types.get(DETACHED)?);
    edges.first().map(|e| e.dst)
}

/// Why an identity edit has nothing to move. Nothing was written.
#[derive(Clone, Debug, PartialEq)]
pub enum LinkRefusal {
    /// The occurrence has no identity to take away.
    Unresolved(Unresolved),
    /// The occurrence was not detached, so there is nothing to give back.
    NotDetached(NodeId),
}

/// The writes of an identity edit: `token`'s edge to its form moves from [`FORM`] to [`DETACHED`] (`attached`
/// false) or back. The graph itself holds which form the occurrence had, so only that form can be given back; naming
/// another word is a Token edit. This module is the only writer of either relation.
pub(crate) fn link_writes(
    g: &Graph,
    token: NodeId,
    attached: bool,
) -> Result<Vec<GraphWrite>, LinkRefusal> {
    let (form, from, to) = if attached {
        let form = detached_form(g, token).ok_or(LinkRefusal::NotDetached(token))?;
        (form, DETACHED, FORM)
    } else {
        (
            form_of(g, token).map_err(LinkRefusal::Unresolved)?,
            FORM,
            DETACHED,
        )
    };
    let mut writes = vec![
        GraphWrite::RemoveEdges {
            from: Place::Node(token),
            relation: from.into(),
        },
        GraphWrite::Edge {
            from: Place::Node(token),
            relation: to.into(),
            to: Place::Node(form),
            weight: 1.0,
        },
    ];
    writes.extend(usage_change(g, token, form, attached));
    Ok(writes)
}
