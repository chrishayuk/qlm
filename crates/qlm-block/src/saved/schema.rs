//! The names of the saved graph: what a node is, what a use of it means, and its properties.

/// The model is the first node, and the only one with this label.
pub const MODEL_ID: u64 = 1;
/// Every node here comes from the one writer.
pub const ORIGIN: u64 = 1;
/// No use has a port or a weight of its own.
pub const PORT: u32 = 0;
pub const WEIGHT: f64 = 1.0;
/// The branch a model's revisions are published to.
pub const MAIN: &str = "main";

pub mod label {
    pub const MODEL: &str = "Model";
    pub const VOCABULARY: &str = "Vocabulary";
    pub const WORD: &str = "Word";
    /// The outcome that ends a text. It is no word, and learned rules point at it too.
    pub const END: &str = "End";
    pub const PROVENANCE: &str = "Provenance";
    /// What one part learned, and from what.
    pub const RECORD: &str = "Record";
    /// A text or file that a part learned from.
    pub const SOURCE: &str = "Source";
    pub const MEMORY: &str = "Memory";
    pub const TABLE: &str = "Table";
    pub const BLOCK: &str = "Block";
    pub const COUNTS: &str = "Counts";
    pub const SETTINGS: &str = "Settings";
    pub const LIST: &str = "List";
    pub const STAGE: &str = "Stage";
    pub const REUSE_READ: &str = "ReuseRead";
    pub const RULES_READ: &str = "RulesRead";
    pub const RULE: &str = "Rule";
    pub const PROGRAM_READ: &str = "ProgramRead";
    pub const GRAPH_CALLS: &str = "GraphCalls";
    pub const KEYED: &str = "Keyed";
    pub const SLOTS: &str = "Slots";
    pub const SLOT_READ: &str = "SlotRead";
    pub const SLOT_RULES: &str = "SlotRules";
    pub const SPELLING: &str = "Spelling";
    pub const NUMERIC_READ: &str = "NumericRead";
    pub const GATE: &str = "Gate";
    pub const READ_POLICY: &str = "ReadPolicy";
    pub const PARAMETER: &str = "Parameter";
    pub const LIBRARY: &str = "Library";
    pub const PROGRAM: &str = "Program";
    /// A program that a read may apply, and its bounds there.
    pub const OFFER: &str = "Offer";
    pub const ADDRESS: &str = "AddressTable";
    pub const STEP: &str = "Step";
    pub const STEP_INPUT: &str = "StepInput";
    pub const MASK_TERM: &str = "MaskTerm";
    /// A value that a record says is nothing.
    pub const NOTHING: &str = "Nothing";
    /// A record whose keys are free text, and one of its entries.
    pub const MAP: &str = "Map";
    pub const ENTRY: &str = "Entry";
}
/// What a use means.
pub mod role {
    pub const VOCABULARY: &str = "vocabulary";
    pub const WORD: &str = "word";
    pub const END: &str = "end";
    pub const BLOCK: &str = "block";
    /// The vocabulary that a table's rows follow.
    pub const ROWS_FOLLOW: &str = "rows_follow";
    pub const ORDER: &str = "order";
    pub const PROVENANCE: &str = "provenance";
    pub const STAGE: &str = "stage";
    pub const CAPABILITIES: &str = "capabilities";
    pub const STEP: &str = "step";
    pub const GRAPH_CALLS: &str = "graph_calls";
    pub const SETTINGS: &str = "settings";
    pub const ITEM: &str = "item";
    pub const EMBEDDING: &str = "embedding";
    /// What a read returns for each word, where that is not the embedding.
    pub const READ_VALUES: &str = "read_values";
    /// What a query adds for each band of distance.
    pub const QUERY_BANDS: &str = "query_bands";
    pub const MEMORY: &str = "memory";
    pub const ADDRESS_KEYS: &str = "address_keys";
    pub const RELEVANCE: &str = "relevance";
    pub const READOUT: &str = "readout";
    pub const COUNTS: &str = "counts";
    pub const RARITY: &str = "rarity";
    pub const LINKS: &str = "links";
    pub const COMMON: &str = "common";
}
/// Properties.
pub mod name {
    pub const TEXT: &str = "text";
    pub const ROWS: &str = "rows";
    /// What a table's row is, one of [`super::axis`].
    pub const ROW_IS: &str = "row_is";
    /// What the places in a table's row are.
    pub const PLACE_IS: &str = "place_is";
    /// The numbers' type and byte order.
    pub const ELEMENT: &str = "element";
    pub const VALUES: &str = "values";
    /// On a use of the vocabulary: the digest of the words in the order the rows were written for.
    pub const WORDS: &str = "words";
    pub const KIND: &str = "kind";
    /// What the engine that wrote it means by it: see [`crate::meaning`].
    pub const MEANING: &str = "meaning";
    /// On the model: what it means that its stages follow one another.
    pub const STAGES_MEAN: &str = "stages_mean";
}
/// What a row of a table stands for.
pub mod axis {
    /// Every word, in the vocabulary's order.
    pub const WORDS: &str = "words";
    /// The words, then END.
    pub const OUTCOMES: &str = "outcomes";
    /// The words, then END, then START.
    pub const INPUTS: &str = "inputs";
    /// A counted continuation of a context.
    pub const CONTINUATIONS: &str = "continuations";
    pub const FEATURES: &str = "features";
    /// A band of distance between a word and an earlier one.
    pub const BANDS: &str = "bands";
    pub const MEMORY_KEYS: &str = "memory_keys";
}
