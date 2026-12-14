//! **Readout terms over named rows** (engine requirement 32, part 1). The readout's input as a model-defined
//! list of rows besides the block state: each term is a row (one or more named parts, concatenated in order)
//! times its own weight block, added to the logits after the base readout:
//!
//! ```text
//! z = [x, 1] W  +  row_1 W_1  +  row_2 W_2  + ...        (each product summed in full, then added, in list order)
//! ```
//!
//! A part says where its values come from:
//! - [`RowPart::Lookup`]: the row of a model table for the token `offset` positions back in the story (1 = the
//!   last token), read from the story's Token nodes; a position before the story's first token reads the table's
//!   row for the model's `before` token.
//! - [`RowPart::DecayedMean`] (part 2): for each decay λ of a fixed list, the mean of a table's rows over every
//!   story token at least `min_offset` positions back, weighted `λ^(offset − min_offset)` and divided by the
//!   weights' sum; then an empty flag (1 when no token is that far back, every mean then 0). No addressing and
//!   no content dependence: a fixed recency profile. Kept as running sums ([`DecayState`]), derived state
//!   advanced one token at a time and rebuilt from the story's tokens whenever they are not an extension of
//!   what it has seen.
//!
//!   A decayed mean may carry an origin policy (engine requirement 33, trust by provenance): each token enters
//!   both sums with the weight of its Token node's origin ([`OriginWeights`]), so a model can read only what it
//!   observed, or discount what it generated. Without a policy every weight is 1 (bit-identical to part 2).
//!
//! Tables, weights, offsets, decays, origin policies and `before` are model data; the engine only addresses,
//! sums and multiplies.
//!
//! Applied in story execution only ([`crate::story::StorySession`] on its token graph), as the story read is;
//! a model with readout rows is not a single-read model, so interventions and explanations refuse it.

/// A model table that terms read rows of: `rows x width`, row-major.
#[derive(Clone, Debug, PartialEq)]
pub struct RowTable {
    pub name: String,
    pub rows: usize,
    pub width: usize,
    pub data: Vec<f64>,
}

use qlm_wgraph::Mode;

/// Where one part of a term's row comes from.
#[derive(Clone, Debug, PartialEq)]
pub enum RowPart {
    /// The row of table `table` (an index into [`ReadoutRows::tables`]) for the token `offset >= 1` positions
    /// back in the story.
    Lookup { table: usize, offset: usize },
    /// For each decay λ in `decays` (each in [0, 1)), the mean of table `table`'s rows over the story's tokens at
    /// offset `>= min_offset >= 1`, the token at offset o weighted `λ^(o − min_offset)`, divided by the weights'
    /// sum; the means concatenated in list order, then an empty flag (1 when there is no such token, every
    /// mean then 0). Width: `decays.len() x` the table's width, + 1.
    /// With `origins`, each token's weight is also multiplied by its origin's ([`OriginWeights`]).
    DecayedMean {
        table: usize,
        min_offset: usize,
        decays: Vec<f64>,
        origins: Option<OriginWeights>,
    },
}

/// The weight a decayed mean gives a token by its Token node's origin (engine requirement 33): one per mode, in
/// [`Mode::ALL`] order, and `unstated` for a token whose node records no origin. Every weight is stated (no
/// default), finite and `>= 0`. A token's weight multiplies its row in the numerator and its decay weight in the
/// denominator.
#[derive(Clone, Debug, PartialEq)]
pub struct OriginWeights {
    pub modes: [f64; 6],
    pub unstated: f64,
}

impl OriginWeights {
    /// Weight 1 for the named origins (mode names, or `"unstated"`), 0 for the rest. Refused: an unknown or
    /// repeated name, or no name.
    pub fn only(names: &[&str]) -> Result<Self, String> {
        let mut w = OriginWeights {
            modes: [0.0; 6],
            unstated: 0.0,
        };
        if names.is_empty() {
            return Err("an origin list names no origin".into());
        }
        for (i, n) in names.iter().enumerate() {
            if names[..i].contains(n) {
                return Err(format!("origin {n:?} named twice"));
            }
            *w.slot(n)? = 1.0;
        }
        Ok(w)
    }

    /// Every origin's weight, by name: each mode's name and `"unstated"`, all of them. Refused: a missing,
    /// unknown or repeated name, or a weight that is not finite and `>= 0`.
    pub fn weighted(weights: &[(&str, f64)]) -> Result<Self, String> {
        let mut w = OriginWeights {
            modes: [f64::NAN; 6],
            unstated: f64::NAN,
        };
        for (i, (n, x)) in weights.iter().enumerate() {
            if weights[..i].iter().any(|(m, _)| m == n) {
                return Err(format!("origin {n:?} weighted twice"));
            }
            *w.slot(n)? = *x;
        }
        w.check()?;
        Ok(w)
    }

    fn slot(&mut self, n: &str) -> Result<&mut f64, String> {
        if n == "unstated" {
            return Ok(&mut self.unstated);
        }
        let m = Mode::from_name(n).ok_or(format!("no origin {n:?}"))?;
        let i = Mode::ALL.iter().position(|&x| x == m).expect("every mode");
        Ok(&mut self.modes[i])
    }

    /// Every weight stated, finite and `>= 0`.
    pub fn check(&self) -> Result<(), String> {
        for (n, x) in self.named() {
            if x.is_nan() {
                return Err(format!("no weight for origin {n:?}"));
            }
            if !(x.is_finite() && x >= 0.0) {
                return Err(format!("origin {n:?}: weight {x} is not finite and >= 0"));
            }
        }
        Ok(())
    }

    /// Every origin's name and weight, the modes in [`Mode::ALL`] order, then `"unstated"`.
    pub fn named(&self) -> impl Iterator<Item = (&'static str, f64)> + '_ {
        (Mode::ALL.iter().zip(self.modes).map(|(m, x)| (m.name(), x)))
            .chain(std::iter::once(("unstated", self.unstated)))
    }

    /// The weight of a token whose node records `origin` (`None`: no origin recorded).
    pub fn of(&self, origin: Option<Mode>) -> f64 {
        match origin {
            None => self.unstated,
            Some(m) => self.modes[Mode::ALL.iter().position(|&x| x == m).expect("every mode")],
        }
    }
}

/// The weight of story token `j` under a part's policy (`None`: 1). `origins` gives each token's recorded
/// origin; `None` (a story of token ids alone, no graph) is observed text throughout.
fn token_weight(policy: Option<&OriginWeights>, origins: Option<&[Option<Mode>]>, j: usize) -> f64 {
    match (policy, origins) {
        (None, _) => 1.0,
        (Some(p), None) => p.of(Some(Mode::Observed)),
        (Some(p), Some(o)) => p.of(o[j]),
    }
}

/// The running sums of one decayed-mean part.
#[derive(Clone, Debug, PartialEq)]
struct Sums {
    /// Per decay, the decayed sum of the table's rows (`decays x width`).
    num: Vec<f64>,
    /// Per decay, the decayed sum of the weights.
    den: Vec<f64>,
    /// How many of the story's first tokens are summed.
    count: usize,
    /// How many of them had a weight above 0 (none: the mean is empty).
    weighted: usize,
}

/// The running sums of a model's decayed-mean parts over one story ([`ReadoutRows::decay_state`]): derived
/// state, never authoritative. [`ReadoutRows::advance`] brings it up to a story's tokens; a caller whose tokens
/// are not an extension of those it has seen starts a new one.
#[derive(Clone, Debug, PartialEq)]
pub struct DecayState {
    /// One per decayed-mean part, in term then part order.
    sums: Vec<Sums>,
    /// How many story tokens it has seen.
    seen: usize,
}

impl DecayState {
    /// How many story tokens it has seen.
    pub fn seen(&self) -> usize {
        self.seen
    }
}

/// The decayed means of `table`'s rows over `story` (oldest first) at the next position, by the direct sum (not
/// the recursion): the reference [`RowPart::DecayedMean`] is tested against. `weights` is each story token's
/// origin weight (`None`: every token 1): a token at offset o enters the numerator as `w λ^(o - min_offset) row`
/// and the denominator as `w λ^(o - min_offset)`. Empty (every mean 0, the flag 1) when no summed token has a
/// weight above 0; a decay whose weight sum is 0 (λ = 0 and a last summed token of weight 0) has mean 0.
pub fn decayed_means_direct(
    table: &RowTable,
    min_offset: usize,
    decays: &[f64],
    story: &[usize],
    weights: Option<&[f64]>,
) -> Vec<f64> {
    let w = table.width;
    let count = (story.len() + 1).saturating_sub(min_offset);
    let wt_of = |j: usize| weights.map_or(1.0, |v| v[j]);
    let mut out = vec![0.0; decays.len() * w + 1];
    if (0..count).all(|j| wt_of(j) <= 0.0) {
        out[decays.len() * w] = 1.0;
        return out;
    }
    for (i, &lam) in decays.iter().enumerate() {
        let (mut num, mut den) = (vec![0.0; w], 0.0);
        for (j, &tok) in story[..count].iter().enumerate() {
            let wt = wt_of(j) * lam.powi((count - 1 - j) as i32);
            let row = &table.data[tok * w..(tok + 1) * w];
            num.iter_mut().zip(row).for_each(|(a, &b)| *a += wt * b);
            den += wt;
        }
        if den > 0.0 {
            for (o, a) in out[i * w..(i + 1) * w].iter_mut().zip(&num) {
                *o = a / den;
            }
        }
    }
    out
}

/// The outcome sets filtered terms are zeroed on, at one position ([`ReadoutRows::add_to`]): `v1` flags each,
/// `None` where no term needs it.
#[derive(Clone, Copy, Debug, Default)]
pub struct Filters<'a> {
    /// The outcomes already in the story ([`Target::UnseenInStory`]).
    pub seen: Option<&'a [bool]>,
    /// The outcomes attested after the previous token ([`Target::UnattestedAfterPrev`]).
    pub attested: Option<&'a [bool]>,
    /// The last pushed ids, most recent first, at least [`ReadoutRows::exclude_reach`] of them (or all pushed
    /// while fewer) ([`RowTerm::exclude_recent`]).
    pub last: &'a [usize],
    /// How many ids were pushed so far (`last` may hold them all).
    pub pushed: usize,
}

/// Which outcomes a term's product reaches (engine requirement 34).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Target {
    /// Every outcome (the term as it always was).
    #[default]
    All,
    /// Only the outcomes not yet in the story: the product is zeroed at every token id already pushed, of any
    /// origin, the opening and END included (the seen set mask terms read, [`crate::mix::seen_tokens`]).
    UnseenInStory,
    /// Only the outcomes never attested after the previous pushed token: the product is zeroed at every id with an
    /// order-2 row after it in the composition's exact memory, and everywhere at a story's start
    /// ([`crate::exact::ExactMemory::attested_after`]).
    UnattestedAfterPrev,
    /// Only the outcomes already in the story: the complement of [`Target::UnseenInStory`] (the product is zeroed
    /// at every id not yet pushed).
    SeenInStory,
}

/// The atoms a term's product must pass, ANDed (engine requirement 34): none is every outcome. A checkpoint writes
/// one atom as its name and several as a list of names, in the fixed order [`Targets::atoms`] gives.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Targets(u8);

impl From<Target> for Targets {
    fn from(t: Target) -> Targets {
        Targets(Targets::bit(t))
    }
}

impl Targets {
    const ORDER: [Target; 3] = [
        Target::UnseenInStory,
        Target::SeenInStory,
        Target::UnattestedAfterPrev,
    ];

    fn bit(t: Target) -> u8 {
        match t {
            Target::All => 0,
            Target::UnseenInStory => 1,
            Target::SeenInStory => 2,
            Target::UnattestedAfterPrev => 4,
        }
    }

    /// The conjunction of `atoms` (each at most once; [`Target::All`] adds nothing).
    pub fn of(atoms: &[Target]) -> Targets {
        Targets(atoms.iter().fold(0, |b, &t| b | Targets::bit(t)))
    }

    /// Every outcome: no atom.
    pub fn is_all(self) -> bool {
        self.0 == 0
    }

    pub fn contains(self, t: Target) -> bool {
        t != Target::All && self.0 & Targets::bit(t) != 0
    }

    /// The atoms, in their fixed order.
    pub fn atoms(self) -> impl Iterator<Item = Target> {
        Targets::ORDER
            .into_iter()
            .filter(move |&t| self.contains(t))
    }

    /// The JSON a checkpoint writes: absent for every outcome, a name for one atom, a list of names for several.
    pub fn to_json(self) -> Option<serde_json::Value> {
        let names: Vec<&str> = self.atoms().filter_map(Target::name).collect();
        match names.len() {
            0 => None,
            1 => Some(serde_json::json!(names[0])),
            _ => Some(serde_json::json!(names)),
        }
    }

    /// From a name or a list of names (ANDed); unknown names, an empty list, a repeated atom and the contradiction
    /// of seen and unseen are refused.
    pub fn of_json(v: &serde_json::Value) -> Result<Targets, String> {
        let names: Vec<&str> = match v {
            serde_json::Value::String(s) => vec![s.as_str()],
            serde_json::Value::Array(a) if !a.is_empty() => a
                .iter()
                .map(|x| x.as_str().ok_or("a target filter list holds names"))
                .collect::<Result<_, _>>()?,
            _ => return Err("a target filter is a name or a non-empty list of names".into()),
        };
        let mut t = Targets::default();
        for n in names {
            let a = Target::of_name(n)?;
            if t.contains(a) {
                return Err(format!("target filter {n:?} repeated"));
            }
            t = Targets(t.0 | Targets::bit(a));
        }
        if t.contains(Target::SeenInStory) && t.contains(Target::UnseenInStory) {
            return Err("seen_in_story and unseen_in_story together reach no outcome".into());
        }
        Ok(t)
    }
}

impl Target {
    /// The name a checkpoint writes (`None` for [`Target::All`], which is written by leaving the option out).
    pub fn name(self) -> Option<&'static str> {
        match self {
            Target::All => None,
            Target::UnseenInStory => Some("unseen_in_story"),
            Target::UnattestedAfterPrev => Some("unattested_after_prev"),
            Target::SeenInStory => Some("seen_in_story"),
        }
    }

    /// The filter a name means; an unknown name is refused.
    pub fn of_name(s: &str) -> Result<Target, String> {
        match s {
            "unseen_in_story" => Ok(Target::UnseenInStory),
            "unattested_after_prev" => Ok(Target::UnattestedAfterPrev),
            "seen_in_story" => Ok(Target::SeenInStory),
            _ => Err(format!(
                "unknown target filter {s:?} (known: \"unseen_in_story\", \"seen_in_story\", \"unattested_after_prev\")"
            )),
        }
    }
}

/// One term: its parts' rows concatenated in order, times `w` (`width x v1`, row-major), reaching the outcomes its
/// `target` admits.
#[derive(Clone, Debug, PartialEq)]
pub struct RowTerm {
    pub parts: Vec<RowPart>,
    pub w: Vec<f64>,
    pub target: Targets,
    /// The term adds nothing at the last `exclude_recent` pushed ids (END included, no reset at sentence ends;
    /// every id pushed so far while fewer): composed by AND with `target` (engine requirement 34, recency brake).
    /// 0: none.
    pub exclude_recent: usize,
}

/// The terms a model adds to its readout, and the tables they read.
#[derive(Clone, Debug, PartialEq)]
pub struct ReadoutRows {
    /// The token a position before the story's first token reads.
    pub before: usize,
    pub tables: Vec<RowTable>,
    pub terms: Vec<RowTerm>,
    v1: usize,
    /// The furthest offset any part reads.
    reach: usize,
}

/// A part's width over table `t`.
fn part_width(p: &RowPart, t: &RowTable) -> usize {
    match p {
        RowPart::Lookup { .. } => t.width,
        RowPart::DecayedMean { decays, .. } => decays.len() * t.width + 1,
    }
}

fn name_ok(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
}

impl ReadoutRows {
    /// The terms over `v1` outcomes. Refused: a table of the wrong size, an unnamed or repeated table (names are
    /// `[a-z0-9_]+`), a part reading a table that is not there or at offset 0, `before` outside a table, a term
    /// with no parts or a weight block that is not `width x v1`, or any value that is not finite.
    pub fn new(
        before: usize,
        tables: Vec<RowTable>,
        terms: Vec<RowTerm>,
        v1: usize,
    ) -> Result<Self, String> {
        for (i, t) in tables.iter().enumerate() {
            if !name_ok(&t.name) || tables[..i].iter().any(|u| u.name == t.name) {
                return Err(format!(
                    "table {i}: the name {:?} is not [a-z0-9_]+ or is repeated",
                    t.name
                ));
            }
            if t.width == 0 || t.data.len() != t.rows * t.width {
                return Err(format!(
                    "table {}: {} values for {} x {}",
                    t.name,
                    t.data.len(),
                    t.rows,
                    t.width
                ));
            }
            if before >= t.rows {
                return Err(format!(
                    "table {}: {} rows, no row for before ({before})",
                    t.name, t.rows
                ));
            }
            if t.data.iter().any(|x| !x.is_finite()) {
                return Err(format!("table {}: a value that is not finite", t.name));
            }
        }
        let mut reach = 0;
        for (i, term) in terms.iter().enumerate() {
            if term.parts.is_empty() {
                return Err(format!("term {i}: no parts"));
            }
            let mut width = 0;
            for p in &term.parts {
                let table = match p {
                    RowPart::Lookup { table, .. } | RowPart::DecayedMean { table, .. } => *table,
                };
                let t = tables
                    .get(table)
                    .ok_or(format!("term {i}: table {table} is not there"))?;
                match p {
                    RowPart::Lookup { offset, .. } => {
                        if *offset == 0 {
                            return Err(format!("term {i}: offset 0 (1 is the last token)"));
                        }
                        reach = reach.max(*offset);
                    }
                    RowPart::DecayedMean {
                        min_offset,
                        decays,
                        origins,
                        ..
                    } => {
                        if let Some(o) = origins {
                            o.check().map_err(|e| format!("term {i}: {e}"))?;
                        }
                        if *min_offset == 0 {
                            return Err(format!(
                                "term {i}: minimum offset 0 (1 is the last token)"
                            ));
                        }
                        if decays.is_empty() || decays.iter().any(|&l| !(0.0..1.0).contains(&l)) {
                            return Err(format!(
                                "term {i}: decays {decays:?}: at least one, each in [0, 1)"
                            ));
                        }
                    }
                }
                width += part_width(p, t);
            }
            if term.w.len() != width * v1 {
                return Err(format!(
                    "term {i}: {} weights for {width} x {v1}",
                    term.w.len()
                ));
            }
            if term.w.iter().any(|x| !x.is_finite()) {
                return Err(format!("term {i}: a weight that is not finite"));
            }
        }
        Ok(ReadoutRows {
            before,
            tables,
            terms,
            v1,
            reach,
        })
    }

    pub fn v1(&self) -> usize {
        self.v1
    }

    /// The furthest offset back any lookup part reads: how many of the story's last tokens
    /// [`ReadoutRows::add_to`] needs (decayed-mean parts read the whole story, through a [`DecayState`]).
    pub fn reach(&self) -> usize {
        self.reach
    }

    /// The decayed-mean parts, in term then part order.
    #[allow(clippy::type_complexity)]
    fn decayed(&self) -> impl Iterator<Item = (&RowTable, usize, &[f64], Option<&OriginWeights>)> {
        (self.terms.iter().flat_map(|t| t.parts.iter())).filter_map(|p| match p {
            RowPart::DecayedMean {
                table,
                min_offset,
                decays,
                origins,
            } => Some((
                &self.tables[*table],
                *min_offset,
                decays.as_slice(),
                origins.as_ref(),
            )),
            RowPart::Lookup { .. } => None,
        })
    }

    /// Whether any decayed-mean part has an origin policy (so its sums need each token's origin).
    pub fn has_origin_policy(&self) -> bool {
        self.decayed().any(|(.., o)| o.is_some())
    }

    /// Whether any term is filtered by its target (so [`ReadoutRows::add_to`] needs a filter set).
    pub fn has_target_filter(&self) -> bool {
        self.terms.iter().any(|t| !t.target.is_all())
    }

    /// The most recent pushed ids any term excludes ([`RowTerm::exclude_recent`]); 0: none.
    pub fn exclude_reach(&self) -> usize {
        self.terms
            .iter()
            .map(|t| t.exclude_recent)
            .max()
            .unwrap_or(0)
    }

    /// Whether any term is filtered by `target` (each filter needs its own set in [`Filters`]).
    pub fn has_target(&self, target: Target) -> bool {
        self.terms.iter().any(|t| t.target.contains(target))
    }

    /// Whether any part is a decayed mean (so [`ReadoutRows::add_to`] needs an advanced [`DecayState`]).
    pub fn has_decay(&self) -> bool {
        self.decayed().next().is_some()
    }

    /// The sums of an empty story.
    pub fn decay_state(&self) -> DecayState {
        let sums = (self.decayed())
            .map(|(t, _, decays, _)| Sums {
                num: vec![0.0; decays.len() * t.width],
                den: vec![0.0; decays.len()],
                count: 0,
                weighted: 0,
            })
            .collect();
        DecayState { sums, seen: 0 }
    }

    /// Brings `st` up to `story` (every token so far, oldest first; an extension of the tokens `st` has seen):
    /// each part sums the tokens at offset `>= min_offset` from the next position, one token at a time,
    /// `num <- w row + λ num` and `den <- w + λ den` (sequential in the token's position), `w` the token's
    /// origin weight under the part's policy (1 without one; `1 x` is exact, so a part without a policy sums as
    /// part 2 did, bit for bit). `origins` gives each token's recorded origin, as long as `story`; `None` (token
    /// ids alone, no graph) is observed text throughout.
    pub fn advance(&self, st: &mut DecayState, story: &[usize], origins: Option<&[Option<Mode>]>) {
        assert!(
            story.len() >= st.seen,
            "a story shorter than the tokens seen"
        );
        if let Some(o) = origins {
            assert_eq!(o.len(), story.len(), "an origin for every token");
        }
        assert_eq!(
            st.sums.len(),
            self.decayed().count(),
            "another model's sums"
        );
        for ((t, min_offset, decays, policy), s) in self.decayed().zip(&mut st.sums) {
            let w = t.width;
            let count = (story.len() + 1).saturating_sub(min_offset);
            let from = s.count.min(count);
            for (j, &tok) in story.iter().enumerate().take(count).skip(from) {
                assert!(tok < t.rows, "token {tok} outside table {}", t.name);
                let row = &t.data[tok * w..(tok + 1) * w];
                let wt = token_weight(policy, origins, j);
                s.weighted += usize::from(wt > 0.0);
                for (i, &lam) in decays.iter().enumerate() {
                    for (a, &b) in s.num[i * w..(i + 1) * w].iter_mut().zip(row) {
                        *a = wt * b + lam * *a;
                    }
                    s.den[i] = wt + lam * s.den[i];
                }
            }
            s.count = s.count.max(count);
        }
        st.seen = story.len();
    }

    /// A term's row: its parts' rows in order, `recent` the story's last tokens, most recent first; `decay`
    /// the decayed-mean sums, `k` the index of the term's first decayed-mean part among them.
    fn row(&self, term: &RowTerm, recent: &[usize], decay: &DecayState, k: &mut usize) -> Vec<f64> {
        let mut row = Vec::new();
        for p in &term.parts {
            match p {
                RowPart::Lookup { table, offset } => {
                    let t = &self.tables[*table];
                    let tok = recent.get(offset - 1).copied().unwrap_or(self.before);
                    assert!(
                        tok < t.rows,
                        "token {tok} outside table {} ({} rows)",
                        t.name,
                        t.rows
                    );
                    row.extend_from_slice(&t.data[tok * t.width..(tok + 1) * t.width]);
                }
                RowPart::DecayedMean { decays, table, .. } => {
                    let (s, w) = (&decay.sums[*k], self.tables[*table].width);
                    *k += 1;
                    if s.weighted == 0 {
                        row.extend(std::iter::repeat_n(0.0, decays.len() * w));
                        row.push(1.0);
                    } else {
                        for i in 0..decays.len() {
                            let d = s.den[i];
                            let num = &s.num[i * w..(i + 1) * w];
                            if d > 0.0 {
                                row.extend(num.iter().map(|a| a / d));
                            } else {
                                row.extend(std::iter::repeat_n(0.0, w));
                            }
                        }
                        row.push(0.0);
                    }
                }
            }
        }
        row
    }

    /// Every term's row at the next position, in list order (for inspection and parity).
    pub fn rows(&self, recent: &[usize], decay: &DecayState) -> Vec<Vec<f64>> {
        let mut k = 0;
        (self.terms.iter())
            .map(|t| self.row(t, recent, decay, &mut k))
            .collect()
    }

    /// Adds every term to the logits `z` (`v1`), in list order: each term's product `row W` summed in full over
    /// the row (in row order), then added. `recent`: the story's last tokens, most recent first (at least
    /// [`ReadoutRows::reach`] of them, or every token of a shorter story); `decay`: the decayed-mean sums,
    /// advanced to the story ([`ReadoutRows::advance`]); `filters`: the outcome sets filtered terms are zeroed on
    /// ([`Filters`]), each needed when a term has that filter ([`ReadoutRows::has_target`]): such a term's product
    /// is set to zero there before it is added.
    pub fn add_to(&self, z: &mut [f64], recent: &[usize], decay: &DecayState, filters: &Filters) {
        assert_eq!(z.len(), self.v1, "logits over v1 outcomes");
        for s in [filters.seen, filters.attested].into_iter().flatten() {
            assert_eq!(s.len(), self.v1, "a flag per outcome");
        }
        assert_eq!(
            decay.sums.len(),
            self.decayed().count(),
            "another model's sums"
        );
        let mut acc = vec![0.0; self.v1];
        let mut k = 0;
        for term in &self.terms {
            let row = self.row(term, recent, decay, &mut k);
            acc.iter_mut().for_each(|a| *a = 0.0);
            for (j, &a) in row.iter().enumerate() {
                let w = &term.w[j * self.v1..(j + 1) * self.v1];
                acc.iter_mut().zip(w).for_each(|(s, &b)| *s += a * b);
            }
            // each atom zeroes the outcomes it does not reach: the term acts only where every atom allows
            for atom in term.target.atoms() {
                let seen = || (filters.seen).expect("a filtered term needs the story's seen set");
                let (set, zero_where) = match atom {
                    Target::All => continue,
                    Target::UnseenInStory => (seen(), true),
                    Target::SeenInStory => (seen(), false),
                    Target::UnattestedAfterPrev => (
                        (filters.attested).expect(
                            "a filtered term needs the ids attested after the previous token",
                        ),
                        true,
                    ),
                };
                (acc.iter_mut().zip(set))
                    .filter(|(_, &s)| s == zero_where)
                    .for_each(|(a, _)| *a = 0.0);
            }
            if term.exclude_recent > 0 {
                let k = term.exclude_recent;
                assert!(
                    filters.last.len() >= k || filters.last.len() == filters.pushed,
                    "a term excluding recent ids needs the last {k} pushed"
                );
                for &y in filters.last.iter().take(k) {
                    if let Some(a) = acc.get_mut(y) {
                        *a = 0.0;
                    }
                }
            }
            z.iter_mut().zip(&acc).for_each(|(s, &a)| *s += a);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_conjunction_of_atoms_reads_and_writes_as_a_name_or_a_list() {
        use serde_json::json;
        let one = Targets::of_json(&json!("unseen_in_story")).unwrap();
        assert_eq!(one, Target::UnseenInStory.into());
        assert_eq!(one.to_json(), Some(json!("unseen_in_story")));
        let two = Targets::of_json(&json!(["unattested_after_prev", "seen_in_story"])).unwrap();
        assert!(two.contains(Target::SeenInStory) && two.contains(Target::UnattestedAfterPrev));
        assert!(!two.contains(Target::UnseenInStory) && !two.is_all());
        // written in the fixed order, whatever order it was read in
        assert_eq!(
            two.to_json(),
            Some(json!(["seen_in_story", "unattested_after_prev"]))
        );
        assert_eq!(Targets::of_json(&two.to_json().unwrap()), Ok(two));
        assert_eq!(Targets::default().to_json(), None);
        assert_eq!(Targets::from(Target::All), Targets::default());
        for bad in [
            json!([]),
            json!(["seen_in_story", "seen_in_story"]),
            json!(["seen_in_story", "unseen_in_story"]),
            json!(["seen"]),
            json!(3),
            json!([1]),
        ] {
            assert!(Targets::of_json(&bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_term_acts_only_where_every_atom_allows() {
        // four outcomes; a ones table at offset 1 and W = ones: the term adds 1 wherever it acts
        let v1 = 4;
        let t = RowTable {
            name: "one".into(),
            rows: v1,
            width: 1,
            data: vec![1.0; v1],
        };
        let rows = |target: Targets| {
            let term = RowTerm {
                parts: vec![RowPart::Lookup {
                    table: 0,
                    offset: 1,
                }],
                w: vec![1.0; v1],
                target,
                exclude_recent: 1,
            };
            ReadoutRows::new(3, vec![t.clone()], vec![term], v1).unwrap()
        };
        let seen = [true, true, false, true];
        let attested = [false, true, false, false];
        // last pushed: 3
        let f = Filters {
            seen: Some(&seen),
            attested: Some(&attested),
            last: &[3],
            pushed: 1,
        };
        let acts = |target: Targets| {
            let r = rows(target);
            let mut z = vec![0.0; v1];
            r.add_to(&mut z, &[3], &r.decay_state(), &f);
            z.iter().map(|&x| x == 1.0).collect::<Vec<_>>()
        };
        let both = Targets::of(&[Target::SeenInStory, Target::UnattestedAfterPrev]);
        // seen and unattested and not the last pushed: only id 0
        assert_eq!(acts(both), [true, false, false, false]);
        assert_eq!(acts(Target::SeenInStory.into()), [true, true, false, false]);
        assert_eq!(
            acts(Target::UnseenInStory.into()),
            [false, false, true, false]
        );
        assert_eq!(acts(Targets::default()), [true, true, true, false]);
    }

    fn table(name: &str, rows: usize, width: usize) -> RowTable {
        let data = (0..rows * width).map(|i| (i as f64 * 0.37).sin()).collect();
        RowTable {
            name: name.into(),
            rows,
            width,
            data,
        }
    }

    #[test]
    fn a_term_adds_its_rows_product_and_reads_before_at_the_story_start() {
        let v1 = 3;
        let t = table("ew", 4, 2);
        let w: Vec<f64> = (0..4 * v1).map(|i| i as f64 - 5.0).collect();
        let parts = vec![
            RowPart::Lookup {
                table: 0,
                offset: 1,
            },
            RowPart::Lookup {
                table: 0,
                offset: 2,
            },
        ];
        let rr = ReadoutRows::new(
            3,
            vec![t.clone()],
            vec![RowTerm {
                parts,
                w: w.clone(),
                target: Target::All.into(),
                exclude_recent: 0,
            }],
            v1,
        )
        .unwrap();
        assert_eq!(rr.reach(), 2);
        // one token so far: offset 1 is token 1, offset 2 is before (3)
        let mut z = vec![1.0, 2.0, 3.0];
        rr.add_to(&mut z, &[1], &rr.decay_state(), &Filters::default());
        let row: Vec<f64> = [&t.data[2..4], &t.data[6..8]].concat();
        for k in 0..v1 {
            let p: f64 = (0..4).fold(0.0, |s, j| s + row[j] * w[j * v1 + k]);
            assert_eq!(z[k], (k + 1) as f64 + p);
        }
    }

    #[test]
    fn a_filtered_term_adds_nothing_at_seen_outcomes_and_its_full_product_elsewhere() {
        let v1 = 4;
        let t = table("ew", 5, 2);
        let w: Vec<f64> = (0..2 * v1).map(|i| i as f64 * 0.3 - 1.0).collect();
        let term = |target: Target| RowTerm {
            parts: vec![RowPart::Lookup {
                table: 0,
                offset: 1,
            }],
            w: w.clone(),
            target: target.into(),
            exclude_recent: 0,
        };
        let all = ReadoutRows::new(4, vec![t.clone()], vec![term(Target::All)], v1).unwrap();
        let only = ReadoutRows::new(4, vec![t], vec![term(Target::UnseenInStory)], v1).unwrap();
        assert!(!all.has_target_filter() && only.has_target_filter());
        let seen = [false, true, false, true];
        let base = [0.5, -1.0, 2.0, 0.25];
        let (mut a, mut b) = (base, base);
        all.add_to(&mut a, &[2], &all.decay_state(), &Filters::default());
        let f = Filters {
            seen: Some(&seen),
            attested: None,
            last: &[],
            pushed: 0,
        };
        only.add_to(&mut b, &[2], &only.decay_state(), &f);
        for k in 0..v1 {
            // bit for bit: the unfiltered sum where unseen, the base where seen
            assert_eq!(
                b[k].to_bits(),
                if seen[k] { base[k] } else { a[k] }.to_bits()
            );
        }
        // an unfiltered term ignores the seen set
        let mut c = base;
        let both = Filters {
            seen: Some(&seen),
            attested: Some(&seen),
            last: &[],
            pushed: 0,
        };
        all.add_to(&mut c, &[2], &all.decay_state(), &both);
        assert_eq!(c, a);
        // the second filter reads its own set, not the seen set
        let att = [true, false, false, true];
        let other = ReadoutRows::new(
            4,
            vec![table("ew", 5, 2)],
            vec![term(Target::UnattestedAfterPrev)],
            v1,
        )
        .unwrap();
        let mut d = base;
        let f = Filters {
            seen: Some(&seen),
            attested: Some(&att),
            last: &[],
            pushed: 0,
        };
        other.add_to(&mut d, &[2], &other.decay_state(), &f);
        for k in 0..v1 {
            assert_eq!(
                d[k].to_bits(),
                if att[k] { base[k] } else { a[k] }.to_bits()
            );
        }
        assert!(other.has_target(Target::UnattestedAfterPrev));
        assert!(!other.has_target(Target::UnseenInStory));
        assert_eq!(
            Target::of_name("unattested_after_prev"),
            Ok(Target::UnattestedAfterPrev)
        );
        assert_eq!(
            Target::UnattestedAfterPrev.name(),
            Some("unattested_after_prev")
        );
        assert_eq!(
            Target::of_name("unseen_in_story"),
            Ok(Target::UnseenInStory)
        );
        assert!(Target::of_name("unseen").is_err());
        assert_eq!(Target::All.name(), None);
    }

    #[test]
    fn malformed_terms_are_refused() {
        let v1 = 3;
        let ok = || RowTerm {
            parts: vec![RowPart::Lookup {
                table: 0,
                offset: 1,
            }],
            w: vec![0.0; 2 * v1],
            target: Target::All.into(),
            exclude_recent: 0,
        };
        assert!(ReadoutRows::new(0, vec![table("ew", 4, 2)], vec![ok()], v1).is_ok());
        assert!(ReadoutRows::new(4, vec![table("ew", 4, 2)], vec![ok()], v1).is_err());
        assert!(ReadoutRows::new(0, vec![table("E W", 4, 2)], vec![ok()], v1).is_err());
        assert!(
            ReadoutRows::new(0, vec![table("a", 4, 2), table("a", 4, 2)], vec![ok()], v1).is_err()
        );
        assert!(ReadoutRows::new(0, vec![], vec![ok()], v1).is_err());
        let mut t = ok();
        t.parts[0] = RowPart::Lookup {
            table: 0,
            offset: 0,
        };
        assert!(ReadoutRows::new(0, vec![table("ew", 4, 2)], vec![t], v1).is_err());
        let mut t = ok();
        t.w.pop();
        assert!(ReadoutRows::new(0, vec![table("ew", 4, 2)], vec![t], v1).is_err());
        let mut t = ok();
        t.w[0] = f64::NAN;
        assert!(ReadoutRows::new(0, vec![table("ew", 4, 2)], vec![t], v1).is_err());
        assert!(ReadoutRows::new(
            0,
            vec![table("ew", 4, 2)],
            vec![RowTerm {
                parts: vec![],
                w: vec![],
                target: Target::All.into(),
                exclude_recent: 0,
            }],
            v1
        )
        .is_err());
    }

    fn decayed(min_offset: usize, decays: Vec<f64>, width: usize, v1: usize) -> ReadoutRows {
        decayed_by(min_offset, decays, width, v1, None)
    }

    fn decayed_by(
        min_offset: usize,
        decays: Vec<f64>,
        width: usize,
        v1: usize,
        origins: Option<OriginWeights>,
    ) -> ReadoutRows {
        let part = RowPart::DecayedMean {
            table: 0,
            min_offset,
            decays: decays.clone(),
            origins,
        };
        let w = (0..(decays.len() * width + 1) * v1)
            .map(|i| (i as f64 * 0.11).cos())
            .collect();
        ReadoutRows::new(
            0,
            vec![table("ew", 9, width)],
            vec![RowTerm {
                parts: vec![part],
                w,
                target: Target::All.into(),
                exclude_recent: 0,
            }],
            v1,
        )
        .unwrap()
    }

    /// The running sums, advanced a token at a time (and in jumps), give the direct sum's means at every
    /// position, within rounding; the empty flag is 1 (every mean 0) until a token is `min_offset` back.
    #[test]
    fn the_decayed_means_are_the_direct_sums_at_every_position() {
        let decays = vec![0.7, 0.9, 0.97, 0.995];
        let rr = decayed(4, decays.clone(), 3, 2);
        let story: Vec<usize> = (0..60).map(|i| (i * 7 + i / 5) % 9).collect();
        let mut st = rr.decay_state();
        for n in 0..=story.len() {
            rr.advance(&mut st, &story[..n], None);
            let got = &rr.rows(&[], &st)[0];
            let want = decayed_means_direct(&rr.tables[0], 4, &decays, &story[..n], None);
            assert_eq!(got.len(), 4 * 3 + 1);
            assert_eq!(got[12], if n < 4 { 1.0 } else { 0.0 }, "empty flag at {n}");
            for (a, b) in got.iter().zip(&want) {
                assert!((a - b).abs() <= 1e-12 * (1.0 + b.abs()), "{n}: {a} vs {b}");
            }
            if n < 4 {
                assert!(got[..12].iter().all(|&x| x == 0.0));
            }
        }
        // in jumps, and repeated advances to the same story, the same sums as one token at a time
        let mut jumps = rr.decay_state();
        for n in [0, 3, 3, 4, 17, 17, 60] {
            rr.advance(&mut jumps, &story[..n], None);
        }
        assert_eq!(jumps, st);
        assert_eq!(st.seen(), 60);
        // the term adds its row's product
        let mut z = vec![0.5, -0.5];
        rr.add_to(&mut z, &[], &st, &Filters::default());
        let row = &rr.rows(&[], &st)[0];
        for k in 0..2 {
            let p = (0..row.len()).fold(0.0, |s, j| s + row[j] * rr.terms[0].w[j * 2 + k]);
            assert_eq!(z[k], [0.5, -0.5][k] + p);
        }
    }

    #[test]
    fn malformed_decayed_means_are_refused() {
        let term = |min_offset, decays: Vec<f64>| RowTerm {
            w: vec![0.0; (decays.len() * 2 + 1) * 3],
            target: Target::All.into(),
            exclude_recent: 0,
            parts: vec![RowPart::DecayedMean {
                table: 0,
                min_offset,
                decays,
                origins: None,
            }],
        };
        let new = |t| ReadoutRows::new(0, vec![table("ew", 4, 2)], vec![t], 3);
        assert!(new(term(1, vec![0.0, 0.5])).is_ok());
        assert!(new(term(0, vec![0.5])).is_err());
        assert!(new(term(2, vec![])).is_err());
        assert!(new(term(2, vec![1.0])).is_err());
        assert!(new(term(2, vec![-0.1])).is_err());
        assert!(new(term(2, vec![f64::NAN])).is_err());
        let mut t = term(2, vec![0.5]);
        t.w.pop();
        assert!(new(t).is_err());
        // an origin policy: every weight stated, finite and >= 0
        let with = |o: OriginWeights| {
            let mut t = term(2, vec![0.5]);
            if let RowPart::DecayedMean { origins, .. } = &mut t.parts[0] {
                *origins = Some(o);
            }
            new(t)
        };
        assert!(with(OriginWeights::only(&["observed"]).unwrap()).is_ok());
        let mut o = OriginWeights::only(&["observed"]).unwrap();
        o.modes[2] = -0.5;
        assert!(with(o.clone()).is_err());
        o.modes[2] = f64::INFINITY;
        assert!(with(o).is_err());
    }

    /// Origin policies: the names, every weight stated (no default), and refusals.
    #[test]
    fn origin_weights_are_stated_for_every_origin() {
        let o = OriginWeights::only(&["observed", "unstated"]).unwrap();
        assert_eq!(o.of(Some(Mode::Observed)), 1.0);
        assert_eq!(o.of(None), 1.0);
        assert_eq!(o.of(Some(Mode::Statistical)), 0.0);
        assert!(OriginWeights::only(&[]).is_err());
        assert!(OriginWeights::only(&["observed", "observed"]).is_err());
        assert!(OriginWeights::only(&["seen"]).is_err());
        let all: Vec<(&str, f64)> = Mode::ALL
            .iter()
            .map(|m| (m.name(), if *m == Mode::Statistical { 0.25 } else { 1.0 }))
            .chain([("unstated", 0.0)])
            .collect();
        let w = OriginWeights::weighted(&all).unwrap();
        assert_eq!(w.of(Some(Mode::Statistical)), 0.25);
        assert_eq!(w.of(None), 0.0);
        let names: Vec<&str> = w.named().map(|(n, _)| n).collect();
        assert_eq!(names.len(), 7);
        assert!(
            OriginWeights::weighted(&all[1..]).is_err(),
            "a missing origin"
        );
        let mut twice = all.clone();
        twice.push(("observed", 1.0));
        assert!(OriginWeights::weighted(&twice).is_err());
        let mut neg = all.clone();
        neg[0].1 = -1.0;
        assert!(OriginWeights::weighted(&neg).is_err());
    }

    /// With origins, the running sums are the direct per-token-weighted sums at every position; tokens of weight
    /// 0 are not read (the mean is empty until a weighted token is far enough back); and a policy giving every
    /// origin weight 1 sums bit for bit as no policy.
    #[test]
    fn origin_weighted_means_are_the_direct_weighted_sums() {
        let decays = vec![0.0, 0.7, 0.97];
        let story: Vec<usize> = (0..50).map(|i| (i * 5 + i / 3) % 9).collect();
        let origins: Vec<Option<Mode>> = (0..50)
            .map(|i| match i % 5 {
                0 | 1 => Some(Mode::Observed),
                2 => None,
                3 => Some(Mode::Statistical),
                _ => Some(Mode::Acquired),
            })
            .collect();
        let half: Vec<(&str, f64)> = Mode::ALL
            .iter()
            .map(|m| (m.name(), if *m == Mode::Observed { 1.0 } else { 0.5 }))
            .chain([("unstated", 0.0)])
            .collect();
        for policy in [
            OriginWeights::only(&["observed"]).unwrap(),
            OriginWeights::weighted(&half).unwrap(),
            OriginWeights::only(&["statistical"]).unwrap(),
        ] {
            let rr = decayed_by(2, decays.clone(), 3, 2, Some(policy.clone()));
            let mut st = rr.decay_state();
            for n in 0..=story.len() {
                rr.advance(&mut st, &story[..n], Some(&origins[..n]));
                let got = &rr.rows(&[], &st)[0];
                let wts: Vec<f64> = origins[..n].iter().map(|&m| policy.of(m)).collect();
                let want = decayed_means_direct(&rr.tables[0], 2, &decays, &story[..n], Some(&wts));
                for (a, b) in got.iter().zip(&want) {
                    assert!((a - b).abs() <= 1e-12 * (1.0 + b.abs()), "{n}: {a} vs {b}");
                }
                // the flag: 1 until a token of weight above 0 is 2 or more back
                let any = (0..(n + 1).saturating_sub(2)).any(|j| wts[j] > 0.0);
                assert_eq!(got[9], if any { 0.0 } else { 1.0 }, "flag at {n}");
            }
        }
        // statistical only: the first statistical token is at index 3, so the mean is empty through n = 4
        let rr = decayed_by(
            2,
            decays.clone(),
            3,
            2,
            OriginWeights::only(&["statistical"]).ok(),
        );
        let mut st = rr.decay_state();
        rr.advance(&mut st, &story[..4], Some(&origins[..4]));
        assert_eq!(rr.rows(&[], &st)[0][9], 1.0);
        rr.advance(&mut st, &story[..5], Some(&origins[..5]));
        assert_eq!(rr.rows(&[], &st)[0][9], 0.0);
        // every origin weight 1: bit-identical to no policy
        let ones: Vec<(&str, f64)> = Mode::ALL
            .iter()
            .map(|m| (m.name(), 1.0))
            .chain([("unstated", 1.0)])
            .collect();
        let a = decayed_by(2, decays.clone(), 3, 2, None);
        let b = decayed_by(2, decays.clone(), 3, 2, OriginWeights::weighted(&ones).ok());
        let (mut sa, mut sb) = (a.decay_state(), b.decay_state());
        a.advance(&mut sa, &story, None);
        b.advance(&mut sb, &story, Some(&origins));
        assert_eq!(a.rows(&[], &sa), b.rows(&[], &sb));
        // a story of token ids alone (no graph) is observed text: under "observed only" it reads every token
        let c = decayed_by(
            2,
            decays.clone(),
            3,
            2,
            OriginWeights::only(&["observed"]).ok(),
        );
        let mut sc = c.decay_state();
        c.advance(&mut sc, &story, None);
        assert_eq!(a.rows(&[], &sa), c.rows(&[], &sc));
    }
}
