//! Loading a model from an immutable checkpoint, validating every array and option.
//! Role blocks come from the legacy single `config.role` section (every older checkpoint, loaded
//! exactly as before) or the `config.roles` list of prefixed blocks; see `Model::roles_from`.

use super::source::Source;
use super::{Arm, Model};
use crate::address::{Addressing, Relevance};
use crate::attention::AttentionConfig;
use crate::embed::Embeddings;
use crate::hmm::Hmm;
use crate::memory::Memory;
use crate::readout::Readout;
use crate::role::{Role, RoleKind};
use qlm_format::{Checkpoint, Error, Result};

fn cfg_usize(ck: &Source, k: &str) -> Result<usize> {
    ck.config(k)
        .and_then(|v| v.as_u64())
        .map(|x| x as usize)
        .ok_or(Error::Format(format!("config lacks {k}")))
}

fn bad<T>(s: String) -> Result<T> {
    Err(Error::Format(s))
}

/// The features (`config.requires`) this engine implements; a checkpoint requiring any other is
/// refused ([`qlm_format::Checkpoint::check_requires`]). The model sections
/// ([`crate::sections::MODEL_FEATURES`]) are applied by the model. The composition section
/// features ([`crate::sections::FEATURES`]) are run only by a composed session
/// ([`crate::Sections::from_checkpoint`], [`crate::compose::Composition::from_sections`]):
/// [`Model::from_checkpoint`] refuses a checkpoint that requires them (it would otherwise run
/// the base model alone and silently ignore the composition), and a caller that runs the
/// composition itself, or deliberately wants the base model, says so with
/// [`Model::from_checkpoint_base_only`]. A test keeps the lists in step.
pub const SUPPORTED: &[&str] = &[
    crate::story::FEATURE,
    crate::story::OPENING_FEATURE,
    VALUES_FEATURE,
    super::load_heads::HEADS_FEATURE,
    super::load_heads::CONTEXT_FEATURE,
    "exact-memory/1",
    "mixture/1",
    "slots/1",
    "spell/1",
    "numeric-read/1",
    "read-policy/1",
    "read-templates/1",
    "capabilities/1",
    "execution-contracts/1",
    "capability-address/1",
    "steps/1",
    "composition/1",
    "readout-refit/1",
    "story-read/1",
    "interaction/1",
    "story-params/1",
    "readout-rows/1",
];

/// The start of [`Model::from_checkpoint`]'s refusal of a checkpoint with composition sections.
pub const COMPOSED_REFUSED: &str = "composed checkpoint refused by the base model loader";

/// The composition section features ([`crate::sections::FEATURES`]) a checkpoint requires, in
/// its `config.requires` order: empty for a checkpoint the base model runs whole.
pub fn composition_features(ck: &Checkpoint) -> Result<Vec<String>> {
    Ok(ck
        .requires()?
        .into_iter()
        .filter(|r| crate::sections::FEATURES.iter().any(|(_, f)| f == r))
        .collect())
}

/// A checkpoint whose reads return a learned value table (array `values`, the embedding's shape)
/// instead of the embedding itself requires this feature; the array and the requirement come
/// together.
pub const VALUES_FEATURE: &str = "values/1";

/// The base model's arrays (those a checkpoint has are checked finite).
const BASE_ARRAYS: [&str; 10] = [
    "ein",
    "eq1",
    "m",
    "bb",
    "qb",
    "keys",
    "vals",
    "tau",
    "key_counts",
    "w",
];

/// Whether the model uses the key-value memory (F2/F3). The flag's legacy name is `use_ffn` (every
/// checkpoint so far; the stage is an associative memory, not a feed-forward network); `use_memory`
/// is its current name. Either may be given; both must then agree.
fn memory_flag(ck: &Source) -> Result<bool> {
    let get = |k: &str| -> Result<Option<bool>> {
        match ck.config(k) {
            None => Ok(None),
            Some(v) => v
                .as_bool()
                .map(Some)
                .ok_or(Error::Format(format!("config.{k} must be a boolean"))),
        }
    };
    match (get("use_memory")?, get("use_ffn")?) {
        (Some(a), Some(b)) if a != b => bad(format!(
            "config.use_memory ({a}) and its legacy name config.use_ffn ({b}) disagree"
        )),
        (Some(a), _) | (None, Some(a)) => Ok(a),
        (None, None) => bad("config lacks use_memory (legacy name use_ffn)".into()),
    }
}

impl Model {
    pub fn load(path: &str) -> Result<Self> {
        Self::from_checkpoint(&Checkpoint::open(path)?)
    }

    /// The checkpoint's model: the base model with its model sections applied. Refuses a
    /// checkpoint with composition sections ([`composition_features`]): this model does not run
    /// them, and a checkpoint's parts are refused, not ignored. A composed session loads its
    /// base model with [`Model::from_checkpoint_base_only`].
    pub fn from_checkpoint(ck: &Checkpoint) -> Result<Self> {
        ck.check_requires(SUPPORTED)?;
        let comp = composition_features(ck)?;
        if !comp.is_empty() {
            return bad(format!(
                "{}: {COMPOSED_REFUSED}: it requires {comp:?}, which run only in a composed session; \
                 load the base model alone explicitly (Model::from_checkpoint_base_only) or open \
                 the composition (Sections::from_checkpoint, Composition::from_sections)",
                ck.path.display()
            ));
        }
        Self::from_checkpoint_base_only(ck)
    }

    /// The base model of a checkpoint (its model sections applied) whether or not it carries
    /// composition sections, which this does not read: for a caller that runs the composition
    /// itself (a composed session over [`crate::Sections::from_checkpoint`]) or that explicitly
    /// wants the base model alone. Every other requirement is checked as by
    /// [`Model::from_checkpoint`].
    pub fn from_checkpoint_base_only(ck: &Checkpoint) -> Result<Self> {
        Self::base_only(&Source::borrowed(ck), || {
            crate::sections::ModelSections::from_checkpoint(ck)
        })
    }

    /// As [`Model::from_checkpoint_base_only`], with the checkpoint's model sections already read
    /// ([`crate::sections::ModelSections::from_checkpoint`] of the same checkpoint, as
    /// [`crate::Sections::from_checkpoint`] reads them): a caller that has read the sections moves them in, so
    /// they are neither read nor held twice. The checks and their order are [`Model::from_checkpoint_base_only`]'s.
    pub fn from_checkpoint_base_only_with(
        ck: &Checkpoint,
        sections: crate::sections::ModelSections,
    ) -> Result<Self> {
        Self::base_only(&Source::borrowed(ck), || Ok(sections))
    }

    /// As [`Model::from_checkpoint_base_only_with`], moving each table the model keeps out of `ck`
    /// instead of copying it, so that no table and its copy coexist while the model loads (the load
    /// peak). The same checks in the same order and the same model; `ck` keeps its manifest,
    /// vocabulary and integer arrays and loses its float arrays: a caller that has read what else
    /// it needs from the checkpoint (its sections) passes it here last.
    pub fn from_checkpoint_base_only_moving(
        ck: &mut Checkpoint,
        sections: crate::sections::ModelSections,
    ) -> Result<Self> {
        Self::base_only(&Source::moving(ck), || Ok(sections))
    }

    pub(crate) fn base_only(
        ck: &Source,
        model_sections: impl FnOnce() -> Result<crate::sections::ModelSections>,
    ) -> Result<Self> {
        ck.check_requires(SUPPORTED)?;
        let d = cfg_usize(ck, "d")?;
        let dq = cfg_usize(ck, "dq")?;
        // the addressing arrays are dq + 1 wide: a dq with no successor is refused, never wrapped or overflowed
        if dq.checked_add(1).is_none() {
            return Err(Error::Format(format!("config dq {dq} is out of range")));
        }
        let flag = |k: &str| {
            ck.config(k)
                .and_then(|v| v.as_bool())
                .ok_or(Error::Format(format!("config lacks {k}")))
        };
        let arm = Arm {
            attention: flag("use_att")?,
            memory: memory_flag(ck)?,
        };
        let b: Vec<usize> = ck
            .config("bands")
            .and_then(|v| v.as_array())
            .and_then(|a| a.iter().map(|x| x.as_u64().map(|x| x as usize)).collect())
            .unwrap_or_default();
        if b.len() != 3 {
            return bad("config.bands must have 3 entries, whole numbers".into());
        }
        for name in BASE_ARRAYS {
            if ck.contains(name) {
                let a = ck.array(name)?;
                super::load_heads::finite(&a, name)?;
            }
        }
        let ein = ck.take("ein")?;
        if ein.shape.len() != 2 || ein.rows() < 2 {
            return bad(format!(
                "ein is {:?}; it needs a row per word, END and START",
                ein.shape
            ));
        }
        let v = ein.rows() - 2;
        if ein.cols() != d || ck.vocab().len() != v {
            return bad(format!(
                "ein is {:?}; d {d}, vocabulary {}",
                ein.shape,
                ck.vocab().len()
            ));
        }
        let (eq1, m, bb) = (ck.take("eq1")?, ck.take("m")?, ck.take("bb")?);
        if eq1.shape != vec![v + 2, dq + 1] || m.shape != vec![dq + 1, dq + 1] || bb.data.len() != 4
        {
            return bad("addressing arrays have the wrong shapes".into());
        }
        let memory = if arm.memory {
            let (keys, vals) = (ck.take("keys")?, ck.take("vals")?);
            let din = if arm.attention { 2 * d } else { d };
            if keys.cols() != din || vals.cols() != d || keys.rows() != vals.rows() {
                return bad("memory arrays have the wrong shapes".into());
            }
            let tau = ck.array("tau")?;
            if tau.data.len() != 1 {
                return bad(format!("tau must hold one value, not {:?}", tau.shape));
            }
            let mem = Memory::new(
                din,
                d,
                keys.data,
                vals.data,
                tau.data[0],
                cfg_usize(ck, "soft")?,
            );
            mem.validate()
                .map_err(|e| Error::Format(format!("memory: {e}")))?;
            let version = match ck.config("memory_semantics") {
                None => 1, // absent: every checkpoint written before v2
                Some(v) => v.as_u64().ok_or_else(|| {
                    Error::Format(format!(
                        "config.memory_semantics is malformed ({v}); an integer version is required"
                    ))
                })?,
            };
            match version {
                1 => Some(mem),
                2 => {
                    let mem = mem.v2();
                    let positions = ck
                        .config("memory_positions")
                        .and_then(|v| v.as_u64())
                        .ok_or_else(|| {
                            Error::Format(
                                "memory v2 needs config.memory_positions (training positions assigned)"
                                    .into(),
                            )
                        })?;
                    mem.validate_v2(&ck.array("key_counts")?.data, positions as f64)
                        .map_err(|e| Error::Format(format!("memory v2 contract: {e}")))?;
                    Some(mem)
                }
                v => {
                    return bad(format!(
                        "memory semantics v{v} is not implemented by this engine (v1, v2)"
                    ))
                }
            }
        } else {
            None
        };
        let roles = Self::roles_from(ck, v, arm)?;
        let w = ck.take("w")?;
        let din = d * arm.blocks() + roles.iter().map(|r| r.dim).sum::<usize>();
        if w.shape != vec![din + 1, v + 1] {
            return bad(format!(
                "readout is {:?}, expected [{}, {}]",
                w.shape,
                din + 1,
                v + 1
            ));
        }
        let model = Model {
            id: ck.id().to_string(),
            arm,
            v,
            embed: Embeddings::dense(d, ein.data),
            values: None,
            address: Addressing {
                q1: dq + 1,
                eq1: eq1.data,
                bands: [b[0], b[1], b[2]],
            },
            relevance: Relevance {
                m: m.data,
                bb: [bb.data[0], bb.data[1], bb.data[2], bb.data[3]],
                qb: match ck.take("qb") {
                    Ok(a) if a.shape == vec![4, dq + 1] => Some(a.data),
                    Ok(a) => return bad(format!("qb must be 4 x {}, not {:?}", dq + 1, a.shape)),
                    Err(_) => None,
                },
            },
            top: cfg_usize(ck, "top")?,
            attention: match ck.config("attention") {
                None => AttentionConfig::legacy(cfg_usize(ck, "top")?),
                Some(v) => AttentionConfig::from_json(v).map_err(Error::Format)?,
            },
            memory,
            roles,
            readout: Readout {
                din,
                v1: v + 1,
                w: w.data,
            },
            story: crate::story::StoryMemory::from_source(ck, v + 1)?,
            context: None,
            heads: Vec::new(),
            interaction: None,
            derivation: None,
            story_read: None,
            readout_rows: None,
        };
        let wants_values = ck.requires()?.iter().any(|r| r == VALUES_FEATURE);
        let values = {
            let _r = ck.reading("values");
            ck.take("values")
        };
        let model = match (values, wants_values) {
            (Ok(a), true) => {
                if a.shape != ein.shape {
                    return bad(format!(
                        "values is {:?}, expected the embedding's shape {:?}",
                        a.shape, ein.shape
                    ));
                }
                if a.data.iter().any(|x| !x.is_finite()) {
                    return bad("values must be finite".to_string());
                }
                model.with_values(Embeddings::dense(d, a.data))
            }
            (Ok(_), false) => {
                return bad(format!(
                    "a values array without {VALUES_FEATURE} in config.requires"
                ))
            }
            (Err(_), true) => {
                return bad(format!(
                    "config.requires lists {VALUES_FEATURE} but there is no values array"
                ))
            }
            (Err(_), false) => model,
        };
        let model = model.with_heads_from(ck)?;
        let sections = model_sections()?;
        if sections.readout.is_some() {
            // the base readout is read and checked above, then replaced: inference never uses it
            ck.replaced("w", crate::sections::readout_refit::NAME);
        }
        let model = sections.apply(model)?;
        if let Some(a) = ck.config("arm").and_then(|x| x.as_str()) {
            if a != model.arm.name() {
                return bad(format!(
                    "config.arm {a} does not match its stages ({})",
                    model.arm.name()
                ));
            }
        }
        Ok(model)
    }

    /// The role blocks, in state order, from one of two sections (never both):
    ///
    /// - legacy `config.role` {kind, dim, states}: one block, kind `occurrence` or `static`,
    ///   with arrays role_pi (K), role_a (K x K), role_e (K x V1), role_p (K x dim), role_mu
    ///   (dim), role_scl (1), and for the static kind role_table ((V + 2) x K). Every checkpoint
    ///   written before `config.roles` uses it and loads exactly as before.
    /// - `config.roles`: a non-empty list of {kind, dim, states, prefix} (other keys are
    ///   provenance, not read), in the order of their columns in the state. A block's arrays
    ///   are named `<prefix>_<name>`: p (K x dim), mu (dim), scl (1); for `occurrence` the HMM
    ///   pi (K), a (K x K), e (K x V1); for `static` and `attended` the table ((V + 2) x K).
    ///
    /// Refused: both sections; an empty or malformed list; an unknown kind; dim or states 0; a
    /// missing, misshapen or non-finite array; prefixes that repeat or nest (one a prefix of
    /// another's `<prefix>_`); an array under a block's prefix that its kind does not use;
    /// `role_*` arrays that no section claims; an attended block on a model without
    /// attention, or one whose table's START row is not zero (a START read slot reads it).
    pub(super) fn roles_from(ck: &Source, v: usize, arm: Arm) -> Result<Vec<Role>> {
        let (legacy, list) = (ck.config("role"), ck.config("roles"));
        let roles = match (legacy, list) {
            (Some(_), Some(_)) => {
                return bad("config.role and config.roles are both present: use one".into())
            }
            (None, None) => Vec::new(),
            (Some(cfg), None) => {
                let kind = match cfg.get("kind").and_then(|x| x.as_str()) {
                    Some("occurrence") => RoleKind::Occurrence,
                    Some("static") => RoleKind::Static,
                    Some("attended") => {
                        return bad("config.role.kind \"attended\": attended blocks are declared in config.roles".into())
                    }
                    k => return bad(format!("config.role.kind {k:?}: occurrence or static")),
                };
                let at = "config.role";
                let (dim, k) = (role_num(cfg, at, "dim")?, role_num(cfg, at, "states")?);
                vec![role_block(ck, v, kind, dim, k, "role", true)?]
            }
            (None, Some(list)) => {
                let Some(list) = list.as_array().filter(|l| !l.is_empty()) else {
                    return bad(format!(
                        "config.roles must be a non-empty list of role blocks, not {list}"
                    ));
                };
                let mut prefixes: Vec<&str> = Vec::new();
                let mut out = Vec::new();
                for (i, cfg) in list.iter().enumerate() {
                    let at = format!("config.roles[{i}]");
                    if !cfg.is_object() {
                        return bad(format!("{at} must be an object, not {cfg}"));
                    }
                    let kind = match cfg.get("kind").and_then(|x| x.as_str()) {
                        Some(k) => RoleKind::from_name(k).ok_or_else(|| {
                            Error::Format(format!(
                                "{at}.kind {k:?}: occurrence, static or attended"
                            ))
                        })?,
                        None => return bad(format!("{at} lacks kind")),
                    };
                    let prefix = match cfg.get("prefix").and_then(|x| x.as_str()) {
                        Some(p)
                            if !p.is_empty()
                                && p.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') =>
                        {
                            p
                        }
                        p => {
                            return bad(format!(
                                "{at}.prefix {p:?}: a non-empty name of letters, digits and _"
                            ))
                        }
                    };
                    if let Some(q) = prefixes.iter().find(|q| nests(q, prefix)) {
                        return bad(format!(
                            "{at}.prefix {prefix:?} repeats or nests with {q:?}: the blocks' arrays would be ambiguous"
                        ));
                    }
                    if kind == RoleKind::Attended && !arm.attention {
                        return bad(format!(
                            "{at} is an attended role block on a model without attention (use_att false): there is no route to read through"
                        ));
                    }
                    let (dim, k) = (role_num(cfg, &at, "dim")?, role_num(cfg, &at, "states")?);
                    let with_hmm = kind == RoleKind::Occurrence;
                    let role = role_block(ck, v, kind, dim, k, prefix, with_hmm)?;
                    if kind == RoleKind::Attended {
                        let t = role
                            .table
                            .as_deref()
                            .expect("an attended block has a table");
                        if t[(v + 1) * k..(v + 2) * k].iter().any(|&x| x != 0.0) {
                            return bad(format!(
                                "{prefix}_table: an attended table's START row (row {}) must be zero",
                                v + 1
                            ));
                        }
                    }
                    let used = block_arrays(kind, with_hmm);
                    let under = format!("{prefix}_");
                    for name in ck.names() {
                        if let Some(rest) = name.strip_prefix(&under) {
                            if !used.contains(&rest) {
                                return bad(format!(
                                    "array {name} is under {at}'s prefix, but the {} kind does not use it",
                                    kind.name()
                                ));
                            }
                        }
                    }
                    prefixes.push(prefix);
                    out.push(role);
                }
                out
            }
        };
        if legacy.is_none() {
            let claimed = prefixes_of(list);
            if let Some(name) = ck.names().into_iter().find(|k| {
                k.starts_with("role_") && !claimed.iter().any(|p| k.starts_with(&format!("{p}_")))
            }) {
                return bad(format!(
                    "role arrays without config.role (or a config.roles block claiming them): {name}"
                ));
            }
        }
        Ok(roles)
    }
}

/// Whether two block prefixes are equal or one nests in the other's `<prefix>_` namespace.
fn nests(a: &str, b: &str) -> bool {
    a == b || a.starts_with(&format!("{b}_")) || b.starts_with(&format!("{a}_"))
}

/// A role section's integer field, at least 1.
fn role_num(cfg: &serde_json::Value, at: &str, key: &str) -> Result<usize> {
    match cfg.get(key).and_then(|x| x.as_u64()) {
        Some(0) => bad(format!("{at}.{key} must be at least 1")),
        Some(x) => Ok(x as usize),
        None => bad(format!("{at} lacks {key}")),
    }
}

/// The array names (after `<prefix>_`) a block of `kind` uses.
fn block_arrays(kind: RoleKind, with_hmm: bool) -> Vec<&'static str> {
    let mut a = vec!["p", "mu", "scl"];
    if with_hmm {
        a.extend(["pi", "a", "e"]);
    }
    if kind != RoleKind::Occurrence {
        a.push("table");
    }
    a
}

/// The prefixes a `config.roles` list declares (empty without one).
fn prefixes_of(list: Option<&serde_json::Value>) -> Vec<&str> {
    list.and_then(|l| l.as_array())
        .map(|l| {
            l.iter()
                .filter_map(|c| c.get("prefix").and_then(|x| x.as_str()))
                .collect()
        })
        .unwrap_or_default()
}

/// One role block from arrays `<prefix>_<name>`, each checked for shape and finiteness.
/// `with_hmm`: the block stores an HMM (occurrence blocks, and every legacy block).
fn role_block(
    ck: &Source,
    v: usize,
    kind: RoleKind,
    dim: usize,
    k: usize,
    prefix: &str,
    with_hmm: bool,
) -> Result<Role> {
    let _r = ck.reading(format!("roles.{prefix}"));
    let arr = |name: &str, shape: Vec<usize>| -> Result<Vec<f64>> {
        let name = format!("{prefix}_{name}");
        let a = ck.take(&name)?;
        if a.shape != shape {
            return bad(format!("{name} is {:?}, expected {shape:?}", a.shape));
        }
        if a.data.iter().any(|x| !x.is_finite()) {
            return bad(format!("{name} is not finite"));
        }
        Ok(a.data)
    };
    let scl = arr("scl", vec![1])?[0];
    let hmm = if with_hmm {
        Some(Hmm::new(
            k,
            v + 1,
            arr("pi", vec![k])?,
            arr("a", vec![k, k])?,
            arr("e", vec![k, v + 1])?,
        ))
    } else {
        None
    };
    Ok(Role {
        kind,
        hmm,
        dim,
        p: arr("p", vec![k, dim])?,
        mu: arr("mu", vec![dim])?,
        scl,
        table: match kind {
            RoleKind::Static | RoleKind::Attended => Some(arr("table", vec![v + 2, k])?),
            RoleKind::Occurrence => None,
        },
    })
}
