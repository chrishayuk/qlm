//! Loading a model from an immutable checkpoint, validating every array and option.

use super::{Arm, Model};
use crate::address::{Addressing, Relevance};
use crate::attention::AttentionConfig;
use crate::embed::Embeddings;
use crate::memory::Memory;
use crate::readout::Readout;
use qlm_format::{Checkpoint, Error, Result};

fn cfg_usize(ck: &Checkpoint, k: &str) -> Result<usize> {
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
    crate::occurrence::FEATURE,
    crate::clause_read::FEATURE,
    crate::selected_read::FEATURE,
    crate::story::FEATURE,
    crate::story::OPENING_FEATURE,
    VALUES_FEATURE,
    "exact-memory/1",
    "mixture/1",
    "slots/1",
    "spell/1",
    crate::sections::LEGACY_NUMERIC,
    "numeric-read/2",
    "read-policy/1",
    "read-templates/1",
    "capabilities/1",
    "execution-contracts/1",
    "capability-address/1",
    "graph-calls/1",
    "steps/1",
    "composition/1",
    "readout-refit/1",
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
        .filter(|r| {
            r == crate::sections::LEGACY_NUMERIC
                || crate::sections::FEATURES.iter().any(|(_, f)| f == r)
        })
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
fn memory_flag(ck: &Checkpoint) -> Result<bool> {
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
        super::native_config::check_checkpoint(ck)?;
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
        Self::base_only(ck, || crate::sections::ModelSections::from_checkpoint(ck))
    }

    /// As [`Model::from_checkpoint_base_only`], with the checkpoint's model sections already read
    /// ([`crate::sections::ModelSections::from_checkpoint`] of the same checkpoint, as
    /// [`crate::Sections::from_checkpoint`] reads them): a caller that has read the sections moves them in, so
    /// they are neither read nor held twice. The checks and their order are [`Model::from_checkpoint_base_only`]'s.
    pub fn from_checkpoint_base_only_with(
        ck: &Checkpoint,
        sections: crate::sections::ModelSections,
    ) -> Result<Self> {
        Self::base_only(ck, || Ok(sections))
    }

    fn base_only(
        ck: &Checkpoint,
        model_sections: impl FnOnce() -> Result<crate::sections::ModelSections>,
    ) -> Result<Self> {
        ck.check_requires(SUPPORTED)?;
        super::native_config::check_checkpoint(ck)?;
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
            if let Some(a) = ck.arrays.get(name) {
                if let Some(i) = a.data.iter().position(|x| !x.is_finite()) {
                    return bad(format!("{name} has a non-finite entry at {i}"));
                }
            }
        }
        let ein = ck.array("ein")?;
        if ein.shape.len() != 2 || ein.rows() < 2 {
            return bad(format!(
                "ein is {:?}; it needs a row per word, END and START",
                ein.shape
            ));
        }
        let v = ein.rows() - 2;
        if ein.cols() != d || ck.vocab.len() != v {
            return bad(format!(
                "ein is {:?}; d {d}, vocabulary {}",
                ein.shape,
                ck.vocab.len()
            ));
        }
        let (eq1, m, bb) = (ck.array("eq1")?, ck.array("m")?, ck.array("bb")?);
        if eq1.shape != vec![v + 2, dq + 1] || m.shape != vec![dq + 1, dq + 1] || bb.data.len() != 4
        {
            return bad("addressing arrays have the wrong shapes".into());
        }
        let memory = if arm.memory {
            let (keys, vals) = (ck.array("keys")?, ck.array("vals")?);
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
                keys.data.clone(),
                vals.data.clone(),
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
        if let Some(k) = ["role", "roles"]
            .into_iter()
            .find(|k| ck.config(k).is_some())
        {
            return bad(format!(
                "config.{k}: role blocks are not supported by this engine"
            ));
        }
        let w = ck.array("w")?;
        let din = d * arm.blocks();
        if w.shape != vec![din + 1, v + 1] {
            return bad(format!(
                "readout is {:?}, expected [{}, {}]",
                w.shape,
                din + 1,
                v + 1
            ));
        }
        let model = Model {
            id: ck.id.clone(),
            arm,
            v,
            embed: Embeddings::dense(d, ein.data.clone()),
            values: None,
            address: Addressing {
                q1: dq + 1,
                eq1: eq1.data.clone(),
                bands: [b[0], b[1], b[2]],
            },
            relevance: Relevance {
                m: m.data.clone(),
                bb: [bb.data[0], bb.data[1], bb.data[2], bb.data[3]],
                qb: match ck.array("qb") {
                    Ok(a) if a.shape == vec![4, dq + 1] => Some(a.data.clone()),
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
            readout: Readout {
                din,
                v1: v + 1,
                w: w.data.clone(),
            },
            story: crate::story::StoryMemory::from_checkpoint(ck, v + 1)?,
            derivation: None,
            readout_rows: None,
        };
        let wants_values = ck.requires()?.iter().any(|r| r == VALUES_FEATURE);
        let model = match (ck.array("values"), wants_values) {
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
                model.with_values(Embeddings::dense(d, a.data.clone()))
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
        let model = model_sections()?.apply(model)?;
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
}
