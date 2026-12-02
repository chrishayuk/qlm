//! Loading a model from an immutable checkpoint, validating every array and option.

use super::{Arm, Model};
use crate::address::{Addressing, Relevance};
use crate::attention::AttentionConfig;
use crate::embed::Embeddings;
use crate::hmm::Hmm;
use crate::memory::Memory;
use crate::readout::Readout;
use crate::role::{Role, RoleKind};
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

impl Model {
    pub fn load(path: &str) -> Result<Self> {
        Self::from_checkpoint(&Checkpoint::open(path)?)
    }

    pub fn from_checkpoint(ck: &Checkpoint) -> Result<Self> {
        let d = cfg_usize(ck, "d")?;
        let dq = cfg_usize(ck, "dq")?;
        let flag = |k: &str| {
            ck.config(k)
                .and_then(|v| v.as_bool())
                .ok_or(Error::Format(format!("config lacks {k}")))
        };
        let arm = Arm {
            attention: flag("use_att")?,
            memory: flag("use_ffn")?,
        };
        let b: Vec<usize> = ck
            .config("bands")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_u64())
                    .map(|x| x as usize)
                    .collect()
            })
            .unwrap_or_default();
        if b.len() != 3 {
            return bad("config.bands must have 3 entries".into());
        }
        let ein = ck.array("ein")?;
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
        let role = Self::role_from(ck, v)?;
        let w = ck.array("w")?;
        let din = d * arm.blocks() + role.as_ref().map_or(0, |r| r.dim);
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
            role,
            readout: Readout {
                din,
                v1: v + 1,
                w: w.data.clone(),
            },
        };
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

    /// The optional role block: `config.role` {kind, dim, states} with arrays role_pi (K),
    /// role_a (K x K), role_e (K x V1), role_p (K x dim), role_mu (dim), role_scl (1), and for
    /// the static kind role_table (V + 2 x K). Role arrays without the section are refused.
    pub(super) fn role_from(ck: &Checkpoint, v: usize) -> Result<Option<Role>> {
        let Some(cfg) = ck.config("role") else {
            if ck.arrays.keys().any(|k| k.starts_with("role_")) {
                return bad("role arrays without config.role".into());
            }
            return Ok(None);
        };
        let kind = match cfg.get("kind").and_then(|x| x.as_str()) {
            Some("occurrence") => RoleKind::Occurrence,
            Some("static") => RoleKind::Static,
            k => return bad(format!("config.role.kind {k:?}: occurrence or static")),
        };
        let num = |key: &str| {
            cfg.get(key)
                .and_then(|x| x.as_u64())
                .map(|x| x as usize)
                .ok_or(Error::Format(format!("config.role lacks {key}")))
        };
        let (dim, k) = (num("dim")?, num("states")?);
        let arr = |name: &str, shape: Vec<usize>| -> Result<Vec<f64>> {
            let a = ck.array(name)?;
            if a.shape != shape {
                return bad(format!("{name} is {:?}, expected {shape:?}", a.shape));
            }
            if a.data.iter().any(|x| !x.is_finite()) {
                return bad(format!("{name} is not finite"));
            }
            Ok(a.data.clone())
        };
        let scl = arr("role_scl", vec![1])?[0];
        Ok(Some(Role {
            kind,
            hmm: Hmm::new(
                k,
                v + 1,
                arr("role_pi", vec![k])?,
                arr("role_a", vec![k, k])?,
                arr("role_e", vec![k, v + 1])?,
            ),
            dim,
            p: arr("role_p", vec![k, dim])?,
            mu: arr("role_mu", vec![dim])?,
            scl,
            table: match kind {
                RoleKind::Static => Some(arr("role_table", vec![v + 2, k])?),
                RoleKind::Occurrence => None,
            },
        }))
    }
}
