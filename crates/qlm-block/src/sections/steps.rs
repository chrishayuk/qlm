//! `config.steps` (version 1): distribution steps and their places in the composition's order
//! ([`crate::cycle::DistributionSteps`], [`crate::compose::PlacedStep`]). The order is model data: each step
//! names the stage it follows (`"base"`: directly above the base model) and the dense types it reads and writes;
//! steps after the same stage form a chain by those types.
//!
//! One operator so far: `"evidence_read"`, the provenance-weighted evidence read
//! ([`crate::evidence_read::EvidenceParams`]). Everything that changes what it computes is here: no bucket edge,
//! window, fade, word id, origin or row name is the engine's.
//!
//! ```text
//! {"version": 1, "steps": [{"name": NAME, "after": "base" | STAGE, "from": TYPE, "to": TYPE,
//!    "operator": "evidence_read",
//!    "read": {"words": V, "d": D, "state_width": S, "window": W, "end": END, "cleared": [id, ...],
//!             "edges": [int, ...], "fades": [dec, ...], "scale": dec, "floor": dec | null,
//!             "origins": [mode name, ...],
//!             "state": {"leading": TYPE, "single": bool,
//!                       "groups": [{"row": TYPE, "columns": [int, ...] | null, "width": K}, ...]}}}]}
//! per step i, arrays named steps_{i}_...  (B = edges + 1 buckets, F = fades, O = origins):
//!   vectors <f8 [V, D]   bias <f8 [V]        word_free <f8 [V]      state_scale <f8 [S]
//!   rec <f8 [B]          rec_word <f8 [B, D] count <f8 [B]          gate <f8 [S, B]   state_word <f8 [S, D]
//!   match1 <f8 [B]       match1_word <f8 [D] match2 <f8 [B]         context <f8 [D, D]
//!   topic <f8 [F*D, D]   topic_scale <f8 [F*D]
//!   trust <f8 [O, 5, B]  (per origin: recency, count, match1, match2, context)
//!   group{j}_mean <f8 [K]  group{j}_matrix <f8 [K, K]  group_scale <f8 [sum of K]
//! ```

use super::fields::{bad, dec, floats, real, Out, Sec};
use super::CompositionStage;
use crate::evidence_read::{EvidenceParams, Trust};
use crate::state_read::{Projection, StateSpec};
use qlm_format::{Checkpoint, Error, Result};
use qlm_wgraph::Mode;
use serde_json::{json, Value};

pub(super) const NAME: &str = "steps";

/// One step of the section.
#[derive(Clone, Debug, PartialEq)]
pub struct StepSection {
    pub name: String,
    /// The stage it follows (`None`: directly above the base model).
    pub after: Option<CompositionStage>,
    pub from: String,
    pub to: String,
    pub read: EvidenceParams,
}

pub(super) fn to_section(steps: &[StepSection], out: &mut Out) -> Value {
    let mut list = Vec::new();
    for (i, s) in steps.iter().enumerate() {
        let (p, b) = (&s.read, s.read.buckets());
        let (v, d, sw, f) = (p.words, p.d, p.state_width(), p.fades.len());
        let mut put = |k: &str, shape: Vec<usize>, data: &[f64]| {
            out.float(&format!("{NAME}_{i}_{k}"), shape, data.to_vec())
        };
        put("vectors", vec![v, d], &p.vectors);
        put("bias", vec![v], &p.bias);
        put("word_free", vec![v], &p.word_free);
        put("state_scale", vec![sw], &p.state_scale);
        put("rec", vec![b], &p.rec);
        put("rec_word", vec![b, d], &p.rec_word);
        put("count", vec![b], &p.count);
        put("gate", vec![sw, b], &p.gate);
        put("state_word", vec![sw, d], &p.state_word);
        put("match1", vec![b], &p.match1);
        put("match1_word", vec![d], &p.match1_word);
        put("match2", vec![b], &p.match2);
        put("context", vec![d, d], &p.context);
        put("topic", vec![f * d, d], &p.topic);
        put("topic_scale", vec![f * d], &p.topic_scale);
        let trust: Vec<f64> = (p.trust.iter())
            .flat_map(|(_, t)| [&t.recency, &t.count, &t.match1, &t.match2, &t.context])
            .flatten()
            .copied()
            .collect();
        put("trust", vec![p.trust.len(), 5, b], &trust);
        let mut groups = Vec::new();
        for (j, g) in p.state.groups.iter().enumerate() {
            let k = g.mean.len();
            put(&format!("group{j}_mean"), vec![k], &g.mean);
            put(&format!("group{j}_matrix"), vec![k, k], &g.matrix);
            groups.push(json!({"row": g.row, "columns": g.columns, "width": k}));
        }
        put("group_scale", vec![p.state.scale.len()], &p.state.scale);
        list.push(json!({
            "name": s.name,
            "after": s.after.map_or("base", |a| a.name()),
            "from": s.from,
            "to": s.to,
            "operator": "evidence_read",
            "read": {
                "words": v, "d": d, "state_width": sw, "window": p.window, "end": p.end,
                "cleared": p.cleared, "edges": p.edges,
                "fades": p.fades.iter().map(|&x| dec(x)).collect::<Vec<_>>(),
                "scale": dec(p.scale), "floor": p.floor.map(dec),
                "origins": p.trust.iter().map(|t| t.0.name()).collect::<Vec<_>>(),
                "state": {"leading": p.state.leading, "single": p.state.single, "groups": groups},
            },
        }));
    }
    json!({"version": 1, "steps": list})
}

fn list<'a>(s: &Sec<'a>, k: &str) -> Result<&'a Vec<Value>> {
    (s.get(k)?.as_array()).ok_or(Error::Format(format!("{}.{k} must be a list", s.name)))
}

fn counts(s: &Sec<'_>, k: &str) -> Result<Vec<u64>> {
    (list(s, k)?.iter())
        .map(|x| x.as_u64())
        .collect::<Option<_>>()
        .ok_or(Error::Format(format!("{}.{k} must be counts", s.name)))
}

pub(super) fn from_section(ck: &Checkpoint, v: &Value) -> Result<Vec<StepSection>> {
    from_parts(v, &|name, shape| {
        let shape: Vec<Option<usize>> = shape.iter().map(|&x| Some(x)).collect();
        Ok(floats(ck, name, &shape)?.data.clone())
    })
}

/// The steps of section `v` (the module's format), their arrays from `array(name, shape)`: the one reader, for
/// a checkpoint and for a caller holding the arrays (a research fit writing them for the first time).
pub fn from_parts(
    v: &Value,
    array: &dyn Fn(&str, &[usize]) -> Result<Vec<f64>>,
) -> Result<Vec<StepSection>> {
    let top = Sec::versioned(&format!("config.{NAME}"), v, &["version", "steps"])?;
    let mut steps = Vec::new();
    for (i, item) in list(&top, "steps")?.iter().enumerate() {
        let name = format!("config.{NAME}.steps[{i}]");
        let s = Sec::new(
            &name,
            item,
            &["name", "after", "from", "to", "operator", "read"],
        )?;
        if s.text("operator")? != "evidence_read" {
            return bad(format!(
                "{name}: unknown operator {:?}",
                s.text("operator")?
            ));
        }
        let after = match s.text("after")? {
            "base" => None,
            stage => Some(CompositionStage::parse(stage)?),
        };
        let r = Sec::new(
            &format!("{name}.read"),
            s.get("read")?,
            &[
                "words",
                "d",
                "state_width",
                "window",
                "end",
                "cleared",
                "edges",
                "fades",
                "scale",
                "floor",
                "origins",
                "state",
            ],
        )?;
        let n = |k: &str| r.uint(k).map(|x| x as usize);
        let (words, d, sw) = (n("words")?, n("d")?, n("state_width")?);
        let edges: Vec<i64> = counts(&r, "edges")?.into_iter().map(|e| e as i64).collect();
        let fades = (list(&r, "fades")?.iter())
            .map(|x| real(x, &format!("{}.fades", r.name)))
            .collect::<Result<Vec<f64>>>()?;
        let (b, f) = (edges.len() + 1, fades.len());
        let get = |k: &str, shape: &[usize]| array(&format!("{NAME}_{i}_{k}"), shape);
        let origins = (list(&r, "origins")?.iter())
            .map(|o| o.as_str().and_then(Mode::from_name))
            .collect::<Option<Vec<Mode>>>()
            .ok_or(Error::Format(format!(
                "{}.origins must be origin names",
                r.name
            )))?;
        let rows = get("trust", &[origins.len(), 5, b])?;
        let trust = (origins.into_iter().zip(rows.chunks_exact(5 * b)))
            .map(|(m, t)| {
                let row = |j: usize| t[j * b..(j + 1) * b].to_vec();
                let t = Trust {
                    recency: row(0),
                    count: row(1),
                    match1: row(2),
                    match2: row(3),
                    context: row(4),
                };
                (m, t)
            })
            .collect();
        let st = Sec::new(
            &format!("{}.state", r.name),
            r.get("state")?,
            &["leading", "single", "groups"],
        )?;
        let mut groups = Vec::new();
        for (j, g) in list(&st, "groups")?.iter().enumerate() {
            let g = Sec::new(
                &format!("{}.groups[{j}]", st.name),
                g,
                &["row", "columns", "width"],
            )?;
            let k = g.uint("width")? as usize;
            let columns = match g.opt("columns") {
                None => None,
                Some(_) => Some(
                    counts(&g, "columns")?
                        .into_iter()
                        .map(|c| c as usize)
                        .collect(),
                ),
            };
            groups.push(Projection {
                row: g.text("row")?.to_string(),
                columns,
                mean: get(&format!("group{j}_mean"), &[k])?,
                matrix: get(&format!("group{j}_matrix"), &[k, k])?,
            });
        }
        let width: usize = groups.iter().map(|g| g.mean.len()).sum();
        let read = EvidenceParams {
            words,
            d,
            vectors: get("vectors", &[words, d])?,
            bias: get("bias", &[words])?,
            rec: get("rec", &[b])?,
            rec_word: get("rec_word", &[b, d])?,
            word_free: get("word_free", &[words])?,
            count: get("count", &[b])?,
            gate: get("gate", &[sw, b])?,
            state_word: get("state_word", &[sw, d])?,
            match1: get("match1", &[b])?,
            match1_word: get("match1_word", &[d])?,
            match2: get("match2", &[b])?,
            context: get("context", &[d, d])?,
            topic: get("topic", &[f * d, d])?,
            topic_scale: get("topic_scale", &[f * d])?,
            fades,
            scale: r.real("scale")?,
            floor: r
                .opt("floor")
                .map(|x| real(x, &format!("{}.floor", r.name)))
                .transpose()?,
            state_scale: get("state_scale", &[sw])?,
            edges,
            window: n("window")?,
            end: n("end")? as u32,
            cleared: counts(&r, "cleared")?
                .into_iter()
                .map(|c| c as u32)
                .collect(),
            trust,
            state: StateSpec {
                leading: st.text("leading")?.to_string(),
                groups,
                scale: get("group_scale", &[width])?,
                single: st.flag("single")?,
            },
        };
        read.check()
            .map_err(|e| Error::Format(format!("{name}: {e}")))?;
        steps.push(StepSection {
            name: s.text("name")?.to_string(),
            after,
            from: s.text("from")?.to_string(),
            to: s.text("to")?.to_string(),
            read,
        });
    }
    if steps.is_empty() {
        return bad(format!("config.{NAME}: a steps section with no step"));
    }
    Ok(steps)
}
