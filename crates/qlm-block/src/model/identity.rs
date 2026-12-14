//! **The identity of a changed model** (engine requirement 21). A model as its checkpoint gives it
//! has the checkpoint's id. One with a replaced part has its own:
//!
//! ```text
//! id = sha256(canonical JSON of {"parent": the checkpoint's id, "change": {part: hash, ...}})
//! ```
//!
//! over the parts that differ, bit for bit, from the checkpoint's. So a change that changes nothing
//! keeps the id, undoing a change restores it, and the order of the changes does not matter. A
//! part's hash is the sha256 of its canonical JSON, with numbers as exact text and each array as
//! its dtype, shape and the sha256 of its `.npy` file (the hash a checkpoint's manifest gives).
//!
//! The parts are those a model can be given anew: the value table, attention, relevance, context
//! map, further heads, interaction block, story read, readout terms over named rows, readout, and the story memory's
//! coefficients and sentence-opening operator. How a table is stored (sparse or dense) is no part.

use super::Model;
use crate::address::Relevance;
use crate::embed::Embeddings;
use crate::heads::ContextValue;
use qlm_format::{canonical, npy_bytes, sha256_hex, Array};
use serde_json::{json, Value};
use std::borrow::Cow;
use std::collections::BTreeMap;

/// The checkpoint a model was made from and what was changed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Derivation {
    /// The checkpoint's id.
    pub parent: String,
    /// Per changed part, its hash in the checkpoint and now.
    pub change: BTreeMap<&'static str, (String, String)>,
}

impl Derivation {
    /// `{"parent": id, "change": {part: hash}}`: what the model's id is the hash of.
    pub fn to_json(&self) -> Value {
        let change: BTreeMap<_, _> = self.change.iter().map(|(k, (_, new))| (*k, new)).collect();
        json!({"parent": self.parent, "change": change})
    }
}

/// A part's settings and arrays.
#[derive(Default)]
struct Part<'a> {
    settings: Value,
    arrays: Vec<(String, Vec<usize>, Cow<'a, [f64]>)>,
}

impl<'a> Part<'a> {
    fn add(&mut self, name: &str, shape: &[usize], data: impl Into<Cow<'a, [f64]>>) {
        (self.arrays).push((name.into(), shape.to_vec(), data.into()));
    }

    fn table(&mut self, name: &str, e: &'a Embeddings) {
        let shape = [e.rows(), e.d()];
        match e {
            Embeddings::Dense { data, .. } => self.add(name, &shape, data),
            _ => {
                let data: Vec<f64> = (0..e.rows()).flat_map(|i| e.row(i)).collect();
                self.add(name, &shape, data)
            }
        }
    }

    fn context(&mut self, name: &str, c: &'a Option<ContextValue>) {
        if let Some(c) = c {
            self.add(name, &[c.din, c.d], &c.u);
        }
    }

    fn relevance(&mut self, name: &str, r: &'a Relevance) {
        self.add(&format!("{name}m"), &[r.m.len()], &r.m);
        self.add(&format!("{name}bb"), &[4], &r.bb[..]);
        if let Some(q) = &r.qb {
            self.add(&format!("{name}qb"), &[q.len()], q);
        }
    }

    fn same(&self, o: &Part) -> bool {
        let bits = |x: &[f64], y: &[f64]| {
            x.len() == y.len() && x.iter().zip(y).all(|(a, b)| a.to_bits() == b.to_bits())
        };
        (self.settings == o.settings && self.arrays.len() == o.arrays.len())
            && (self.arrays.iter().zip(&o.arrays))
                .all(|(a, b)| a.0 == b.0 && a.1 == b.1 && bits(&a.2, &b.2))
    }

    fn hash(self) -> String {
        let arrays: BTreeMap<String, Value> = (self.arrays.into_iter())
            .map(|(n, shape, data)| {
                let sha = sha256_hex(&npy_bytes(&Array::new(shape.clone(), data.into_owned())));
                (n, json!({"dtype": "<f8", "shape": shape, "sha256": sha}))
            })
            .collect();
        hash(&json!({"settings": self.settings, "arrays": arrays}))
    }
}

fn hash(v: &Value) -> String {
    let text = canonical(v).expect("strings, integers, flags and lists only");
    sha256_hex(text.as_bytes())
}

/// A number's exact text.
fn num(x: f64) -> Value {
    format!("{x:?}").into()
}

type Read = for<'a> fn(&'a Model) -> Part<'a>;

const PARTS: [(&str, Read); 10] = [
    ("values", |m| {
        let mut p = Part::default();
        p.table("values", m.value_table());
        p
    }),
    ("attention", |m| Part {
        settings: m.attention.to_json(),
        ..Default::default()
    }),
    ("relevance", |m| {
        let mut p = Part::default();
        p.relevance("", &m.relevance);
        p
    }),
    ("context", |m| {
        let mut p = Part::default();
        p.context("u", &m.context);
        p
    }),
    ("heads", |m| {
        let mut p = Part {
            settings: m.heads.iter().map(|h| h.attention.to_json()).collect(),
            ..Default::default()
        };
        for (i, h) in m.heads.iter().enumerate() {
            p.relevance(&format!("{i}_"), &h.relevance);
            p.table(&format!("{i}_values"), &h.values);
            p.context(&format!("{i}_context"), &h.context);
        }
        p
    }),
    ("interaction", |m| {
        let mut p = Part::default();
        if let Some(b) = m.interaction.as_ref().map(|b| b.parts()) {
            p.settings = json!({"at": b.at});
            p.add("mu", &[b.din], b.mu);
            p.add("sd", &[b.din], b.sd);
            p.add("p", &[b.din, b.rank], b.p);
            p.add("r", &[b.din, b.rank], b.r);
            p.add("o", &[b.rank, b.dout], b.o);
        }
        p
    }),
    ("story_read", |m| {
        let mut p = Part::default();
        if let Some(r) = m.story_read.as_ref().map(|r| r.parts()) {
            p.settings = json!({"window": r.window, "din": r.din, "d": r.d, "rank": r.rank});
            p.add("values", &[r.values.len() / r.d, r.d], &r.values);
            p.add("q", &[r.din, r.rank], &r.q);
            p.add("k", &[r.d, r.rank], &r.k);
            if let Some(d) = &r.distance {
                p.add("value_maps", &[r.window, r.d, r.d], &d.value_maps);
                p.add("query_bias", &[r.din, r.window], &d.query_bias);
                p.add("bias", &[r.window], &d.bias);
            }
        }
        p
    }),
    ("readout_rows", |m| {
        let mut p = Part::default();
        if let Some(r) = &m.readout_rows {
            use crate::readout::rows::RowPart;
            let tables: Vec<_> = r.tables.iter().map(|t| t.name.clone()).collect();
            // a lookup part as [name, offset] (as it always was); a decayed mean as an object, decays by bits
            let terms: Vec<Vec<serde_json::Value>> = (r.terms.iter())
                .map(|t| {
                    (t.parts.iter())
                        .map(|p| match p {
                            RowPart::Lookup { table, offset } => {
                                json!([r.tables[*table].name, offset])
                            }
                            RowPart::DecayedMean {
                                table,
                                min_offset,
                                decays,
                                origins,
                            } => {
                                let mut v = json!({
                                    "decayed_mean": r.tables[*table].name,
                                    "min_offset": min_offset,
                                    "decays": decays.iter().map(|l| l.to_bits()).collect::<Vec<_>>(),
                                });
                                // an origin policy (requirement 33), every weight by bits; absent as before
                                if let Some(o) = origins {
                                    v["origin_weight"] = (o.named())
                                        .map(|(n, x)| (n.to_string(), json!(x.to_bits())))
                                        .collect::<serde_json::Map<_, _>>()
                                        .into();
                                }
                                v
                            }
                        })
                        .collect()
                })
                .collect();
            p.settings = json!({"before": r.before, "tables": tables, "terms": terms});
            // target filters (requirement 34), one per term (null: every outcome); absent as before
            if r.has_target_filter() {
                p.settings["target_filters"] = json!(r
                    .terms
                    .iter()
                    .map(|t| t.target.to_json())
                    .collect::<Vec<_>>());
            }
            // the recency brake, one count per term (0: none); absent as before
            if r.exclude_reach() > 0 {
                p.settings["exclude_recent"] =
                    json!(r.terms.iter().map(|t| t.exclude_recent).collect::<Vec<_>>());
            }
            for t in &r.tables {
                p.add(&format!("table_{}", t.name), &[t.rows, t.width], &t.data);
            }
            for (i, t) in r.terms.iter().enumerate() {
                p.add(&format!("term_{i}"), &[t.w.len() / r.v1(), r.v1()], &t.w);
            }
        }
        p
    }),
    ("readout", |m| {
        let mut p = Part::default();
        p.add("w", &[m.readout.din + 1, m.readout.v1], &m.readout.w);
        p
    }),
    ("story", |m| {
        let mut p = Part::default();
        if let Some(s) = &m.story {
            let coefficients: Vec<Value> = s.params.as_array().map(num).to_vec();
            let weight = s.opening.as_ref().map(|o| num(o.weight));
            p.settings = json!({"coefficients": coefficients, "opening": weight});
            if let Some(o) = &s.opening {
                p.add("opening", &[o.delta.len()], &o.delta);
            }
        }
        p
    }),
];

impl Model {
    /// This model, made from `from` by replacing parts, under its own identity (the module's
    /// documentation). Every way to replace a part ends here; a caller that sets a field itself
    /// must call it too.
    pub fn derived_from(mut self, from: &Model) -> Model {
        let mut d = from.derivation.clone().unwrap_or_else(|| Derivation {
            parent: from.id.clone(),
            change: BTreeMap::new(),
        });
        for (name, part) in PARTS {
            let (old, new) = (part(from), part(&self));
            if old.same(&new) {
                continue;
            }
            let new = new.hash();
            let first = match d.change.remove(name) {
                Some((first, _)) => first,
                None => old.hash(),
            };
            if first != new {
                d.change.insert(name, (first, new));
            }
        }
        (self.id, self.derivation) = match d.change.is_empty() {
            true => (d.parent, None),
            false => (hash(&d.to_json()), Some(d)),
        };
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench_data::{model, Sizes};

    fn changed(m: &Model, f: impl FnOnce(&mut Model)) -> Model {
        let mut c = m.clone();
        f(&mut c);
        c.derived_from(m)
    }

    #[test]
    fn a_changed_model_has_its_own_id_and_an_unchanged_one_its_checkpoints() {
        let m = model(Sizes::SMALL, false, 3);
        assert_eq!(changed(&m, |_| ()).id, m.id);
        // another way to store the same table
        assert_eq!(
            changed(&m, |c| *c = c.clone().with_sparse_embeddings()).id,
            m.id
        );
        assert_eq!(changed(&m, |c| c.values = Some(c.embed.clone())).id, m.id);
        let w = |c: &mut Model| c.readout.w[5] += 1e-15;
        let bb = |c: &mut Model| c.relevance.bb[1] = 0.25;
        let a = changed(&m, w);
        assert_ne!(a.id, m.id);
        let d = a.derivation.as_ref().unwrap();
        assert_eq!((d.parent.as_str(), d.change.len()), (m.id.as_str(), 1));
        assert_eq!(a.id, hash(&d.to_json()));
        assert!(a.id.len() == 64 && d.change.contains_key("readout"));
        // the same change gives the same id, in any order; undone, the checkpoint's
        assert_eq!(changed(&m, w).id, a.id);
        let (ab, ba) = (changed(&a, bb), changed(&changed(&m, bb), w));
        assert!(ab.id == ba.id && ab.id != a.id);
        assert_eq!(changed(&ab, |c| c.relevance = m.relevance.clone()).id, a.id);
        let back = changed(&a, |c| c.readout = m.readout.clone());
        assert!(back.id == m.id && back.derivation.is_none());
        // -0.0 is not 0.0
        let zero = changed(&m, |c| c.relevance.bb[0] = 0.0);
        assert_ne!(zero.id, changed(&m, |c| c.relevance.bb[0] = -0.0).id);
    }
}
