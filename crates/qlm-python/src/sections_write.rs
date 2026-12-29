//! `write_sections`: a native (format 3) checkpoint from its parts and composition sections (the binding of
//! qlm_block::sections::write_native), with its arguments' parsing.

use crate::args::err;
use crate::call::PyLibrary;
use crate::exact::PyExactMemory;
use numpy::PyReadonlyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use qlm_block as b;
use qlm_block::sections::{self, CompositionStage};
use std::collections::BTreeMap;

fn stage(s: &str) -> PyResult<CompositionStage> {
    [CompositionStage::ExactMemory, CompositionStage::MaskTerms]
        .into_iter()
        .find(|x| x.name() == s)
        .ok_or_else(|| PyValueError::new_err(format!("unknown composition stage {s:?}")))
}

fn item<'py, T>(d: &Bound<'py, PyDict>, k: &str) -> PyResult<T>
where
    T: for<'a> FromPyObject<'a, 'py, Error = PyErr>,
{
    let v = d
        .get_item(k)?
        .ok_or_else(|| PyValueError::new_err(format!("missing {k:?}")))?;
    v.extract::<T>()
        .map_err(|e| PyValueError::new_err(format!("{k}: {e}")))
}

fn only(d: &Bound<'_, PyDict>, what: &str, keys: &[&str]) -> PyResult<()> {
    for k in d.keys() {
        let k: String = k.extract()?;
        if !keys.contains(&k.as_str()) {
            return Err(PyValueError::new_err(format!("{what}: unknown key {k:?}")));
        }
    }
    Ok(())
}

/// mixture = {"exact": None | {"kind": "log_linear", "k_base", "w", "floor"}
///                         | {"kind": "linear", "floor", "bias", "coef": [...], "features": [...]},
///            "mask_terms": [{"mask": bool array, "g_unseen", "g_seen", "after_end": id | None}]}
fn mixture(d: &Bound<'_, PyDict>) -> PyResult<sections::Mixture> {
    only(d, "mixture", &["exact", "mask_terms"])?;
    let exact = match d.get_item("exact")? {
        None => None,
        Some(e) if e.is_none() => None,
        Some(e) => {
            let e = e.cast::<PyDict>()?;
            let kind: String = item(e, "kind")?;
            Some(match kind.as_str() {
                "log_linear" => {
                    only(e, "mixture.exact", &["kind", "k_base", "w", "floor"])?;
                    b::ExactMix::LogLinear {
                        k_base: item(e, "k_base")?,
                        w: item(e, "w")?,
                        floor: item(e, "floor")?,
                    }
                }
                "linear" => {
                    only(
                        e,
                        "mixture.exact",
                        &["kind", "floor", "bias", "coef", "features"],
                    )?;
                    let names: Vec<String> = item(e, "features")?;
                    b::ExactMix::Linear {
                        floor: item(e, "floor")?,
                        gate: b::Gate {
                            bias: item(e, "bias")?,
                            coef: item(e, "coef")?,
                        },
                        features: names
                            .iter()
                            .map(|n| b::GateFeature::parse(n).map_err(PyValueError::new_err))
                            .collect::<PyResult<_>>()?,
                    }
                }
                k => return Err(PyValueError::new_err(format!("mixture.exact kind {k:?}"))),
            })
        }
    };
    let mut mask_terms = Vec::new();
    if let Some(list) = d.get_item("mask_terms")? {
        for t in list.cast::<PyList>()?.iter() {
            let t = t.cast::<PyDict>()?;
            only(t, "mask term", &["mask", "g_unseen", "g_seen", "after_end"])?;
            let mo = t
                .get_item("mask")?
                .ok_or_else(|| PyValueError::new_err("mask term: missing \"mask\""))?;
            let m: PyReadonlyArray1<'_, bool> = mo
                .extract()
                .map_err(|e| PyValueError::new_err(format!("mask: {e}")))?;
            mask_terms.push(b::MaskTerm {
                mask: m.as_slice().map_err(err)?.to_vec(),
                g_unseen: item(t, "g_unseen")?,
                g_seen: item(t, "g_seen")?,
                after_end: item(t, "after_end")?,
            });
        }
    }
    Ok(sections::Mixture { exact, mask_terms })
}

/// Write a new checkpoint at `out` from a native model's parts (`native`; see `sections_native` for the dict) and
/// these sections. `exact` is a qlm.learn.ExactMemory, and `exact_prefix` the token ids its history starts with at the
/// start of a document (part of the composition section; empty for none); `mixture` a dict (see the module);
/// `composition` lists the stages innermost first. `capabilities` (a qlm.capabilities.Library) is the model's
/// capability library by content id, with the promotion provenance it records (`Library.provenance`); format 3 takes
/// one only with a read that names a program in it. `provenance` maps each section written to
/// {"writer": str, "sources": [{"path", "sha256"}], ...}. `dependencies` ([{"path", "sha256"}]) is recorded as
/// provenance.dependencies, the frozen manifest of the files the checkpoint was made from (part of its id). Returns
/// the new checkpoint id.
#[pyfunction]
#[pyo3(signature = (out, created, *, native, provenance, composition=Vec::new(), exact=None, exact_prefix=Vec::new(), mixture=None, dependencies=None, capabilities=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_sections(
    py: Python<'_>,
    out: &str,
    created: &str,
    native: &Bound<'_, PyDict>,
    provenance: &Bound<'_, PyDict>,
    composition: Vec<String>,
    exact: Option<PyRef<'_, PyExactMemory>>,
    exact_prefix: Vec<u32>,
    mixture: Option<&Bound<'_, PyDict>>,
    dependencies: Option<Vec<Bound<'_, PyDict>>>,
    capabilities: Option<PyRef<'_, PyLibrary>>,
) -> PyResult<String> {
    let n = crate::sections_native::parse(py, native)?;
    let deps = dependencies
        .unwrap_or_default()
        .iter()
        .map(|d| -> PyResult<sections::Dependency> {
            only(d, "a dependency", &["path", "sha256"])?;
            Ok(sections::Dependency {
                path: item(d, "path")?,
                sha256: item(d, "sha256")?,
            })
        })
        .collect::<PyResult<Vec<_>>>()?;
    let capabilities = capabilities
        .map(|l| {
            b::ModelLibrary::new(l.library().clone())
                .and_then(|m| m.with_provenance(l.provenance_records().clone()))
        })
        .transpose()
        .map_err(PyValueError::new_err)?;
    let s = b::Sections {
        exact: exact.map(|e| std::sync::Arc::clone(&e.inner)),
        mixture: mixture.map(self::mixture).transpose()?,
        composition: (composition.iter())
            .map(|x| stage(x))
            .collect::<PyResult<_>>()?,
        exact_prefix,
        capabilities,
        ..Default::default()
    };
    let mut prov = BTreeMap::new();
    for (k, v) in provenance.iter() {
        prov.insert(k.extract::<String>()?, crate::from_py_json(py, &v)?);
    }
    let by = sections::EntryPoint::PythonBinding;
    py.detach(|| {
        sections::write_native(
            &n.model,
            &s,
            n.policies.clone(),
            &prov,
            &deps,
            &n.hashes,
            by,
            out,
            created,
        )
    })
    .map_err(err)
}
