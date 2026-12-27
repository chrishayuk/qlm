//! Converting between Python values and the block's: arrays, policies, interventions and
//! sequences in; the slot sweep's columns out.

use numpy::{IntoPyArray, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use qlm_block as b;

/// A rows x cols float64 array of row-major `data`.
pub(crate) fn arr<'py>(
    py: Python<'py>,
    data: Vec<f64>,
    rows: usize,
    cols: usize,
) -> PyResult<Bound<'py, numpy::PyArray2<f64>>> {
    Ok(numpy::ndarray::Array2::from_shape_vec((rows, cols), data)
        .map_err(err)?
        .into_pyarray(py))
}

/// A 2-D float64 array's values in row-major order, refused unless it is C-contiguous. numpy also calls a
/// Fortran-ordered array contiguous, and `as_slice` would hand back its memory in column order: read as rows, that
/// silently scrambles it (a checkpoint written from it would hold other values). Refused, never reordered: the
/// caller passes `np.ascontiguousarray(a)`.
pub(crate) fn slice2<'a>(a: &'a PyReadonlyArray2<'_, f64>, what: &str) -> PyResult<&'a [f64]> {
    let refuse = || {
        PyValueError::new_err(format!(
            "{what} must be C-contiguous float64 (np.ascontiguousarray); a Fortran-ordered or strided array is refused"
        ))
    };
    if !a.is_c_contiguous() {
        return Err(refuse());
    }
    a.as_slice().map_err(|_| refuse())
}

pub(crate) fn err(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// None or "threshold"; ("matched", M, bb); or ("explicit", [[(node, weight), ...] per position]).
pub(crate) fn parse_policy(p: Option<&Bound<'_, PyAny>>, q1: usize) -> PyResult<b::Policy> {
    let Some(p) = p else {
        return Ok(b::Policy::Threshold);
    };
    if p.is_none() {
        return Ok(b::Policy::Threshold);
    }
    if let Ok(s) = p.extract::<String>() {
        return match s.as_str() {
            "threshold" => Ok(b::Policy::Threshold),
            x => Err(PyValueError::new_err(format!("unknown policy {x:?}"))),
        };
    }
    let t = p.cast::<PyTuple>().map_err(|_| {
        PyValueError::new_err(
            "policy: None, 'threshold', ('matched', M, bb) or ('explicit', routes)",
        )
    })?;
    let kind: String = t.get_item(0)?.extract()?;
    match kind.as_str() {
        "matched" => {
            let m: PyReadonlyArray2<'_, f64> = t.get_item(1)?.extract()?;
            let bb: PyReadonlyArray1<'_, f64> = t.get_item(2)?.extract()?;
            let ms = slice2(&m, "M")?.to_vec();
            let bv = bb.as_slice().map_err(err)?;
            if ms.len() != q1 * q1 || bv.len() != 4 {
                return Err(PyValueError::new_err(format!(
                    "M must be {q1}x{q1} and bb 4 long"
                )));
            }
            Ok(b::Policy::Matched(b::Relevance {
                m: ms,
                bb: [bv[0], bv[1], bv[2], bv[3]],
                qb: None,
            }))
        }
        "explicit" => {
            let rows: Vec<Vec<(i128, f64)>> = t.get_item(1)?.extract()?;
            Ok(b::Policy::Explicit(
                rows.into_iter().map(route).collect::<PyResult<_>>()?,
            ))
        }
        x => Err(PyValueError::new_err(format!("unknown policy {x:?}"))),
    }
}

// BlockModel.run reports START as -1. Round trip it without casting
// arbitrary negative indices to unsigned positions.
fn route(slots: Vec<(i128, f64)>) -> PyResult<b::Route> {
    slots
        .into_iter()
        .map(|(id, weight)| {
            let node = if id == -1 {
                b::START_NODE
            } else {
                usize::try_from(id).map_err(|_| PyValueError::new_err("invalid route index"))?
            };
            Ok(b::Slot { node, weight })
        })
        .collect()
}

/// One policy for every sequence, or a list with one per sequence.
pub(crate) fn parse_policies(
    p: Option<&Bound<'_, PyAny>>,
    q1: usize,
    seqs: &[Vec<usize>],
) -> PyResult<Vec<b::Policy>> {
    let n = seqs.len();
    let policies = if let Some(l) = p.and_then(|p| p.cast::<PyList>().ok()) {
        if l.len() != n {
            return Err(PyValueError::new_err(format!(
                "{} policies for {n} sequences",
                l.len()
            )));
        }
        l.iter()
            .map(|x| parse_policy(Some(&x), q1))
            .collect::<PyResult<Vec<_>>>()?
    } else {
        vec![parse_policy(p, q1)?; n]
    };
    for (policy, seq) in policies.iter().zip(seqs) {
        policy.validate_positions(seq.len()).map_err(err)?;
    }
    Ok(policies)
}

pub(crate) fn parse_iv(o: &Bound<'_, PyAny>) -> PyResult<b::Intervention> {
    let t = o
        .cast::<PyTuple>()
        .map_err(|_| PyValueError::new_err("an intervention is a tuple"))?;
    let kind: String = t.get_item(0)?.extract()?;
    Ok(match kind.as_str() {
        "slot" => b::Intervention::ReplaceSlot { pos: t.get_item(1)?.extract()?, slot: t.get_item(2)?.extract()?, node: t.get_item(3)?.extract()? },
        "weight" => b::Intervention::SetSlotWeight { pos: t.get_item(1)?.extract()?, slot: t.get_item(2)?.extract()?, weight: t.get_item(3)?.extract()? },
        "route" => {
            b::Intervention::SetRoute { pos: t.get_item(1)?.extract()?, route: route(t.get_item(2)?.extract()?)? }
        }
        "memory_value" => b::Intervention::MemoryValue { key: t.get_item(1)?.extract()?, value: t.get_item(2)?.extract()? },
        "memory_key" => b::Intervention::MemoryKey { key: t.get_item(1)?.extract()?, value: t.get_item(2)?.extract()? },
        "decoder_column" => b::Intervention::DecoderColumn { class: t.get_item(1)?.extract()?, column: t.get_item(2)?.extract()? },
        x => return Err(PyValueError::new_err(format!("unknown intervention {x:?} (slot, weight, route, memory_value, memory_key, decoder_column)"))),
    })
}

pub(crate) fn check_seq(m: &b::Model, seq: &[usize]) -> PyResult<()> {
    if let Some(&t) = seq.iter().find(|&&t| t > m.v) {
        return Err(PyValueError::new_err(format!(
            "token {t} out of range (words 0..{}, END {})",
            m.v, m.v
        )));
    }
    Ok(())
}

/// One slot sweep row: sentence, position, slot, weight, occupant, node, log-probability, base.
pub(crate) type SweepRow = (usize, usize, usize, f64, usize, usize, f64, f64);

/// The slot sweep's rows as flat column arrays.
pub(crate) fn sweep_columns<'py>(
    py: Python<'py>,
    flat: &[SweepRow],
) -> PyResult<Bound<'py, PyDict>> {
    let o = PyDict::new(py);
    o.set_item(
        "sent",
        flat.iter()
            .map(|r| r.0 as i64)
            .collect::<Vec<_>>()
            .into_pyarray(py),
    )?;
    o.set_item(
        "pos",
        flat.iter()
            .map(|r| r.1 as i64)
            .collect::<Vec<_>>()
            .into_pyarray(py),
    )?;
    o.set_item(
        "slot",
        flat.iter()
            .map(|r| r.2 as i64)
            .collect::<Vec<_>>()
            .into_pyarray(py),
    )?;
    o.set_item(
        "weight",
        flat.iter()
            .map(|r| r.3)
            .collect::<Vec<_>>()
            .into_pyarray(py),
    )?;
    o.set_item(
        "occupant",
        flat.iter()
            .map(|r| r.4 as i64)
            .collect::<Vec<_>>()
            .into_pyarray(py),
    )?;
    o.set_item(
        "node",
        flat.iter()
            .map(|r| r.5 as i64)
            .collect::<Vec<_>>()
            .into_pyarray(py),
    )?;
    o.set_item(
        "logp",
        flat.iter()
            .map(|r| r.6)
            .collect::<Vec<_>>()
            .into_pyarray(py),
    )?;
    o.set_item(
        "base",
        flat.iter()
            .map(|r| r.7)
            .collect::<Vec<_>>()
            .into_pyarray(py),
    )?;
    Ok(o)
}

/// Both session bindings require bounded graph reads.
pub(crate) fn parse_read_path(path: &str, max_tokens: Option<usize>) -> PyResult<b::ReadPath> {
    use pyo3::exceptions::PyValueError;
    if path != "graph" {
        return Err(PyValueError::new_err(format!(
            "unsupported read_path {path:?}, use graph with max_tokens"
        )));
    }
    let max_tokens =
        max_tokens.ok_or_else(|| PyValueError::new_err("a session needs max_tokens"))?;
    Ok(b::ReadPath::Graph { max_tokens })
}
