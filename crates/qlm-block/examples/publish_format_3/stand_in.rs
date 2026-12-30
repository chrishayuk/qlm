//! The learned slots, spelling, numeric read, counts and mask term of a frozen format 2 model whose base this engine no
//! longer runs, above a STAND-IN base: its embedding and addressing, and those rows of its readout that this engine has
//! a place for. It answers through every stage, but nobody fitted it: its answers say nothing about quality and do not
//! reproduce the frozen model's. Only the archived engine reproduces those.
use crate::Outcome;
use qlm_block::{Addressing, Arm, AttentionConfig, Embeddings, Model, Readout, Relevance};
use qlm_format::{sha256_hex, Array, Checkpoint, IntArray, IntData};
use serde_json::{json, Value};
use std::collections::BTreeMap;

const NAME: &str = "stand-in";
const TOP: usize = 4;

/// The stand-in by the digest of its numbers.
pub fn describe(m: &Model) -> String {
    let Embeddings::Dense { data, .. } = &m.embed else {
        unreachable!()
    };
    let all = [
        data,
        &m.address.eq1,
        &m.relevance.m,
        &m.relevance.bb.to_vec(),
        &m.readout.w,
    ]
    .map(|a| a.to_vec())
    .concat();
    let bytes: Vec<u8> = all.iter().flat_map(|x| x.to_le_bytes()).collect();
    format!(
        "a stand-in base, not fitted; numbers sha256 {}",
        sha256_hex(&bytes)
    )
}

pub fn base(ck: &Checkpoint) -> Outcome<Model> {
    let get = |n: &str| ck.arrays.get(n).ok_or_else(|| format!("no array {n}"));
    let (ein, eq1, w) = (get("ein")?, get("eq1")?, get("w")?);
    let (d, v1) = (ein.cols(), w.cols());
    let arm = Arm {
        attention: true,
        memory: false,
    };
    let din = d * arm.blocks();
    let rows = |r: std::ops::Range<usize>| w.data[r.start * v1..r.end * v1].to_vec();
    Ok(Model {
        id: NAME.into(),
        derivation: None,
        arm,
        v: v1 - 1,
        embed: Embeddings::dense(d, ein.data.clone()),
        values: None,
        address: Addressing {
            q1: eq1.cols(),
            eq1: eq1.data.clone(),
            bands: [1, 3, 7],
        },
        relevance: Relevance {
            m: get("m")?.data.clone(),
            bb: get("bb")?.data[..].try_into()?,
            qb: None,
        },
        top: TOP,
        attention: AttentionConfig::legacy(TOP),
        memory: None,
        readout: Readout {
            din,
            v1,
            w: [rows(0..din), rows(w.rows() - 1..w.rows())].concat(),
        },
    })
}

/// Says the frozen slot and numeric sections in the form this engine reads: the same numbers, each weight resolved.
pub fn say_as_format_3(ck: &mut Checkpoint) -> Outcome<()> {
    let config = &mut ck.manifest["config"];
    let gate = &config["numeric_read"]["value_gate"];
    config["numeric_read"]["end_prior"] = json!({"a": gate["a"], "b": gate["b"]});
    config["numeric_read"]["version"] = 2.into();
    let features = config["requires"]
        .as_array_mut()
        .ok_or("no list of features")?;
    features
        .iter_mut()
        .filter(|f| **f == "numeric-read/1")
        .for_each(|f| *f = "numeric-read/2".into());
    let read = &mut config["slots"]["read"];
    read["kind"] = "resolved".into();
    let real = |v: &Value| -> Outcome<f64> { Ok(v.as_str().ok_or("a decimal")?.parse()?) };
    let (a, b) = (real(&read["a"])?, real(&read["b"])?);
    let width = read["context"].as_u64().ok_or("no width")? as usize;

    let mut rows: BTreeMap<Vec<i64>, [Option<f64>; 3]> = BTreeMap::new();
    for (place, name) in ["n", "hit", "lam"].into_iter().enumerate() {
        let lost = || format!("no slots_{name}");
        let values = ck
            .arrays
            .remove(&format!("slots_{name}"))
            .ok_or_else(lost)?
            .data;
        let IntData::I8(keys) = ck
            .ints
            .remove(&format!("slots_{name}_keys"))
            .ok_or_else(lost)?
            .data
        else {
            return Err(lost().into());
        };
        for (k, v) in keys.chunks(width).zip(values) {
            rows.entry(k.to_vec()).or_default()[place] = Some(v);
        }
    }
    let n = rows.len();
    let weight = |[n, hit, fitted]: &[Option<f64>; 3]| {
        fitted.unwrap_or_else(|| (hit.unwrap_or(0.) + a) / (n.unwrap_or(0.) + a + b))
    };
    let source = |r: &[Option<f64>; 3]| (0..3).map(|i| u8::from(r[i].is_some()) << i).sum();
    let counts = |r: &[Option<f64>; 3]| [r[0].unwrap_or(0.), r[1].unwrap_or(0.)];
    ck.arrays.insert(
        "slots_rate".into(),
        Array::new(vec![n], rows.values().map(weight).collect()),
    );
    ck.arrays.insert(
        "slots_counts".into(),
        Array::new(vec![n, 2], rows.values().flat_map(counts).collect()),
    );
    let source = IntData::U1(rows.values().map(source).collect());
    ck.ints
        .insert("slots_source".into(), IntArray::new(vec![n], source));
    let keys = IntData::I8(rows.into_keys().flatten().collect());
    ck.ints.insert(
        "slots_rate_keys".into(),
        IntArray::new(vec![n, width], keys),
    );
    Ok(())
}
