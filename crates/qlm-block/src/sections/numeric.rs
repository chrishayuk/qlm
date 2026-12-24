//! `config.numeric_read` (version 2): the computation reads above the open vocabulary
//! ([`crate::compose::NumericStep`]): their settings, the quantity lexicon, the value read's
//! counted gate and, optionally, the Boolean read's gate, comparison and answer table.
//!
//! ```text
//! {"version": 2, "end_prior":{"a":"1","b":"3"},
//!  "read": {NumericReadConfig's JSON form, "kind": "numeric_read"},
//!  "lexicon": {"number_words": {"one": "1", ...}, "max_chars": 400, "prefixes": ["$"],
//!              "scale_after": {"%": "1/100"}, "sentence_end": [...], "question_end": [...],
//!              "not_in_question": [...], "frame_labels": [...], "label_sep": ":",
//!              "frame_window": 200},
//!  "value_gate": GATE,
//!  "boolean": null | {"gate": GATE, "comparison": {"rows": R, "dim": D, "tau": "0.4"},
//!                     "answers": {"answers": ["no", "yes"], "statuses": ["match", ...],
//!                                 "smoothing": "0.5"}}}
//! Optional (minimal native E3, written only when present):
//!  "address": {"families": ["R", "Q", "c1"], "bins": [[0, 1, 2], [0, 1, 2], []],
//!              "value": GATE, "boolean": null | GATE}
//! numeric_read_address_classes <u4 [V1]>         per base id: 0 no class, k + 1 class k
//! numeric_read_address_{value,boolean}_gate_*    as a gate's arrays
//! GATE = {"a": "0.1", "b": "20.0", "s": "2.0", "width": 4, "coarse_len": 2, "min_lam": "0.1",
//!         "pool_base": P, "pool_extra": ["...", ...]}
//! numeric_read_{value,bool}_gate_keys <u8 [K]>, _n <u4 [K]>, _hit <u4 [K]>   fine counts
//! numeric_read_comparison_rows <f8 [R, D]>        the comparison's rows (as used)
//! numeric_read_comparison_content |u1 [V1]        its content mask
//! numeric_read_answer_counts <f8 [S, A]>          counts per status (statuses order)
//! ```
//! A gate's word pool is the checkpoint's first `pool_base` vocabulary words (in id order)
//! followed by `pool_extra` (words its keys name that the vocabulary lacks). Values (number
//! words, scales) are qlm-alu's canonical text.

use super::fields::{bad, dec, floats, mask, u4, u8s, Out, Sec};
use crate::compare::{AnswerTable, Comparison, QuestionStatus};
use crate::compose::{AddressTable, BooleanData, EndPrior, NumericData, NumericReadConfig};
use crate::counted_gate::{CountedGate, GateParams};
use crate::model_library::ModelLibrary;
use crate::quantity::QuantityLexicon;
use qlm_alu::Value as Num;
use qlm_format::{Checkpoint, Error, IntData, Result};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

pub(super) const NAME: &str = "numeric_read";

/// The numeric read's settings and data.
#[derive(Clone, Debug)]
pub struct NumericSection {
    pub config: NumericReadConfig,
    pub data: NumericData,
}

impl PartialEq for NumericSection {
    fn eq(&self, o: &Self) -> bool {
        let (a, b) = (&self.data, &o.data);
        let lex = |l: &QuantityLexicon| lexicon_json(l);
        let boolean = match (&a.boolean, &b.boolean) {
            (None, None) => true,
            (Some(x), Some(y)) => {
                x.gate == y.gate && x.comparison == y.comparison && x.table == y.table
            }
            _ => false,
        };
        self.config == o.config
            && lex(&a.lexicon) == lex(&b.lexicon)
            && a.value_gate == b.value_gate
            && a.end_prior == b.end_prior
            && boolean
            && a.address == b.address
    }
}

fn sorted(s: &HashSet<String>) -> Vec<&String> {
    let mut v: Vec<&String> = s.iter().collect();
    v.sort();
    v
}

fn values(m: &HashMap<String, Num>) -> BTreeMap<&String, String> {
    m.iter().map(|(k, v)| (k, v.to_string())).collect()
}

fn lexicon_json(l: &QuantityLexicon) -> Value {
    json!({"number_words": values(&l.number_words), "max_chars": l.max_chars,
        "prefixes": l.prefixes, "scale_after": values(&l.scale_after),
        "sentence_end": sorted(&l.sentence_end), "question_end": sorted(&l.question_end),
        "not_in_question": sorted(&l.not_in_question), "frame_labels": sorted(&l.frame_labels),
        "label_sep": l.label_sep, "frame_window": l.frame_window})
}

fn gate_json(g: &CountedGate, name: &str, vocab: &[String], out: &mut Out) -> Value {
    let p = g.params();
    let pool = g.pool();
    let base = pool.iter().zip(vocab).take_while(|(a, b)| a == b).count();
    let (keys, n, hit) = g.fine_counts();
    out.int(
        &format!("{name}_keys"),
        vec![keys.len()],
        IntData::U8(keys.to_vec()),
    );
    out.int(&format!("{name}_n"), vec![n.len()], IntData::U4(n.to_vec()));
    out.int(
        &format!("{name}_hit"),
        vec![hit.len()],
        IntData::U4(hit.to_vec()),
    );
    json!({"a": dec(p.a), "b": dec(p.b), "s": dec(p.s), "width": p.width,
        "coarse_len": p.coarse_len, "min_lam": dec(p.min_lam), "pool_base": base,
        "pool_extra": pool[base..]})
}

pub(super) fn to_section(s: &NumericSection, vocab: &[String], out: &mut Out) -> Value {
    let d = &s.data;
    let vg = gate_json(&d.value_gate, &format!("{NAME}_value_gate"), vocab, out);
    let boolean = d.boolean.as_ref().map(|b| {
        let g = gate_json(&b.gate, &format!("{NAME}_bool_gate"), vocab, out);
        let c = &b.comparison;
        let r = c.rows().len() / c.dim();
        out.float(
            &format!("{NAME}_comparison_rows"),
            vec![r, c.dim()],
            c.rows().to_vec(),
        );
        out.mask(&format!("{NAME}_comparison_content"), c.content());
        let t = &b.table;
        let statuses: Vec<QuestionStatus> = [
            QuestionStatus::Match,
            QuestionStatus::Mismatch,
            QuestionStatus::Unknown,
        ]
        .into_iter()
        .filter(|&x| t.counts(x).is_some())
        .collect();
        let counts: Vec<f64> = (statuses.iter())
            .flat_map(|&x| t.counts(x).expect("filtered").to_vec())
            .collect();
        out.float(
            &format!("{NAME}_answer_counts"),
            vec![statuses.len(), t.answers().len()],
            counts,
        );
        json!({"gate": g, "comparison": {"rows": r, "dim": c.dim(), "tau": dec(c.tau())},
            "answers": {"answers": t.answers(),
                "statuses": statuses.iter().map(|x| x.name()).collect::<Vec<_>>(),
                "smoothing": dec(t.smoothing())}})
    });
    let (a, b) = d.end_prior.counts();
    let mut v = json!({"version":2,"end_prior":{"a":dec(a),"b":dec(b)},"read":s.config.to_json(), "lexicon": lexicon_json(&d.lexicon),
        "value_gate": vg, "boolean": boolean});
    // written only when present: a section without it is byte for byte what it was
    if let Some(a) = &d.address {
        out.int(
            &format!("{NAME}_address_classes"),
            vec![a.classes.len()],
            IntData::U4(a.classes.to_vec()),
        );
        let value = gate_json(&a.value, &format!("{NAME}_address_value_gate"), vocab, out);
        let boolean = (a.boolean.as_ref())
            .map(|b| gate_json(b, &format!("{NAME}_address_boolean_gate"), vocab, out));
        v["address"] = json!({"families": a.families, "bins": a.bins, "value": value,
            "boolean": boolean});
    }
    v
}

fn address(ck: &Checkpoint, v: &Value, v1: usize) -> Result<AddressTable> {
    let name = format!("config.{NAME}.address");
    let s = Sec::new(&name, v, &["families", "bins", "value", "boolean"])?;
    let families = strings(&s, "families")?;
    let bins = (list(&s, "bins")?.iter())
        .map(|b| {
            (b.as_array().ok_or(()))
                .and_then(|x| {
                    x.iter()
                        .map(|e| e.as_u64().ok_or(()))
                        .collect::<std::result::Result<Vec<u64>, ()>>()
                })
                .map_err(|_| Error::Format(format!("{name}.bins: lists of counts")))
        })
        .collect::<Result<Vec<_>>>()?;
    let classes = u4(ck, &format!("{NAME}_address_classes"), &[Some(v1)])?.to_vec();
    let value = gate(
        ck,
        s.get("value")?,
        &format!("{name}.value"),
        &format!("{NAME}_address_value_gate"),
    )?;
    let boolean = match s.opt("boolean") {
        None | Some(Value::Null) => None,
        Some(b) => Some(Arc::new(gate(
            ck,
            b,
            &format!("{name}.boolean"),
            &format!("{NAME}_address_boolean_gate"),
        )?)),
    };
    AddressTable::new(
        families,
        bins,
        Arc::new(classes),
        Arc::new(value),
        boolean,
        v1,
    )
    .map_err(|e| Error::Format(format!("{name}: {e}")))
}

fn list<'a>(s: &Sec<'a>, k: &str) -> Result<&'a Vec<Value>> {
    s.get(k)?
        .as_array()
        .ok_or(Error::Format(format!("{}.{k} must be a list", s.name)))
}

fn strings(s: &Sec<'_>, k: &str) -> Result<Vec<String>> {
    list(s, k)?
        .iter()
        .map(|v| {
            v.as_str()
                .map(String::from)
                .ok_or(Error::Format(format!("{}.{k}: strings", s.name)))
        })
        .collect()
}

fn value_map(s: &Sec<'_>, k: &str) -> Result<HashMap<String, Num>> {
    let m: &Map<String, Value> = s
        .get(k)?
        .as_object()
        .ok_or(Error::Format(format!("{}.{k} must be an object", s.name)))?;
    m.iter()
        .map(|(w, v)| {
            let t = v.as_str().unwrap_or_default();
            Num::parse_bounded(t, crate::execution_contracts::MAX_DIGITS)
                .map(|x| (w.clone(), x))
                .map_err(|e| Error::Format(format!("{}.{k}.{w}: {e}", s.name)))
        })
        .collect()
}

fn lexicon(v: &Value) -> Result<QuantityLexicon> {
    let s = Sec::new(
        &format!("config.{NAME}.lexicon"),
        v,
        &[
            "number_words",
            "max_chars",
            "prefixes",
            "scale_after",
            "sentence_end",
            "question_end",
            "not_in_question",
            "frame_labels",
            "label_sep",
            "frame_window",
        ],
    )?;
    let set = |k: &str| strings(&s, k).map(|v| v.into_iter().collect::<HashSet<_>>());
    Ok(QuantityLexicon {
        number_words: value_map(&s, "number_words")?,
        max_chars: s.uint("max_chars")? as usize,
        prefixes: strings(&s, "prefixes")?,
        scale_after: value_map(&s, "scale_after")?,
        sentence_end: set("sentence_end")?,
        question_end: set("question_end")?,
        not_in_question: set("not_in_question")?,
        frame_labels: set("frame_labels")?,
        label_sep: s.text("label_sep")?.into(),
        frame_window: s.uint("frame_window")? as usize,
    })
}

fn gate(ck: &Checkpoint, v: &Value, what: &str, arrays: &str) -> Result<CountedGate> {
    let s = Sec::new(
        what,
        v,
        &[
            "a",
            "b",
            "s",
            "width",
            "coarse_len",
            "min_lam",
            "pool_base",
            "pool_extra",
        ],
    )?;
    let base = s.uint("pool_base")? as usize;
    if base > ck.vocab.len() {
        return bad(format!("{what}.pool_base {base} exceeds the vocabulary"));
    }
    let mut pool: Vec<String> = ck.vocab[..base].to_vec();
    pool.extend(strings(&s, "pool_extra")?);
    let params = GateParams {
        a: s.real("a")?,
        b: s.real("b")?,
        s: s.real("s")?,
        width: s.uint("width")? as usize,
        coarse_len: s.uint("coarse_len")? as usize,
        min_lam: s.real("min_lam")?,
    };
    let keys = u8s(ck, &format!("{arrays}_keys"), &[None])?.to_vec();
    let k = keys.len();
    let n = u4(ck, &format!("{arrays}_n"), &[Some(k)])?.to_vec();
    let hit = u4(ck, &format!("{arrays}_hit"), &[Some(k)])?.to_vec();
    CountedGate::from_packed(&pool, keys, n, hit, params)
        .map_err(|e| Error::Format(format!("{what}: {e}")))
}

fn boolean(ck: &Checkpoint, v: &Value, v1: usize) -> Result<BooleanData> {
    let name = format!("config.{NAME}.boolean");
    let s = Sec::new(&name, v, &["gate", "comparison", "answers"])?;
    let g = gate(
        ck,
        s.get("gate")?,
        &format!("{name}.gate"),
        &format!("{NAME}_bool_gate"),
    )?;
    let c = Sec::new(
        &format!("{name}.comparison"),
        s.get("comparison")?,
        &["rows", "dim", "tau"],
    )?;
    let (r, d) = (c.uint("rows")? as usize, c.uint("dim")? as usize);
    let rows = floats(ck, &format!("{NAME}_comparison_rows"), &[Some(r), Some(d)])?;
    let content = mask(ck, &format!("{NAME}_comparison_content"), v1)?;
    let comparison = Comparison::new(rows.data.clone(), d, false, content, c.real("tau")?)
        .map_err(|e| Error::Format(format!("{}: {e}", c.name)))?;
    let a = Sec::new(
        &format!("{name}.answers"),
        s.get("answers")?,
        &["answers", "statuses", "smoothing"],
    )?;
    let answers = strings(&a, "answers")?;
    let statuses = strings(&a, "statuses")?;
    let counts = floats(
        ck,
        &format!("{NAME}_answer_counts"),
        &[Some(statuses.len()), Some(answers.len())],
    )?;
    let mut table = HashMap::new();
    for (i, st) in statuses.iter().enumerate() {
        let status = QuestionStatus::parse(st)
            .ok_or(Error::Format(format!("{}: unknown status {st:?}", a.name)))?;
        let row = &counts.data[i * answers.len()..(i + 1) * answers.len()];
        let m: HashMap<String, f64> = answers.iter().cloned().zip(row.iter().copied()).collect();
        if table.insert(status, m).is_some() {
            return bad(format!("{}: status {st:?} repeated", a.name));
        }
    }
    let t = AnswerTable::new(table, a.real("smoothing")?)
        .map_err(|e| Error::Format(format!("{}: {e}", a.name)))?;
    if t.answers() != answers.as_slice() {
        return bad(format!(
            "{}.answers must be distinct and sorted, each counted",
            a.name
        ));
    }
    Ok(BooleanData {
        gate: Arc::new(g),
        comparison: Arc::new(comparison),
        table: Arc::new(t),
    })
}

/// The section, its capability ids resolved in `library` (the checkpoint's `capabilities` section).
pub(super) fn from_section(
    ck: &Checkpoint,
    v: &Value,
    v1: usize,
    library: Option<&ModelLibrary>,
) -> Result<NumericSection> {
    let s = Sec::new(
        &format!("config.{NAME}"),
        v,
        &[
            "version",
            "read",
            "lexicon",
            "value_gate",
            "end_prior",
            "boolean",
            "address",
        ],
    )?;
    let config = NumericReadConfig::from_json_with(s.get("read")?, library)
        .map_err(|e| Error::Format(format!("config.{NAME}.read: {e}")))?;
    let version = s.uint("version")?;
    let legacy = ck.requires()?.iter().any(|r| r == super::LEGACY_NUMERIC);
    let expected = if legacy { 1 } else { 2 };
    if version != expected || (legacy && v.get("end_prior").is_some()) {
        return bad("config.numeric_read requires version 2 for an explicit end_prior and version 1 for legacy data");
    }
    let value_gate = Arc::new(gate(
        ck,
        s.get("value_gate")?,
        &format!("config.{NAME}.value_gate"),
        &format!("{NAME}_value_gate"),
    )?);
    let (a, b) = if version == 1 {
        let p = value_gate.params();
        (p.a, p.b)
    } else {
        let prior = Sec::new(
            "config.numeric_read.end_prior",
            s.get("end_prior")?,
            &["a", "b"],
        )?;
        (prior.real("a")?, prior.real("b")?)
    };
    let data = NumericData {
        lexicon: Arc::new(lexicon(s.get("lexicon")?)?),
        value_gate,
        end_prior: EndPrior::new(a, b).map_err(Error::Format)?,
        boolean: s.opt("boolean").map(|b| boolean(ck, b, v1)).transpose()?,
        address: s.opt("address").map(|a| address(ck, a, v1)).transpose()?,
    };
    Ok(NumericSection { config, data })
}

#[cfg(test)]
mod max_digits_tests {
    use super::*;
    use crate::execution_contracts::MAX_DIGITS;

    /// A checkpoint lexicon's values are read up to MAX_DIGITS decimal digits and refused past it.
    #[test]
    fn a_lexicon_value_is_bounded_by_max_digits() {
        let map = |digits: usize| {
            let v = serde_json::json!({"number_words": {"big": "9".repeat(digits)}});
            let s = Sec::new("lexicon", &v, &["number_words"]).unwrap();
            value_map(&s, "number_words")
        };
        assert!(map(MAX_DIGITS).is_ok());
        assert!(map(MAX_DIGITS + 1).is_err());
    }
}
