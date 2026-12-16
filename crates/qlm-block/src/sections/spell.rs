//! `config.spell` (version 1): the open vocabulary's token extension, character n-gram and
//! spelling read, and the text layer that maps text to ids.
//!
//! ```text
//! {"version": 1, "base": V1, "unk": U, "alphabet": "abc...9?", "fallback": 36, "order": 5,
//!  "lam": "0.9", "half": "1000000000.0", "beta": "40.0", "max_len": 24, "text": "sentences/1"}
//! spell_context      <u2 [C, order - 1]  context symbols (begin-of-word = 65535), zero-padded
//! spell_context_len  |u1 [C]             context lengths
//! spell_counts       <f8 [C, n_sym]      counts over the symbols (end-of-word last)
//! ```
//! Contexts are sorted by (length, symbols). `text` names the text layer (word splitting and
//! sentence ends) the ids were made with; the engine stores it, the text layer interprets it.

use super::fields::{bad, dec, floats, u1s, u2, Out, Sec};
use crate::spell::{CharNgram, SpellParams, SpellVocab};
use qlm_format::{Checkpoint, Error, IntData, Result};
use serde_json::{json, Value};

pub(super) const NAME: &str = "spell";

/// The spell section.
#[derive(Clone, Debug, PartialEq)]
pub struct SpellSection {
    pub vocab: SpellVocab,
    /// Shared ([`std::sync::Arc`]): a composition built from these sections holds the same n-gram.
    pub ngram: std::sync::Arc<CharNgram>,
    pub params: SpellParams,
    /// The text layer's name (e.g. "sentences/1").
    pub text: String,
    /// The most spelled words a document may remember (each keeps a key the width of the base vocabulary on
    /// the working graph): the checkpoint's declared budget. `None`: bounded by the session's ids only. An
    /// optional field (`max_words`), absent from checkpoints written before it existed.
    pub max_words: Option<u64>,
}

pub(super) fn to_section(s: &SpellSection, out: &mut Out) -> Value {
    let (order, n_sym) = (s.ngram.order(), s.ngram.n_sym());
    let w = order - 1;
    let mut e: Vec<(&Vec<u16>, &Vec<f64>)> = s.ngram.entries().collect();
    e.sort_by(|a, b| (a.0.len(), a.0).cmp(&(b.0.len(), b.0)));
    let mut ctx = Vec::with_capacity(e.len() * w);
    for (c, _) in &e {
        ctx.extend(c.iter().copied());
        ctx.extend(std::iter::repeat_n(0, w - c.len()));
    }
    out.int(
        &format!("{NAME}_context"),
        vec![e.len(), w],
        IntData::U2(ctx),
    );
    out.int(
        &format!("{NAME}_context_len"),
        vec![e.len()],
        IntData::U1(e.iter().map(|(c, _)| c.len() as u8).collect()),
    );
    out.float(
        &format!("{NAME}_counts"),
        vec![e.len(), n_sym],
        e.iter().flat_map(|(_, c)| c.iter().copied()).collect(),
    );
    let p = &s.params;
    let mut v = json!({"version": 1, "base": s.vocab.base, "unk": s.vocab.unk,
           "alphabet": s.vocab.symbols.iter().collect::<String>(), "fallback": s.vocab.fallback,
           "order": order, "lam": dec(p.lam), "half": dec(p.half), "beta": dec(p.beta),
           "max_len": p.max_len, "text": s.text});
    // written only when declared: a checkpoint without it is byte for byte what it was
    if let Some(n) = s.max_words {
        v["max_words"] = json!(n);
    }
    // written only when on: a checkpoint without it is byte for byte what it was
    if s.vocab.open {
        v["open_symbols"] = json!(true);
    }
    v
}

pub(super) fn from_section(ck: &Checkpoint, v: &Value, v1: usize) -> Result<SpellSection> {
    let s = Sec::versioned(
        &format!("config.{NAME}"),
        v,
        &[
            "version",
            "base",
            "unk",
            "alphabet",
            "fallback",
            "order",
            "lam",
            "half",
            "beta",
            "max_len",
            "text",
            "max_words",
            "open_symbols",
        ],
    )?;
    let base = s.uint("base")? as usize;
    if base != v1 {
        return bad(format!(
            "{}.base {base}; the checkpoint has {v1} outcomes",
            s.name
        ));
    }
    let err = |e: String| Error::Format(format!("{}: {e}", s.name));
    let unk = u32::try_from(s.uint("unk")?).map_err(|e| err(e.to_string()))?;
    let vocab = SpellVocab::new(
        base,
        unk,
        s.text("alphabet")?.chars().collect(),
        s.uint("fallback")? as usize,
    )
    .map_err(err)?;
    let vocab = match s.opt("open_symbols") {
        Some(_) if s.flag("open_symbols")? => vocab.with_open_symbols().map_err(err)?,
        _ => vocab,
    };
    let order = s.uint("order")? as usize;
    if !(1..=256).contains(&order) {
        return bad(format!("{}.order {order} outside 1..=256", s.name));
    }
    let n_sym = vocab.n_sym();
    let w = order - 1;
    let lens = u1s(ck, &format!("{NAME}_context_len"), &[None])?;
    let c = lens.len();
    let (ctx, _) = u2(ck, &format!("{NAME}_context"), &[Some(c), Some(w)])?;
    let counts = &floats(ck, &format!("{NAME}_counts"), &[Some(c), Some(n_sym)])?.data;
    let mut entries = Vec::with_capacity(c);
    for (i, &l) in lens.iter().enumerate() {
        let l = l as usize;
        let row = &ctx[i * w..(i + 1) * w];
        if l > w || row[l..].iter().any(|&x| x != 0) {
            return bad(format!(
                "{NAME}_context: row {i} has length {l} or nonzero padding"
            ));
        }
        entries.push((
            row[..l].to_vec(),
            counts[i * n_sym..(i + 1) * n_sym].to_vec(),
        ));
    }
    let ngram = CharNgram::from_tables(order, n_sym, entries).map_err(err)?;
    let params = SpellParams {
        lam: s.real("lam")?,
        half: s.real("half")?,
        beta: s.real("beta")?,
        max_len: s.uint("max_len")? as usize,
    };
    if !(0.0..=1.0).contains(&params.lam)
        || params.half.is_nan()
        || params.half <= 0.0
        || !params.beta.is_finite()
    {
        return bad(format!(
            "{}: lam in [0, 1], half > 0 and beta finite",
            s.name
        ));
    }
    Ok(SpellSection {
        vocab,
        ngram: std::sync::Arc::new(ngram),
        params,
        text: s.text("text")?.to_string(),
        max_words: match s.opt("max_words") {
            None => None,
            Some(_) => Some(s.uint("max_words")?),
        },
    })
}
