//! What a saved revision holds, as the manifests of the registered fits recorded it: the settings of each part, and the
//! digest of each array as the `.npy` file it then was. For comparing a repeated fit with its record (`refits.py`).
use qlm_block::saved::{digest_of, find, name_of};
use qlm_block::ExactMix;
use serde_json::{json, Map, Value};

/// A `.npy` file, version 1.0, as numpy writes it.
fn npy(kind: &str, shape: &[usize], bytes: impl Iterator<Item = u8>) -> Vec<u8> {
    const MAGIC: &[u8] = b"\x93NUMPY\x01\x00";
    const LENGTH: usize = 2;
    const ALIGNED: usize = 64;
    let sizes: Vec<String> = shape.iter().map(usize::to_string).collect();
    let shape = match &sizes[..] {
        [one] => format!("({one},)"),
        many => format!("({})", many.join(", ")),
    };
    let mut head = format!("{{'descr': '{kind}', 'fortran_order': False, 'shape': {shape}, }}");
    while !(MAGIC.len() + LENGTH + head.len() + 1).is_multiple_of(ALIGNED) {
        head.push(' ');
    }
    head.push('\n');
    let mut out = [MAGIC, &(head.len() as u16).to_le_bytes(), head.as_bytes()].concat();
    out.extend(bytes);
    out
}

fn main() {
    let place = std::env::args().nth(1).expect("PATH@REVISION");
    let opened = find(&place).unwrap();
    let (m, s) = (&opened.model, &opened.sections);
    let mut arrays = Map::new();
    let mut add = |name: String, kind: &str, shape: &[usize], bytes: Vec<u8>| {
        let digest = name_of(&digest_of(&npy(kind, shape, bytes.into_iter())));
        arrays.insert(name, digest.into());
    };
    let reals = |x: &[f64]| x.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let small = |x: &[u32]| x.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let flags = |x: &[bool]| x.iter().map(|&x| u8::from(x)).collect::<Vec<u8>>();
    assert!(m.values.is_none() && m.memory.is_none() && m.relevance.qb.is_none());
    let (rows, q1, w) = (m.embed.rows(), m.address.q1, &m.readout);
    add("ein".into(), "<f8", &[rows, m.d()], reals(&m.embed.table()));
    add("eq1".into(), "<f8", &[rows, q1], reals(&m.address.eq1));
    add("m".into(), "<f8", &[q1, q1], reals(&m.relevance.m));
    add("bb".into(), "<f8", &[4], reals(&m.relevance.bb));
    add("w".into(), "<f8", &[w.din + 1, w.v1], reals(&w.w));
    let mut settings = Map::new();
    if let Some(e) = &s.exact {
        for (i, t) in e.tables().iter().enumerate() {
            let (order, n) = (i + 1, [t.len()]);
            let keys = t.ctx.iter().flat_map(|x| x.to_le_bytes()).collect();
            add(format!("exact_memory_ctx_{order}"), "<u8", &n, keys);
            add(
                format!("exact_memory_next_{order}"),
                "<u4",
                &n,
                small(&t.next),
            );
            add(
                format!("exact_memory_count_{order}"),
                "<u4",
                &n,
                small(&t.count),
            );
        }
        let c = e.config();
        settings.insert(
            "exact_memory".into(),
            json!({"version": 1, "vocab": e.vocab(), "order": c.order, "key_bits": e.bits(),
                "discount": c.discount, "floor": c.floor}),
        );
    }
    if let Some(form) = &s.occurrences {
        let qlm_block::occurrence::Form::Reuse(r) = form else {
            panic!("a registered fit has the reuse read")
        };
        let n = [r.rarity.len()];
        add("occurrence_read_rarity".into(), "<f8", &n, reals(&r.rarity));
        settings.insert("occurrence_read".into(), serde_json::to_value(r).unwrap());
    }
    if let Some(c) = &s.clauses {
        let (links, common) = (&c.data.links, &c.data.common);
        add(
            "clause_read_links".into(),
            "|u1",
            &[links.len()],
            flags(links),
        );
        add(
            "clause_read_common".into(),
            "|u1",
            &[common.len()],
            flags(common),
        );
        settings.insert("clause_read".into(), serde_json::to_value(c).unwrap());
    }
    if let Some(r) = &s.selected {
        settings.insert("selected_read".into(), serde_json::to_value(r).unwrap());
    }
    if let Some(x) = &s.mixture {
        let Some(ExactMix::LogLinear { k_base, w, floor }) = &x.exact else {
            panic!("a registered fit mixes the exact memory log-linearly")
        };
        assert!(x.mask_terms.is_empty());
        settings.insert(
            "mixture".into(),
            json!({"version": 1, "mask_terms": [],
                "exact": {"kind": "log_linear", "k_base": k_base, "w": w, "floor": floor}}),
        );
    }
    let stages: Vec<Value> = s.composition.iter().map(|c| c.name().into()).collect();
    settings.insert("stages".into(), stages.into());
    let words = opened.words.join("\n") + "\n";
    println!(
        "{}",
        json!({"vocab": name_of(&digest_of(words.as_bytes())), "arrays": arrays, "settings": settings})
    );
}
