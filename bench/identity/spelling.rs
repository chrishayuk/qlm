//! Spelling transfer intervention, with identical target histories and mixture weights.
use super::*;
use std::collections::BTreeSet;

fn substitute(raw: &str, data: &[Event], spell: &Spell) -> Vec<Event> {
    let mut seen = BTreeSet::new();
    let mut reserved = 1.;
    let mut out = vec![];
    for (i, word) in raw.lines().enumerate() {
        let first = seen.insert(word);
        let p = spell.prob(word);
        if i >= START {
            let r = &data[i - START];
            assert_eq!(r.kind == 0, first);
            let mut row = r.p;
            row[0] = p;
            out.push(Event {
                p: row,
                unseen: reserved,
                group: r.group,
                kind: r.kind,
            });
        }
        if first {
            reserved -= p
        }
        assert!(reserved > 0.);
    }
    assert_eq!(out.len(), data.len());
    out
}
pub(super) fn compare(
    base: &Path,
    name: &str,
    data: &[Event],
    g: &Gate,
    summary: &mut BTreeMap<String, Value>,
) {
    let target = fs::read_to_string(base.join(format!("{name}.words"))).unwrap();
    let text = SOURCE.map(|n| fs::read_to_string(base.join(format!("{n}.words"))).unwrap());
    let src: Vec<_> = text.iter().flat_map(|s| s.lines()).collect();
    let wrong: Vec<String> = src.iter().map(|s| s.chars().rev().collect()).collect();
    let warm: Vec<_> = target.lines().take(START).collect();
    for (label, pre) in [
        ("pooled", src.clone()),
        ("reversed", wrong.iter().map(String::as_str).collect()),
        ("warm_check", vec![]),
        ("source_only", src),
    ] {
        let mut samples = pre;
        if label != "source_only" {
            samples.extend(&warm)
        }
        let sp = Spell::fit(&samples).unwrap();
        let alt = substitute(&target, data, &sp);
        if label == "warm_check" {
            for (x, y) in data.iter().zip(&alt) {
                assert!(
                    (x.p[0] / y.p[0] - 1.).abs() < 1e-10 && (x.unseen - y.unseen).abs() < 1e-10
                );
            }
        }
        let mut value = score(g, &alt[1024..]);
        value["table_bytes"] = json!(sp.1.nbytes());
        summary.insert(label.into(), value);
        if label == "pooled" {
            summary.insert(
                "pooled_memory".into(),
                score(&fit(&source(base), &ALL[..10], true, None), &alt[1024..]),
            );
        }
    }
}
