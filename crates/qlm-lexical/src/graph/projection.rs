//! Only this projection feeds the byte predictor. The audit returns no model data.
use super::*;

// Each continuation is a native unsigned property. Event 256 is end of story.
fn histogram(
    id: Id,
    label: &str,
    fields: &[(&str, Value)],
    cells: impl Iterator<Item = (usize, u32)>,
) -> Result<Body> {
    let named: Vec<_> = cells
        .map(|(y, n)| (format!("next_{y}"), Value::Uint(n.into())))
        .collect();
    let mut props = fields.to_vec();
    props.extend(named.iter().map(|(name, v)| (name.as_str(), *v)));
    node(id, label, &props)
}
pub(super) fn base(counts: &Counts) -> Result<Body> {
    histogram(BASE, "Marginal", &[], counts.cells.iter().copied())
}
pub(super) fn measurement(id: Id, e: &Evidence, cells: &[(u16, u32)]) -> Result<Body> {
    histogram(
        id + 1,
        "SpanEvidence",
        &[
            ("train", Value::Uint(e.train.into())),
            ("checks", Value::Uint(e.checks.into())),
            ("gain_bits", Value::Float(e.gain)),
        ],
        cells.iter().map(|&(y, n)| (y as usize, n)),
    )
}
fn read_counts(g: &Graph, id: Id) -> Result<Counts> {
    let mut counts = Counts::default();
    for (name, value) in g.get(id).map_err(err)?.record.properties() {
        if let Some(event) = name.strip_prefix("next_") {
            let y: usize = event.parse().map_err(err)?;
            let Value::Uint(n) = value else {
                return Err("invalid count".into());
            };
            if y > super::super::EOS || !(1..=160_000_000).contains(&n) {
                return Err("count range".into());
            }
            counts.n = counts.n.checked_add(n as u32).ok_or("count overflow")?;
            counts.cells.push((y, n as u32));
        }
    }
    if counts.n == 0 || counts.n > 160_000_000 || counts.cells.len() > 257 {
        return Err("invalid histogram".into());
    }
    Ok(counts)
}
pub(super) fn load(g: &Graph, n: usize, cancel: Cancel) -> Result<(Span, Vec<Vec<u8>>)> {
    let inventory = g.row(INVENTORY).map_err(err)?;
    let k = inventory.uses().len() as Id;
    if k >= 40_000_000 || g.counts().map_err(err)? != (5 + n as Id + 2 * k, 4 + n as Id + 6 * k) {
        return Err("unreachable or unexpected graph declarations".into());
    }
    let marginal = read_counts(g, BASE)?;
    let mut probabilities = [1. / 257.; 257];
    marginal.blend(&mut probabilities);
    let mut trie = compact::Trie::from_graph();
    let mut disabled = vec![];
    let mut order = Vec::with_capacity(k as usize);
    for edge in inventory.uses() {
        check(cancel)?;
        let id = edge.target;
        let Some(Value::Bytes(key)) = g.get(id).map_err(err)?.record.get("key") else {
            return Err("missing key".into());
        };
        if key.is_empty() || key.len() > super::super::MAX || id != address(key) {
            return Err("invalid key".into());
        }
        order.push((key, id));
    }
    // The disposable trie groups sorted siblings by their reversed parent
    // path. Its node indices stay identical to those of the fit traversal.
    order.sort_unstable_by(|(a, _), (b, _)| {
        a[1..]
            .iter()
            .rev()
            .cmp(b[1..].iter().rev())
            .then(a[0].cmp(&b[0]))
    });
    for (key, id) in order {
        check(cancel)?;
        exact(g, id, identity(id, key)?)?;
        let uses = g.row(id).map_err(err)?;
        let [proof, contribution, standing] = uses.uses() else {
            return Err("missing span inputs".into());
        };
        let active = match contribution.record.label {
            "Contributes" => true,
            "FrequencyOnly" => false,
            _ => return Err("invalid contribution".into()),
        };
        let withheld = match standing.record.label {
            "Withdrawn" => true,
            "Permitted" => false,
            _ => return Err("invalid standing".into()),
        };
        row(g, id, &links(id, contribution.record.label, withheld)?)?;
        row(g, proof.target, &provenance(id, key)?)?;
        let r = g.get(proof.target).map_err(err)?.record;
        let (Some(Value::Uint(train)), Some(Value::Uint(checks)), Some(Value::Float(gain))) =
            (r.get("train"), r.get("checks"), r.get("gain_bits"))
        else {
            return Err("untyped evidence".into());
        };
        let counts = read_counts(g, proof.target)?;
        if train.checked_add(checks) != Some(counts.n.into()) || train < 4 {
            return Err("invalid totals".into());
        }
        if withheld {
            disabled.push(key.to_vec());
        }
        trie.add_record(
            Evidence {
                key: key.to_vec(),
                train: train as u32,
                checks: checks as u32,
                gain,
                passes_screen: active,
                contributes: active && !withheld,
            },
            counts,
            withheld,
        )?;
    }
    disabled.sort_unstable();
    Ok((
        Span {
            keys: Vec::new(),
            trie,
            base: probabilities,
            marginal,
        },
        disabled,
    ))
}

pub(super) fn audit(g: &Graph, docs: &[String], cancel: Cancel) -> Result<()> {
    let rebuilt = compact::build(docs, cancel)?;
    exact(g, BASE, base(&rebuilt.marginal)?)?;
    let members = checked_keys(&rebuilt, cancel)?;
    row(g, INVENTORY, &members)?;
    for (key, member) in rebuilt.keys.iter().zip(members) {
        check(cancel)?;
        let id = member.target;
        let e = rebuilt.trie.evidence(key).ok_or("missing evidence")?;
        exact(g, id + 1, measurement(id, &e, rebuilt.trie.counts(key)?)?)?;
        if g.row(id)
            .map_err(err)?
            .uses()
            .get(1)
            .map(|u| u.record.label)
            != Some(role(&e))
        {
            return Err("screen replay mismatch".into());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Model;
    // Counterfactual projection for validation only. Public reopening must
    // independently detect tampered evidence before it can serve predictions.
    #[test]
    fn authoritative_counts_and_contribution_cause_the_prediction() -> Result<()> {
        let d = tempfile::tempdir().map_err(err)?;
        let path = d.path().join("counterfactual");
        let docs: Vec<_> = include_str!("../../fixtures/authority.txt")
            .lines()
            .cycle()
            .take(100)
            .map(str::to_owned)
            .collect();
        let pin = Model::build(&path, &docs)?;
        let mut actual = Model::open(&path, &pin)?;
        let before = actual.predict(b"un")?;
        let sham = actual.predict(b"n")?;
        let id = address(b"un");
        let e = actual.evidence(b"un").unwrap();
        for edit in [
            Edit::PutNode(
                id + 1,
                measurement(id, &e, &[(b'Z' as u16, e.train + e.checks)])?,
            ),
            Edit::SetRow(id, links(id, "FrequencyOnly", false)?),
        ] {
            let r = Repository::open(&path, Durability::Device).map_err(err)?;
            let mut store = r.load(Verify::Now).map_err(err)?;
            let head = r.head(LEX).map_err(err)?.unwrap();
            let revision = commit(&store, &[head], &[edit])
                .map_err(err)?
                .admit(&mut store)
                .map_err(err)?;
            let g = Graph::open(&store, revision).map_err(err)?;
            actual.span = load(&g, docs.len(), &|| false)?.0;
            assert_ne!(actual.predict(b"un")?, before);
            assert_eq!(actual.predict(b"n")?, sham);
            assert!(audit(&g, &docs, &|| false).is_err());
        }
        assert_eq!(Model::open(&path, &pin)?.predict(b"un")?, before);
        Ok(())
    }
}
