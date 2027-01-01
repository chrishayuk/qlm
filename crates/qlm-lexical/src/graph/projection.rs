//! Only this projection feeds the byte predictor. The replay returns no model data.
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
    let most = super::super::MAX_OBSERVATION_BYTES as u64;
    for (name, value) in g.get(id).map_err(storage)?.record.properties() {
        if let Some(event) = name.strip_prefix("next_") {
            let (Ok(y), Value::Uint(n)) = (event.parse::<usize>(), value) else {
                return Err(rejected("invalid count"));
            };
            if y > super::super::EOS || !(1..=most).contains(&n) {
                return Err(rejected("count range"));
            }
            counts.n = counts
                .n
                .checked_add(n as u32)
                .ok_or_else(|| rejected("count overflow"))?;
            counts.cells.push((y, n as u32));
        }
    }
    if counts.n == 0 || u64::from(counts.n) > most || counts.cells.len() > 257 {
        return Err(rejected("invalid histogram"));
    }
    Ok(counts)
}
/// The only source of the byte predictor: stated counts, contribution and standing.
pub(super) fn load(
    g: &Graph,
    n: usize,
    rule: &Rule,
    cancel: Cancel,
) -> Result<(Span, Vec<Vec<u8>>)> {
    let inventory = g.row(INVENTORY).map_err(storage)?;
    let k = inventory.uses().len() as Id;
    let s = rule.word_contexts as Id + 1;
    if k >= super::super::MAX_TRIE_NODES as Id
        || g.counts().map_err(storage)?
            != (6 + n as Id + 2 * k + 2 * s, 5 + n as Id + 6 * k + 6 * s)
    {
        return Err(rejected("unreachable or unexpected graph declarations"));
    }
    let marginal = read_counts(g, BASE)?;
    let mut probabilities = [1. / 257.; 257];
    marginal.blend(&mut probabilities, rule.smoothing);
    let mut trie = compact::Trie::from_graph();
    let mut disabled = vec![];
    let mut order = Vec::with_capacity(k as usize);
    for edge in inventory.uses() {
        check(cancel)?;
        let id = edge.target;
        let Some(Value::Bytes(key)) = g.get(id).map_err(storage)?.record.get("key") else {
            return Err(rejected("missing key"));
        };
        if key.is_empty() || key.len() > rule.maximum_bytes || id != address(key) {
            return Err(rejected("invalid key"));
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
        let uses = g.row(id).map_err(storage)?;
        let [proof, contribution, standing] = uses.uses() else {
            return Err(rejected("missing span inputs"));
        };
        let active = match contribution.record.label {
            "Contributes" => true,
            "FrequencyOnly" => false,
            _ => return Err(rejected("invalid contribution")),
        };
        let withheld = match standing.record.label {
            "Withdrawn" => true,
            "Permitted" => false,
            _ => return Err(rejected("invalid standing")),
        };
        row(g, id, &links(id, contribution.record.label, withheld)?)?;
        row(g, proof.target, &provenance(id, key)?)?;
        let r = g.get(proof.target).map_err(storage)?.record;
        let (Some(Value::Uint(train)), Some(Value::Uint(checks)), Some(Value::Float(gain))) =
            (r.get("train"), r.get("checks"), r.get("gain_bits"))
        else {
            return Err(rejected("untyped evidence"));
        };
        let counts = read_counts(g, proof.target)?;
        if train.checked_add(checks) != Some(counts.n.into())
            || train < rule.minimum_train.into()
            || !gain.is_finite()
        {
            return Err(rejected("invalid totals"));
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
            trie,
            base: probabilities,
            marginal,
        },
        disabled,
    ))
}

/// The word sources as stated: definition, typed evidence, contribution and standing.
pub(super) fn load_sources(g: &Graph, rule: &Rule) -> Result<Vec<SourceEvidence>> {
    let mut found = vec![];
    for index in 0..=rule.word_contexts {
        let id = source_id(index);
        exact(g, id, source(index, rule)?)?;
        let uses = g.row(id).map_err(storage)?;
        let [_, _, standing] = uses.uses() else {
            return Err(rejected("missing source inputs"));
        };
        let withheld = match standing.record.label {
            "Withdrawn" => true,
            "Permitted" => false,
            _ => return Err(rejected("invalid standing")),
        };
        row(g, id, &links(id, SUPPLIED, withheld)?)?;
        row(g, id + 1, &source_provenance(index)?)?;
        let r = g.get(id + 1).map_err(storage)?.record;
        let (Some(Value::Uint(stories)), Some(Value::Uint(checks)), Some(Value::Float(gain))) =
            (r.get("stories"), r.get("checks"), r.get("gain_bits"))
        else {
            return Err(rejected("untyped source evidence"));
        };
        let e = SourceEvidence {
            name: source_name(index, rule),
            preceding_words: (index < rule.word_contexts).then_some(index),
            stories: u32::try_from(stories).map_err(|_| rejected("source story count"))?,
            checks,
            gain,
            contributes: !withheld,
        };
        if !gain.is_finite() || stories > rule.source_check_stories as u64 {
            return Err(rejected("invalid source evidence"));
        }
        exact(g, id + 1, source_measurement(index, &e)?)?;
        found.push(e);
    }
    Ok(found)
}

/// Refit the observations under the declared rule and compare every
/// measurement. The refit is discarded and never feeds a predictor.
pub(super) fn replay(g: &Graph, corpus: &Corpus, rule: &Rule, cancel: Cancel) -> Result<()> {
    let differs = |what: &str| rejected(format!("replay mismatch: {what}"));
    let rebuilt = compact::build(corpus, rule, cancel)?;
    exact(g, BASE, base(&rebuilt.span.marginal)?).map_err(|_| differs("marginal counts"))?;
    let members = checked_keys(&rebuilt.keys, cancel)?;
    row(g, INVENTORY, &members).map_err(|_| differs("inventory"))?;
    for (key, member) in rebuilt.keys.iter().zip(members) {
        check(cancel)?;
        let id = member.target;
        let trie = &rebuilt.span.trie;
        let e = trie.evidence(key).ok_or_else(|| differs("inventory"))?;
        let named = |what: &str| differs(&format!("{what} of key {}", hex_key(key)));
        exact(g, id + 1, measurement(id, &e, trie.counts(key)?)?).map_err(|_| named("evidence"))?;
        let stated = g.row(id).map_err(storage)?;
        if stated.uses().get(1).map(|u| u.record.label) != Some(role(&e)) {
            return Err(named("contribution"));
        }
    }
    for (index, e) in rebuilt.sources.iter().enumerate() {
        let id = source_id(index);
        let named = |what: &str| differs(&format!("{what} of source {}", e.name));
        exact(g, id + 1, source_measurement(index, e)?).map_err(|_| named("evidence"))?;
    }
    Ok(())
}
fn hex_key(key: &[u8]) -> String {
    key.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Model;
    // Stated counts, contribution and rule parameters drive the public
    // predictor. Each edit is an ordinary Core commit and is reversible.
    #[test]
    fn stated_evidence_and_rule_cause_the_prediction_and_replay_reports_edits() -> Result<()> {
        let run = &|| false;
        let docs: Vec<_> = include_str!("../../fixtures/authority.txt")
            .lines()
            .cycle()
            .take(100)
            .map(str::to_owned)
            .collect();
        let id = address(b"un");
        for case in 0..4 {
            let d = tempfile::tempdir().map_err(storage)?;
            let path = d.path().join("counterfactual");
            let pin = Model::build(&path, &docs)?;
            Model::verify(&path, &pin, run)?;
            let original = Model::open(&path, &pin)?;
            let before = original.predict(b"un")?.map(f64::to_bits);
            let sham = original.predict(b"n")?.map(f64::to_bits);
            let e = original.evidence(b"un").unwrap();
            assert!(e.contributes);
            let mut rule = *original.rule();
            let stated = original.span.trie.counts(b"un")?;
            // The edit, its inverse, whether an unrelated prefix moves and
            // whether a replay under the declared rule still agrees.
            let (edit, inverse, local, replays) = match case {
                0 => (
                    Edit::PutNode(
                        id + 1,
                        measurement(id, &e, &[(b'Z' as u16, e.train + e.checks)])?,
                    ),
                    Edit::PutNode(id + 1, measurement(id, &e, stated)?),
                    true,
                    false,
                ),
                1 => (
                    Edit::SetRow(id, links(id, "FrequencyOnly", false)?),
                    Edit::SetRow(id, links(id, "Contributes", false)?),
                    true,
                    false,
                ),
                2 => {
                    rule.span_weight = 0.25;
                    (
                        Edit::PutNode(RULE, predictor(&rule, VERSION)?),
                        Edit::PutNode(RULE, predictor(original.rule(), VERSION)?),
                        false,
                        true,
                    )
                }
                _ => {
                    rule.gain_above_bits = 1e6;
                    (
                        Edit::PutNode(RULE, predictor(&rule, VERSION)?),
                        Edit::PutNode(RULE, predictor(original.rule(), VERSION)?),
                        false,
                        false,
                    )
                }
            };
            let publish = |edit: Edit| -> Result<String> {
                let mut r = Repository::open(&path, Durability::Device).map_err(storage)?;
                let store = r.load(Verify::Now).map_err(storage)?;
                let head = r.head(LEX).map_err(storage)?.unwrap();
                let c = commit(&store, &[head], &[edit]).map_err(storage)?;
                Ok(hex(r.publish(LEX, &c, &[]).map_err(storage)?))
            };
            let changed = publish(edit)?;
            let m = Model::open(&path, &changed)?;
            assert_eq!(m.rule(), &rule);
            // A declared threshold describes the fit. It does not rescreen.
            assert_eq!(m.predict(b"un")?.map(f64::to_bits) != before, case != 3);
            assert_eq!(
                m.predict(b"n")?.map(f64::to_bits) == sham,
                local || case == 3
            );
            let verdict = Model::verify(&path, &changed, run);
            assert_eq!(verdict.is_ok(), replays, "{verdict:?}");
            if !replays {
                assert!(matches!(verdict, Err(Error::Rejected(_))));
            }
            let restored = publish(inverse)?;
            Model::verify(&path, &restored, run)?;
            let back = Model::open(&path, &restored)?;
            assert_eq!(back.predict(b"un")?.map(f64::to_bits), before);
            assert_eq!(back.predict(b"n")?.map(f64::to_bits), sham);
            assert_eq!(
                Model::open(&path, &pin)?.predict(b"un")?.map(f64::to_bits),
                before
            );
        }
        Ok(())
    }
    // A source's stated measurement is reported as stated. Only the replay
    // compares it with the observations.
    #[test]
    fn edited_source_evidence_opens_as_stated_and_fails_replay() -> Result<()> {
        let run = &|| false;
        let docs: Vec<_> = include_str!("../../fixtures/authority.txt")
            .lines()
            .cycle()
            .take(100)
            .map(str::to_owned)
            .collect();
        let d = tempfile::tempdir().map_err(storage)?;
        let path = d.path().join("sources");
        let pin = Model::build(&path, &docs)?;
        let found = Model::open(&path, &pin)?.sources().to_vec();
        let mut edited = found[1].clone();
        edited.gain = 7.5;
        let commit_one = |parent: &str, e: &SourceEvidence| -> Result<String> {
            let mut repo = Repository::open(&path, Durability::Device).map_err(storage)?;
            let store = repo.load(Verify::Now).map_err(storage)?;
            let tip = repo.head(LEX).map_err(storage)?.ok_or("missing head")?;
            assert_eq!(hex(tip), parent);
            let c = commit(
                &store,
                &[tip],
                &[Edit::PutNode(source_id(1) + 1, source_measurement(1, e)?)],
            )
            .map_err(storage)?;
            publish(&mut repo, &c)
        };
        let changed = commit_one(&pin, &edited)?;
        assert_eq!(Model::open(&path, &changed)?.sources()[1].gain, 7.5);
        assert_eq!(
            Model::verify(&path, &changed, run),
            Err(rejected("replay mismatch: evidence of source history-1"))
        );
        let restored = commit_one(&changed, &found[1])?;
        assert_eq!(Model::open(&path, &restored)?.sources(), &found[..]);
        Model::verify(&path, &restored, run)
    }
}
