use super::*;
use std::{cell::Cell, fs, path::PathBuf};
struct Scratch(PathBuf);
impl Scratch {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "qlm-lexical-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn path(&self) -> PathBuf {
        self.0.join("model.db")
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn fixture() -> Vec<String> {
    let docs: Vec<_> = [
        "Ada Ada had 11 red apples.\r\nAda had tea.",
        "Ada had tea. Ada had 🫖 tea.",
        "Ada had 11 red apples.\tMia had milk.",
        "The dax was here. The dax was there.",
        "Mia had tea. Ada had tea.",
        "Ada had milk. Mia had 11 red apples.",
        "Mia had 11 red apples. Ada had tea.",
        "The dax was here.\nAda had milk.",
        "Ada had 11 red apples. Ada had tea.",
        "Mia had tea.\r\nThe dax was there.",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    docs
}
// Predictions and proposals use the independent a498dc74 oracle.
// Storage identity changes. The independent numerical oracle remains frozen.
#[test]
fn standalone_conformance() -> Result<()> {
    let docs = fixture();
    let prompts = [
        "Ada",
        "Mia had",
        "The dax was",
        "New\0猫\tAda had",
        "Zoe\u{301} 🫖 11",
        "Ada Ada had 11 red",
        "",
        "Ada had\r\nThe dax",
    ];
    let temp = Scratch::new();
    let path = temp.path();
    let pin = Model::build(&path, &docs)?;
    let m = Model::open(&path, &pin)?;
    let mut dist = Vec::new();
    let mut words = Vec::new();
    let mut count = 0;
    for prompt in prompts {
        for i in 0..=prompt.len() {
            for v in m.predict(&prompt.as_bytes()[..i])? {
                dist.extend(v.to_le_bytes())
            }
        }
        let offers = m.proposals(prompt)?;
        assert!(offers.iter().map(|p| p.probability).sum::<f64>() <= 1.);
        for p in offers {
            assert_eq!(p.pin, pin);
            let mut mask = 0u16;
            for source in p.sources {
                mask |= match source {
                    Source::Words => 1,
                    Source::Prompt => 2,
                    Source::Frequency => 4,
                    Source::Utility => 8,
                    Source::Longest => 16,
                    Source::Joint => 32,
                    Source::Spelling => 128,
                };
            }
            count += 1;
            words.extend((p.form.len() as u32).to_le_bytes());
            words.extend(p.form.as_bytes());
            words.extend(p.probability.to_le_bytes());
            words.extend(mask.to_le_bytes());
        }
        words.extend(0u32.to_le_bytes());
    }
    assert_eq!(dist.len(), 91 * 257 * 8);
    assert_eq!(
        graph::digest(&dist),
        "cc179c32e417516ade2026ea737f52ca0d86f095c0de261b19de2ced32c44f10"
    );
    assert_eq!(count, 36);
    assert_eq!(
        graph::digest(&words),
        "af0bc14f65d365f606c255ec0a4d7471520fe9aa2bba7aa711d506137bfceb46"
    );
    Ok(())
}
#[test]
fn lossless_occurrences_and_open_expression() -> Result<()> {
    let t = Scratch::new();
    let path = t.path();
    let doc = "\0É e\u{301}\tAda Ada\r\n🫖 <unk> 009\u{b}";
    let docs = vec![doc.to_owned(), doc.to_owned(), String::new()];
    let pin = Model::build(&path, &docs)?;
    let m = Model::open(&path, &pin)?;
    assert_eq!(docs, m.stories());
    let w = m.words(0)?;
    assert_ne!(w[2], w[3]);
    assert_eq!(w[2].identity, w[3].identity);
    assert_eq!(m.resolve(&w[2])?, b"Ada");
    assert_eq!(m.words(1)?[2].identity, w[2].identity);
    assert_ne!(m.words(1)?[2], w[2]);
    assert_eq!(m.resolve(&m.occurrence(0, 2, 3)?)?, &doc.as_bytes()[2..3]);
    assert!(m.occurrence(0, 2, 2).is_err());
    assert!(m.occurrence(3, 0, 1).is_err());
    let mut fake = w[2].clone();
    fake.start += 1;
    assert!(m.resolve(&fake).is_err());
    for s in [
        doc,
        "",
        "新しい flibberwock 👋🏽 𝟘\u{10ffff}",
        "\0\u{800}\u{d7ff}\u{10000}",
    ] {
        let mut bits = 0.;
        for i in 0..=s.len() {
            let p = &s.as_bytes()[..i];
            let d = m.predict(p)?;
            assert!((d.iter().sum::<f64>() - 1.).abs() < 1e-12);
            assert_eq!(d[EOS] > 0., s.is_char_boundary(i));
            for (b, q) in d[..256].iter().enumerate() {
                let mut test = p.to_vec();
                test.push(b as u8);
                let legal = std::str::from_utf8(&test)
                    .err()
                    .is_none_or(|e| e.error_len().is_none());
                assert_eq!(*q > 0., legal);
            }
            bits -= libm::log2(d[s.as_bytes().get(i).map_or(EOS, |b| *b as usize)]);
        }
        let score = m.score(s)?;
        assert_eq!(score.bits, bits);
        assert_eq!(score.bits_per_byte.is_none(), s.is_empty());
        assert_eq!(score.stop_bits, -libm::log2(m.predict(s.as_bytes())?[EOS]));
    }
    for invalid in [
        &[255][..],
        &[128],
        &[0xed, 0xa0],
        &[0xf4, 0x90],
        &[0xe0, 0x9f],
        &[0xc0, 0x80],
    ] {
        assert!(m.predict(invalid).is_err())
    }
    Ok(())
}
#[test]
fn intervention_and_append_preserve_prior_pins() -> Result<()> {
    let t = Scratch::new();
    let path = t.path();
    let docs = fixture();
    let a = Model::build(&path, &docs)?;
    let m = Model::open(&path, &a)?;
    let mut hit = None;
    for end in 1..=docs[0].len() {
        let spans = m.spans_at(0, end)?;
        if spans.len() > 1 && spans.iter().any(|s| s.contributes) {
            hit = Some((end, spans.into_iter().find(|e| e.contributes).unwrap()));
            break;
        }
    }
    let (end, span) = hit.expect("overlapping screened witness");
    let p = &docs[0].as_bytes()[..end];
    let before = m.predict(p)?;
    let b = Model::set_span(&path, &a, &span.key, false)?;
    let off = Model::open(&path, &b)?;
    assert_ne!(off.predict(p)?, before);
    assert_eq!(off.predict(b"unrelated!")?, m.predict(b"unrelated!")?);
    assert_eq!(off.withdrawn(), Some(span.key.as_slice()));
    assert!(off.score_controls(&docs, 17, &|| false).is_err());
    let e = off.evidence(&span.key).unwrap();
    assert!(e.passes_screen && !e.contributes);
    assert!(Model::set_span(&path, &a, &span.key, false).is_err());
    assert!(Model::set_span(&path, &b, b"no", true).is_err());
    let c = Model::set_span(&path, &b, &span.key, true)?;
    let d = Model::append(&path, &c, &["never-seen 🐾".to_owned()])?;
    assert!(Model::append(&path, &c, &docs).is_err());
    let latest = Model::open(&path, &d)?;
    assert_eq!(latest.stories().len(), 11);
    assert_eq!(latest.words(10)?.len(), 2);
    assert!(latest.resolve(&m.words(0)?[0]).is_err());
    assert_eq!(Model::open(&path, &a)?.predict(p)?, before);
    assert_eq!(Model::open(&path, &b)?.predict(p)?, off.predict(p)?);
    assert_eq!(Model::open(&path, &c)?.predict(p)?, before);
    assert_eq!(Model::open(&path, &c)?.stories(), docs);
    assert!(Model::open(&path, &"0".repeat(64)).is_err());
    assert!(Model::open(&path, &c.to_uppercase()).is_err());
    Ok(())
}
#[test]
fn story_append_and_replay() -> Result<()> {
    let t = Scratch::new();
    let path = t.path();
    let docs = vec!["".to_owned(); 1000];
    let a = Model::build(&path, &docs)?;
    let b = Model::append(&path, &a, &["a".to_owned()])?;
    let extra = vec!["🙂🫖".to_owned(); 9000];
    let c = Model::append(&path, &b, &extra)?;
    let m = Model::open(&path, &c)?;
    assert_eq!(&m.stories()[..1000], docs);
    assert_eq!(m.stories()[1000], "a");
    assert_eq!(&m.stories()[1001..], extra);
    assert_eq!(Model::open(&path, &b)?.stories().len(), 1001);
    assert_eq!(Model::open(&path, &a)?.stories(), docs);
    Ok(())
}
#[test]
fn limits_cancellation_and_generation() -> Result<()> {
    let t = Scratch::new();
    let path = t.path();
    assert!(Model::build(&path, &[]).is_err());
    assert!(Model::build(&path, &["x".repeat(MAX_STORY_BYTES + 1)]).is_err());
    let docs = vec!["🙂".to_owned(); 10];
    assert!(Model::build_with(&path, &docs, &|| true).is_err());
    assert!(!path.exists());
    let pin = Model::build(&path, &docs)?;
    assert!(Model::build(&path, &docs).is_err());
    let calls = Cell::new(0);
    let cancel = || {
        calls.set(calls.get() + 1);
        calls.get() > 15
    };
    assert!(Model::append_with(&path, &pin, &docs, &cancel).is_err());
    assert!(Model::open_with(&path, &pin, &|| true).is_err());
    let m = Model::open(&path, &pin)?;
    assert!(m.score_with("abc", &|| true).is_err());
    assert!(m.proposals_with("abc", &|| true).is_err());
    assert!(m.generate_with("abc", 10, None, &|| true).is_err());
    assert!(m.generate("abc", usize::MAX, None).is_err());
    assert!(m.predict(&vec![0; MAX_PREFIX_BYTES + 1]).is_err());
    for limit in 0..4 {
        assert_eq!(
            m.generate("", limit, None)?,
            Generation {
                text: String::new(),
                stop: Stop::ByteLimit
            }
        );
    }
    assert_eq!(
        m.generate("", 10, None)?,
        Generation {
            text: "🙂".into(),
            stop: Stop::EndStory
        }
    );
    let reopened = Model::open(&path, &pin)?;
    for seed in 0..16 {
        assert_eq!(
            m.generate("", 16, Some(seed))?,
            reopened.generate("", 16, Some(seed))?
        );
    }
    Model::append(&path, &pin, &docs)?;
    Ok(())
}
#[test]
fn ordered_audit_matches_every_key_and_does_not_confer_authority() -> Result<()> {
    let temp = Scratch::new();
    let path = temp.path();
    let docs = fixture();
    let pin = Model::build(&path, &docs)?;
    let m = Model::open(&path, &pin)?;
    let mut seen = std::collections::BTreeSet::new();
    let mut screened = None;
    let mut total = 0;
    for (story, text) in docs.iter().enumerate() {
        for end in 1..=text.len() {
            for e in m.spans_at(story, end)? {
                if !seen.insert(e.key.clone()) {
                    continue;
                }
                let audit = m.audit(&e.key, e.checks as usize)?;
                assert_eq!(audit.evidence, e);
                assert_eq!(audit.witnesses.len(), e.checks as usize);
                assert_eq!(audit.matched.is_none(), e.checks == 0);
                for witness in audit.witnesses {
                    assert_eq!(m.resolve(&witness.occurrence)?, e.key);
                    assert!(witness.occurrence.story >= docs.len() * 4 / 5);
                }
                if e.passes_screen {
                    total += 1;
                    screened = Some(e)
                }
            }
        }
    }
    assert_eq!(m.inventory(), (seen.len(), total));
    let e = screened.unwrap();
    assert!(m.audit(&e.key, 0).is_err());
    assert!(m.audit_with(&e.key, 128, &|| true).is_err());
    let off = Model::set_span(&path, &pin, &e.key, false)?;
    let withdrawn = Model::open(&path, &off)?;
    assert_eq!(withdrawn.inventory(), m.inventory());
    let a = withdrawn.audit(&e.key, 128)?;
    assert!(!a.evidence.contributes);
    assert!(a.evidence.passes_screen);
    assert_eq!(a.matched.unwrap().net, e.gain);
    Ok(())
}

#[test]
fn prompt_lookup_is_read_only_and_distinguishes_equal_occurrences() -> Result<()> {
    let temp = Scratch::new();
    let path = temp.path();
    let pin = Model::build(&path, &fixture())?;
    let m = Model::open(&path, &pin)?;
    assert!(m.proposals(&"a".repeat(MAX_PREFIX_BYTES - 127)).is_err());
    let polls = Cell::new(0);
    assert!(m
        .proposals_with("Ada", &|| {
            polls.set(polls.get() + 1);
            polls.get() == 3
        })
        .is_err());
    let before = m.predict(b"Ada")?;
    let p = "Ada\tZé🪐  Zé🪐\r\nAda";
    let words = m.prompt_words(p)?;
    assert_eq!(words.len(), 4);
    assert_eq!(words[0].identity, m.words(0)?[0].identity);
    assert_eq!(words[0].identity, words[3].identity);
    assert_eq!(words[1].identity, words[2].identity);
    assert_ne!(words[1], words[2]);
    assert_eq!(&p[words[1].start..words[1].end], "Zé🪐");
    assert_ne!(
        words[1].prompt_identity,
        m.prompt_words("Zé🪐")?[0].prompt_identity
    );
    assert!(m.prompt_words(&"a".repeat(MAX_PREFIX_BYTES + 1)).is_err());
    assert!(m.prompt_words("")?.is_empty());
    assert_eq!(before, m.predict(b"Ada")?);
    assert_eq!(m.stories(), fixture());
    Ok(())
}

#[test]
fn cancelled_root_is_retryable_and_malformed_dependency_fails_closed() -> Result<()> {
    use knotrail::ordered2::{commit, Body, Durability, EdgeDecl, Edit, Repository, Verify};
    let temp = Scratch::new();
    let path = temp.path();
    let docs = fixture();
    let count = Cell::new(0);
    let a = Model::build_with(&path, &docs, &|| {
        count.set(count.get() + 1);
        false
    })?;
    let second = temp.0.join("retry.db");
    let left = Cell::new(count.get());
    assert!(Model::build_with(&second, &docs, &|| {
        left.set(left.get() - 1);
        left.get() == 0
    })
    .is_err());
    assert!(!second.exists());
    assert_eq!(Model::build(&second, &docs)?, a);
    let mut repo = Repository::open(&path, Durability::Device).map_err(err)?;
    let head = repo.head("lexical").map_err(err)?.unwrap();
    let store = repo.load(Verify::Now).map_err(err)?;
    let edge = EdgeDecl {
        id: 200001,
        target: 1,
        port: 0,
        weight: 0.5,
        body: Body::new("Uses", 2, &[]).map_err(err)?,
    };
    let c = commit(&store, &[head], &[Edit::SetRow(2, vec![edge])]).map_err(err)?;
    let raw = repo.publish("lexical", &c, &[]).map_err(err)?;
    // Release the writer before testing a cold open, including on Windows.
    drop(repo);
    let bad = raw.iter().map(|b| format!("{b:02x}")).collect::<String>();
    assert_eq!(
        Model::open(&path, &bad).err().as_deref(),
        Some("changed dependency")
    );
    assert_eq!(Model::open(&path, &a)?.stories(), docs);
    Ok(())
}

// Independent closure check. Traverse outgoing dependencies from Authority,
// then compare the complete pinned revision by identity, not just row count.
fn census(path: &std::path::Path, pin: &str) -> Result<([u8; 32], usize, usize)> {
    use knotrail::ordered2::{Durability, Repository, Verify};
    use std::collections::BTreeSet;
    let repo = Repository::open(path, Durability::Device).map_err(err)?;
    let store = repo.load(Verify::Now).map_err(err)?;
    let g = knotrail_learn::replay::reopen(&store, pin).map_err(err)?;
    let nodes = g.nodes().map_err(err)?;
    let declared = nodes.iter().map(|n| n.id).collect::<BTreeSet<_>>();
    let mut pending = vec![4];
    let mut seen = BTreeSet::new();
    let mut uses = BTreeSet::new();
    while let Some(id) = pending.pop() {
        if seen.insert(id) {
            for edge in g.row(id).map_err(err)?.uses() {
                assert!(uses.insert(edge.id));
                pending.push(edge.target);
            }
        }
    }
    assert_eq!(seen, declared);
    assert_eq!(
        g.counts().map_err(err)?,
        (seen.len() as u64, uses.len() as u64)
    );
    let count = |label: &str| nodes.iter().filter(|n| n.record.label == label).count();
    assert_eq!(count("Raw"), 0);
    Ok((g.state(), count("Story"), count("SpanEvidence")))
}

#[test]
fn native_growth_preserves_closure_and_parent_revisions() -> Result<()> {
    let temp = Scratch::new();
    let path = temp.path();
    let docs = vec!["abcdefghijklmnopqrstuv".repeat(2); 10001];
    let a = Model::build(&path, &docs[..1000])?;
    let b = Model::append(&path, &a, &docs[1000..10000])?;
    let c = Model::append(&path, &b, &docs[10000..])?;
    for (pin, n) in [(&a, 1000), (&b, 10000), (&c, 10001)] {
        let (_, raw, evidence) = census(&path, pin)?;
        assert_eq!(raw, n);
        assert_eq!(evidence, Model::open(&path, pin)?.inventory().0);
        assert_eq!(Model::open(&path, pin)?.stories(), &docs[..n]);
    }
    let clean = temp.0.join("clean.db");
    let root = Model::build(&clean, &docs)?;
    assert_ne!(root, c);
    assert_eq!(census(&path, &c)?, census(&clean, &root)?);
    Ok(())
}

#[test]
fn overlapping_authority_is_atomic_and_reversible() -> Result<()> {
    let tmp = Scratch::new();
    let path = tmp.path();
    let docs: Vec<_> = include_str!("../fixtures/authority.txt")
        .lines()
        .cycle()
        .take(100)
        .map(str::to_owned)
        .collect();
    let a = Model::build(&path, &docs)?;
    let before = Model::open(&path, &a)?;
    let both: &[(&[u8], bool)] = &[(b"un", false), (b"n", false)];
    let apply =
        |pin: &str, edits: &[(&[u8], bool)]| Model::set_spans_with(&path, pin, edits, &|| false);
    for edits in [
        &[][..],
        &[(b"un".as_slice(), false), (b"un", false)],
        &[(b"un", false), (b"?", false)],
        &[(b"n", true)],
    ] {
        assert!(apply(&a, edits).is_err());
    }
    assert!(Model::set_spans_with(&path, &a, both, &|| true).is_err());
    assert_eq!(graph::head(&path)?, a);
    let b = apply(&a, both)?;
    let cut = Model::open(&path, &b)?;
    assert_eq!(cut.withdrawals(), [b"n".to_vec(), b"un".to_vec()]);
    assert!(apply(&a, both).is_err());
    assert!(apply(&b, both).is_err());
    assert_ne!(before.predict(b"un")?, cut.predict(b"un")?);
    assert_eq!(before.predict(b"u")?, cut.predict(b"u")?);
    let c = apply(&b, &[(b"n", true)])?;
    let n = Model::open(&path, &c)?;
    assert_eq!(n.withdrawals(), [b"un".to_vec()]);
    assert_ne!(n.predict(b"un")?, cut.predict(b"un")?);
    assert_eq!(n.predict(b"n")?, before.predict(b"n")?);
    let d = apply(&c, &[(b"un", true), (b"n", false)])?;
    let un = Model::open(&path, &d)?;
    assert_eq!(un.withdrawals(), [b"n".to_vec()]);
    assert_ne!(un.predict(b"un")?, cut.predict(b"un")?);
    assert_eq!(un.predict(b"n")?, cut.predict(b"n")?);
    let e = apply(&d, &[(b"n", true)])?;
    let f = apply(&e, &[both[1], both[0]])?;
    let h = apply(&f, &[(b"n", true), (b"un", true)])?;
    assert_eq!(census(&path, &b)?, census(&path, &f)?);
    assert_eq!(census(&path, &a)?, census(&path, &h)?);
    let restored = Model::open(&path, &h)?;
    for text in docs.iter().take(10) {
        for end in 0..=text.len() {
            let prefix = &text.as_bytes()[..end];
            assert_eq!(
                restored.predict(prefix)?.map(f64::to_bits),
                before.predict(prefix)?.map(f64::to_bits)
            );
        }
    }
    for (prior, model) in [(&a, &before), (&b, &cut), (&c, &n), (&d, &un)] {
        assert_eq!(
            Model::open(&path, prior)?.predict(b"un")?,
            model.predict(b"un")?
        );
    }
    Ok(())
}

#[test]
fn refuses_orphan_even_with_valid_graph_and_unchanged_evidence() -> Result<()> {
    use knotrail::ordered2::{commit, Body, Durability, Edit, Repository, Value, Verify};
    let temp = Scratch::new();
    let path = temp.path();
    let docs = fixture();
    let good = Model::build(&path, &docs)?;
    let mut repo = Repository::open(&path, Durability::Device).map_err(err)?;
    let head = repo.head("lexical").map_err(err)?.unwrap();
    let store = repo.load(Verify::Now).map_err(err)?;
    let orphan = Edit::PutNode(
        9123,
        Body::new("Raw", 9123, &[("data", Value::Bytes(b"unused"))]).map_err(err)?,
    );
    let c = commit(&store, &[head], &[orphan]).map_err(err)?;
    let raw = repo.publish("lexical", &c, &[]).map_err(err)?;
    // Release the writer before testing a cold open, including on Windows.
    drop(repo);
    let bad = raw.iter().map(|b| format!("{b:02x}")).collect::<String>();
    let reason = Model::open(&path, &bad).err().expect("accepted orphan");
    assert!(reason.contains("unreachable"), "{reason}");
    assert!(Model::append(&path, &bad, &docs).is_err());
    assert_eq!(Model::open(&path, &good)?.stories(), docs);
    Ok(())
}

#[test]
fn read_only_scoring_controls() -> Result<()> {
    let dir = Scratch::new();
    let path = dir.path();
    let stories = fixture();
    let pin = Model::build(&path, &stories)?;
    let m = Model::open(&path, &pin)?;
    let before = m.predict(b"Ada")?;
    let probe = vec!["".to_owned(), "Ada had 🫖".into(), "Mia had tea.".into()];
    let results = m.score_controls(&probe, 17, &|| false)?;
    assert_eq!(results.len(), 3);
    let replay = m.score_controls(&probe, 17, &|| false)?;
    for (i, r) in results.iter().enumerate() {
        assert_eq!(r.full.bits, m.score(&probe[i])?.bits);
        assert_eq!(r.shuffled.bits, replay[i].shuffled.bits);
        assert_eq!(r.full.bytes, probe[i].len());
        assert!(r.charged_keys <= m.inventory().1);
        assert!(r.marginal.bits.is_finite());
        assert!(r.all.bits.is_finite() && r.fourgram.bits.is_finite());
    }
    let flags = m.span.trie.shuffled(17, &|| false)?;
    assert_eq!(flags.iter().filter(|&&v| v).count(), m.inventory().1);
    assert_eq!(results[0].disabled.bits, results[0].full.bits);
    assert_eq!(results[0].uniform.bits_per_byte, None);
    assert!(results.iter().any(|r| r.full.bits != r.disabled.bits));
    assert_eq!(m.predict(b"Ada")?, before);
    assert!(m.score_controls(&[], 17, &|| false).is_err());
    assert!(m.score_controls(&probe, 17, &|| true).is_err());
    assert!(m
        .score_controls(&["a".repeat(MAX_PREFIX_BYTES + 1)], 17, &|| false)
        .is_err());
    Ok(())
}

#[test]
fn withdrawals_follow_identity_through_screen_changes_and_append() -> Result<()> {
    let d = Scratch::new();
    let db = d.path();
    let docs: Vec<_> = include_str!("../fixtures/authority.txt")
        .lines()
        .cycle()
        .take(100)
        .map(str::to_owned)
        .collect();
    let run = &|| false;
    let a = Model::build(&db, &docs)?;
    let b = Model::set_spans_with(&db, &a, &[(b"un", false), (b"n", false)], run)?;
    // All former check events enter training. Neither key has a check left.
    let filler = vec!["!".to_owned(); 25];
    let c = Model::append(&db, &b, &filler)?;
    let dormant = Model::open(&db, &c)?;
    assert!(!dormant.evidence(b"un").unwrap().passes_screen);
    assert_eq!(dormant.withdrawals(), [b"n".to_vec(), b"un".to_vec()]);
    let d = Model::set_span(&db, &c, b"n", true)?;
    assert!(!Model::open(&db, &d)?.evidence(b"n").unwrap().contributes);
    let e = Model::append(&db, &d, &docs)?;
    let back = Model::open(&db, &e)?;
    let un = back.evidence(b"un").unwrap();
    assert!(un.passes_screen && !un.contributes);
    assert!(back.evidence(b"n").unwrap().contributes);
    assert_eq!(back.withdrawals(), [b"un".to_vec()]);
    let f = Model::set_span(&db, &e, b"un", true)?;
    let restored = Model::open(&db, &f)?;
    let fresh = db.with_extension("fresh");
    let clean = Model::build(&fresh, restored.stories())?;
    assert_eq!(census(&db, &f)?, census(&fresh, &clean)?);
    assert_ne!(back.predict(b"un")?, restored.predict(b"un")?);
    assert_eq!(Model::open(&db, &b)?.withdrawals(), dormant.withdrawals());
    Ok(())
}

// Test-only fingerprint of the original ordered evidence at 5d0161a4.
// Read the new model through its public interface. Never persist or load this buffer.
#[test]
fn native_evidence_matches_frozen_digest() -> Result<()> {
    let t = Scratch::new();
    let path = t.path();
    let pin = Model::build(&path, &fixture())?;
    let m = Model::open(&path, &pin)?;
    let mut keys = std::collections::BTreeMap::new();
    for (i, d) in m.stories().iter().enumerate() {
        for j in 1..=d.len() {
            for e in m.spans_at(i, j)? {
                keys.insert(e.key.clone(), e);
            }
        }
    }
    assert_eq!(keys.len(), m.inventory().0);
    let mut receipt = vec![];
    for e in keys.values() {
        receipt.push(e.key.len() as u8);
        receipt.extend(&e.key);
        receipt.extend(e.train.to_le_bytes());
        receipt.extend(e.checks.to_le_bytes());
        receipt.extend(e.gain.to_le_bytes());
        receipt.push(e.passes_screen as u8);
    }
    assert_eq!(
        graph::digest(&receipt),
        "ed4d13078b66a8edbb22fee3330124657aa9d5046287511b008cfb9bb59819ac"
    );
    Ok(())
}

#[test]
fn verified_model_edits_match_cold_edits_and_reject_stale_requests() -> Result<()> {
    let a = Scratch::new();
    let path = a.path();
    let cold = a.0.join("second");
    let docs = fixture();
    let pin = Model::build(&path, &docs)?;
    assert_eq!(Model::build(&cold, &docs)?, pin);
    let model = Model::open(&path, &pin)?;
    let edit: &[(&[u8], bool)] = &[(b"da", false), (b"a", false)];
    let run = &|| false;
    assert!(model.edit_verified(&path, &[], run).is_err());
    assert!(model.edit_verified(&path, &[(b"a", true)], run).is_err());
    assert!(model.edit_verified(&path, &[(b"xxx", false)], run).is_err());
    assert!(model.edit_verified(&path, edit, &|| true).is_err());
    let child = model.edit_verified(&path, edit, run)?;
    assert_eq!(child, Model::set_spans_with(&cold, &pin, edit, run)?);
    assert!(model.edit_verified(&path, edit, run).is_err());
    let changed = Model::open(&path, &child)?;
    assert_eq!(changed.withdrawals().len(), 2);
    let restored = changed.edit_verified(&path, &[(b"da", true), (b"a", true)], run)?;
    let fresh = Model::open(&path, &restored)?;
    for doc in &docs {
        for i in 0..=doc.len() {
            assert_eq!(
                model.predict(&doc.as_bytes()[..i])?,
                fresh.predict(&doc.as_bytes()[..i])?
            );
        }
    }
    Ok(())
}
