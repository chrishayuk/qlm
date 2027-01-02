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
        "7f154b8e13bdba7c41bd092eeb868c10a5f7eabd31f50d97a0c953f4067ff2b0"
    );
    assert_eq!(count, 36);
    assert_eq!(
        graph::digest(&words),
        "5365b2f0710d7265edf287553b7ab2db68779bc9739bf4b56625a5548907df54"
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
    assert_eq!(off.withdrawals(), std::slice::from_ref(&span.key));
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
    let mut repo = Repository::open(&path, Durability::Device).map_err(storage)?;
    let head = repo.head("lexical").map_err(storage)?.unwrap();
    let store = repo.load(Verify::Now).map_err(storage)?;
    let edge = EdgeDecl {
        id: 200001,
        target: 1,
        port: 0,
        weight: 0.5,
        body: Body::new("Uses", 2, &[]).map_err(storage)?,
    };
    let c = commit(&store, &[head], &[Edit::SetRow(2, vec![edge])]).map_err(storage)?;
    let raw = repo.publish("lexical", &c, &[]).map_err(storage)?;
    // Release the writer before testing a cold open, including on Windows.
    drop(repo);
    let bad = raw.iter().map(|b| format!("{b:02x}")).collect::<String>();
    assert_eq!(
        Model::open(&path, &bad).err(),
        Some(Error::Rejected("changed dependency".into()))
    );
    assert_eq!(Model::open(&path, &a)?.stories(), docs);
    Ok(())
}

// Independent closure check. Traverse outgoing dependencies from Authority,
// then compare the complete pinned revision by identity, not just row count.
fn census(path: &std::path::Path, pin: &str) -> Result<([u8; 32], usize, usize)> {
    use knotrail::ordered2::{Durability, Repository, Verify};
    use std::collections::BTreeSet;
    let repo = Repository::open(path, Durability::Device).map_err(storage)?;
    let store = repo.load(Verify::Now).map_err(storage)?;
    let g = knotrail_learn::replay::reopen(&store, pin).map_err(storage)?;
    let nodes = g.nodes().map_err(storage)?;
    let declared = nodes.iter().map(|n| n.id).collect::<BTreeSet<_>>();
    let mut pending = vec![4];
    let mut seen = BTreeSet::new();
    let mut uses = BTreeSet::new();
    while let Some(id) = pending.pop() {
        if seen.insert(id) {
            for edge in g.row(id).map_err(storage)?.uses() {
                assert!(uses.insert(edge.id));
                pending.push(edge.target);
            }
        }
    }
    assert_eq!(seen, declared);
    assert_eq!(
        g.counts().map_err(storage)?,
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
    let mut repo = Repository::open(&path, Durability::Device).map_err(storage)?;
    let head = repo.head("lexical").map_err(storage)?.unwrap();
    let store = repo.load(Verify::Now).map_err(storage)?;
    let orphan = Edit::PutNode(
        9123,
        Body::new("Raw", 9123, &[("data", Value::Bytes(b"unused"))]).map_err(storage)?,
    );
    let c = commit(&store, &[head], &[orphan]).map_err(storage)?;
    let raw = repo.publish("lexical", &c, &[]).map_err(storage)?;
    // Release the writer before testing a cold open, including on Windows.
    drop(repo);
    let bad = raw.iter().map(|b| format!("{b:02x}")).collect::<String>();
    let reason = Model::open(&path, &bad).err().expect("accepted orphan");
    assert!(reason.to_string().contains("unreachable"), "{reason}");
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
    let grown: Vec<_> = restored.stories().into_iter().map(str::to_owned).collect();
    let clean = Model::build(&fresh, &grown)?;
    assert_eq!(census(&db, &f)?, census(&fresh, &clean)?);
    assert_ne!(back.predict(b"un")?, restored.predict(b"un")?);
    assert_eq!(Model::open(&db, &b)?.withdrawals(), dormant.withdrawals());
    Ok(())
}

// Independent statement of the screen. Enumerate every context from the raw
// stories by increasing length, keep one running estimate per held-out event
// and let only a passing key replace it. Shares no code with the fit.
#[test]
fn naive_enumeration_reproduces_every_recorded_measurement() -> Result<()> {
    use std::collections::{BTreeMap, HashMap};
    let mut docs = fixture();
    docs.extend(
        include_str!("../fixtures/authority.txt")
            .lines()
            .cycle()
            .take(40)
            .map(str::to_owned),
    );
    let t = Scratch::new();
    let path = t.path();
    let pin = Model::build(&path, &docs)?;
    let m = Model::open(&path, &pin)?;
    Model::verify(&path, &pin, &|| false)?;
    let rule = *m.rule();
    assert_eq!(rule, Rule::standard(docs.len()));
    // One event per byte and one stop per story, in observation order.
    let events = |range: std::ops::Range<usize>| {
        let mut out = vec![];
        for (story, doc) in docs.iter().enumerate().take(range.end).skip(range.start) {
            let bytes = doc.as_bytes();
            for i in 0..=bytes.len() {
                out.push((story, i, bytes.get(i).map_or(256, |&b| b as usize)));
            }
        }
        out
    };
    let (fit, held) = (
        events(0..rule.fit_stories),
        events(rule.fit_stories..docs.len()),
    );
    let estimate = |hist: &BTreeMap<usize, u32>, p: f64, y: usize| {
        let n: u32 = hist.values().sum();
        let den = f64::from(n) + hist.len() as f64 * rule.smoothing;
        (1. - f64::from(n) / den) * p + f64::from(*hist.get(&y).unwrap_or(&0)) / den
    };
    let mut marginal = BTreeMap::new();
    for &(_, _, y) in &fit {
        *marginal.entry(y).or_insert(0) += 1;
    }
    let mut running: Vec<f64> = held
        .iter()
        .map(|&(_, _, y)| estimate(&marginal, 1. / 257., y))
        .collect();
    let context = |story: usize, i: usize, k: usize| {
        (i >= k).then(|| docs[story].as_bytes()[i - k..i].to_vec())
    };
    let (mut recorded, mut passing) = (0, 0);
    for k in 1..=rule.maximum_bytes {
        let mut train: HashMap<Vec<u8>, BTreeMap<usize, u32>> = HashMap::new();
        for &(story, i, y) in &fit {
            if let Some(key) = context(story, i, k) {
                *train.entry(key).or_default().entry(y).or_insert(0) += 1;
            }
        }
        let mut checks: HashMap<Vec<u8>, Vec<usize>> = HashMap::new();
        for (at, &(story, i, _)) in held.iter().enumerate() {
            if let Some(key) = context(story, i, k) {
                checks.entry(key).or_default().push(at);
            }
        }
        for (key, hist) in train {
            let support: u32 = hist.values().sum();
            let stated = m.evidence(&key);
            if support < rule.minimum_train {
                assert_eq!(stated, None);
                continue;
            }
            let at = checks.remove(&key).unwrap_or_default();
            let moved: Vec<_> = at
                .iter()
                .map(|&e| estimate(&hist, running[e], held[e].2))
                .collect();
            let mut gain = 0.;
            for (&e, new) in at.iter().zip(&moved) {
                gain += libm::log2(new / running[e]);
            }
            let passes = at.len() >= rule.minimum_checks as usize && gain > rule.gain_above_bits;
            if passes {
                for (&e, new) in at.iter().zip(&moved) {
                    running[e] = *new;
                }
                passing += 1;
            }
            recorded += 1;
            let stated = stated.expect("recorded key");
            assert_eq!(
                (stated.train, stated.checks as usize, stated.passes_screen),
                (support, at.len(), passes),
                "{key:?}"
            );
            assert_eq!(stated.gain.to_bits(), gain.to_bits(), "{key:?}");
        }
    }
    assert_eq!(m.inventory(), (recorded, passing));
    assert!(passing > 0 && passing < recorded);
    Ok(())
}

#[test]
fn standing_edits_match_a_second_repository_and_reject_stale_requests() -> Result<()> {
    let a = Scratch::new();
    let path = a.path();
    let cold = a.0.join("second");
    let docs = fixture();
    let pin = Model::build(&path, &docs)?;
    assert_eq!(Model::build(&cold, &docs)?, pin);
    let model = Model::open(&path, &pin)?;
    let edit: &[(&[u8], bool)] = &[(b"da", false), (b"a", false)];
    let run = &|| false;
    let set = |pin: &str, edit: &[(&[u8], bool)]| Model::set_spans_with(&path, pin, edit, run);
    assert_eq!(set(&pin, &[]), Err(Error::Budget("change budget")));
    let refused = Err(Error::Request("invalid authority change"));
    assert_eq!(set(&pin, &[(b"a", true)]), refused);
    assert_eq!(set(&pin, &[(b"xxx", false)]), refused);
    assert_eq!(
        Model::set_spans_with(&path, &pin, edit, &|| true),
        Err(Error::Cancelled)
    );
    let child = set(&pin, edit)?;
    assert_eq!(child, Model::set_spans_with(&cold, &pin, edit, run)?);
    assert_eq!(set(&pin, edit), Err(Error::Stale));
    let changed = Model::open(&path, &child)?;
    assert_eq!(changed.withdrawals().len(), 2);
    Model::verify(&path, &child, run)?;
    let restored = set(&child, &[(b"da", true), (b"a", true)])?;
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

#[test]
fn a_supplied_rule_is_stored_and_drives_the_fit() -> Result<()> {
    let t = Scratch::new();
    let docs = fixture();
    let standard = Rule::standard(docs.len());
    let pin = Model::build(&t.path(), &docs)?;
    let m = Model::open(&t.path(), &pin)?;
    assert_eq!(m.rule(), &standard);
    let (recorded, passing) = m.inventory();
    let mut strict = standard;
    strict.gain_above_bits += (recorded as f64).log2();
    let other = t.0.join("strict.db");
    let strict_pin = Model::build_ruled(&other, &docs, &strict, &|| false)?;
    let s = Model::open(&other, &strict_pin)?;
    assert_eq!(s.rule(), &strict);
    assert_eq!(s.inventory().0, recorded);
    assert!(s.inventory().1 < passing);
    Model::verify(&other, &strict_pin, &|| false)?;
    let mut moved = standard;
    moved.fit_stories -= 1;
    let third = t.0.join("third.db");
    assert_eq!(
        Model::build_ruled(&third, &docs, &moved, &|| false),
        Err(Error::Request("fit boundary does not follow the rule"))
    );
    let mut invalid = standard;
    invalid.smoothing = 0.;
    assert!(matches!(
        Model::build_ruled(&third, &docs, &invalid, &|| false),
        Err(Error::Rejected(_))
    ));
    assert!(!third.exists());
    Ok(())
}

#[test]
fn each_word_source_is_named_withdrawn_and_restored_independently() -> Result<()> {
    let t = Scratch::new();
    let path = t.path();
    let docs: Vec<_> = include_str!("../fixtures/authority.txt")
        .lines()
        .cycle()
        .take(100)
        .map(str::to_owned)
        .collect();
    let pin = Model::build(&path, &docs)?;
    let m = Model::open(&path, &pin)?;
    let names: Vec<_> = m.sources().iter().map(|s| s.name.clone()).collect();
    assert_eq!(
        names,
        ["history-0", "history-1", "history-2", "history-3", "prompt"]
    );
    for (i, s) in m.sources().iter().enumerate() {
        assert_eq!(s.preceding_words, (i < 4).then_some(i));
        assert!(s.contributes && s.stories == 20 && s.checks > 0 && s.gain.is_finite());
    }
    // An unseen spelling with no repetition gives no source anything to say.
    let control = b"zq";
    let probes: Vec<Vec<u8>> = (0..=docs[0].len())
        .map(|i| docs[0].as_bytes()[..i].to_vec())
        .chain((0..=docs[0].len()).map(|i| {
            let mut p = docs[0].as_bytes().to_vec();
            p.push(b' ');
            p.extend(&docs[0].as_bytes()[..i]);
            p
        }))
        .filter(|p| std::str::from_utf8(p).is_ok())
        .collect();
    let read =
        |m: &Model| -> Result<Vec<Distribution>> { probes.iter().map(|p| m.predict(p)).collect() };
    let before = read(&m)?;
    let mut head = pin.clone();
    for name in &names {
        let off = Model::set_sources_with(&path, &head, &[(name, false)], &|| false)?;
        let w = Model::open(&path, &off)?;
        for s in w.sources() {
            assert_eq!(s.contributes, &s.name != name);
        }
        assert_ne!(read(&w)?, before, "{name} had no effect");
        assert_eq!(w.predict(control)?, m.predict(control)?);
        // Standing is a decision. The stated measurements still replay.
        Model::verify(&path, &off, &|| false)?;
        assert_eq!(
            Model::set_sources_with(&path, &off, &[(name, false)], &|| false),
            Err(Error::Request("invalid authority change"))
        );
        assert_eq!(
            Model::set_sources_with(&path, &pin, &[(name, true)], &|| false),
            Err(Error::Stale)
        );
        head = Model::set_sources_with(&path, &off, &[(name, true)], &|| false)?;
        let r = Model::open(&path, &head)?;
        assert_eq!(read(&r)?, before);
        assert_eq!(r.sources(), m.sources());
    }
    for bad in [
        &[("history-4", false)][..],
        &[],
        &[("prompt", false), ("prompt", false)],
    ] {
        assert!(matches!(
            Model::set_sources_with(&path, &head, bad, &|| false),
            Err(Error::Request(_))
        ));
    }
    // Two sources in one commit, kept across growth, then restored.
    let both = Model::set_sources_with(
        &path,
        &head,
        &[("history-2", false), ("prompt", false)],
        &|| false,
    )?;
    let grown = Model::append(&path, &both, &docs[..10])?;
    let g = Model::open(&path, &grown)?;
    let off: Vec<_> = g
        .sources()
        .iter()
        .filter(|s| !s.contributes)
        .map(|s| s.name.as_str())
        .collect();
    assert_eq!(off, ["history-2", "prompt"]);
    Model::verify(&path, &grown, &|| false)?;
    Ok(())
}
#[test]
fn a_damaged_file_never_opens_to_another_answer() -> Result<()> {
    let temp = Scratch::new();
    let path = temp.path();
    let pin = Model::build(&path, &fixture())?;
    let answers = |m: &Model| -> Result<Vec<u64>> {
        let mut out = vec![];
        for prefix in [&b""[..], b"un", b"the ", b"happ"] {
            out.extend(m.predict(prefix)?.map(f64::to_bits));
        }
        Ok(out)
    };
    let expected = answers(&Model::open(&path, &pin)?)?;
    // The database and any pack beside it.
    let files: Vec<_> = fs::read_dir(&temp.0)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    let (mut refused, mut opened, mut unverified) = (0, 0, 0);
    for file in &files {
        let bytes = fs::read(file).unwrap();
        let step = (bytes.len() / 192).max(1);
        for at in (0..bytes.len()).step_by(step) {
            let mut bad = bytes.clone();
            bad[at] ^= 0x10;
            fs::write(file, &bad).unwrap();
            // Open reads on demand. It refuses damage that it reaches, and what
            // it does not reach cannot change what it answers.
            match Model::open(&path, &pin) {
                Ok(m) => {
                    assert_eq!(answers(&m)?, expected, "byte {at}");
                    opened += 1;
                }
                Err(_) => refused += 1,
            }
            unverified += usize::from(Model::verify(&path, &pin, &|| false).is_err());
            fs::write(file, &bytes).unwrap();
        }
    }
    assert!(refused > 0 && unverified >= refused);
    Model::verify(&path, &pin, &|| false)?;
    assert_eq!(answers(&Model::open(&path, &pin)?)?, expected);
    eprintln!("damage: {refused} refused at open, {opened} opened with the same answers, {unverified} refused by verify");
    Ok(())
}

#[test]
fn continuation_counts_equal_a_naive_count_of_the_stories() -> Result<()> {
    use std::collections::{BTreeMap, BTreeSet};
    let mut docs = fixture();
    docs.extend(
        include_str!("../fixtures/authority.txt")
            .lines()
            .cycle()
            .take(40)
            .map(str::to_owned),
    );
    let t = Scratch::new();
    let path = t.path();
    let pin = Model::build(&path, &docs)?;
    let m = Model::open(&path, &pin)?;
    // For each context, each event after it and the distinct bytes before it.
    let mut seen: BTreeMap<Vec<u8>, BTreeMap<u16, BTreeSet<u8>>> = BTreeMap::new();
    for doc in &docs {
        let b = doc.as_bytes();
        for i in 0..=b.len() {
            let y = b.get(i).map_or(256, |&c| u16::from(c));
            for k in 0..=m.rule().maximum_bytes.min(i) {
                // A context at a story start has no byte before it.
                let before = seen
                    .entry(b[i - k..i].to_vec())
                    .or_default()
                    .entry(y)
                    .or_default();
                if i > k {
                    before.insert(b[i - k - 1]);
                }
            }
        }
    }
    let naive = |key: &[u8]| -> Vec<(u16, u32)> {
        seen.get(key).map_or(vec![], |e| {
            e.iter()
                .filter(|(_, a)| !a.is_empty())
                .map(|(&y, a)| (y, a.len() as u32))
                .collect()
        })
    };
    assert_eq!(m.span.trie.root_left(), naive(b"").as_slice());
    let mut checked = 0;
    for key in seen.keys() {
        if key.is_empty() || m.evidence(key).is_none() {
            continue;
        }
        let (cells, left) = m.span.trie.stated(key)?;
        assert_eq!(left, naive(key).as_slice(), "{key:?}");
        // Each continuation names an event the span counts, at most as often.
        for &(y, n) in left {
            assert!(cells.iter().any(|&(z, c)| z == y && n <= c));
        }
        checked += 1;
    }
    assert_eq!(checked, m.inventory().0);
    // Replay agrees, and every prediction is a distribution.
    Model::verify(&path, &pin, &|| false)?;
    for prefix in [&b""[..], b"Ada", b"Ada had 11 red apples. Ada had"] {
        let d = m.predict(prefix)?;
        assert!((d.iter().sum::<f64>() - 1.).abs() < 1e-12);
    }
    Ok(())
}

#[test]
fn the_story_so_far_raises_what_it_repeated() -> Result<()> {
    let t = Scratch::new();
    let path = t.path();
    let pin = Model::build(&path, &fixture())?;
    let m = Model::open(&path, &pin)?;
    // "Qix" never occurs in training. Once the story has said it, its
    // next byte follows the story.
    let once = m.predict(b"Qix had tea. Qi")?[b'x' as usize];
    let never = m.predict(b"Ada had tea. Qi")?[b'x' as usize];
    assert!(once > 10. * never, "{once} {never}");
    // The incremental scorer reads the same story counts as the stateless one.
    for text in ["Qix had tea. Qix had tea.", "Ada Ada Ada had", ""] {
        let b = text.as_bytes();
        let mut bits = 0.;
        for i in 0..=b.len() {
            let y = b.get(i).map_or(EOS, |&c| c as usize);
            bits -= libm::log2(m.predict(&b[..i])?[y]);
        }
        assert_eq!(m.score(text)?.bits.to_bits(), bits.to_bits(), "{text:?}");
    }
    Ok(())
}
