//! Deterministic generative properties. Reproduce a failure with its stream and step.
use qlm_lexical::{Model, Result, EOS};
use std::collections::BTreeSet;

struct Draw(u64);
impl Draw {
    fn next(&mut self, n: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as usize % n
    }
    fn text(&mut self) -> String {
        let parts = [
            "",
            "a",
            "a",
            "X",
            "é",
            "e\u{301}",
            "☘️",
            "👩🏽‍🚀",
            "\r\n",
            "\0",
            " ",
            "\t",
            "\n",
            "\u{0b}",
            "\u{0c}",
            "\u{a0}",
            "₀",
            "<unk>",
            "\u{10ffff}",
            "𐀀",
            "。",
            "١٢",
            "混合",
        ];
        let mut s = String::new();
        for _ in 0..self.next(22) {
            if self.next(4) == 0 {
                if let Some(c) = char::from_u32(self.next(0x110000) as u32) {
                    s.push(c);
                }
            } else {
                s.push_str(parts[self.next(parts.len())]);
            }
        }
        s
    }
}
#[test]
fn generated_unicode_prefixes_and_distinct_addresses() -> Result<()> {
    let mut rng = Draw(35);
    let docs = (0..128).map(|_| rng.text()).collect::<Vec<_>>();
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("text.db");
    let pin = Model::build(&path, &docs)?;
    let m = Model::open(&path, &pin)?;
    assert_eq!(m.stories(), docs);
    for (i, text) in docs.iter().enumerate() {
        let words = m.words(i)?;
        let actual = words
            .iter()
            .map(|o| m.resolve(o))
            .collect::<Result<Vec<_>>>()?;
        assert_eq!(
            actual,
            text.split_ascii_whitespace()
                .map(str::as_bytes)
                .collect::<Vec<_>>()
        );
        for _ in 0..6 {
            if text.is_empty() {
                break;
            }
            let start = rng.next(text.len());
            let end = start + 1 + rng.next(text.len() - start);
            assert_eq!(
                m.resolve(&m.occurrence(i, start, end)?)?,
                &text.as_bytes()[start..end]
            );
        }
        let novel = rng.text();
        for j in 0..=novel.len() {
            let p = &novel.as_bytes()[..j];
            let d = m.predict(p)?;
            assert!((d.iter().sum::<f64>() - 1.).abs() < 1e-12);
            assert_eq!(d[EOS] > 0., novel.is_char_boundary(j));
            let b = rng.next(256);
            let mut test = p.to_vec();
            test.push(b as u8);
            let legal = std::str::from_utf8(&test)
                .err()
                .is_none_or(|e| e.error_len().is_none());
            assert_eq!(d[b] > 0., legal, "story {i} prefix {j}");
            assert!(d[novel.as_bytes().get(j).map_or(EOS, |&x| x as usize)] > 0.);
        }
        assert!(m.score(&novel)?.bits.is_finite());
    }
    Ok(())
}
#[test]
fn randomized_revision_histories() -> Result<()> {
    for seed in [21, 77, 138, 2026] {
        let mut rng = Draw(seed);
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("history.db");
        let mut docs: Vec<_> = include_str!("../fixtures/teaching.txt")
            .lines()
            .cycle()
            .take(100)
            .map(str::to_owned)
            .collect();
        let mut pin = Model::build(&path, &docs)?;
        let mut history = Vec::new();
        let mut actions = BTreeSet::new();
        // Shuffle a balanced bag, so no history silently misses a transition.
        let mut schedule: Vec<_> = (0..12).map(|i| i % 4).collect();
        for i in (1..schedule.len()).rev() {
            schedule.swap(i, rng.next(i + 1));
        }
        for (step, action) in schedule.into_iter().enumerate() {
            let m = Model::open(&path, &pin)?;
            assert_eq!(m.stories(), docs);
            let p = rng.text();
            history.push((
                pin.clone(),
                p.clone(),
                m.predict(p.as_bytes())?,
                m.stories().len(),
            ));

            actions.insert(action);
            match action {
                0 => {
                    let form = format!("new{seed}-{step}🐈");
                    let read = m.prompt_words(&form)?;
                    assert!(!m.stories().iter().any(|d| d.contains(&form)));
                    let next = Model::append(&path, &pin, std::slice::from_ref(&form))?;
                    let child = Model::open(&path, &next)?;
                    assert_eq!(child.words(docs.len())?[0].identity, read[0].identity);
                    assert!(Model::append(&path, &pin, &docs[..1]).is_err());
                    docs.push(form);
                    pin = next;
                }
                1 => {
                    let mut keys = Vec::new();
                    for end in 1..=docs[0].len() {
                        keys.extend(
                            m.spans_at(0, end)?
                                .into_iter()
                                .filter(|e| e.contributes)
                                .map(|e| e.key),
                        );
                    }
                    assert!(!keys.is_empty());
                    let k = &keys[rng.next(keys.len())];
                    let off = Model::set_span(&path, &pin, k, false)?;
                    let cut = Model::open(&path, &off)?;
                    assert_eq!(cut.withdrawals(), std::slice::from_ref(k));
                    assert!(!cut.evidence(k).unwrap().contributes);
                    assert!(Model::set_span(&path, &pin, k, false).is_err());
                    let restored = Model::set_span(&path, &off, k, true)?;
                    let again = Model::open(&path, &restored)?;
                    assert_eq!(m.predict(k)?, again.predict(k)?);
                    assert_eq!(m.evidence(k), again.evidence(k));
                    assert_eq!(m.predict(b"unrelated!")?, cut.predict(b"unrelated!")?);
                    pin = restored;
                }
                2 => {
                    let (old, text, row, n) = &history[rng.next(history.len())];
                    let old_model = Model::open(&path, old)?;
                    assert_eq!(old_model.predict(text.as_bytes())?, *row);
                    assert_eq!(old_model.stories(), &docs[..*n]);
                }
                _ => {
                    assert!(Model::append_with(&path, &pin, &docs[..1], &|| true).is_err());
                    assert!(Model::open_with(&path, &pin, &|| true).is_err());
                    assert!(m.generate_with(&p, 10, Some(seed), &|| true).is_err());
                }
            }
        }
        assert_eq!(actions.len(), 4, "seed {seed}");
        let fresh = tmp.path().join("fresh.db");
        let last = Model::open(&path, &pin)?;
        let other = Model::build(&fresh, &docs)?;
        let direct = Model::open(&fresh, &other)?;
        for (_, p, _, _) in history {
            assert_eq!(last.predict(p.as_bytes())?, direct.predict(p.as_bytes())?);
            assert_eq!(
                last.generate(&p, 24, Some(seed))?,
                direct.generate(&p, 24, Some(seed))?
            );
        }
    }
    Ok(())
}
