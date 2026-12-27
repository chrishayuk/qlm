//! The reuse read through declared features: the named types against an independent reference, and a feature the
//! engine never had, added by data alone.
use super::tests::{base, bits, document, gated, END, UNKNOWN_ID, WIDTH};
use super::*;
use crate::declared::{Declarations, Measure, Pick, Quantity, Reach, Shape};
use qlm_wgraph::occurrence::MATCH;

/// The values as the engine computed them before any declaration existed: one arm per named type, written out
/// against the document's Tokens. Kept here only to check the declarations; nothing in the engine calls it.
mod reference {
    use super::*;

    pub struct Use {
        pub at: Vec<usize>,
        pub sentence: usize,
    }

    pub struct Seen {
        pub length: usize,
        pub sentence: usize,
        pub begins: usize,
        /// Per form, in order of first use.
        pub uses: Vec<(NodeId, Use)>,
        pub runs: Vec<(usize, bool)>,
        /// Per form: the Token whose stretch its run is, and whether another use had a stretch as long.
        pub witnesses: Vec<(Option<NodeId>, bool)>,
    }

    pub fn seen(g: &Graph, limit: usize) -> Seen {
        let tokens = sequence(g, WIDTH, 16).unwrap();
        let mut uses: BTreeMap<NodeId, Use> = BTreeMap::new();
        let (mut sentence, mut begins) = (0, 0);
        let length = tokens.sources().len();
        for (i, o) in tokens.sources().iter().enumerate() {
            match o.form {
                _ if o.boundary => {
                    sentence += 1;
                    begins = i + 1;
                }
                None => {}
                Some(form) => {
                    let u = uses.entry(form).or_insert(Use {
                        at: vec![],
                        sentence,
                    });
                    u.at.push(i);
                    u.sentence = sentence;
                }
            }
        }
        let mut uses: Vec<_> = uses.into_iter().collect();
        uses.sort_by_key(|(_, u)| u.at[0]);
        let row = tokens.runs(limit).unwrap();
        let run = |u: &Use| {
            let mut best = (0, 0, false);
            for &j in &u.at {
                let (_, span) = row.at(j).unwrap();
                if (span.length, j) >= (best.0, best.1) {
                    best = (span.length, j, span.crosses_end());
                }
            }
            (best.0, best.0 > 0 && best.2)
        };
        let runs = uses.iter().map(|(_, u)| run(u)).collect();
        // which Token: the latest use among those with the longest stretch, found by its own scan
        let witness = |u: &Use| {
            let length = |&j: &usize| row.at(j).unwrap().1.length;
            let most = u.at.iter().map(length).max().unwrap();
            let longest: Vec<usize> = (u.at.iter().copied())
                .filter(|j| length(j) == most)
                .collect();
            let chosen = row.at(*longest.last().unwrap()).unwrap().0;
            ((most > 0).then_some(chosen), most > 0 && longest.len() > 1)
        };
        let witnesses = uses.iter().map(|(_, u)| witness(u)).collect();
        Seen {
            length,
            sentence,
            begins,
            uses,
            runs,
            witnesses,
        }
    }

    fn flag(b: bool) -> f64 {
        f64::from(u8::from(b))
    }

    pub fn path(p: Path, s: &Seen, i: usize, (r, b): (f64, f64)) -> f64 {
        let u = &s.uses[i].1;
        let gap = s.sentence - u.sentence;
        let (count, last) = (u.at.len(), *u.at.last().unwrap());
        let (own, next) = (s.runs[i], s.runs[(i + 1) % s.runs.len()]);
        match p {
            Path::SameSentence => flag(gap == 0),
            Path::Gap1 => flag(gap == 1),
            Path::Gap2 => flag(gap == 2),
            Path::Gap3To4 => flag((3..=4).contains(&gap)),
            Path::Uses2 => flag(count == 2),
            Path::Uses3To4 => flag((3..=4).contains(&count)),
            Path::Uses5Up => flag(count >= 5),
            Path::Rarity => r,
            Path::RaritySquared => r * r,
            Path::RaritySameSentence => r * flag(gap == 0),
            Path::RarityGap1 => r * flag(gap == 1),
            Path::BaseLogp => b,
            Path::BaseLogpSameSentence => b * flag(gap == 0),
            Path::LogDistance => ((s.length - last) as f64).ln(),
            Path::LastWord => flag(last + 1 == s.length),
            Path::PreviousWord => flag(last + 2 == s.length),
            Path::CopyRun => (own.0 as f64).ln_1p(),
            Path::RunCrossesEnd => flag(own.1),
            Path::CopyRunShifted => (next.0 as f64).ln_1p(),
            Path::RunCrossesEndShifted => flag(next.1),
        }
    }

    pub fn input(i: Input, s: &Seen, odds: f64) -> f64 {
        let longest = s.runs.iter().map(|r| r.0).max().unwrap_or(0);
        match i {
            Input::Constant => 1.0,
            Input::NativeOdds => odds,
            Input::NativeOddsSquared => odds * odds.abs(),
            Input::DistinctWords => (s.uses.len() as f64).ln_1p(),
            Input::Position => ((s.length - s.begins) as f64).ln_1p(),
            Input::SentenceStart => flag(s.length == s.begins),
            Input::LongestRun => (longest as f64).ln_1p(),
        }
    }
}

/// Every named type and gate input, each with its own scale so that a swapped value or scale shows.
fn every() -> Reuse {
    let mut r = gated(&[], &[]);
    r.gate = (Input::ALL.iter().enumerate())
        .map(|(k, &evidence)| Weighted {
            evidence,
            scale: 1.0 + k as f64 / 4.0,
            weight: 0.25 - k as f64 / 16.0,
        })
        .collect();
    r.paths = (Path::ALL.iter().enumerate())
        .map(|(k, &evidence)| Weighted {
            evidence,
            scale: 0.5 + k as f64 / 8.0,
            weight: 0.125 * (k as f64 - 9.0),
        })
        .collect();
    r.run_limit = Some(16);
    r.check(WIDTH).unwrap();
    r
}

/// Documents of up to 16 Tokens over the four words, the unknown word and END, from a fixed generator.
fn documents(n: usize) -> Vec<Vec<u32>> {
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    let mut next = |bound: u64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state % bound
    };
    (0..n)
        .map(|_| {
            let length = next(17) as usize;
            // END and the unknown word are each about one Token in six
            (0..length).map(|_| next(6) as u32).collect()
        })
        .collect()
}

#[test]
fn every_named_type_is_its_declaration_bit_for_bit() {
    let r = every();
    let (mut positions, mut candidates, mut matched, mut tied) = (0, 0, 0, 0);
    for ids in documents(400) {
        let d = document(&ids);
        let g = d.graph();
        let found = r.read(&g, &base()).unwrap();
        let seen = reference::seen(&g, 16);
        positions += 1;
        for c in &found.candidates {
            let i = (seen.uses.iter().position(|(form, _)| *form == c.form)).unwrap();
            let inputs = (r.rarity[c.word as usize], base()[c.word as usize]);
            let want: Vec<f64> = (r.paths.iter())
                .map(|p| reference::path(p.evidence, &seen, i, inputs) / p.scale)
                .collect();
            assert_eq!(bits(&c.values), bits(&want), "{ids:?} word {}", c.word);
            assert_eq!(
                (c.run.length, c.run.crosses_end),
                seen.runs[i],
                "{ids:?} word {}",
                c.word
            );
            assert_eq!(c.witnesses.len(), seen.uses[i].1.at.len());
            // which Token the run is read at, not only how long it is: a tie goes to the later use
            let (witness, tie) = seen.witnesses[i];
            assert_eq!(c.run.witness, witness, "{ids:?} word {}", c.word);
            tied += usize::from(tie);
            candidates += 1;
            matched += usize::from(c.run.length > 0);
        }
        assert_eq!(found.distinct_words, seen.uses.len(), "{ids:?}");
        if let Some(gate) = &found.gate {
            let odds = found.branches.native_odds().unwrap();
            let want: Vec<f64> = (r.gate.iter())
                .map(|w| reference::input(w.evidence, &seen, odds) / w.scale)
                .collect();
            assert_eq!(bits(gate), bits(&want), "{ids:?}");
        }
    }
    // the population exercises what it claims to
    assert!(positions == 400 && candidates > 800 && matched > 100 && tied > 10);
}

/// The generated documents are too short for a word to be used ten times, so the open upper end of the last
/// count bin is checked here: a bin closed at nine would pass above.
#[test]
fn a_word_used_many_times_is_in_the_open_bin() {
    let r = gated(
        &[(Input::NativeOdds, 1.0)],
        &[(Path::Uses3To4, 1.0), (Path::Uses5Up, 1.0)],
    );
    for (uses, want) in [
        (4, [1.0, 0.0]),
        (5, [0.0, 1.0]),
        (9, [0.0, 1.0]),
        (10, [0.0, 1.0]),
        (16, [0.0, 1.0]),
    ] {
        let d = document(&vec![1; uses]);
        let found = r.read(&d.graph(), &base()).unwrap();
        assert_eq!(found.candidates[0].values, want, "{uses} uses");
    }
}

/// No name is left without a declaration except the two controls, and each control names the path it reads.
#[test]
fn a_name_is_a_declaration_and_a_control_is_another_names() {
    for p in Path::ALL {
        let declared = p.declaration();
        match p.control() {
            Some(read) => assert!(declared.is_none() && read.declaration().is_some()),
            None => declared.unwrap().check().unwrap(),
        }
    }
    for i in Input::ALL {
        let f = i.declaration();
        f.check().unwrap();
        assert!(!f.reads_candidate(), "{i:?}");
    }
    let named: Vec<_> = Path::ALL.iter().filter_map(|p| p.declaration()).collect();
    for (i, a) in named.iter().enumerate() {
        assert!(
            named[i + 1..].iter().all(|b| a != b),
            "two names, one declaration"
        );
    }
}

const REFERS: &str = "test.refers";
const OTHER: &str = "test.other";

/// How many Tokens a relation the engine has never heard of links to the candidate.
fn referred() -> Weighted<Named> {
    Weighted {
        evidence: Named {
            name: "referred".into(),
            feature: Feature::new(
                Quantity::Count(Reach::Uses {
                    relation: REFERS.into(),
                }),
                Shape::Identity,
            ),
        },
        scale: 1.0,
        weight: 1.5,
    }
}

fn own(r: &mut Reuse) -> &mut Vec<Weighted<Named>> {
    &mut r.declared.as_mut().unwrap().paths
}

fn declaring() -> Reuse {
    let mut r = gated(&[(Input::NativeOdds, 1.0)], &[(Path::Uses2, 0.5)]);
    r.version = VERSION_DECLARED;
    r.declared = Some(Declarations {
        gate: vec![],
        paths: vec![referred()],
    });
    r.check(WIDTH).unwrap();
    r
}

/// [1, 0, 2] with the relations registered, and `links` written from the last Token to a word's form.
fn linked(links: &[(&str, u32)]) -> (crate::compose::Document, Vec<NodeId>) {
    let d = document(&[1, 0, 2]);
    let found = gated(&[(Input::NativeOdds, 1.0)], &[(Path::Uses2, 0.5)])
        .read(&d.graph(), &base())
        .unwrap();
    let forms: Vec<NodeId> = found.candidates.iter().map(|c| c.form).collect();
    {
        let mut g = d.graph_mut();
        let last = *g.token_nodes().last().unwrap();
        for name in [REFERS, OTHER] {
            g.types.id(name);
        }
        for &(name, word) in links {
            let rel = g.types.id(name);
            g.add_edge(last, rel, forms[word as usize], 1.0).unwrap();
        }
    }
    (d, forms)
}

/// The third part of the first test: a feature that was never in the engine's list, added by data alone. The
/// declaration and its weight are supplied here by hand; nothing is fitted or acquired.
#[test]
fn a_feature_the_engine_never_had_is_added_by_data_and_follows_its_relation() {
    let r = declaring();
    let row = |links: &[(&str, u32)]| r.predict(&linked(links).0.graph(), &base()).unwrap();
    let none = row(&[]);
    let refers = row(&[(REFERS, 0)]);
    // the relation's edge raises the word it points at, and only relative to the other used words
    assert!(refers[0] > none[0] && refers[1] < none[1] && refers[2] < none[2]);
    let ratio = (refers[0] - refers[1]) - (none[0] - none[1]);
    assert!((ratio - 1.5).abs() < 1e-12, "{ratio}");
    for kept in [UNKNOWN_ID as usize, END as usize] {
        assert_eq!(refers[kept].to_bits(), none[kept].to_bits());
    }
    // pointing it at another word moves the rise there: the relationship, not the Token, carries it
    let moved = row(&[(REFERS, 2)]);
    assert!(moved[2] > none[2] && moved[0] < none[0]);
    // an edge of a relation no feature names changes nothing at all
    assert_eq!(bits(&row(&[(OTHER, 0)])), bits(&none));
    assert_eq!(bits(&row(&[(REFERS, 0), (OTHER, 2)])), bits(&refers));
    // and the policy without the declaration is the same read where the relation has no edge
    let mut plain = r.clone();
    (plain.version, plain.declared) = (VERSION, None);
    let (d, _) = linked(&[(REFERS, 0)]);
    assert_eq!(
        bits(&plain.predict(&d.graph(), &base()).unwrap()),
        bits(&none)
    );
}

#[test]
fn a_declared_feature_is_named_in_the_evidence_and_charged() {
    let r = declaring();
    let (d, forms) = linked(&[(REFERS, 0)]);
    let (_, evidence) = r.evidence(&d.graph(), &base()).unwrap();
    let of = |form: NodeId| {
        let all = evidence["candidates"].as_array().unwrap();
        let c = all.iter().find(|c| c["form"] == json!(form)).unwrap();
        c["terms"].clone()
    };
    assert_eq!(of(forms[0]), json!({"referred": 1.5}));
    assert_eq!(of(forms[1]), json!({}));
    // one more relation read at every Token, one more value per candidate, and work for both
    let mut plain = r.clone();
    (plain.version, plain.declared) = (VERSION, None);
    let g = d.graph();
    let n = g.token_nodes().len() as u64;
    assert_eq!(r.physical(&g).nodes_read, plain.physical(&g).nodes_read + n);
    assert_eq!(r.physical(&g).held, plain.physical(&g).held + 3 * n);
    assert_eq!(r.work(), plain.work() + 2 * r.max_tokens as u64);
    assert_ne!(r.content(), plain.content());
}

/// A relation nothing has written is refused, not read as empty: a misspelt name must not look like absence.
#[test]
fn a_relation_the_graph_does_not_have_is_refused() {
    let r = declaring();
    let d = document(&[1, 0, 2]);
    assert_eq!(
        r.predict(&d.graph(), &base()),
        Err("a declared relation is not on the graph".into())
    );
}

/// A section's version chooses the form that reads it, so a policy with declarations must reach the reuse form and
/// come back as it was written: the path a saved checkpoint takes when it is opened.
#[test]
fn a_policy_with_declarations_is_admitted_from_its_section() {
    use crate::occurrence::Form;
    assert_ne!(VERSION_DECLARED, crate::occurrence::program::VERSION);
    assert_ne!(VERSION_DECLARED, crate::occurrence::reuse::VERSION);
    let r = declaring();
    let section = serde_json::to_value(&r).unwrap();
    let native = qlm_format::VERSION_NATIVE;
    let admitted = Form::admitted(&section, native, Some(WIDTH)).unwrap();
    assert_eq!(admitted.to_value().unwrap(), section);
    // the rarity table is an array the caller reads; with it, this is the policy that was written
    let Form::Reuse(mut read) = admitted else {
        panic!("a policy with declarations is a reuse policy")
    };
    read.rarity = r.rarity.clone();
    assert_eq!(read.content(), r.content());
    // not in an earlier format, and not at another width
    assert!(Form::admitted(&section, native - 1, Some(WIDTH)).is_err());
    assert!(Form::admitted(&section, native, Some(WIDTH + 1)).is_err());
    // the version alone does not admit it: the declarations must be there
    let mut bare = section.clone();
    bare.as_object_mut().unwrap().remove("declared");
    assert!(Form::admitted(&bare, native, Some(WIDTH)).is_err());
}

#[test]
fn a_policy_with_declarations_has_one_spelling_and_is_checked() {
    let r = declaring();
    let spelled = serde_json::to_value(&r).unwrap();
    assert_eq!(spelled["version"], json!(VERSION_DECLARED));
    assert_eq!(
        spelled["declared"]["paths"][0]["evidence"],
        json!({"name": "referred", "feature": {"of": {"count": {"uses": {"relation": REFERS}}}, "shape": "identity"}})
    );
    assert_eq!(Reuse::header(&spelled).unwrap().declared, r.declared);
    // a policy without declarations is spelled exactly as before: no new key, the old version
    let mut plain = r.clone();
    (plain.version, plain.declared) = (VERSION, None);
    let old = serde_json::to_value(&plain).unwrap();
    assert!(old.get("declared").is_none());
    let refused = |change: &dyn Fn(&mut Reuse)| {
        let mut bad = r.clone();
        change(&mut bad);
        bad.check(WIDTH).is_err()
    };
    assert!(
        refused(&|r| r.version = VERSION),
        "declarations need their version"
    );
    assert!(
        !plain.check(WIDTH).is_err() && {
            plain.version = VERSION_DECLARED;
            plain.check(WIDTH).is_err()
        }
    );
    assert!(refused(&|r| own(r).push(referred())), "a name twice");
    assert!(refused(&|r| own(r).clear()), "nothing added is not spelled");
    assert!(refused(&|r| own(r)[0].evidence.name = "uses2".into()));
    assert!(refused(&|r| own(r)[0].evidence.name.clear()));
    assert!(refused(&|r| own(r)[0].scale = 0.0));
    assert!(refused(&|r| own(r)[0].weight = f64::NAN));
    // one spelling: what a name already stands for is written as the name
    assert!(refused(&|r| {
        own(r)[0].evidence.feature = Path::Uses2.declaration().unwrap()
    }));
    // a scorer cannot read what is known only after the candidates are; a gate cannot read a candidate
    assert!(refused(&|r| {
        own(r)[0].evidence.feature = Input::NativeOdds.declaration()
    }));
    assert!(refused(
        &|r| r.declared.as_mut().unwrap().gate = vec![referred()]
    ));
    // a bin of something that is not a count, and a match along a relation that is not prepared
    let shaped = |of: Quantity, shape: Shape| {
        move |r: &mut Reuse| own(r)[0].evidence.feature = Feature::new(of.clone(), shape)
    };
    let bin = Shape::Within { lo: 1, hi: Some(2) };
    assert!(refused(&shaped(
        Quantity::Input(crate::declared::EngineInput::Rarity),
        bin
    )));
    let along = |relation: &str| Quantity::Measure {
        reach: Reach::Uses {
            relation: crate::lexical::FORM.into(),
        },
        pick: Pick::Latest,
        measure: Measure::Match {
            relation: relation.into(),
        },
    };
    assert!(refused(&shaped(along("test.match"), Shape::Identity)));
    // the prepared match needs the caller's limit, as a named run path does
    assert!(refused(&shaped(along(MATCH), Shape::Ln1p)));
    let mut runs = r.clone();
    own(&mut runs)[0].evidence.feature = Feature::new(along(MATCH), Shape::Ln1p);
    runs.run_limit = Some(16);
    runs.check(WIDTH).unwrap();
    // the latest use's own match, which no named type reads: 1 0 2 1 0 has matched one Token before its last 0
    let d = document(&[1, 0, 2, 1, 0]);
    let found = runs.read(&d.graph(), &base()).unwrap();
    let last = |word: u32| {
        found
            .candidates
            .iter()
            .find(|c| c.word == word)
            .unwrap()
            .values[1]
    };
    assert_eq!((last(0), last(2)), (0.0, 2.0_f64.ln_1p()));
}
