use super::*;
use crate::state::Mode;
use crate::{bench_data, Policy, StoryLimits, StorySession};

const LIMITS: Limits = Limits {
    max_tokens: 4096,
    max_bytes: 1 << 24,
};

fn lexis(end: usize) -> Lexis {
    Lexis {
        named: vec![true; end],
        cuts: vec![],
        end,
    }
}

/// Bit for bit what the present runtime gives, over sentences of every length up to 40.
#[test]
fn the_base_prediction_equals_the_present_one() {
    for memory in [false, true] {
        let m = bench_data::model(bench_data::Sizes::SMALL, memory, 21);
        let limits = StoryLimits { max_tokens: 600 };
        let mut old = StorySession::new(&m, Policy::Threshold, limits).unwrap();
        let mut text = Text::new().unwrap();
        let (mut seed, mut left) = (7usize, 0);
        for i in 0..500 {
            let open = text.open().unwrap();
            let words = words(&text.graph().unwrap(), open.sentence).unwrap();
            let state = m.state_after(&words);
            assert_eq!(state, old.readout_input(), "{i}");
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let word = if left == 0 {
                m.end()
            } else {
                (seed >> 33) % m.v
            };
            left = if left == 0 {
                (seed >> 40) % 40
            } else {
                left - 1
            };
            old.push_unscored(word).unwrap();
            text.push(word, Mode::Observed, &lexis(m.end())).unwrap();
        }
        knotrail::ordered2::verify_history(&text.store, text.at, 1 << 30).unwrap();
    }
}

/// Two Sentences, the first cut in two by word 3: words 1 2 | 3 1, then 1 so far.
fn cut_text() -> Text {
    let lexis = Lexis {
        named: vec![true, true, true, true, false],
        cuts: vec![3],
        end: 5,
    };
    let mut text = Text::new().unwrap();
    for word in [1, 2, 3, 1, 5, 1] {
        text.push(word, Mode::Observed, &lexis).unwrap();
    }
    text
}

#[test]
fn equal_words_are_two_occurrences_of_one_form_and_clauses_hold_them() {
    let text = cut_text();
    let seen = seen::Seen::read(&text.graph().unwrap()).unwrap();
    let ones: Vec<_> = (seen.tokens.iter())
        .filter(|t| t.form == Some(seen::form(1)))
        .collect();
    assert_eq!(ones.len(), 3);
    assert!(ones[0].id != ones[1].id && ones[1].id != ones[2].id);
    let held: Vec<_> = seen.clauses.iter().map(|c| c.1.clone()).collect();
    let ids: Vec<_> = seen.tokens.iter().map(|t| t.id).collect();
    assert_eq!(held, [ids[0..2].to_vec(), ids[2..4].to_vec()]);
    assert_eq!((seen.open, seen.sentences), (5, 2));
}

/// Each use of a choice can be redirected, removed and put back, and going back to a commit undoes all of it.
#[test]
fn a_choice_can_be_changed_and_taken_back() {
    let mut text = cut_text();
    let clauses: Vec<_> = seen::Seen::read(&text.graph().unwrap()).unwrap().clauses;
    text.choose(&[(clauses[0].0, 0.25), (clauses[1].0, 0.75)])
        .unwrap();
    let made = text.at();
    let choice = text.choice().unwrap().unwrap();
    let read = |text: &Text| -> Vec<(Id, f64)> {
        let g = text.graph().unwrap();
        let row = g.row(choice).unwrap();
        row.uses().iter().map(|u| (u.target, u.weight)).collect()
    };
    let first = text.graph().unwrap().row(choice).unwrap().uses()[0].id;
    let to_second = EdgeDecl {
        weight: 0.25,
        ..used(first, SELECTS, clauses[1].0).unwrap()
    };
    text.revise(&[Edit::ReplaceEdge(to_second)]).unwrap();
    assert_eq!(read(&text), [(clauses[1].0, 0.25), (clauses[1].0, 0.75)]);
    text.revise(&[Edit::RemoveEdge(first)]).unwrap();
    assert_eq!(read(&text), [(clauses[1].0, 0.75)]);
    text.go_to(made).unwrap();
    assert_eq!(read(&text), [(clauses[0].0, 0.25), (clauses[1].0, 0.75)]);
}

/// Letting history go keeps every identity and use, and going back past it is refused.
#[test]
fn history_can_be_let_go() {
    let (mut text, mut kept) = (cut_text(), cut_text());
    let before = text.at();
    text.push(2, Mode::Observed, &lexis(5)).unwrap();
    kept.push(2, Mode::Observed, &lexis(5)).unwrap();
    let held = text.held();
    text.forget_history().unwrap();
    assert!(text.held() < held);
    let state = |t: &Text| t.graph().unwrap().state();
    assert_eq!(state(&text), state(&kept));
    assert!(text.go_to(before).is_err());
    let next = text.push(3, Mode::Observed, &lexis(5)).unwrap();
    assert_eq!(next, kept.push(3, Mode::Observed, &lexis(5)).unwrap());
    assert_eq!(state(&text), state(&kept));
}

/// A text saved and opened in another store is the same text: the same state, each occurrence under its own identity,
/// and every commit still there. An identity that is gone stays refused and is never given out again. The same after
/// an edit, and after history was let go.
#[test]
fn a_saved_text_opens_as_itself() {
    let mut text = cut_text();
    let started = text.at();
    let clause = seen::Seen::read(&text.graph().unwrap()).unwrap().clauses[0].0;
    text.choose(&[(clause, 1.0)]).unwrap();
    let gone = text.choice().unwrap().unwrap();
    let last_use = text.next - 1;
    text.push(2, Mode::Observed, &lexis(5)).unwrap();
    text.revise(&[Edit::PutNode(900, Body::new("Clause", 900, &[]).unwrap())])
        .unwrap();
    text.revise(&[Edit::RemoveNode(900)]).unwrap();
    for forgotten in [false, true] {
        if forgotten {
            text.forget_history().unwrap();
        }
        let saved = text.save(1 << 24).unwrap();
        let (bytes, pin) = (saved.bytes().to_vec(), saved.pin());
        let mut damaged = bytes.clone();
        *damaged.last_mut().unwrap() ^= 1;
        assert!(Text::reopen(damaged, pin, text.at()).is_err());
        let mut again = Text::reopen(bytes, pin, text.at()).unwrap();
        let ids = |t: &Text| -> Vec<Id> {
            let seen = seen::Seen::read(&t.graph().unwrap()).unwrap();
            seen.tokens.iter().map(|t| t.id).collect()
        };
        assert_eq!(ids(&again), ids(&text));
        assert!(again.graph().unwrap().get(gone).is_err());
        assert_eq!(again.go_to(started).is_ok(), !forgotten);
        again.go_to(text.at()).unwrap();
        let mut before =
            Text::reopen(text.save(1 << 24).unwrap().bytes().to_vec(), pin, text.at()).unwrap();
        let next = again.push(3, Mode::Observed, &lexis(5)).unwrap();
        assert!(next > last_use && next > 900);
        assert_eq!(before.push(3, Mode::Observed, &lexis(5)).unwrap(), next);
        assert_eq!(again.at(), before.at());
    }
}

/// The same words give the same commits, so a text can be made again from what was said.
#[test]
fn a_replay_is_the_same_commit() {
    assert_eq!(cut_text().at(), cut_text().at());
}

#[test]
fn a_refused_change_changes_nothing() {
    let mut text = cut_text();
    let (at, counts) = (text.at(), text.graph().unwrap().counts().unwrap());
    let nowhere = used(900, SELECTS, 901).unwrap();
    let edits = [
        Edit::PutNode(800, Body::new("Clause", 800, &[]).unwrap()),
        Edit::InsertEdge(800, 0, nowhere),
    ];
    assert!(text.revise(&edits).is_err());
    assert_eq!(text.at(), at);
    assert_eq!(text.graph().unwrap().counts().unwrap(), counts);
}

/// A push lets the choice before it go: it was made for a text that is no longer the present one.
#[test]
fn a_push_lets_the_choice_go() {
    let mut text = cut_text();
    let clause = seen::Seen::read(&text.graph().unwrap()).unwrap().clauses[0].0;
    text.choose(&[(clause, 1.0)]).unwrap();
    let choice = text.choice().unwrap().unwrap();
    text.push(2, Mode::Observed, &lexis(5)).unwrap();
    assert_eq!(text.choice().unwrap(), None);
    assert!(text.graph().unwrap().get(choice).is_err());
}

/// The saved models named by `QLM_MODELS` say the same, bit for bit, through the present session and through the text.
#[test]
#[ignore]
fn saved_models_predict_the_same() {
    use std::{sync::Arc, time::Instant};
    let (place, stories) = (
        std::env::var("QLM_MODELS").unwrap(),
        std::env::var("QLM_TEXTS").unwrap(),
    );
    let most: usize = std::env::var("QLM_MOST").map_or(400, |n| n.parse().unwrap());
    let stories = std::fs::read_to_string(stories).unwrap();
    for name in ["native", "reuse-400", "clause-W", "mixed", "composed"] {
        let crate::saved::Opened {
            model,
            sections,
            words,
            ..
        } = crate::saved::find(&format!("{place}/{name}/model.qlm")).unwrap();
        let layer = crate::spell::TextLayer::for_sections(words, &sections).unwrap();
        let c = crate::compose::Composition::from_sections(sections, layer.vocab()).unwrap();
        let model = Arc::new(model);
        let mut old = c.session(model.clone(), Policy::Threshold, 4096).unwrap();
        let mut new = Session::new(model, &c, layer.vocab(), LIMITS).unwrap();
        let mut ids = vec![];
        for line in stories.lines() {
            let line: serde_json::Value = serde_json::from_str(line).unwrap();
            ids.extend(
                layer
                    .encode_document(line["prompt"].as_str().unwrap())
                    .unwrap(),
            );
            ids.push(layer.end());
        }
        let (mut before, mut after, mut push, mut done) = (0., 0., 0., 0);
        for (i, &id) in ids.iter().take(most).enumerate() {
            let t = Instant::now();
            let a = old.next_log_probs().unwrap();
            before += t.elapsed().as_secs_f64();
            let t = Instant::now();
            let b = new.next_log_probs().unwrap();
            after += t.elapsed().as_secs_f64();
            let differ = a
                .iter()
                .zip(&b)
                .position(|(a, b)| a.to_bits() != b.to_bits());
            assert_eq!((a.len(), differ), (b.len(), None), "{name} at {i}");
            old.push_unscored(id).unwrap();
            let t = Instant::now();
            new.push(id as usize, Mode::Observed).unwrap();
            push += t.elapsed().as_secs_f64();
            done = i + 1;
        }
        let us = |s: f64| s * 1e6 / done as f64;
        println!("{name}: {done} words equal; prediction {:.0} -> {:.0} us, push {:.0} us, store {} KB, {:?}",
            us(before), us(after), us(push), new.text.store.in_memory() / 1000, new.text.graph().unwrap().counts());
        knotrail::ordered2::verify_history(&new.text.store, new.text.at, 1 << 34).unwrap();
    }
}

/// The recorded answers of a saved model: `QLM_ANSWERS` has the requests (`NAME.in`) and what the present engine
/// answered (`NAME.out`). Every id and every printed log-probability is the same.
fn answers_the_same(name: &str) {
    let place = std::env::var("QLM_MODELS").unwrap();
    let crate::saved::Opened {
        model,
        sections,
        words,
        ..
    } = crate::saved::find(&format!("{place}/{name}/model.qlm")).unwrap();
    let layer = crate::spell::TextLayer::for_sections(words, &sections).unwrap();
    let c = crate::compose::Composition::from_sections(sections, layer.vocab()).unwrap();
    let model = std::sync::Arc::new(model);
    let read = |kind: &str| {
        let path = format!("{}/{name}.{kind}", std::env::var("QLM_ANSWERS").unwrap());
        std::io::BufRead::lines(std::io::BufReader::new(std::fs::File::open(path).unwrap()))
    };
    let (mut same, mut printed) = (0, 0);
    for (asked, answer) in read("in").zip(read("out").skip(1)) {
        let (asked, answer) = (asked.unwrap(), answer.unwrap());
        let asked: serde_json::Value = serde_json::from_str(&asked).unwrap();
        let mut text = Session::new(model.clone(), &c, layer.vocab(), LIMITS).unwrap();
        for id in layer.encode(asked["prompt"].as_str().unwrap()).unwrap() {
            text.push(id as usize, Mode::Observed).unwrap();
        }
        if asked["distribution"] == true {
            let row = serde_json::to_string(&text.next_log_probs().unwrap()).unwrap();
            assert!(
                answer.contains(&format!("\"log_probs\":{row}")),
                "{name} {same}"
            );
            printed += 1;
        }
        let stop = crate::compose::Stop {
            max_tokens: asked["max_tokens"].as_u64().unwrap() as usize,
            end: Some((layer.end(), asked["ends"].as_u64().unwrap_or(1) as usize)),
        };
        let ids = serde_json::to_string(&text.generate_greedy(stop).unwrap()).unwrap();
        assert!(
            answer.contains(&format!("\"ids\":{ids}")),
            "{name} {same}: {ids}"
        );
        same += 1;
    }
    println!("{name}: {same} answers equal, {printed} distributions equal");
}

#[test]
#[ignore]
fn the_native_model_answers_the_same() {
    answers_the_same("native");
}

#[test]
#[ignore]
fn the_composed_model_answers_the_same() {
    answers_the_same("composed");
}

/// Not a check: what one prediction and its push cost as the text of the composed model grows, and what is held.
#[test]
#[ignore]
fn costs_by_length() {
    use std::{sync::Arc, time::Instant};
    let (place, texts) = (
        std::env::var("QLM_MODELS").unwrap(),
        std::env::var("QLM_TEXTS").unwrap(),
    );
    let crate::saved::Opened {
        model,
        sections,
        words,
        ..
    } = crate::saved::find(&format!("{place}/composed/model.qlm")).unwrap();
    let layer = crate::spell::TextLayer::for_sections(words, &sections).unwrap();
    let c = crate::compose::Composition::from_sections(sections, layer.vocab()).unwrap();
    let model = Arc::new(model);
    let mut old = c.session(model.clone(), Policy::Threshold, 4096).unwrap();
    let mut new = Session::new(model, &c, layer.vocab(), LIMITS).unwrap();
    let texts = std::fs::read_to_string(texts).unwrap();
    let ids: Vec<u32> = (texts.lines().cycle())
        .flat_map(|l| {
            let line: serde_json::Value = serde_json::from_str(l).unwrap();
            let mut ids = layer
                .encode_document(line["prompt"].as_str().unwrap())
                .unwrap();
            ids.push(layer.end());
            ids
        })
        .take(2000)
        .collect();
    let (mut a, mut b, mut p) = (vec![], vec![], vec![]);
    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;
    for (i, &id) in ids.iter().enumerate() {
        let timed = (i + 1) % 500 > 480 || i % 500 == 499;
        if timed {
            let t = Instant::now();
            old.next_log_probs().unwrap();
            a.push(ms(t));
        }
        let t = Instant::now();
        new.next_log_probs().unwrap();
        if timed {
            b.push(ms(t));
        }
        old.push_unscored(id).unwrap();
        let t = Instant::now();
        new.push(id as usize, Mode::Observed).unwrap();
        if timed {
            p.push(ms(t));
        }
        if i % 500 == 499 {
            let mean = |v: &mut Vec<f64>| v.drain(..).sum::<f64>() / 20.;
            println!(
                "{} words: prediction {:.2} -> {:.2} ms, push {:.2} ms, held {:.1} MB, {:?}",
                i + 1,
                mean(&mut a),
                mean(&mut b),
                mean(&mut p),
                new.text.held() as f64 / 1e6,
                new.text.graph().unwrap().counts().unwrap()
            );
        }
    }
}

/// Not a check: what a push and a read cost. Run with `--release --ignored --nocapture`.
#[test]
#[ignore]
fn costs() {
    use std::time::Instant;
    let mut text = Text::new().unwrap();
    let (mut push, mut read) = (0., 0.);
    for i in 1..=4000usize {
        let t = Instant::now();
        text.push(
            if i % 14 == 0 { 700 } else { i % 700 },
            Mode::Observed,
            &lexis(700),
        )
        .unwrap();
        push += t.elapsed().as_secs_f64();
        let t = Instant::now();
        let s = text.open().unwrap().sentence;
        std::hint::black_box(words(&text.graph().unwrap(), s).unwrap());
        read += t.elapsed().as_secs_f64();
        if [250, 500, 1000, 2000, 4000].contains(&i) {
            let alone = knotrail::ordered2::compact(&text.store, &[text.at], 1 << 30).unwrap();
            println!(
                "{i} words: push {:.0} us, read {:.1} us, store {} KB, compacted history {} KB",
                push * 1e6 / i as f64,
                read * 1e6 / i as f64,
                text.store.in_memory() / 1000,
                alone.bytes().len() / 1000
            );
        }
    }
}

/// Every named path and gate input of the reuse read, copy runs and shuffled controls included, over the composed
/// model with weights made up for this test: the text says what the present engine says, bit for bit.
#[test]
#[ignore]
fn every_named_path_reads_the_same() {
    use crate::occurrence::{gate::Input, reuse::Path, reuse::Weighted, Form};
    let place = std::env::var("QLM_MODELS").unwrap();
    let crate::saved::Opened {
        model,
        mut sections,
        words,
        ..
    } = crate::saved::find(&format!("{place}/composed/model.qlm")).unwrap();
    let layer = crate::spell::TextLayer::for_sections(words, &sections).unwrap();
    let Some(Form::Reuse(read)) = &mut sections.occurrences else {
        panic!("the composed model reads reuse");
    };
    let weight = |i: usize| 0.3 + 0.07 * i as f64;
    let paths = Path::ALL.iter().enumerate();
    read.paths = paths
        .map(|(i, &evidence)| Weighted {
            evidence,
            scale: 1.5,
            weight: weight(i),
        })
        .collect();
    let gate = Input::ALL.iter().enumerate();
    read.gate = gate
        .map(|(i, &evidence)| Weighted {
            evidence,
            scale: 4.0,
            weight: weight(i),
        })
        .collect();
    read.run_limit = Some(6);
    let c = crate::compose::Composition::from_sections(sections, layer.vocab()).unwrap();
    let mut old = c.session(&model, Policy::Threshold, 4096).unwrap();
    let mut new = Session::new(&model, &c, layer.vocab(), LIMITS).unwrap();
    let story = "the cat sat on the mat . the cat sat on the mat . the dog sat on the mat and the cat ran . \
        tom saw the cat . the cat sat on the zzqx mat . tom saw the dog . the cat sat on the zzqx";
    let ids = layer.encode(story).unwrap();
    let (mut before, mut after) = (0., 0.);
    for (i, &id) in ids.iter().chain(&ids).chain(&ids).enumerate() {
        let t = std::time::Instant::now();
        let a = old.next_log_probs().unwrap();
        before += t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        let b = new.next_log_probs().unwrap();
        after += t.elapsed().as_secs_f64();
        assert!(
            a.iter().zip(&b).all(|(a, b)| a.to_bits() == b.to_bits()),
            "{i}"
        );
        old.push_unscored(id).unwrap();
        new.push(id as usize, Mode::Observed).unwrap();
    }
    let us = |s: f64| s * 1e6 / (3 * ids.len()) as f64;
    println!(
        "{} words with copy runs: prediction {:.0} -> {:.0} us",
        3 * ids.len(),
        us(before),
        us(after)
    );
}

/// On the composed model: moving, removing and restoring one use of the choice changes the prediction, and putting it
/// back gives the first prediction again.
#[test]
#[ignore]
fn the_prediction_depends_on_the_choice() {
    let place = std::env::var("QLM_MODELS").unwrap();
    let crate::saved::Opened {
        model,
        sections,
        words,
        ..
    } = crate::saved::find(&format!("{place}/composed/model.qlm")).unwrap();
    let layer = crate::spell::TextLayer::for_sections(words, &sections).unwrap();
    let c = crate::compose::Composition::from_sections(sections, layer.vocab()).unwrap();
    let mut s = Session::new(std::sync::Arc::new(model), &c, layer.vocab(), LIMITS).unwrap();
    let story = "once upon a time there was a lonely bug . a girl had a red ball . the bug saw the";
    for id in layer.encode(story).unwrap() {
        s.push(id as usize, Mode::Observed).unwrap();
    }
    let first = s.next_log_probs().unwrap();
    let made = s.text.at();
    let choice = s.text.choice().unwrap().unwrap();
    let uses: Vec<EdgeDecl> = {
        let g = s.text.graph().unwrap();
        let row = g.row(choice).unwrap();
        row.uses().iter().map(|u| u.declaration()).collect()
    };
    assert_eq!(uses.len(), 2);
    let most = |a: &[f64], b: &[f64]| {
        a.iter()
            .zip(b)
            .map(|(a, b)| (a - b).abs())
            .fold(0., f64::max)
    };
    let moved = EdgeDecl {
        target: uses[0].target,
        ..uses[1].clone()
    };
    s.text.revise(&[Edit::ReplaceEdge(moved)]).unwrap();
    let redirected = s.next_log_probs().unwrap();
    s.text.go_to(made).unwrap();
    s.text.revise(&[Edit::RemoveEdge(uses[0].id)]).unwrap();
    let removed = s.next_log_probs().unwrap();
    println!(
        "largest change: redirected {:.3}, removed {:.3} nats",
        most(&first, &redirected),
        most(&first, &removed)
    );
    assert!(first != redirected && first != removed && redirected != removed);
    s.text
        .revise(&[Edit::InsertEdge(choice, 0, uses[0].clone())])
        .unwrap();
    assert_eq!(s.next_log_probs().unwrap(), first);
}
