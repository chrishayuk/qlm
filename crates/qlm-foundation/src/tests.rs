use super::*;
use std::fs;
const LESSON: &str = include_str!("../../../examples/data/lesson.txt");
fn limits() -> Limits {
    Limits {
        max_stories: 200,
        max_tokens: 10000,
        max_steps: 12,
        max_evidence: 256,
    }
}
fn location(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "qlm-test-{name}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&p).unwrap();
    p.join("model.db")
}
fn request(prompt: &str) -> Request {
    Request {
        prompt: prompt.into(),
        steps: 6,
        seed: Some(72),
        evidence_offset: 0,
        evidence_limit: 8,
    }
}
fn docs() -> Vec<String> {
    LESSON.lines().map(str::to_string).collect()
}
fn model(path: &Path) -> Model {
    Model::train(path, &docs(), &limits(), &|| false, &|_| {}).unwrap()
}
#[test]
fn prepared_reference_and_paging() {
    fn send<T: Send>() {}
    send::<Model>();
    let path = location("parity");
    let mut m = model(&path);
    for text in [
        "",
        "a",
        "Jo has a",
        "Ada has a blue",
        "the kite is",
        "Ada has a blue kite . Ada has a",
        "Zorbin Flimble Zorbin",
    ] {
        let (p, ev) = m.engine.prompt(text, 0, 256, false);
        let (slow, raw) = m.engine.prompt(text, 0, 256, true);
        assert_eq!(p, slow);
        assert_eq!(ev["items"], raw["items"]);
        assert_eq!(ev["total"], raw["total"]);
        assert!((p.iter().sum::<f64>() - 1.).abs() < 1e-12);
    }
    let mut r = request("Jo has a");
    let prediction = m.predict(&r, &limits(), &|| false).unwrap();
    assert_eq!(prediction.evidence["items"].as_array().unwrap().len(), 8);
    assert_eq!(prediction.steps[0]["row_pin"], prediction.row_pin);
    r.evidence_offset = 8;
    let page = m.predict(&r, &limits(), &|| false).unwrap();
    assert_eq!(page.evidence["items"][0]["index"], 8);
    assert_eq!(prediction.mass, page.mass);
    r.evidence_offset = usize::MAX;
    assert_eq!(
        m.predict(&r, &limits(), &|| false).unwrap().evidence["items"],
        json!([])
    );
}
#[test]
fn lifecycle() {
    let path = location("lifecycle");
    let l = limits();
    let r = request("Jo has a");
    let mut m = model(&path);
    let pin = m.pin();
    let predict = |m: &mut Model| m.predict(&r, &l, &|| false).unwrap();
    let initial = predict(&mut m);
    drop(m);
    let mut m = Model::open(&path, Some(&pin), &l).unwrap();
    assert_eq!(initial.steps, predict(&mut m).steps);
    m.set_authority(false, &l, &|| false).unwrap();
    let off = predict(&mut m);
    assert_ne!(initial.mass, off.mass);
    assert_eq!(off.evidence["stages"].as_array().unwrap().len(), 1);
    assert!(m.set_authority(false, &l, &|| false).is_err());
    m.set_authority(true, &l, &|| false).unwrap();
    let restored = predict(&mut m);
    assert_eq!(initial.mass, restored.mass);
    assert_eq!(initial.evidence, restored.evidence);
    let extra = docs()[..20].to_vec();
    let mut old = Model::open(&path, Some(&pin), &l).unwrap();
    assert!(old.append(&extra, &l, &|| false, &|_| {}).is_err());
    let previous = m.pin();
    assert!(m.append(&extra, &l, &|| true, &|_| {}).is_err());
    assert_eq!(Model::open(&path, None, &l).unwrap().pin(), previous);
    m.append(&extra, &l, &|| false, &|_| {}).unwrap();
    assert_ne!(previous, m.pin());
    assert_eq!(Model::open(&path, None, &l).unwrap().info()["stories"], 120);
    assert_eq!(predict(&mut old).mass, initial.mass);
    let held = vec!["Jo has a newword".into()];
    let e = m.evaluate(&held, &l, &|| false, &|_| {}).unwrap();
    assert_eq!(e["targets"], 3);
    assert_eq!(e["unknown"], 1);
    assert_eq!(e, m.evaluate(&held, &l, &|| false, &|_| {}).unwrap());
}
#[test]
fn refusal_is_explicit() {
    let p = location("limits");
    let l = limits();
    assert!(Model::open(&p, None, &l).is_err());
    for d in [
        vec![],
        docs()[..80].to_vec(),
        vec!["abc\0def".into(); 100],
        vec!["x".into(); 100],
    ] {
        assert!(Model::train(&p, &d, &l, &|| false, &|_| {}).is_err());
        assert!(!p.exists());
    }
    let mut m = model(&p);
    assert!(Model::train(&p, &docs(), &l, &|| false, &|_| {}).is_err());
    assert!(Model::open(&p, Some("0000"), &l).is_err());
    assert!(m.predict(&request("test"), &l, &|| true).is_err());
    let mut r = request("test");
    r.steps = 13;
    assert!(m.predict(&r, &l, &|| false).is_err());
    assert!(m
        .evaluate(&["only".into()], &l, &|| false, &|_| {})
        .is_err());
}

#[test]
fn prompt_and_evaluation_share_line_boundaries() {
    let mut m = model(&location("lines"));
    let text = "Jo has a ball .\n\nJo has a kite .\nZorbin has a ball .";
    let scored = m
        .evaluate(&[text.into()], &limits(), &|| false, &|_| {})
        .unwrap();
    let lines: Vec<_> = text.split('\n').collect();
    for item in scored["positions"][0].as_array().unwrap() {
        let line = item[0].as_u64().unwrap() as usize;
        let pos = item[1].as_u64().unwrap() as usize;
        let y = item[2].as_u64().unwrap() as usize;
        let mut parts = lines[..line].to_vec();
        let tail = lines[line]
            .split_ascii_whitespace()
            .take(pos)
            .collect::<Vec<_>>()
            .join(" ");
        parts.push(&tail);
        let prompt = parts.join("\n");
        let (mass, trace) = m.engine.prompt(&prompt, 0, 256, false);
        let (raw, witnesses) = m.engine.prompt(&prompt, 0, 256, true);
        assert_eq!(mass, raw);
        assert_eq!(trace["items"], witnesses["items"]);
        assert_eq!(json!(-mass[y].log2()), item[3][0]);
    }
}

#[test]
fn cancellation_during_first_address_scan_prevents_publication() {
    let path = location("stop");
    let count = std::cell::Cell::new(0);
    let stop = || {
        count.set(count.get() + 1);
        count.get() >= 4
    };
    let result = Model::train(&path, &docs(), &limits(), &stop, &|_| {
        panic!("unexpected stage")
    });
    assert_eq!(result.err().as_deref(), Some("cancelled"));
    assert!(!path.exists());
}
