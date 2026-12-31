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
    for invalid in [
        pin.to_uppercase(),
        "é".repeat(32),
        "0".repeat(64),
        pin[1..].into(),
    ] {
        assert!(Model::open(&path, Some(&invalid), &l).is_err());
    }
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

#[test]
fn evaluation_identity_is_story_scoped() {
    let mut m = model(&location("identity"));
    let l = Limits {
        max_tokens: 100_000,
        ..limits()
    };
    let eval = |m: &mut Model, ds: &[String]| m.evaluate(ds, &l, &|| false, &|_| {}).unwrap();
    // One-token lines consume identities but have no scored positions.
    let mut panel: Vec<String> = (0..6)
        .map(|i| {
            let mut text = (i * 9900..(i + 1) * 9900)
                .map(|j| format!("{j}\n"))
                .collect::<String>();
            text.push_str("Jo has a red ball .");
            text
        })
        .collect();
    let repeated = "Jo\n".repeat(6400) + "Jo has a blue kite .";
    let isolated = eval(&mut m, std::slice::from_ref(&repeated));
    panel.push(repeated);
    let mut forward = eval(&mut m, &panel);
    assert_eq!(forward["positions"][6], isolated["positions"][0]);
    panel.reverse();
    let reverse = eval(&mut m, &panel);
    forward["positions"].as_array_mut().unwrap().reverse();
    assert_eq!(forward, reverse);
    // More distinct forms across the panel than fit in a single identity space.
    panel.push((60000..68000).map(|j| format!("{j}\n")).collect::<String>() + "Jo has a");
    assert_eq!(
        eval(&mut m, &panel)["positions"][7]
            .as_array()
            .unwrap()
            .len(),
        2
    );
}

#[test]
fn local_matches_are_not_necessarily_votes() {
    let mut m = model(&location("admission"));
    let prompt = "Jo has a blue kite . Jo has a";
    let (mass, ev) = m.engine.prompt(prompt, 0, 4096, false);
    assert_eq!(ev["policy"]["allocation"]["local"], false);
    let items = ev["items"].as_array().unwrap();
    let local: Vec<_> = items.iter().filter(|x| x["scope"] == "prompt").collect();
    assert!(local.iter().any(|x| x["definition"] == 101));
    assert!(local.iter().any(|x| x["definition"] == 102));
    for x in items {
        assert_eq!(
            x["admitted"],
            x["scope"] == "historical" || x["definition"] != 101
        );
    }
    let excluded = items.iter().filter(|x| x["admitted"] == false).count();
    assert_eq!(ev["matched"], items.len());
    assert_eq!(ev["excluded"], excluded);
    assert_eq!(ev["admitted"], items.len() - excluded);
    for s in ev["stages"].as_array().unwrap() {
        let group: Vec<_> = items
            .iter()
            .filter(|x| x["definition"] == s["definition"])
            .collect();
        assert_eq!(s["matched"], group.len());
        assert_eq!(
            s["admitted"],
            group.iter().filter(|x| x["admitted"] == true).count()
        );
        assert_eq!(
            s["excluded"],
            group.iter().filter(|x| x["admitted"] == false).count()
        );
    }
    let offset = items.iter().position(|x| x["admitted"] == false).unwrap();
    for linear in [false, true] {
        let (row, page) = m.engine.prompt(prompt, offset, 1, linear);
        assert_eq!(row, mass);
        assert_eq!(page["items"][0], items[offset]);
        assert_eq!(page["excluded"], ev["excluded"]);
        assert_eq!(page["stages"], ev["stages"]);
    }
    // The very same local match is still excluded when only the direct rule runs.
    m.set_authority(false, &limits(), &|| false).unwrap();
    let (off, trace) = m.engine.prompt(prompt, 0, 4096, false);
    assert_eq!(off, m.engine.prompt("Jo has a", 0, 0, false).0);
    assert_ne!(off, mass);
    assert_eq!(trace["excluded"], excluded);
}
#[test]
fn independent_occurrences_rebind_by_block_not_by_value() {
    let path = location("rebind");
    let mut a = model(&path);
    let first = a.locate(0, 0, 4).unwrap();
    let later = a.locate(0, 0, 7).unwrap();
    assert_ne!(first, later);
    assert_eq!(a.read_occurrence(&first).unwrap(), "ball");
    assert_eq!(a.read_occurrence(&later).unwrap(), "ball");
    assert!(a.locate(0, usize::MAX, 1).is_err());
    let parent = a.pin();
    a.append(&docs()[..20], &limits(), &|| false, &|_| {})
        .unwrap();
    assert!(a.read_occurrence(&first).is_err());
    let x = a.rebind(&first).unwrap();
    let y = a.rebind(&later).unwrap();
    assert_ne!(x, y);
    assert_eq!(
        a.read_occurrence(&x).unwrap(),
        a.read_occurrence(&y).unwrap()
    );
    let child = a.locate(100, 0, 4).unwrap();
    let old = Model::open(&path, Some(&parent), &limits()).unwrap();
    assert!(old.rebind(&child).is_err());
    let mut tampered = json!(first);
    tampered["digest"] = json!("wrong");
    assert!(a
        .rebind(&serde_json::from_value(tampered).unwrap())
        .is_err());
}

fn joint_fixture(name: &str) -> (PathBuf, Vec<String>, Model) {
    let path = location(name);
    let docs = (0..100)
        .map(|i| {
            let (a, b) = (i % 2, (i / 2) % 2);
            format!("u{a} v{b} q t{a}{b} .")
        })
        .collect::<Vec<_>>();
    let model = Model::train(&path, &docs, &limits(), &|| false, &|_| {}).unwrap();
    (path, docs, model)
}

#[test]
fn graph_permissions_predict_execution_and_preserve_qualification() {
    let (path, _, mut m) = joint_fixture("permissions");
    let l = limits();
    let prompt = |m: &mut Model| m.predict(&request("u0 v0 q"), &l, &|| false).unwrap();
    let before = prompt(&mut m);
    let parent = m.pin();
    let g = Model::inspect_at(&path, &parent).unwrap();
    let nodes = &g["nodes"];
    let order = nodes["4"]["reads"].as_array().unwrap();
    assert_eq!(order.len(), 3);
    let roles = |i: usize| &nodes[order[i].to_string()]["reads"];
    assert_eq!(roles(2)[5], order[1]);
    let field = |i, j: usize| roles(i)[j].as_u64().unwrap();
    let mut stale = Model::open(&path, Some(&parent), &l).unwrap();
    assert_eq!(before.evidence["stages"].as_array().unwrap().len(), 3);
    assert!(m
        .revise(field(1, 3), Decision::Flag(false), &l, &|| true)
        .is_err());
    assert!(m
        .revise(field(1, 4), Decision::Scalar(f64::NAN), &l, &|| false)
        .is_err());
    assert!(m
        .revise(field(1, 0), Decision::Flag(false), &l, &|| false)
        .is_err());
    assert_eq!(m.pin(), parent);
    for i in [2, 1] {
        for j in [3, 2, 1] {
            let id = field(i, j);
            m.revise(id, Decision::Flag(false), &l, &|| false).unwrap();
            let off = prompt(&mut m);
            assert_ne!(off.mass, before.mass);
            assert_eq!(
                off.evidence["stages"],
                json!(&before.evidence["stages"].as_array().unwrap()[..i])
            );
            if j != 1 {
                assert_eq!(off.evidence["policy"], before.evidence["policy"]);
            }
            assert!(stale
                .revise(id, Decision::Flag(false), &l, &|| false)
                .is_err());
            m.revise(id, Decision::Flag(true), &l, &|| false).unwrap();
            let on = prompt(&mut m);
            assert_eq!(before.mass, on.mass);
            assert_eq!(before.evidence, on.evidence);
            assert_eq!(before.steps, on.steps);
            assert_eq!(
                Model::inspect_at(&path, &m.pin()).unwrap()["state"],
                g["state"]
            );
        }
    }
    let weight = field(2, 4);
    let old = nodes[weight.to_string()]["value"].as_f64().unwrap();
    let new = if old == 0.5 { 0.25 } else { 0.5 };
    m.revise(weight, Decision::Scalar(new), &l, &|| false)
        .unwrap();
    assert_ne!(before.mass, prompt(&mut m).mass);
    m.revise(weight, Decision::Scalar(old), &l, &|| false)
        .unwrap();
    assert_eq!(before.mass, prompt(&mut m).mass);
    assert_eq!(before.mass, prompt(&mut stale).mass);
}

#[test]
fn standing_follows_the_same_definition_through_a_shorter_plan() {
    let (path, docs, mut m) = joint_fixture("dormant");
    let l = limits();
    let view = |m: &Model| Model::inspect_at(&path, &m.pin()).unwrap()["nodes"].clone();
    let before = view(&m);
    let order = &before["4"]["reads"];
    let last = &before[order[2].to_string()]["reads"];
    let standing = last[3].as_u64().unwrap();
    let root = m.pin();
    m.revise(standing, Decision::Flag(false), &l, &|| false)
        .unwrap();
    m.append(&vec!["single".to_string(); 20], &l, &|| false, &|_| {})
        .unwrap();
    let short = view(&m);
    assert_eq!(short["4"]["reads"].as_array().unwrap().len(), 2);
    assert!(short.get(order[2].to_string()).is_none());
    assert_eq!(short["9"]["reads"], json!([standing]));
    let short_pin = m.pin();
    m.append(&docs[80..], &l, &|| false, &|_| {}).unwrap();
    let again = view(&m);
    assert_eq!(&again["4"]["reads"], order);
    assert_eq!(again[standing.to_string()]["value"], json!([0]));
    assert!(again.get("9").is_none());
    let stages = |m: &mut Model| {
        m.predict(&request("u0 v0 q"), &l, &|| false)
            .unwrap()
            .evidence["stages"]
            .as_array()
            .unwrap()
            .len()
    };
    assert_eq!(stages(&mut m), 2);
    m.revise(standing, Decision::Flag(true), &l, &|| false)
        .unwrap();
    assert_eq!(stages(&mut m), 3);
    assert_eq!(view(&Model::open(&path, Some(&root), &l).unwrap()), before);
    assert_eq!(
        view(&Model::open(&path, Some(&short_pin), &l).unwrap()),
        short
    );
}

#[test]
fn direct_allocation_is_addressable_and_reversible() {
    let (path, _, mut m) = joint_fixture("allocation");
    let l = limits();
    let graph = Model::inspect_at(&path, &m.pin()).unwrap();
    let nodes = &graph["nodes"];
    let reads = |id: &Value| &nodes[id.to_string()]["reads"];
    let first = &nodes["4"]["reads"][0];
    let branches = reads(&reads(first)[4]);
    let gate = branches[0].as_u64().unwrap();
    let accepted = nodes[gate.to_string()]["value"][0] == 1;
    let background = reads(&branches[1])[0].as_u64().unwrap();
    let prior = nodes[background.to_string()]["value"].as_f64().unwrap();
    let replacement = if prior == 0.0 { 1. } else { 0. };
    let set = |m: &mut Model, id, decision| {
        m.revise(id, decision, &l, &|| false).unwrap();
    };
    if !accepted {
        set(&mut m, gate, Decision::Flag(true));
    }
    let measure = |m: &mut Model| m.engine.prompt("q u0 missing", 0, 256, false).0;
    let original = measure(&mut m);
    set(&mut m, background, Decision::Scalar(replacement));
    assert_ne!(measure(&mut m), original);
    set(&mut m, gate, Decision::Flag(false));
    let fallback = measure(&mut m);
    set(&mut m, background, Decision::Scalar(prior));
    assert_eq!(measure(&mut m), fallback);
    set(&mut m, gate, Decision::Flag(true));
    assert_eq!(measure(&mut m), original);
    if !accepted {
        set(&mut m, gate, Decision::Flag(false));
    }
    assert_eq!(
        graph["state"],
        Model::inspect_at(&path, &m.pin()).unwrap()["state"]
    );
}
