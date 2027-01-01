type Fallible<T> = Result<T, Box<dyn std::error::Error>>;
#[path = "../examples/scale/panel.rs"]
mod panel;

#[test]
fn external_panel_must_be_pinned_and_separate() -> Fallible<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("panel.json");
    let (mut p, expected) = panel::load(100, &[])?;
    let bytes = serde_json::to_vec(&p)?;
    std::fs::write(&path, &bytes)?;
    let file = path.to_str().unwrap().to_owned();
    let (_, actual) = panel::load(100, &[file.clone(), expected.clone()])?;
    assert_eq!(actual, expected);
    assert!(panel::load(1000, &[file.clone(), expected.clone()]).is_err());
    assert!(panel::load(100, &[file.clone(), "0".repeat(64)]).is_err());
    p.held[0] = p.train[3].clone();
    let changed = serde_json::to_vec(&p)?;
    std::fs::write(path, &changed)?;
    assert!(panel::load(100, &[file.clone(), expected]).is_err());
    assert!(panel::load(100, &[file, panel::hash(&changed)]).is_err());
    Ok(())
}

#[test]
fn pinned_smoke_profile_reproduces_before_timing() -> Fallible<()> {
    use qlm_lexical::Model;
    // v5 states each span differently and keeps every v4 prediction and count.
    let report: serde_json::Value =
        serde_json::from_str(include_str!("../evidence/v4/ladder.json"))?;
    let row = &report["profiles"][0];
    let current: serde_json::Value =
        serde_json::from_str(include_str!("../evidence/v5/ladder.json"))?;
    let (panel, sha) = panel::load(100, &[])?;
    assert_eq!(sha, row["fit"]["sha256"]);
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("model.db");
    let pin = Model::build(&path, &panel.train)?;
    assert_eq!(pin, current["profiles"][0]["fit"]["pin"]);
    let m = Model::open(&path, &pin)?;
    let (keys, qualified) = m.inventory();
    assert_eq!(keys, row["open"]["candidates"]);
    assert_eq!(qualified, row["open"]["qualified"]);
    for (i, text) in panel.held.iter().enumerate() {
        let (prompt, target) = text.rsplit_once(' ').unwrap();
        let options = m.proposals(prompt)?;
        let coverage = options.iter().any(|p| p.form == target);
        let quality = &row["evaluate"]["quality"];
        assert_eq!(quality["coverage_and_hit"][i][0], coverage);
        assert_eq!(
            quality["story_bits"][i].as_f64().unwrap().to_bits(),
            m.score(text)?.bits.to_bits()
        );
    }
    Ok(())
}
