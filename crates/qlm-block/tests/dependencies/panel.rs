//! One input at a time. Keep the two observations separate so that a
//! changed witness cannot masquerade as a changed downstream distribution.
#![allow(dead_code)]
pub type Rows = (Vec<u64>, Vec<u64>);
pub fn bits(x: &[f64]) -> Vec<u64> {
    x.iter().map(|v| v.to_bits()).collect()
}
pub fn probe<T: Clone, V>(
    ids: &str,
    name: &str,
    base: &T,
    values: [V; 3],
    set: impl Fn(&mut T, V),
    run: impl Fn(&T) -> Result<Rows, String>,
) -> [String; 3] {
    let original = run(base).unwrap_or_else(|e| panic!("{ids}/{name} baseline: {e}"));
    assert!(
        !original.1.is_empty(),
        "{ids}/{name}: no downstream observation"
    );
    // Frame each vector independently. Empty, missing and zero differ.
    use sha2::{Digest, Sha256};
    let mut digest = Sha256::new();
    let record = |digest: &mut Sha256, rows: &Rows| {
        digest.update([1]);
        for v in [&rows.0, &rows.1] {
            digest.update((v.len() as u64).to_le_bytes());
            for x in v {
                digest.update(x.to_le_bytes());
            }
        }
    };
    record(&mut digest, &original);
    let effects = values.map(|v| {
        let mut trial = base.clone();
        set(&mut trial, v);
        let changed = run(&trial);
        assert_eq!(changed, run(&trial), "{ids}/{name}: cold replay");
        assert_eq!(Ok(&original), run(base).as_ref(), "{ids}/{name}: restore");
        match &changed {
            Ok(rows) => record(&mut digest, rows),
            Err(reason) => {
                digest.update([0]);
                digest.update((reason.len() as u64).to_le_bytes());
                digest.update(reason.as_bytes());
            }
        }
        match changed {
            Err(e) => {
                assert!(!e.is_empty());
                format!("refused({})", e.replace(['\n', '\t'], " "))
            }
            Ok((a, b)) => match (a != original.0, b != original.1) {
                (true, true) => "both".into(),
                (true, false) => "intermediate".into(),
                (false, true) => "downstream".into(),
                (false, false) => "same".into(),
            },
        }
    });
    eprintln!(
        "DEPENDENCY\t{ids}\t{name}\t{}\t{:x}",
        effects.join("\t"),
        digest.finalize()
    );
    effects
}

/// Knock out the entire field, move one cell and replace the field with a
/// different same-shape series. A zero denominator should be refused.
pub fn series(v: &[f64]) -> [Vec<f64>; 3] {
    assert!(!v.is_empty());
    let mut changed = v.to_vec();
    changed[0] += 0.03125;
    [
        vec![0.; v.len()],
        changed,
        (0..v.len()).map(|i| 0.125 + (i % 5) as f64 / 32.).collect(),
    ]
}
