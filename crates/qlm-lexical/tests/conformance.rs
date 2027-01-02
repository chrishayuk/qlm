//! The lexical-native-v9 reference for the original token004 prompts. The
//! original oracle output at a498dc74 stays beside it, with the difference report.
use qlm_lexical::{Model, Result, Source};
use serde::Deserialize;
#[derive(Deserialize)]
struct Inputs {
    docs: Vec<String>,
    prompts: Vec<String>,
}
#[test]
fn all_reference_rows_forms_and_routes() -> Result<()> {
    let inputs: Inputs =
        serde_json::from_str(include_str!("../fixtures/original-prompts.json")).unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("model.db");
    let pin = Model::build(&path, &inputs.docs)?;
    let rows = include_bytes!("../fixtures/v9-rows.bin");
    let forms = include_bytes!("../fixtures/v9-proposals.bin");
    assert_eq!(rows.len(), 91 * 257 * 8);
    for reverse in [false, true] {
        // Warm the cache in a second order. The answer bytes must remain identical.
        let m = Model::open(&path, &pin)?;
        if reverse {
            for s in inputs.prompts.iter().rev() {
                m.proposals(s)?;
            }
        }
        let (chunks, tail) = rows.as_chunks::<8>();
        assert!(tail.is_empty());
        let mut expected = chunks.iter().copied();
        let mut actual = Vec::new();
        let mut count = 0;
        for s in &inputs.prompts {
            for i in 0..=s.len() {
                for (b, v) in m.predict(&s.as_bytes()[..i])?.into_iter().enumerate() {
                    assert_eq!(
                        v.to_le_bytes(),
                        expected.next().unwrap(),
                        "prompt {s:?}, offset {i}, event {b}"
                    );
                }
            }
            for proposal in m.proposals(s)? {
                let mut mask = 0u16;
                for source in proposal.sources {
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
                actual.extend((proposal.form.len() as u32).to_le_bytes());
                actual.extend(proposal.form.as_bytes());
                actual.extend(proposal.probability.to_le_bytes());
                actual.extend(mask.to_le_bytes());
                count += 1;
            }
            actual.extend(0u32.to_le_bytes());
        }
        assert!(expected.next().is_none());
        assert_eq!(count, 36);
        assert_eq!(actual.as_slice(), forms);
    }
    Ok(())
}
