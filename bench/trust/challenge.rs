//! Standalone evaluation of fresh data using the original benchmark fit.
#[allow(dead_code)]
mod native {
    include!("../identity/main.rs");
    include!("observe.rs");
    include!("evidence.rs");
    include!("learn.rs");
    include!("transfer.rs");
    // Document and node order are rebuilt and verified by the normal observe pass.
    // Re-read the archived graph's token IDs after the first sixteen prefix words.
    fn sharp(b: &Path, name: &str) -> R<Vec<f64>> {
        let doc = fs::read_to_string(b.join(format!("data/{name}.txt"))).unwrap();
        let text = fs::read_to_string(b.join(format!("graph/{name}.full"))).unwrap();
        let mut rows = text.lines();
        let mut out = vec![];
        for (j, line) in doc.lines().enumerate() {
            let mut ids = BTreeMap::new();
            let mut history = vec![];
            for (t, word) in line.split_whitespace().enumerate() {
                let y = *ids.get(word).unwrap_or(&(ids.len() as u32));
                if t >= 16 {
                    let (doc, pos, token, ..): Segment =
                        serde_json::from_str(rows.next().unwrap()).unwrap();
                    assert_eq!((j, t, y as usize), (doc, pos, token));
                    let d = ExactMemory::build(
                        &history,
                        ids.len(),
                        ExactConfig {
                            order: 2,
                            discount: 0.01,
                            floor: 0.1,
                        },
                    )?
                    .dist(&history)?;
                    out.push(d.get(token).copied().unwrap_or(0.));
                }
                ids.insert(word, y);
                history.push(y);
            }
        }
        Ok(out)
    }
    fn project(events: &[Event], extra: &[f64], keys: &[usize]) -> Vec<Event> {
        assert_eq!(events.len(), extra.len());
        events
            .iter()
            .zip(extra)
            .map(|(e, &other)| {
                let mut p = e.p;
                for (k, &i) in keys.iter().enumerate() {
                    p[k + 7] = if i == 8 { other } else { e.p[i + 7] };
                }
                Event {
                    p,
                    group: e.group,
                    new: e.new,
                    unseen: e.unseen,
                    weak: e.weak,
                    tag: e.tag,
                }
            })
            .collect()
    }
    pub(super) fn run_second() -> R<()> {
        let a: Vec<_> = std::env::args().collect();
        let b = Path::new(&a[1]);
        let corpus = fs::read_to_string(b.join("data/pool.txt")).unwrap();
        let cal = sharp(b, "cal")?;
        let test = sharp(b, "test")?;
        let contrasts: [(&str, &[usize]); 9] = [
            ("memory", &[]),
            ("full", &[0, 1, 2, 3, 4, 5, 6, 7]),
            ("a0", &[0]),
            ("others", &[1, 2, 3, 4, 5, 6, 7]),
            ("aligned", &[0, 3, 5, 7]),
            ("unaligned", &[1, 2, 4, 6]),
            ("sharp", &[8]),
            ("sharp_aligned", &[8, 0, 3, 5, 7]),
            ("sharp_seven", &[8, 0, 1, 2, 3, 4, 5, 7]),
        ];
        for size in [64, 16384] {
            let bank = Bank::new(&corpus, size, 1061)?;
            let train = bank.collect(b, "cal", "full")?;
            let held = bank.collect(b, "test", "full")?;
            for (label, keys) in contrasts {
                let gate = estimate(&project(&train, &cal, keys), 7 + keys.len(), false);
                let scores = project(&held, &test, keys)
                    .iter()
                    .map(|e| {
                        check(e, &gate);
                        -prob(e, &gate, 255, false).0.log2()
                    })
                    .collect::<Vec<_>>();
                let story: Vec<_> = scores
                    .as_chunks::<48>()
                    .0
                    .iter()
                    .map(|x| x.iter().sum::<f64>() / 48.)
                    .collect();
                assert_eq!(story.len(), 256);
                println!(
                    "{}",
                    json!({"n":size,"name":label,"bits":story.iter().sum::<f64>()/256.,"story":story,"gate":gate.alpha,"novelty":gate.novelty})
                );
            }
        }
        Ok(())
    }
}
fn main() -> Result<(), String> {
    native::run_second()
}
