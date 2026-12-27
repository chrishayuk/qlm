//! Retrospective stronger statistical control on the archived v0.5 held books.
//! Only the previously frozen v0.5 gate fit is used. No choices leave this executable.
#![allow(
    clippy::duplicate_mod,
    reason = "Private v0.5 fit internals require inclusion in this scope. The old CLI and its nested fit are uncalled and eliminated."
)]
#[allow(dead_code)]
mod native {
    include!("../identity/main.rs");
    mod sensitivity {
        include!("../identity/fit.rs");
        fn data(b: &Path, name: &str) -> (Vec<Event>, Vec<f64>) {
            let rows = read(b, name, "full");
            let text = fs::read_to_string(b.join(format!("{name}.words"))).unwrap();
            let mut ids = BTreeMap::new();
            let mut seq = vec![];
            let mut extra = vec![];
            for (t, w) in text.lines().enumerate() {
                let next = ids.len();
                let y = *ids.get(w).unwrap_or(&(next as u32));
                if t >= START {
                    let h = &seq[(t / STEP - 1) * STEP..];
                    let value = |discount| {
                        ExactMemory::build(
                            h,
                            next,
                            ExactConfig {
                                order: 2,
                                discount,
                                floor: 0.1,
                            },
                        )
                        .unwrap()
                        .dist(h)
                        .unwrap()
                        .get(y as usize)
                        .copied()
                        .unwrap_or(0.)
                    };
                    assert!((value(0.75) - rows[t - START].p[8]).abs() < 1e-12);
                    extra.push(value(0.01));
                }
                ids.insert(w, y);
                seq.push(y);
            }
            (rows, extra)
        }
        pub(super) fn run(b: &Path) {
            let mut src = vec![];
            let mut sharp = vec![];
            for f in SOURCE {
                let (rows, x) = data(b, f);
                src.extend(rows);
                sharp.extend(x);
            }
            let base = fit(&src, &ALL[..10], true, None);
            let full = fit(&src, ALL, true, None);
            let one = fit(&src, &ALL[..11], true, None);
            for (e, p) in src.iter_mut().zip(&sharp) {
                e.p[16] = *p;
            }
            let sharp = fit(&src, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 16], true, None);
            let with = fit(&src, ALL, true, None);
            let aligned = fit(
                &src,
                &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 13, 15, 16, 17],
                true,
                None,
            );
            let old = fs::read_to_string(b.join("results.jsonl")).unwrap();
            let docs = SOURCE.map(|f| fs::read_to_string(b.join(format!("{f}.words"))).unwrap());
            for (name, record) in TARGET.into_iter().zip(old.lines().skip(1)) {
                let summary: Value = serde_json::from_str(record).unwrap();
                let text = fs::read_to_string(b.join(format!("{name}.words"))).unwrap();
                let words: Vec<_> = text.lines().collect();
                let sp = Spell::fit(
                    &docs
                        .iter()
                        .flat_map(|t| t.lines())
                        .chain(words[..START].iter().copied())
                        .collect::<Vec<_>>(),
                )
                .unwrap();
                let (rows, extra) = data(b, name);
                for pooled in [false, true] {
                    let mut loss = [0.; 9];
                    let mut blocks = [[0.; 9]; 16];
                    for i in 1024..3072 {
                        let e = &rows[i];
                        let mut p = e.p;
                        let g = e.group;
                        if pooled {
                            p[0] = sp.prob(words[i + START])
                        }
                        let mut change = p;
                        change[16] = extra[i];
                        let mut off = p;
                        off[10..].fill(p[3]);
                        let mut oracle = p;
                        for x in &mut oracle[10..] {
                            *x = x.max(p[3]);
                        }
                        let q = terminal(&p, &full[g]);
                        let disabled = terminal(&off, &full[g]);
                        let probs = [
                            terminal(&p, &base[g]),
                            q,
                            terminal(&p, &one[g]),
                            terminal(&change, &sharp[g]),
                            terminal(&change, &with[g]),
                            terminal(&change, &aligned[g]),
                            disabled,
                            q.max(disabled),
                            terminal(&oracle, &full[g]),
                        ];
                        for j in 0..9 {
                            let l = -probs[j].log2();
                            loss[j] += l;
                            blocks[i / 128 - 8][j] += l;
                        }
                    }
                    let bits = loss.map(|x| x / 2048.);
                    assert_eq!(name, summary["book"]);
                    for (i, key) in if pooled {
                        ["pooled_memory", "pooled"]
                    } else {
                        ["memory", "context"]
                    }
                    .iter()
                    .enumerate()
                    {
                        assert!(
                            (bits[i] - summary["results"][key]["bits"].as_f64().unwrap()).abs()
                                < 1e-10
                        );
                    }
                    println!(
                        "{}",
                        json!({"name":name,"pooled":pooled,"bits":bits,"blocks":blocks})
                    );
                }
            }
        }
    }
    pub(super) fn diagnostic() {
        sensitivity::run(std::path::Path::new(&std::env::args().nth(1).unwrap()));
    }
}
fn main() {
    native::diagnostic()
}
