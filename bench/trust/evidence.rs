// Derived likelihoods are terminal statistics. Graph windows and source corpus are replayable.
use serde_json::Value;
use std::{collections::BTreeSet, path::PathBuf};
const DIM: usize = 15;
type W = [f64; DIM];
pub(super) struct Event {
    p: W, // spelling, global 1/2/4, prefix 1/2/4, occurrences with global order-4 residual
    tag: [usize; 8],
    group: usize,
    new: bool,
    unseen: f64,
    weak: [f64; 2],
}
type Segment = (
    usize,
    usize,
    usize,
    [f64; 3],
    [f64; 8],
    [f64; 8],
    [usize; 8],
    bool,
    serde_json::Value,
);
struct Bank<'a> {
    ids: BTreeMap<&'a str, u32>,
    mem: Vec<ExactMemory>,
    spell: [Spell; 2],
    outside: [f64; 2],
    n: usize,
}
fn shuffled(len: usize, mut seed: u64) -> Vec<usize> {
    let mut order: Vec<_> = (0..len).collect();
    if seed != 0 {
        for i in (1..len).rev() {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            order.swap(i, (seed as usize) % (i + 1));
        }
    }
    order
}
impl<'a> Bank<'a> {
    fn new(text: &'a str, size: usize, seed: u64) -> R<Self> {
        let docs: Vec<_> = text.lines().collect();
        assert!(size <= docs.len() && size > 0 && docs.len() <= 16384);
        let mut order = shuffled(docs.len(), seed);
        order.truncate(size);
        order.sort_unstable();
        let mut ids = BTreeMap::new();
        let mut freq = BTreeMap::new();
        let mut n = 0;
        let streams: Vec<Vec<u32>> = order
            .iter()
            .map(|&i| {
                docs[i]
                    .split_whitespace()
                    .map(|w| {
                        let next = ids.len() as u32;
                        n += 1;
                        *freq.entry(w).or_insert(0.) += 1.;
                        *ids.entry(w).or_insert(next)
                    })
                    .collect()
            })
            .collect();
        let views = streams.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let mut mem = vec![];
        for order in [1, 2, 4] {
            mem.push(
                ExactMemory::build_documents(
                    &views,
                    ids.len(),
                    ExactConfig {
                        order,
                        discount: 0.75,
                        floor: 0.1,
                    },
                )
                .map_err(|e| format!("{e:?}"))?,
            );
        }
        let forms = freq
            .iter()
            .map(|(&w, &f)| (bytes(w), f))
            .collect::<Vec<_>>();
        let make = |order| -> R<Spell> {
            let v = SpellVocab::new(1, 0, (0..=255).map(char::from).collect(), 0)?;
            let ng = CharNgram::count(&forms, order, v.n_sym())?;
            Ok(Spell(v, ng))
        };
        let spell = [make(4)?, make(1)?];
        let outside =
            std::array::from_fn(|i| 1. - freq.keys().map(|w| spell[i].prob(w)).sum::<f64>());
        assert!(outside.iter().all(|&z| z > 0. && z < 1.));
        Ok(Self {
            ids,
            mem,
            spell,
            outside,
            n,
        })
    }
    fn collect(&self, b: &Path, split: &str, mode: &str) -> R<Vec<Event>> {
        let file = fs::read_to_string(b.join(format!("data/{split}.txt"))).unwrap();
        let cache = fs::read_to_string(b.join(format!("graph/{split}.{mode}"))).unwrap();
        let mut graph = cache.lines();
        let mut events = vec![];
        let mut probs = BTreeMap::new();
        for (doc, line) in file.lines().enumerate() {
            let mut seen = BTreeSet::new();
            let mut outside = self.outside;
            let mut h = vec![];
            for (t, w) in line.split_whitespace().enumerate() {
                let id = self.ids.get(w).copied();
                let novel = id.is_none() && !seen.contains(w);
                let mass = *probs
                    .entry(w)
                    .or_insert_with(|| [self.spell[0].prob(w), self.spell[1].prob(w)]);
                if t >= 16 {
                    let (j, u, _, short, local, rest, tag, rep, _): Segment =
                        serde_json::from_str(graph.next().unwrap()).unwrap();
                    assert_eq!((doc, t), (j, u));
                    let mut p = [0.; DIM];
                    p[0] = mass[0];
                    let ev = self.mem[2].evidence(&h);
                    let depth = ev.iter().map(|e| e.length).max().unwrap_or_default();
                    let group = 2 * depth + usize::from(rep);
                    if let Some(y) = id {
                        for k in 0..3 {
                            p[1 + k] = self.mem[k].dist(&h)?[y as usize];
                        }
                    }
                    p[4..7].copy_from_slice(&short);
                    for i in 0..8 {
                        p[7 + i] = local[i] + p[3] * rest[i];
                    }
                    assert_eq!(novel, p[1..].iter().all(|&x| x == 0.));
                    assert!(group < 8 && outside.iter().all(|&z| z > 0. && z < 1.));
                    events.push(Event {
                        p,
                        group,
                        new: novel,
                        unseen: outside[0],
                        weak: [mass[1], outside[1]],
                        tag,
                    });
                }
                if novel {
                    for i in 0..2 {
                        outside[i] -= mass[i]
                    }
                }
                seen.insert(w);
                if let Some(y) = id {
                    h.push(y)
                } else {
                    h.clear()
                }
            }
        }
        assert!(graph.next().is_none());
        Ok(events)
    }
}
pub(super) fn qualify(args: &[String]) -> R<()> {
    let b = PathBuf::from(&args[2]);
    let size = args[3].parse::<usize>().unwrap();
    let seed = args[4].parse::<u64>().unwrap();
    let test = &args[5];
    let dest = &args[6];
    assert!(matches!(test.as_str(), "test" | "smoke") && matches!(seed, 1061 | 2039 | 4093));
    let mut out = BufWriter::new(fs::File::create_new(dest).unwrap());
    let start = Instant::now();
    let doc = fs::read_to_string(b.join("data/pool.txt")).unwrap();
    let bank = Bank::new(&doc, size, seed)?;
    let prep = start.elapsed().as_millis();
    let train = bank.collect(&b, "cal", "full")?;
    let screen = bank.collect(&b, "screen", "full")?;
    let learn = start.elapsed().as_millis();
    let fitted = learn_models(&train, &screen, size == 16384);
    let fit_ms = start.elapsed().as_millis() - learn;
    let mut records = json!({"size":size,"seed":seed,"words":bank.n,"types":bank.ids.len(),"reserved":bank.outside,"tables_bytes":bank.mem.iter().map(ExactMemory::nbytes).sum::<usize>()+bank.spell.iter().map(|s|s.1.nbytes()).sum::<usize>(),"fit":fitted.receipt()});
    let eval = bank.collect(&b, test, "full")?;
    records["calibration"] = metrics(&train, &fitted);
    records["scores"] = metrics(&eval, &fitted);
    if size == 16384 && test == "test" {
        let cut = bank.collect(&b, test, "cut")?;
        for (r, d) in eval.iter().zip(&cut) {
            assert_eq!(r.p[..7], d.p[..7]);
            assert!(d.p[7..].iter().all(|&v| (v - d.p[3]).abs() < 1e-95));
        }
        records["actual_cut"] = metrics(&cut, &fitted);
        records["transfer"] = transfer(&b, &fitted)?;
    }
    writeln!(out, "{records}").unwrap();
    for e in &eval {
        writeln!(
            out,
            "{}",
            json!([
                e.group,
                e.new,
                e.unseen,
                e.p,
                e.tag,
                e.weak,
                losses(e, &fitted)
            ])
        )
        .unwrap();
    }
    out.flush().unwrap();
    println!(
        "{}",
        json!({"size":size,"seed":seed,"prep_ms":prep,"collect_ms":learn-prep,"fit_ms":fit_ms,"total_ms":start.elapsed().as_millis()})
    );
    Ok(())
}
