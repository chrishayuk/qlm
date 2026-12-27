use qlm_block::{
    occurrence::{Policy, Read, Rule},
    TextLayer,
};
use qlm_block::{
    sections::{CompositionStage, Sections},
    ComposedSession, Composition, Model,
};
use std::sync::Arc;
type R<T> = Result<T, String>;
fn reader(width: usize, address: usize) -> Read {
    Read {
        version: 1,
        text: TextLayer::DOCUMENT_1.into(),
        weights: [0.25, 0.5, 0.75, 0.875],
        policy: Policy {
            rules: vec![Rule {
                address,
                weight: 3,
                when: None,
            }],
            veto: None,
        },
        max_tokens: 64,
        max_paths: 4096,
        width,
    }
}
fn writer(width: usize) -> Read {
    let mut w = reader(width, 0);
    w.policy.rules = (0..8)
        .map(|d| Rule {
            address: d * 8,
            weight: 0,
            when: None,
        })
        .collect();
    w
}
struct Shell {
    m: Arc<Model>,
    c: Composition,
}
impl Shell {
    fn new(path: &str, links: bool) -> R<Self> {
        let ck = qlm_format::Checkpoint::open(path).map_err(|e| e.to_string())?;
        let width = ck.vocab.len() + 1;
        let m = Arc::new(Model::from_checkpoint_base_only(&ck).map_err(|e| e.to_string())?);
        let mut w = writer(width);
        if !links {
            w.policy.rules.clear();
        }
        let c = Composition::from_sections(
            Sections {
                composition: vec![CompositionStage::Occurrences],
                occurrences: Some(w.into()),
                ..Default::default()
            },
            &ck.vocab,
        )?;
        Ok(Self { m, c })
    }
    fn start(&self) -> R<ComposedSession<Arc<Model>>> {
        self.c
            .session(self.m.clone(), qlm_block::Policy::Threshold, 64)
    }
}
use qlm_block::{spell::kernel::ngram_at, CharNgram, ExactConfig, ExactMemory, SpellVocab};
use serde_json::json;
use std::{
    collections::BTreeMap,
    fs,
    io::{BufWriter, Write},
    time::Instant,
};
const ADDRESS: [usize; 8] = [0, 1, 8, 9, 16, 18, 24, 27];
const STEP: usize = 32;
const START: usize = 1024;
struct Spell(SpellVocab, CharNgram);
fn bytes(w: &str) -> Vec<u16> {
    w.bytes().map(u16::from).collect()
}
impl Spell {
    fn fit(words: &[&str]) -> R<Self> {
        let v = SpellVocab::new(1, 0, (0..=255).map(char::from).collect(), 0)?;
        let ng = CharNgram::count(
            &words.iter().map(|w| (bytes(w), 1.)).collect::<Vec<_>>(),
            4,
            v.n_sym(),
        )?;
        Ok(Self(v, ng))
    }
    fn prob(&self, w: &str) -> f64 {
        let seq = bytes(w);
        let mut p = 1.;
        for i in 0..=seq.len() {
            let row = ngram_at(&self.0, &self.1, &seq[..i]);
            let y = seq.get(i).map_or(self.0.eow_sym(), |x| *x as usize);
            p *= row[y];
        }
        assert!(p > 0. && p < 1.);
        p
    }
}
fn history(g: &qlm_wgraph::Graph, ids: &[u32]) -> R<Vec<u32>> {
    Ok(g.token_sequence()
        .map_err(|e| format!("{e:?}"))?
        .into_iter()
        .map(|n| ids[g.token(n).unwrap() as usize])
        .collect())
}
fn slot(ids: &mut Vec<u32>, id: u32, reverse: bool) -> u32 {
    if let Some(i) = ids.iter().position(|&x| x == id) {
        return i as u32;
    }
    let i = if reverse {
        63 - ids.iter().filter(|&&x| x != u32::MAX).count()
    } else {
        ids.len()
    };
    if reverse {
        ids[i] = id
    } else {
        ids.push(id)
    }
    i as u32
}
fn windows(seq: &[u32], v: usize) -> R<Vec<ExactMemory>> {
    [
        (1, usize::MAX),
        (2, usize::MAX),
        (4, usize::MAX),
        (4, 128),
        (4, 512),
        (4, 2048),
    ]
    .into_iter()
    .map(|(order, len)| {
        ExactMemory::build(
            &seq[seq.len().saturating_sub(len)..],
            v,
            ExactConfig {
                order,
                discount: 0.75,
                floor: 0.1,
            },
        )
    })
    .collect()
}
mod fit;
fn run() -> R<()> {
    let a: Vec<_> = std::env::args().collect();
    if a.len() == 3 && matches!(a[1].as_str(), "dev" | "eval") {
        fit::evaluate(a[2].as_ref(), a[1] == "dev");
        return Ok(());
    }
    if a.len() != 6 {
        return Err("header words out full|cut|reverse|cheap|random limit".into());
    }
    let limit: usize = a[5].parse().unwrap();
    let mode = a[4].as_str();
    let reverse = mode == "reverse";
    assert!(matches!(
        mode,
        "full" | "reverse" | "cut" | "cheap" | "random" | "fixed" | "none"
    ));
    let plan = if matches!(mode, "cheap" | "random" | "fixed") {
        fit::schedule(std::path::Path::new(&a[3]).parent().unwrap())
    } else {
        [8; 8]
    };
    let shell = Shell::new(&a[1], mode != "cut")?;
    let input = fs::read_to_string(&a[2]).unwrap();
    let words: Vec<_> = input.lines().take(limit).collect();
    assert!(limit > START && limit <= 4096 && words.len() == limit && limit.is_multiple_of(STEP));
    let mut out = BufWriter::new(fs::File::create_new(&a[3]).unwrap());
    let mut seen: BTreeMap<&str, u32> = BTreeMap::new();
    let mut seq = vec![];
    let mut spell = None;
    let mut reserved = 1.;
    let mut calls = 0;
    let mut pushes = 0;
    let mut mem_bytes = 0;
    let mut trace = 0;
    let mut warm = 0;
    let mut times = [0u128; 4];
    for start in (0..limit).step_by(STEP) {
        let tick = Instant::now();
        let mut s = shell.start()?;
        let mut ids = if reverse { vec![u32::MAX; 64] } else { vec![] };
        let offset = start.saturating_sub(STEP);
        for &id in &seq[offset..] {
            s.push_unscored_from(slot(&mut ids, id, reverse), qlm_wgraph::Mode::Observed)?;
            pushes += 1;
        }
        times[0] += tick.elapsed().as_nanos();
        let tick = Instant::now();
        let v = seen.len();
        let mut mem = vec![];
        if start == START {
            let sp = Spell::fit(
                &seq.iter()
                    .map(|&id| seen.iter().find(|&(_, &x)| x == id).unwrap().0.to_owned())
                    .collect::<Vec<&str>>(),
            )?;
            for &w in seen.keys() {
                reserved -= sp.prob(w)
            }
            warm = v;
            spell = Some(sp);
        }
        if start >= START {
            mem = windows(&seq, v)?;
            mem_bytes = mem_bytes.max(mem.iter().map(ExactMemory::nbytes).sum::<usize>());
        }
        times[1] += tick.elapsed().as_nanos();
        for (t, &w) in words.iter().enumerate().skip(start).take(STEP) {
            let next = seen.len() as u32;
            let y = *seen.get(w).unwrap_or(&next);
            if let Some(sp) = &spell {
                let tick = Instant::now();
                let g = s.document().graph();
                let hist = history(&g, &ids)?;
                assert_eq!(&hist[..start - offset], &seq[offset..]);
                assert_eq!(
                    hist[start - offset..],
                    words[start..t].iter().map(|w| seen[w]).collect::<Vec<_>>()
                );
                let tail = &hist[hist
                    .iter()
                    .rposition(|&id| id as usize >= v)
                    .map_or(0, |i| i + 1)..];
                let mut p = vec![sp.prob(w)];
                for m in &mem {
                    let d = m.dist(tail)?;
                    assert!((d.iter().sum::<f64>() - 1.).abs() < 1e-8);
                    p.push(d.get(y as usize).copied().unwrap_or(0.));
                }
                // Same live 32..63-token context as the graph queries. No block lag.
                for order in [1, 2, 4] {
                    let fresh = ExactMemory::build(
                        &hist,
                        seen.len(),
                        ExactConfig {
                            order,
                            discount: 0.75,
                            floor: 0.1,
                        },
                    )?;
                    let row = fresh.dist(&hist)?;
                    p.push(row.get(y as usize).copied().unwrap_or(0.));
                }
                let ev = mem[2].evidence(tail);
                let count = ev.iter().find(|e| e.length == 1).map_or(0, |e| e.total);
                let depth = ev.iter().map(|e| e.length).max().unwrap_or(0);
                let rep = hist[..hist.len() - 1].contains(hist.last().unwrap());
                let group = if depth >= 2 {
                    3
                } else if count == 0 {
                    0
                } else if count < 8 {
                    1
                } else {
                    2
                };
                let group = group * 2 + usize::from(rep);
                times[2] += tick.elapsed().as_nanos();
                let tick = Instant::now();
                // One residual outcome is split by the full long-memory distribution.
                // Idle slots have negligible positive mass and also route to residual.
                let mut base = vec![1e-100f64.ln(); 66];
                base[64] = 0.;
                let mut witnesses = vec![];
                let mut executed = 0;
                for (i, &addr) in ADDRESS.iter().enumerate() {
                    let buy = match mode {
                        "cheap" => i == plan[group],
                        "fixed" => plan[group] != 8 && i == 0,
                        "none" => false,
                        "random" => plan[group] != 8 && i == ((t * 2654435761usize) >> 16) % 8,
                        _ => true,
                    };
                    if !buy {
                        p.push(p[3]);
                        continue;
                    }
                    calls += 1;
                    executed += 1;
                    let row = reader(66, addr)
                        .predict(&g, &base, |x| {
                            if trace < 10 {
                                witnesses.push(json!([addr, x]));
                            }
                        })
                        .map_err(|e| format!("{e:?}"))?;
                    let d: Vec<_> = row.into_iter().map(f64::exp).collect();
                    assert!((d.iter().sum::<f64>() - 1.).abs() < 1e-10);
                    let local = ids.iter().position(|&x| x == y).map_or(0., |j| d[j]);
                    let residual = d
                        .iter()
                        .enumerate()
                        .filter(|(j, _)| ids.get(*j).copied().unwrap_or(u32::MAX) == u32::MAX)
                        .map(|(_, p)| p)
                        .sum::<f64>();
                    p.push(local + residual * p[3]);
                }
                times[3] += tick.elapsed().as_nanos();
                if !witnesses.is_empty() {
                    trace += 1;
                    eprintln!(
                        "{}",
                        json!({"t":t,"slots":ids,"window_start":offset,"target":w,"path":witnesses,"prob":p})
                    );
                }
                let kind = if y == next {
                    0
                } else if (y as usize) < warm {
                    1
                } else {
                    2
                };
                assert!(reserved > 0. && reserved <= 1.);
                writeln!(
                    out,
                    "{}",
                    json!([t, w, y, kind, group, reserved, p, executed, depth, count])
                )
                .unwrap();
                if y == next {
                    reserved -= p[0]
                }
            }
            seen.insert(w, y);
            let tick = Instant::now();
            s.push_unscored_from(slot(&mut ids, y, reverse), qlm_wgraph::Mode::Observed)?;
            pushes += 1;
            times[0] += tick.elapsed().as_nanos();
        }
        let actual = history(&s.document().graph(), &ids)?;
        seq.extend_from_slice(&actual[actual.len() - STEP..]);
        assert_eq!(seq.len(), start + STEP);
    }
    out.flush().unwrap();
    eprintln!(
        "{}",
        json!({"calls":calls,"pushes":pushes,"warm":warm,"types":seen.len(),"memory_tables_peak":mem_bytes,"timing_ns":times})
    );
    Ok(())
}
fn main() -> R<()> {
    run()
}
