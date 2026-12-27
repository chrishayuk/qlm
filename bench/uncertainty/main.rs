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
    width: usize,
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
        Ok(Self { m, c, width })
    }
    fn start(&self) -> R<ComposedSession<Arc<Model>>> {
        self.c
            .session(self.m.clone(), qlm_block::Policy::Threshold, 64)
    }
}
use qlm_block::{mix, ExactConfig, ExactMemory};
use serde_json::{json, Value};
use std::{fs, path::Path, time::Instant};
mod challenge;
mod data;
mod diagnostics;
mod fit;
mod recent;
use data::Doc;
type Table = Vec<Vec<f64>>;
struct Sources {
    memory: Vec<ExactMemory>,
    reads: Vec<Read>,
    width: usize,
}
impl Sources {
    fn new(width: usize, items: &[Vec<u32>]) -> R<Self> {
        let mut memory = vec![];
        if !items.is_empty() {
            let parts: Vec<_> = items.iter().map(Vec::as_slice).collect();
            for order in [1, 2, 4] {
                memory.push(
                    ExactMemory::build_documents(
                        &parts,
                        width,
                        ExactConfig {
                            order,
                            discount: 0.75,
                            floor: 0.1,
                        },
                    )
                    .map_err(|e| format!("{e:?}"))?,
                );
            }
        }
        let reads = (0..64).map(|a| reader(width, a)).collect();
        Ok(Self {
            memory,
            reads,
            width,
        })
    }
    fn rows(&self, g: &qlm_wgraph::Graph, witness: &mut Vec<Value>, trace: bool) -> R<Table> {
        let hist = g
            .token_sequence()
            .map_err(|e| format!("{e:?}"))?
            .into_iter()
            .map(|n| g.token(n).expect("token") as u32)
            .collect::<Vec<_>>();
        let mut table = self
            .memory
            .iter()
            .map(|m| m.dist(&hist))
            .collect::<R<Table>>()?;
        if table.is_empty() {
            table.push(vec![1. / self.width as f64; self.width]);
        }
        let lp = logs(table.last().unwrap());
        for r in &self.reads {
            let row = r
                .predict(g, &lp, |w| {
                    if trace {
                        witness.push(json!([r.policy.rules[0].address, w]));
                    }
                })
                .map_err(|e| format!("{e:?}"))?;
            table.push(row.into_iter().map(f64::exp).collect());
        }
        Ok(table)
    }
}
fn logs(p: &[f64]) -> Vec<f64> {
    p.iter().map(|x| x.ln()).collect()
}
fn stream(
    shell: &Shell,
    sources: &Sources,
    docs: &[Doc],
    mut see: impl FnMut(&Table, usize, &[Value]) -> R<()>,
) -> R<()> {
    for (i, d) in docs.iter().enumerate() {
        let mut s = shell.start()?;
        for (j, &y) in d.t.iter().enumerate() {
            if j >= d.start {
                let mut trace = vec![];
                let p = sources.rows(&s.document().graph(), &mut trace, i == 0)?;
                see(&p, y as usize, &trace)?;
            }
            if j + 1 < d.t.len() {
                s.push_unscored_from(y, qlm_wgraph::Mode::Observed)?;
            }
        }
    }
    Ok(())
}
fn put(path: &Path, item: &Value) -> R<()> {
    let mut f = fs::File::create_new(path).map_err(|e| format!("{} {e}", path.display()))?;
    std::io::Write::write_all(
        &mut f,
        &serde_json::to_vec(item).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())
}
fn main() -> R<()> {
    let a: Vec<_> = std::env::args().skip(1).collect();
    match a.as_slice() {
        [mode, path, d, out] if mode == "ground" => {
            diagnostics::ground(path, Path::new(d), Path::new(out))
        }
        [mode, book, input, out] if mode == "cost" => {
            diagnostics::cost(Path::new(book), Path::new(input), Path::new(out))
        }
        [mode, path, out, orig] if mode == "challenge" => {
            challenge::run(path, Path::new(out), Path::new(orig))
        }
        [mode, path, out, file] if mode == "recent" => recent::run(path, Path::new(out), file),
        [mode, shell, out, id] if mode == "generate" => {
            data::generate(shell, Path::new(out), id.parse().map_err(|_| "seed")?)
        }
        [mode, shell, out, limit] if mode == "fit" || mode == "test" => fit::run(
            shell,
            Path::new(out),
            mode == "fit",
            limit.parse().map_err(|_| "iterations")?,
        ),
        [mode, shell, out, file, kind] if mode == "text" => {
            data::text(shell, Path::new(out), file, kind)
        }
        _ => Err("generate, text, fit or test".into()),
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn calibrated_mass() -> R<()> {
        let x = vec![vec![0.9, 0.1], vec![0.9, 0.1], vec![0.1, 0.9]];
        let w = fit::em(&x, &[0, 1], 64);
        let scores = fit::combine(&vec![vec![0.9, 0.1], vec![0.1, 0.9]], &w)?;
        assert!((scores[0] - 2. / 3.).abs() < 1e-7);
        Ok(())
    }
    #[test]
    fn shape_and_limits() {
        assert!(reader(5, 63).check(5).is_ok());
        assert!(reader(5, 64).check(5).is_err());
        assert!(reader(5, 0).check(4).is_err());
        assert!(fit::combine(&vec![vec![0.1, 0.9]], &[0.8]).is_err());
    }
    #[test]
    fn pooling_ties_are_invariant() -> R<()> {
        let p = vec![0.125, 0.25, 0.625];
        let q = fit::combine(&vec![p.clone(), p.clone()], &[0.3, 0.7])?;
        for (x, y) in p.iter().zip(q) {
            assert!((x - y).abs() < 1e-12);
        }
        Ok(())
    }
}
