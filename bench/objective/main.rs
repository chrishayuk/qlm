//! Native QLM objective-selection benchmark. Data generators never enter search.
use qlm_alu::{AluOp, Limits, Value as Scalar};
use qlm_program::{
    capability::{json as codec, Library},
    exec::Work,
    graph::{Memory, Operation, StepBound},
};
use qlm_store::Reg;
use qlm_synth::{
    budget::Meter,
    enumerate::{self, Keep, TermPlan},
    eval,
    task::{Example, Frame, Task, Vocabulary},
    term::{self, Arena, Lowered, Operator, Term},
};
use serde_json::{json, Value};
use std::{collections::BTreeSet, fs, path::Path, time::Instant};
type R<T> = Result<T, Box<dyn std::error::Error>>;
struct Rng(u64);
impl Rng {
    fn draw(&mut self, n: usize) -> usize {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        (x as usize) % n
    }
    fn permute<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            v.swap(i, self.draw(i + 1));
        }
    }
}
fn task() -> Task {
    Task {
        frame: Frame {
            data: 2,
            constants: (1..=16).collect(),
        },
        vocabulary: Vocabulary {
            ops: vec![AluOp::Add, AluOp::Sub, AluOp::Mul, AluOp::Quot, AluOp::Mod],
            read: false,
        },
        output: 1,
        further: vec![],
    }
}
fn example(x: i64, y: i64) -> Example {
    Example {
        inputs: vec![(0, x)],
        memory: vec![],
        output: y,
        further: vec![],
        budget: 24,
        size: x.unsigned_abs(),
    }
}
fn operation(p: Lowered) -> Operation {
    Operation {
        graph: p.graph,
        data: p.frame.data,
        constants: p
            .frame
            .constants
            .into_iter()
            .map(|x| Scalar::Int(x.into()))
            .collect(),
        inputs: vec![Reg(0)],
        outputs: vec![Reg(1)],
        memory: Memory::None,
        steps: StepBound {
            base: 25,
            per_unit: 0,
            max: 25,
        },
    }
}
fn learn(
    t: &Task,
    ops: &[Operation],
    e: &[Example],
    m: &mut Meter,
) -> R<(Option<Operation>, String)> {
    let plan = TermPlan {
        max_applications: 2,
        keep: Keep::Distinct,
        max_terms: 8192,
        max_bytes: 16 << 20,
        max_rounds: 2,
        limits: Limits::bounded(4096, 8192),
        call_slots: 0,
    };
    let a = enumerate::acquire(t, ops, e, &[], plan, m, None).map_err(|e| format!("{e:?}"))?;
    Ok((a.program.map(operation), format!("{:?}", a.status)))
}
fn teacher(t: &Task, r: &mut Rng) -> R<Operation> {
    let mut a = Arena::default();
    let mut arg = a.leaf(Term::Input(0));
    for _ in 0..2 {
        let op = t.vocabulary.ops[r.draw(t.vocabulary.ops.len())];
        let k = a.leaf(Term::Constant(r.draw(t.frame.constants.len())));
        let mut pair = [arg, k];
        if op == AluOp::Sub && r.draw(2) == 1 {
            pair.reverse();
        }
        arg = a.apply(Operator::Alu(op), &pair);
    }
    Ok(operation(
        term::lower(t, &a, &[], arg).map_err(|e| format!("{e:?}"))?,
    ))
}
fn predict(op: &Operation, x: i64, w: &mut Work) -> R<i64> {
    eval::call_one(op, &[x], &[], w).ok_or_else(|| "undefined observation or execution cap".into())
}
fn write(path: &Path, d: &Value) -> R<()> {
    if path.exists() {
        return Err("refusing overwrite".into());
    }
    Ok(fs::write(path, serde_json::to_vec(d)?)?)
}
fn generate(d: &Path, seed: u64, n: usize, tries: usize, exp: u64) -> R<()> {
    if n == 0 || n > 1200 || tries > 500000 || seed == 0 || exp > 1_000_000 {
        return Err("generation limits".into());
    }
    fs::create_dir(d)?;
    let t = task();
    let mut rng = Rng(seed);
    let mut bank = Library::new();
    let mut examples = vec![];
    let mut seen = BTreeSet::new();
    let mut xs: Vec<i64> = (-47..=-17).chain(17..=47).collect();
    rng.permute(&mut xs);
    xs.truncate(22);
    let mut w = Work::new(100_000_000);
    let mut cost = 0;
    let mut steps = 0;
    let mut failed = 0;
    let mut attempts = 0;
    let start = Instant::now();
    for _ in 0..tries {
        if examples.len() == n {
            break;
        }
        attempts += 1;
        let target = teacher(&t, &mut rng)?;
        let ys = xs
            .iter()
            .map(|&x| predict(&target, x, &mut w))
            .collect::<R<Vec<_>>>()?;
        if ys.iter().all(|y| y == &ys[0]) || !seen.insert(ys.clone()) {
            continue;
        }
        let e: Vec<_> = xs.iter().zip(&ys).map(|(&x, &y)| example(x, y)).collect();
        let mut m = Meter::new(exp, 20 * exp);
        let (found, status) = learn(&t, &[], &e, &mut m)?;
        cost += m.expansions;
        steps += m.work.used;
        let Some(op) = found else {
            failed += 1;
            continue;
        };
        let id = bank.insert(&op).map_err(|e| format!("{e:?}"))?;
        examples.push(json!({"id":id.to_string(),"y":ys,"hidden":codec::operation_json(&target)?,"status":status,"exp":m.expansions,"steps":m.work.used}));
    }
    let report = json!({"seed":seed,"attempts":attempts,"examples":examples.len(),"distinct":bank.len(),"failed":failed,"expansions":cost,"steps":steps,"generator_work":w.used,"elapsed_ms":start.elapsed().as_millis(),"max_exp_per_fit":exp});
    println!("{report}");
    write(
        &d.join("worlds.json"),
        &json!({"xs":xs,"sources":examples,"cost":report}),
    )?;
    write(&d.join("library.json"), &codec::capabilities_json(&bank)?)?;
    if bank.len() != n {
        return Err("incomplete library".into());
    }
    Ok(())
}
mod assess;
mod index;
mod language;
mod open;
mod qualify;
mod worlds;
fn main() -> R<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [m, d, s, k, b] if m == "open" => {
            open::run(Path::new(d), s.parse()?, k.parse()?, b.parse()?)
        }

        [m, data, out, s, paths @ ..] if m == "sample" => {
            language::sample(paths, data, Path::new(out), s.parse()?)
        }

        [m, d, steps] if m == "assess" => assess::run(Path::new(d), steps.parse()?),

        [m, d, s, k, b] if m == "select" => {
            qualify::run(Path::new(d), s.parse()?, k.parse()?, b.parse()?)
        }

        [m, d, s, n, k] if m == "goals" => {
            worlds::make(Path::new(d), s.parse()?, n.parse()?, k.parse()?)
        }

        [m, d, s, n, k, e] if m == "bank" => {
            generate(Path::new(d), s.parse()?, n.parse()?, k.parse()?, e.parse()?)
        }
        _ => Err("bank DIR SEED SIZE TRIES EXP".into()),
    }
}
#[cfg(test)]
mod tests;
