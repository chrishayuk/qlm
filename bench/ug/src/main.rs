mod active;
mod arena;
mod command;
mod dense;
mod flat;
mod join;
mod library;
mod loops;
mod protocol;
mod stream;
use library::*;
mod graph;
mod pair;
mod repair;
mod search;
mod world;
use search::*;
use serde_json::json;
use world::*;
fn main() {
    let args: Vec<_> = std::env::args().collect();
    if args[1] == "quest" || args[1] == "challenge" {
        return flat::questions::run(args[1] == "quest");
    }
    if args[1] == "flat" || args[1] == "listen" {
        return flat::run(args[1] == "flat");
    }
    if args[1] == "compact" || args[1] == "expand" {
        return stream::joint::compact(args[1] == "compact");
    }
    if args[1] == "joint" || args[1] == "contest" {
        return stream::joint::run(args[1] == "joint");
    }
    if args[1] == "sentence" || args[1] == "readtext" {
        return stream::text(args[1] == "sentence");
    }
    if args[1] == "stream" || args[1] == "history" {
        return stream::run(args[1] == "stream");
    }
    if args[1] == "lex" || args[1] == "read" {
        return command::run(args[1] == "lex");
    }
    if args[1] == "ask" || args[1] == "audit" {
        return active::run(args[1] == "ask");
    }
    if args[1] == "train" {
        return protocol::train(&args[2]);
    }
    if args[1] == "eval" {
        return protocol::evaluate();
    }
    let a: Vec<usize> = args[1..].iter().map(|v| v.parse().unwrap()).collect();
    if let Ok(modes) = std::env::var("DENSE") {
        return dense::study(&a, &modes);
    }
    let [start, count, hops, n, width, depth, repeat, extra, versions, ntest] = a[..] else {
        panic!()
    };
    for seed in start..start + count {
        let mut rng = Rng(seed as u64);
        if std::env::var("LOOPS").is_ok() {
            use loops::*;
            let shape = Shape {
                delta: if seed % 2 == 0 { -2 } else { 2 },
                earlier: seed % 4 < 2,
                collision: true,
                variable: false,
                versions,
                distract: extra,
            };
            let train = (0..n)
                .map(|i| {
                    fork(
                        &mut rng,
                        1 + i % 3,
                        Shape {
                            collision: i % 4 != 0,
                            ..shape
                        },
                    )
                    .case
                })
                .collect::<Vec<_>>();
            let fit = acquire(
                &train,
                Limits {
                    width,
                    depth,
                    repeat,
                },
            );
            let mut dev = Rng(seed as u64 ^ 0x848313);
            for (mode, variant) in [
                (
                    "clean",
                    Shape {
                        collision: false,
                        ..shape
                    },
                ),
                ("alias", shape),
                (
                    "gap",
                    Shape {
                        delta: shape.delta * 2,
                        ..shape
                    },
                ),
                (
                    "padding",
                    Shape {
                        variable: true,
                        ..shape
                    },
                ),
                (
                    "inverse",
                    Shape {
                        earlier: !shape.earlier,
                        ..shape
                    },
                ),
            ] {
                let fs = (0..ntest)
                    .map(|_| fork(&mut dev, hops, variant))
                    .collect::<Vec<_>>();
                let test = fs.iter().map(|f| f.case.clone()).collect::<Vec<_>>();
                let scores = [&fit.fixed, &fit.raw, &fit.guarded].map(|s| score(&test, s, repeat));
                let audit = (mode == "alias").then(|| audit(&fs, &fit.guarded, repeat));
                println!(
                    "{}",
                    json!({"seed":seed,"mode":mode,"fit":fit,"scores":scores,"audit":audit})
                );
            }
            continue;
        }
        let steps: Vec<_> = (0..hops).map(|_| [-2, -1, 1, 2][rng.pick(4)]).collect();
        let train: Vec<_> = (0..n)
            .map(|_| chain(&mut rng, &steps, extra, versions, false))
            .collect();
        let mut dev = Rng(seed as u64 ^ 0x22334455);
        let test: Vec<_> = (0..ntest)
            .map(|_| chain(&mut dev, &steps, extra * 2, versions + 1, false))
            .collect();
        if let Ok(param) = std::env::var("REPAIR") {
            let v = param
                .split(',')
                .map(|x| x.parse::<usize>().unwrap())
                .collect::<Vec<_>>();
            let [nmore, rounds, budget, parity] = v[..] else {
                panic!()
            };
            let more = (0..nmore)
                .map(|_| chain(&mut rng, &steps, extra, versions + 1, false))
                .collect::<Vec<_>>();
            let lim = Limits {
                depth,
                width,
                repeat,
            };
            let fit = fit(&train, lim, "pair_retain", seed as u64, &Bank::default());
            let before = score(&test, &fit.winner, repeat);
            for mode in ["random", "fault", "guided", "forget"] {
                let r = repair::repair(
                    &train,
                    &more,
                    &fit.winner,
                    repair::Policy {
                        mode,
                        rounds,
                        budget,
                        repeat,
                        seed: seed as u64,
                        parity,
                        total: usize::MAX,
                    },
                );
                let score = score(&test, &r.winner, repeat);
                println!(
                    "{}",
                    json!({"seed":seed,"mode":mode,"steps":steps,"fit":fit,"before":before,"repair":r,"score":score})
                );
            }
            continue;
        }
        if let Ok(modes) = std::env::var("REUSE") {
            let lim = Limits {
                depth,
                width,
                repeat,
            };
            let single = sources(seed, lim, 12, false);
            let multi = if modes.contains("mine") {
                sources(seed, lim, 12, true)
            } else {
                vec![]
            };
            for mode in modes.split(',') {
                let src = if mode.starts_with("mine") {
                    &multi
                } else {
                    &single
                };
                let b = bank(src, mode, seed);
                let how = match mode {
                    "forward" | "branch" | "independent" | "pair_wrong" | "multiplicity"
                    | "pair_ring" => mode,
                    _ => "pair_retain",
                };
                let fit = fit(
                    &train,
                    Limits {
                        width: if mode == "wide" { width * 2 } else { width },
                        ..lim
                    },
                    how,
                    seed as u64,
                    &b,
                );
                let score = score_lib(&test, &fit.winner, repeat, &b);
                println!(
                    "{}",
                    json!({"seed":seed,"mode":mode,"steps":steps,"fit":fit,"score":score,"bank":b,"src":if b.pieces.is_empty(){None}else{Some(src)}})
                );
            }
            continue;
        }
        let base = retrieve(&train, &test);
        for mode in std::env::var("MODES").unwrap().split(",") {
            let lim = Limits {
                depth,
                width: if mode == "wide" { width * 4 } else { width },
                repeat,
            };
            let mode = if mode == "wide" { "forward4" } else { mode };
            let fit = fit(
                if mode == "single" {
                    &train[..1]
                } else {
                    &train
                },
                lim,
                mode,
                seed as u64,
                &Bank::default(),
            );
            let score = score(&test, &fit.winner, repeat);
            println!(
                "{}",
                json!({"seed":seed,"steps":steps,"mode":mode,"fit":fit,"base":base,"score":score})
            );
        }
    }
}
#[cfg(test)]
mod tests;
