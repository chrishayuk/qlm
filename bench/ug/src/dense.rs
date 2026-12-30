use crate::{library::*, search::*, world::*};
use serde_json::json;
pub fn study(a: &[usize], modes: &str) {
    let [start, count, hops, n, width, depth, repeat, extra, versions, ntest] = a[..] else {
        panic!()
    };
    for seed in start..start + count {
        let mut rng = Rng(seed as u64);
        let steps = (0..hops)
            .map(|_| [-2, -1, 1, 2][rng.pick(4)])
            .collect::<Vec<_>>();
        let lim = Limits {
            depth,
            width,
            repeat,
        };
        let reverse = seed % 2 == 0;
        let single = sources(seed, lim, 12, false);
        let multi = sources(seed, lim, 12, true);
        let dictionary = compress(&multi, 8, 20);
        let mut dev = Rng(seed as u64 ^ 0x4d818c97);
        let train = (0..n)
            .map(|_| lattice(&mut rng, &steps, extra, versions, false))
            .collect::<Vec<_>>();
        let test = (0..ntest)
            .map(|_| lattice(&mut dev, &steps, extra + 2, versions + 1, false))
            .collect::<Vec<_>>();
        let alt = (0..ntest)
            .map(|_| lattice(&mut dev, &steps, extra + 2, versions + 1, true))
            .collect::<Vec<_>>();
        let simple = (0..ntest)
            .map(|_| chain(&mut dev, &steps, 7, 3, false))
            .collect::<Vec<_>>();
        let mut reversed_bank = single.iter().map(|f| f.winner.clone()).collect::<Vec<_>>();
        if reverse {
            let mut src = Rng(seed as u64 ^ 0x78211);
            reversed_bank.clear();
            for d in [-1, -2, 1, 2] {
                let xs = (0..12)
                    .map(|_| reverse_case(chain(&mut src, &[d], 4, 2, false)))
                    .collect::<Vec<_>>();
                let f = fit(&xs, lim, "pair_retain", seed as u64, &Bank::default());
                if f.hits == 12 {
                    reversed_bank.push(f.winner)
                }
            }
        }
        for mode in modes.split(',') {
            let b = match mode {
                "mdl" | "mdl_only" => Bank {
                    pieces: dictionary.clone(),
                    exclusive: mode.ends_with("only") && !dictionary.is_empty(),
                },
                "xfer" => Bank {
                    pieces: reversed_bank.clone(),
                    exclusive: !reversed_bank.is_empty(),
                },
                "join_only" | "maps_only" | "forward_only" => bank(&single, "bank_only", seed),
                "mine_only" | "mine" => bank(&multi, mode, seed),
                _ => bank(&single, mode, seed),
            };
            let how = match mode {
                "maps_only" => "pair_maps",
                "independent" | "forward" | "pair_wrong" => mode,
                "forward_only" => "forward",
                _ => "pair_retain",
            };
            let fit = if mode == "join_only" {
                crate::join::join(&train, lim, &b, 256, 100000)
            } else {
                fit(&train, lim, how, seed as u64, &b)
            };
            let score = score_lib(&test, &fit.winner, repeat, &b);
            let shifted = score_lib(&alt, &fit.winner, repeat, &b);
            let easy = score_lib(&simple, &fit.winner, repeat, &b);
            println!(
                "{}",
                json!({"seed":seed,"mode":mode,"steps":steps,"fit":fit,"score":score,"alt":shifted,"simple":easy,"bank":b,"reverse":reverse,"source":if mode=="primitive"{Some((&single,&multi))}else{None}})
            );
        }
    }
}
