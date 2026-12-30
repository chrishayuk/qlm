mod alias;
mod ambiguity;
mod audit;
mod books;
mod bridge;
mod certificate;
mod chain_data;
mod choice;
mod data;
mod drift;
mod graph;
mod grow;
mod guards;
mod invent;
mod micro;
mod novelty;
mod ports;
mod ports_data;
mod program;
mod revision;
mod rewire;
mod search;
mod sharing;
mod square;
mod text;
mod twins;
mod word_fit;
use crate::{data::*, program::*, search::*};
use serde_json::json;
fn main() {
    let args = std::env::args().collect::<Vec<_>>();
    if args[1] != "pilot" {
        for row in std::io::stdin().lines() {
            let row = row.unwrap();
            match args[1].as_str() {
                "jtrain" => println!(
                    "{}",
                    serde_json::to_string(&grow::joint::train(serde_json::from_str(&row).unwrap()))
                        .unwrap()
                ),
                "jtest" => println!("{}", grow::joint::test(serde_json::from_str(&row).unwrap())),
                "gtrain" => println!(
                    "{}",
                    serde_json::to_string(&grow::train(serde_json::from_str(&row).unwrap()))
                        .unwrap()
                ),
                "gtest" => println!("{}", grow::test(serde_json::from_str(&row).unwrap())),
                "ttrain" => println!(
                    "{}",
                    serde_json::to_string(&twins::train(serde_json::from_str(&row).unwrap()))
                        .unwrap()
                ),
                "ttest" => println!("{}", twins::test(serde_json::from_str(&row).unwrap())),
                "dtrain" => println!(
                    "{}",
                    serde_json::to_string(&drift::train(serde_json::from_str(&row).unwrap()))
                        .unwrap()
                ),
                "dtest" => println!("{}", drift::test(serde_json::from_str(&row).unwrap())),
                "example" => println!("{}", alias::example(serde_json::from_str(&row).unwrap())),
                "pairbench" => println!("{}", rewire::paired(serde_json::from_str(&row).unwrap())),
                "square" => println!("{}", square::test(serde_json::from_str(&row).unwrap())),
                "ntrain" => println!(
                    "{}",
                    serde_json::to_string(&novelty::train(serde_json::from_str(&row).unwrap()))
                        .unwrap()
                ),
                "ntest" => println!("{}", novelty::test(serde_json::from_str(&row).unwrap())),
                "history" => println!(
                    "{}",
                    sharing::historical::history(serde_json::from_str(&row).unwrap())
                ),
                "ctrain" => println!(
                    "{}",
                    serde_json::to_string(&choice::train(serde_json::from_str(&row).unwrap()))
                        .unwrap()
                ),
                "ctest" => println!("{}", choice::test(serde_json::from_str(&row).unwrap())),
                "ptrain" => println!(
                    "{}",
                    serde_json::to_string(&rewire::train(serde_json::from_str(&row).unwrap()))
                        .unwrap()
                ),
                "ptest" => println!("{}", rewire::test(serde_json::from_str(&row).unwrap())),
                "alias" => println!("{}", alias::score(serde_json::from_str(&row).unwrap())),
                "btrain" => println!(
                    "{}",
                    serde_json::to_string(&bridge::train(serde_json::from_str(&row).unwrap()))
                        .unwrap()
                ),
                "btest" => println!("{}", bridge::test(serde_json::from_str(&row).unwrap())),
                "audit" => println!("{}", audit::cases(serde_json::from_str(&row).unwrap())),
                "strain" => println!(
                    "{}",
                    serde_json::to_string(&sharing::train(serde_json::from_str(&row).unwrap()))
                        .unwrap()
                ),
                "stest" => println!("{}", sharing::test(serde_json::from_str(&row).unwrap())),
                "wtrain" => println!(
                    "{}",
                    serde_json::to_string(&text::train(serde_json::from_str(&row).unwrap()))
                        .unwrap()
                ),
                "wtest" => println!("{}", text::test(serde_json::from_str(&row).unwrap())),
                "itrain" => println!(
                    "{}",
                    serde_json::to_string(&invent::train(serde_json::from_str(&row).unwrap()))
                        .unwrap()
                ),
                "itest" => println!("{}", invent::test(serde_json::from_str(&row).unwrap())),
                "rtrain" => println!(
                    "{}",
                    serde_json::to_string(&revision::train(serde_json::from_str(&row).unwrap()))
                        .unwrap()
                ),
                "rtest" => println!("{}", revision::test(serde_json::from_str(&row).unwrap())),
                _ => panic!(),
            }
        }
        return;
    }
    let n = args[2].parse().unwrap();
    let lim = Limits {
        entry: 3,
        step: 2,
        exit: 3,
        radius: 3,
        depth: 2,
        bound: 24,
        proposals: 150000,
        nodes: 200000,
    };
    for i in 0..n {
        for f in ["one", "two", "all", "either", "except", "parity"] {
            let seed = Seed {
                seed: 7600 + i,
                family: f.into(),
                size: 4,
                noise: args[4].parse().unwrap(),
            };
            let old = generate(&seed, 12, "start", 111);
            let extra = generate(&seed, 32, "feedback", 222);
            let xs = [old.clone(), extra].concat();
            let a = Basis::new(&old, 3, lim.bound, "LRPN");
            let b = Basis::new(&xs, 3, lim.bound, "LRPN");
            let (base, past) = straight(&a, 6, "LRPN");
            let (live, _) = straight(&b, 6, "LRPN");
            let (looped, cost) = if live.is_empty() {
                cycles(&b, &lim, args[3] == "many", None)
            } else {
                (None, Cost::default())
            };
            let chosen = live.first().map(|p| Code::straight(p)).or(looped);
            let train = evaluate(&xs, chosen.as_ref(), lim.bound, false);
            if chosen.is_some() {
                assert_eq!(train.hits, train.n)
            }
            let test = generate(&seed, 24, "long", 333);
            let grade = evaluate(&test, chosen.as_ref(), lim.bound, true);
            println!(
                "{}",
                json!({"seed":seed,"past":past,"initial":base.first(),"live":live.len(),"tests":chosen.as_ref().map(|c|c.guard.tests()),"model":chosen,"cost":cost,"train":train,"grade":grade,"basis_us":b.us,"basis_nodes":b.nodes})
            );
        }
    }
}
#[cfg(test)]
mod tests;
