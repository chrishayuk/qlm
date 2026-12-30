mod adapt;
mod bind;
mod course;
mod cover;
mod egraph;
mod evolve;
mod fault;
mod frontier;
mod fuse;
mod graph;
mod grow;
mod hinge;
mod iterate;
mod join;
mod lang;
mod latent;
mod matrix;
mod mend;
mod meta;
mod orbit;
mod prose;
mod reader;
mod readout;
mod reify;
mod relation;
mod relay;
mod remap;
mod revise;
mod rewrite;
mod scale;
mod splice;
mod stories;
mod strategy;
mod stream;
mod stress;
mod transfer;
mod weave;
use serde_json::json;
fn main() {
    let mode = std::env::args().nth(1).expect("mode");
    for line in std::io::stdin().lines() {
        let s = line.unwrap();
        let r = match mode.as_str() {
            "yfit" => json!(stress::train(serde_json::from_str(&s).unwrap())),
            "ytest" => stress::test(serde_json::from_str(&s).unwrap()),
            "vfit" => json!(reader::train(serde_json::from_str(&s).unwrap())),
            "vtest" => reader::test(serde_json::from_str(&s).unwrap()),
            "ufit" => json!(fuse::train(serde_json::from_str(&s).unwrap())),
            "utest" => fuse::test(serde_json::from_str(&s).unwrap()),
            "zfit" => json!(adapt::train(serde_json::from_str(&s).unwrap())),
            "ztest" => adapt::test(serde_json::from_str(&s).unwrap()),
            "afit" => json!(relay::train(serde_json::from_str(&s).unwrap())),
            "atest" => relay::test(serde_json::from_str(&s).unwrap()),
            "efit" => json!(evolve::train(serde_json::from_str(&s).unwrap())),
            "etest" => evolve::test(serde_json::from_str(&s).unwrap()),
            "pfit" => json!(prose::train(serde_json::from_str(&s).unwrap())),
            "ptest" => prose::test(serde_json::from_str(&s).unwrap()),
            "ifit" => json!(iterate::train(serde_json::from_str(&s).unwrap())),
            "itest" => iterate::test(serde_json::from_str(&s).unwrap()),
            "hfit" => json!(latent::train(serde_json::from_str(&s).unwrap())),
            "htest" => latent::test(serde_json::from_str(&s).unwrap()),
            "lfit" => json!(lang::train(serde_json::from_str(&s).unwrap())),
            "ltest" => lang::test(serde_json::from_str(&s).unwrap()),
            "rfit" => json!(reify::train(serde_json::from_str(&s).unwrap())),
            "rtest" => reify::test(serde_json::from_str(&s).unwrap()),
            "wfit" => json!(weave::train(serde_json::from_str(&s).unwrap())),
            "wtest" => weave::test(serde_json::from_str(&s).unwrap()),
            "xfit" => json!(mend::train(serde_json::from_str(&s).unwrap())),
            "xtest" => mend::test(serde_json::from_str(&s).unwrap()),
            "tfit" => json!(transfer::train(serde_json::from_str(&s).unwrap())),
            "ttest" => transfer::test(serde_json::from_str(&s).unwrap()),
            "gfit" => json!(grow::train(serde_json::from_str(&s).unwrap())),
            "gtest" => grow::test(serde_json::from_str(&s).unwrap()),
            "bfit" => json!(bind::train(serde_json::from_str(&s).unwrap())),
            "btest" => bind::test(serde_json::from_str(&s).unwrap()),
            "sfit" => json!(scale::train(serde_json::from_str(&s).unwrap())),
            "stest" => scale::test(serde_json::from_str(&s).unwrap()),
            "mfit" => json!(meta::train(serde_json::from_str(&s).unwrap())),
            "mtest" => meta::test(serde_json::from_str(&s).unwrap()),
            "fit" => json!(fault::train(serde_json::from_str(&s).unwrap())),
            "test" => fault::test(serde_json::from_str(&s).unwrap()),
            _ => panic!("invalid command"),
        };
        println!("{r}")
    }
}
pub struct Rng(pub u64);
impl Rng {
    pub fn pick(&mut self, n: usize) -> usize {
        assert_ne!(n, 0);
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((x ^ (x >> 31)) % (n as u64)) as usize
    }
    pub fn perm<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            v.swap(i, self.pick(i + 1))
        }
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod validation;
