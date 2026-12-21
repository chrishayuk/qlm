//! Held-out bits and paired controls of the new-word read. Evidence only: it writes no checkpoint.
//! new_words_report REQUEST SKIP TAKE [final]
//! Every arm is fitted on the request's stories and scored on TAKE stories of the same split after the first SKIP, on
//! the same positions. Stories the engine keeps closed are scored only with `final`.
use qlm_block::fit::new_words::{weights, Parent, Position, Request, Words};

mod story_bits;
use story_bits::{check_open, table, Place};

/// Stories observed at once: each new word that came holds a value for every other one.
const BATCH: usize = 50;

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let request: Request = serde_json::from_slice(&std::fs::read(&a[0]).unwrap()).unwrap();
    let number = |i: usize| a[i].parse::<usize>().unwrap();
    let (skip, take) = (number(1), number(2));
    check_open(
        request.take,
        skip,
        take,
        a.get(3).is_some_and(|m| m == "final"),
    );
    let never = || false;
    let parent = Parent::open(&request).unwrap();
    let docs = |skip, take| (parent.stories(&request.stories, skip, take, &never)).unwrap();
    let (fitting, held) = (docs(0, request.take), docs(skip, take));
    let observe = |docs: &_, words| (parent.observe(docs, words, request.limits.values)).unwrap();
    let ln2 = std::f64::consts::LN_2;
    let fit = |rows: &[Position], used: &[bool]| {
        let (ridge, limits) = (request.ridge, request.limits);
        let e = weights(rows, used, ridge, limits, &never, &|_| ()).unwrap();
        println!(
            "  {:?} after {} iterations, loss {:.5}, {} positions",
            e.criterion, e.iterations, e.loss, e.positions
        );
        for (c, w) in request.clues.iter().zip(&e.parameters) {
            println!("    {:?} {w:+.4}", c.evidence);
        }
        e.parameters
    };
    // the held stories go through in batches, each scored under every arm that sees these words
    let score = |words, arms: &[&[f64]]| {
        let (mut places, mut base) = (vec![], vec![]);
        let mut bits = vec![vec![]; arms.len()];
        for (b, docs) in held.chunks(BATCH).enumerate() {
            for p in observe(&docs.to_vec(), words) {
                base.push(p.target / ln2);
                for (bits, w) in bits.iter_mut().zip(arms) {
                    bits.push(p.log_prob(w) / ln2);
                }
                places.push(Place {
                    document: b * BATCH + p.document,
                    kind: p.kind,
                    acts: p.kind == qlm_block::fit::reuse::Kind::First,
                });
            }
        }
        (places, base, bits)
    };
    let every = vec![true; request.clues.len()];
    let recalibrated: Vec<bool> = (request.clues.iter())
        .map(|c| !c.evidence.associates())
        .collect();

    let rows = observe(&fitting, Words::Own);
    println!("read");
    let w = fit(&rows, &every);
    println!("no association evidence");
    let r = fit(&rows, &recalibrated);
    drop(rows);
    println!("another story's words");
    let s = fit(&observe(&fitting, Words::AnotherStory), &every);

    let (places, base, bits) = score(Words::Own, &[&w, &r]);
    let (_, _, another) = score(Words::AnotherStory, &[&s]);
    let mean = -base.iter().sum::<f64>() / base.len() as f64;
    println!("base {mean:.4} bits a position\nthe read against the base");
    table(&places, &base, &bits[0]);
    for (name, control) in [
        ("no association evidence", &bits[1]),
        ("another story's words", &another[0]),
    ] {
        println!("{name}, against the base");
        table(&places, &base, control);
        println!("the read against {name}, paired");
        table(&places, control, &bits[0]);
    }
}
