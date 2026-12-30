//! Publishes a model saved as a format 3 checkpoint as a revision of a Knotrail repository, and shows what came back.
//! It is on a branch of its own: the engine does not load checkpoints, and nothing in it depends on this program.
//!
//! publish  CHECKPOINT REPOSITORY             a whole model; prints the names of both
//! stand-in CHECKPOINT REPOSITORY             the learned parts of a format 2 model whose base no longer runs, above a
//!                                            stand-in base (see `stand_in.rs`)
//! numbers  CHECKPOINT REPOSITORY REVISION    compares every number of the parts above the base, bit by bit
//! read     CHECKPOINT                        < requests: the stand-in's distributions and evidence, never saved
//! reopened REPOSITORY REVISION               < requests: the same of a revision
//! weights  REPOSITORY REVISION               every slot weight as this engine resolves it: its key and its bits
//! without  REPOSITORY REVISION PART          < requests: at how many positions removing slots, numeric or spelling
//!                                            changes the distribution, over the tokens that the larger model chose
//! edit     REPOSITORY REVISION LABEL PROPERTY VALUE
//!                                            publishes a revision in which the first node so labelled has this real
//!                                            number there, and prints its name and the number it had
mod edit;
mod origin;
mod positions;
mod stand_in;

use qlm_block::{
    saved::{self, Parts},
    sections::SlotRead,
    Model, Sections,
};
use qlm_format::{Checkpoint, IntArray};
use std::{collections::BTreeSet, env, path::Path};

type Outcome<T> = Result<T, Box<dyn std::error::Error>>;

fn main() -> Outcome<()> {
    let args: Vec<String> = env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match args[..] {
        ["publish", from, to] => {
            let ck = Checkpoint::open(from)?;
            let model = Model::from_checkpoint_base_only(&ck)?;
            publish(&ck, &model, &Sections::from_checkpoint(&ck)?, None, to)
        }
        ["stand-in", from, to] => {
            let mut ck = Checkpoint::open(from)?;
            let model = stand_in::base(&ck)?;
            stand_in::say_as_format_3(&mut ck)?;
            let about = stand_in::describe(&model);
            publish(
                &ck,
                &model,
                &Sections::from_checkpoint(&ck)?,
                Some(about),
                to,
            )
        }
        ["numbers", from, repository, revision] => numbers(from, repository, revision),
        ["read", from] => {
            let mut ck = Checkpoint::open(from)?;
            let model = stand_in::base(&ck)?;
            stand_in::say_as_format_3(&mut ck)?;
            positions::all(model, Sections::from_checkpoint(&ck)?, &ck.vocab)
        }
        ["reopened", repository, revision] => {
            let o = saved::open(Path::new(repository), saved::pin_of(revision)?)?;
            positions::all(o.model, o.sections, &o.words)
        }
        ["weights", repository, revision] => weights(repository, revision),
        ["without", repository, revision, part] => {
            let o = saved::open(Path::new(repository), saved::pin_of(revision)?)?;
            positions::without(o.model, &o.sections, &o.words, part)
        }
        ["edit", repository, revision, label, property, value] => {
            edit::real(Path::new(repository), saved::pin_of(revision)?, label, property, value.parse()?)
        }
        _ => Err("publish | stand-in | numbers | read | reopened | weights | without | edit (see the source)".into()),
    }
}

fn publish(
    ck: &Checkpoint,
    model: &Model,
    sections: &Sections,
    stand_in: Option<String>,
    to: &str,
) -> Outcome<()> {
    let provenance = &origin::of(ck, sections, stand_in)?;
    let parts = Parts {
        model,
        sections,
        words: &ck.vocab,
        provenance,
    };
    let pin = saved::save(parts, Path::new(to))?;
    println!("checkpoint {}\nrevision {}", ck.id, saved::name_of(&pin));
    Ok(())
}

/// The archived arrays against the ones that the reopened sections would be written as.
fn numbers(from: &str, repository: &str, revision: &str) -> Outcome<()> {
    let archived = Checkpoint::open(from)?;
    let mut said = archived.clone();
    if archived.manifest["format_version"] == 2 {
        stand_in::say_as_format_3(&mut said)?;
    }
    let o = saved::open(Path::new(repository), saved::pin_of(revision)?)?;
    let (floats, ints) = o.sections.arrays(&o.words)?;
    println!("words {}", same(archived.vocab == o.words));
    let bits = |a: &[f64]| a.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let mut n = 0;
    for (name, a) in &floats {
        let was = said
            .arrays
            .get(name)
            .ok_or_else(|| format!("no archived {name}"))?;
        println!(
            "{name} {:?} {}",
            a.shape,
            same(a.shape == was.shape && bits(&a.data) == bits(&was.data))
        );
        n += a.data.len();
    }
    for (name, a) in &ints {
        let was: &IntArray = said
            .ints
            .get(name)
            .ok_or_else(|| format!("no archived {name}"))?;
        println!("{name} {:?} {}", a.shape, same(a == was));
        n += a.shape.iter().product::<usize>();
    }
    let held: BTreeSet<&String> = floats.keys().chain(ints.keys()).collect();
    for name in said
        .arrays
        .keys()
        .chain(said.ints.keys())
        .filter(|k| !held.contains(k))
    {
        println!("{name} not a part above the base");
    }
    println!("{n} numbers compared");
    Ok(())
}
fn same(x: bool) -> &'static str {
    if x {
        "equal"
    } else {
        "DIFFERENT"
    }
}

/// In the form that `slot_weights` prints them with the archived engine.
fn weights(repository: &str, revision: &str) -> Outcome<()> {
    let o = saved::open(Path::new(repository), saved::pin_of(revision)?)?;
    let slots = o.sections.slots.ok_or("no slots")?;
    let SlotRead::Learned(read) = &slots.read else {
        return Err("the slot read is not learned".into());
    };
    let seen = read.observations().gate;
    let columns = [&seen.n, &seen.hit, &seen.lam];
    let keys: BTreeSet<&Vec<i64>> = columns.iter().flat_map(|c| c.keys()).collect();
    for k in keys {
        println!("{k:?} {:016x}", read.weight(k).to_bits());
    }
    Ok(())
}
