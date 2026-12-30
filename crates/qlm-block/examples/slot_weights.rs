//! Prints each slot weight that this engine resolves when it loads a checkpoint: the key, then the weight's bits.
use qlm_block::sections::{Sections, SlotRead};
fn main() {
    let ck = qlm_format::Checkpoint::open(std::env::args().nth(1).unwrap()).unwrap();
    let s = Sections::from_checkpoint(&ck).unwrap();
    let SlotRead::Learned(read) = &s.slots.as_ref().unwrap().read else { panic!("no learned read") };
    let seen = read.observations().gate;
    let keys: std::collections::BTreeSet<&Vec<i64>> = seen.n.keys().chain(seen.hit.keys()).chain(seen.lam.keys()).collect();
    for k in keys {
        println!("{k:?} {:016x}", read.weight(k).to_bits());
    }
}
