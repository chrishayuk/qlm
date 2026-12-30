//! A file that was damaged after it was written: nothing reads it, and nothing publishes another revision on top of it.
use super::{small::publish, tools::Dir};
use qlm_block::saved::{
    self,
    revision::{look, open_to_edit},
    Refusal,
};
use std::fs;

/// How many places of the pack are tried, one bit each.
const PLACES: usize = 40;

#[test]
fn a_flipped_bit_anywhere_in_a_pack_stops_both_reading_and_editing() {
    let dir = Dir::new("damage");
    let file = dir.file();
    let pin = publish(&file);
    assert!(look(&file).is_ok() && open_to_edit(&file).is_ok());

    let pack = (fs::read_dir(&dir.0).unwrap().map(|f| f.unwrap().path()))
        .find(|f| f.extension().is_some_and(|e| e == "pack"))
        .expect("the published pack");
    let whole = fs::read(&pack).unwrap();
    let mut tried = 0;
    for at in (0..whole.len()).step_by((whole.len() / PLACES).max(1)) {
        let mut damaged = whole.clone();
        damaged[at] ^= 1;
        fs::write(&pack, damaged).unwrap();
        assert!(look(&file).is_err(), "byte {at} was read");
        assert!(open_to_edit(&file).is_err(), "byte {at} was edited on");
        tried += 1;
    }
    assert!(tried >= PLACES, "{tried} places in {} bytes", whole.len());
    fs::write(&pack, whole).unwrap();
    assert!(look(&file).is_ok() && open_to_edit(&file).is_ok());

    fs::remove_file(&pack).unwrap();
    assert!(matches!(
        saved::open(&file, pin),
        Err(Refusal::Repository(_))
    ));
    assert!(matches!(
        saved::open(&file, [0; 32]),
        Err(Refusal::Repository(_) | Refusal::Graph(_))
    ));
}
