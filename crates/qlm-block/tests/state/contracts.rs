//! The interned type names' contract: how many there are, and what a refusal leaves.

use qlm_block::state::TypeId;
use qlm_block::state::Types;

#[test]
fn names_are_refused_once_every_id_is_taken() {
    let mut types = Types::default();
    for i in 0..TypeId::MAX {
        assert_eq!(types.try_id(&format!("name{i}")), Some(i));
    }
    assert!(types.room_for(&["name0", "last"]));
    assert!(types.room_for(&["last", "last"]));
    assert!(!types.room_for(&["last", "overflow"]));
    assert_eq!(types.try_id("last"), Some(TypeId::MAX));
    let full = types.len();
    assert_eq!(types.try_id("overflow"), None);
    assert_eq!((types.len(), types.get("overflow")), (full, None));
    // A name already interned is still given its id.
    assert_eq!(types.try_id("name0"), Some(0));
    assert_eq!(types.name(TypeId::MAX), "last");
}
