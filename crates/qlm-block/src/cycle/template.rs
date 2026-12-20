//! Content identity of steps and templates, in a derivation in progress. The identity itself (what is hashed, and
//! [`TEMPLATE_SEMANTICS`]) is `qlm_program::template`'s, shared with acquisition (`qlm_synth::compose`), so a
//! template compiled into a program carries the id the driver reported for it.
//!
//! A **step's content id** names *what* it computes from the inputs and constants, not when it was applied; a
//! **template id** hashes the sorted step content ids, so two derivations that apply the same steps in different
//! orders have one template id. Templates are relative to the cycle's input and constant lists (`Ref::Input(k)`,
//! `Ref::Constant(c)`), so a template replays on fresh inputs.

use super::types::{Kind, Partial, Ref};
use qlm_program::capability::Id;
pub(crate) use qlm_program::template::ContentHasher as Hasher;
pub use qlm_program::template::{template_id, TEMPLATE_SEMANTICS};

/// The content id of a step of `kind` applying `op` to `operands` in derivation `at` (an operand reading a step
/// `at` does not have is refused).
pub fn step_content(
    at: &Partial,
    kind: Kind,
    op: Id,
    operands: &[Ref],
) -> Result<Id, qlm_program::template::DanglingStep> {
    qlm_program::template::step_id(
        kind,
        op,
        operands,
        |j| at.steps.get(j).map(|s| s.content),
        at.depth(),
    )
}
