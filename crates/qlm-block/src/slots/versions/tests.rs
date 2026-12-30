//! Version chains under supplied bindings.
use super::{plan::BindingWrite, Binding, Retain};
use crate::{
    cycle::{apply_writes, Place},
    slots::{Pins, SlotView, SlotWriteError},
    state::{Graph, Mode, Provenance},
};

#[cfg(test)]
mod bindings;
#[cfg(test)]
mod chain;

/// Applies one binding at once, as an edit does. A slot that already holds `max` versions retires its oldest.
pub(crate) fn commit_binding(
    g: &mut Graph,
    next: Binding,
    max: usize,
) -> Result<(), SlotWriteError> {
    let Binding {
        source,
        class,
        target,
        revision,
    } = next;
    let view = SlotView::of(g);
    view.endpoint(source)?;
    view.endpoint(target)?;
    let writes = view.plan_binding(
        Place::Node(source),
        Some(source),
        class,
        Place::Node(target),
        Retain {
            max,
            pins: &Pins::default(),
            restate: &[],
            again: false,
            charge: &mut |_, _| Ok(()),
        },
        BindingWrite {
            revision,
            new: 0,
            observed_at: None,
            provenance: Provenance {
                mode: Mode::Supplied,
                by: None,
                op: "slot.binding".into(),
            },
        },
    )?;
    apply_writes(g, None, &writes)?;
    Ok(())
}
