//! Additional visits in one immutable distribution phase. Static row
//! and token bounds have already been admitted. Each operator gets the
//! remainder of its own allowance. Only the totals cross operators.
use super::Physical;
use crate::compose::{StepCosts, StepLimits};
use crate::cycle::selection::EligibilityError;
use std::cell::Cell;

pub(crate) struct Traversal<'a> {
    limits: StepLimits,
    cancel: &'a dyn Fn() -> bool,
    costs: Cell<StepCosts>,
}

impl<'a> Traversal<'a> {
    pub(crate) fn new(limits: StepLimits, costs: StepCosts, cancel: &'a dyn Fn() -> bool) -> Self {
        Self {
            limits,
            costs: Cell::new(costs),
            cancel,
        }
    }

    pub(crate) fn costs(&self) -> StepCosts {
        self.costs.get()
    }

    pub(crate) fn visitor(
        &self,
        base: Physical,
    ) -> impl FnMut(u64, u64) -> Result<(), EligibilityError> + '_ {
        let mut charged = base.nodes_read;
        move |nodes_read, scratch| {
            if (self.cancel)() {
                return Err(EligibilityError::Cancelled);
            }
            let next = charged
                .checked_add(nodes_read)
                .ok_or(EligibilityError::Budget)?;
            let held = base
                .held
                .checked_add(scratch)
                .ok_or(EligibilityError::Budget)?;
            let mut costs = self.costs.get();
            if next > self.limits.max_nodes_read
                || !costs.reserve(self.limits, Physical { nodes_read, held })
            {
                return Err(EligibilityError::Budget);
            }
            charged = next;
            self.costs.set(costs);
            Ok(())
        }
    }
}

#[test]
fn nested_work_is_per_operator_and_only_successful_visits_count() {
    let limits = StepLimits {
        max_nodes_read: 6,
        max_held: 9,
    };
    let base = Physical {
        nodes_read: 4,
        held: 6,
    };
    let meter = Traversal::new(limits, StepCosts::default(), &|| false);
    let mut visit = meter.visitor(base);
    visit(1, 3).unwrap();
    for (reads, held) in [(2, 0), (0, 4), (u64::MAX, 0), (0, u64::MAX)] {
        assert_eq!(visit(reads, held), Err(EligibilityError::Budget));
    }
    visit(1, 0).unwrap();
    assert_eq!(visit(1, 0), Err(EligibilityError::Budget));
    meter.visitor(base)(2, 1).unwrap();
    let total = meter.costs();
    assert_eq!((total.nodes_read_bound, total.held_bound_peak), (4, 9));
    let stopped = Traversal::new(limits, total, &|| true);
    assert_eq!(
        stopped.visitor(base)(1, 1),
        Err(EligibilityError::Cancelled)
    );
    assert_eq!(stopped.costs(), total);
}
