//! Place graph operations in the ordinary word cycle.
use super::*;
pub(super) fn placed(ops: Vec<Bound>) -> Result<Vec<Entry>, String> {
    let steps = ops.into_iter().enumerate().map(|(i, op)| {
        (
            Some(0),
            PlacedStep {
                rows: false,
                reads: vec![],
                name: format!("scoped-{i}"),
                from: format!("prediction/scoped-{i}"),
                to: format!("prediction/scoped-{}", i + 1),
                op: StepOperator::Invocation(Arc::new(op)),
            },
        )
    });
    order_of(0, steps).map_err(|e| format!("{e:?}"))
}
