//! Shared admission for compiled templates and acquired programs.
use super::*;
use serde_json::{json, Value as Json};

pub(super) struct Admitted {
    pub id: Id,
    pub new: bool,
    pub operation: Operation,
    pub verification: VerificationRecord,
}

/// Canonicalise, verify, then commit only a closed library. No mutation on refusal.
pub(super) fn admit(
    op: &Operation,
    library: &mut Library,
    plan: &VerifyPlan,
    alu: &Alu,
    bounds: CallBounds,
    meter: &mut Meter,
) -> Result<Admitted, Refusal> {
    if op.inputs.is_empty() || op.outputs.len() != 1 || op.memory != Memory::None {
        return Err(Refusal::Graph(
            "expected a pure operation with inputs and one output".into(),
        ));
    }
    let lib = |e: CapabilityError| Refusal::Library(format!("{e:?}"));
    let stored = capability::canonical(op).map_err(lib)?;
    let verification = verify(&stored, plan, alu, bounds, meter)?;
    let id = capability::id(&stored).map_err(lib)?;
    let new = library.get(id).is_err();
    if new {
        let mut next = library.clone();
        next.insert(&stored).map_err(lib)?;
        next.validate().map_err(lib)?;
        *library = next;
    }

    Ok(Admitted {
        id,
        new,
        operation: stored,
        verification,
    })
}

/// Caller-supplied history of the search. Verification below is measured separately.
#[derive(Clone, Debug)]
pub struct Acquisition {
    pub request: Id,
    pub search: String,
    pub steps: u64,
    pub max_steps: u64,
    pub claim: String,
}

#[derive(Debug)]
pub struct ProgramPromotion {
    pub id: Id,
    pub new: bool,
    pub operation: Operation,
    pub provenance: Json,
}

/// Admit an already acquired graph under the same functional test as a compiled template.
/// The domain and restriction are statements by the caller, not proofs.
pub fn from_program(
    op: &Operation,
    source: &Acquisition,
    library: &mut Library,
    plan: &VerifyPlan,
    alu: &Alu,
    bounds: CallBounds,
    meter: &mut Meter,
) -> Result<ProgramPromotion, Refusal> {
    let (Some(result_bits), Some(work_bits)) =
        (alu.limits().result_bits(), alu.limits().work_bits())
    else {
        return Err(Refusal::Acquisition);
    };
    let max_steps = meter.steps_left();
    if source.steps > source.max_steps
        || source.max_steps == 0
        || [&source.search, &source.claim, &plan.domain]
            .iter()
            .any(|s| s.trim().is_empty())
    {
        return Err(Refusal::Acquisition);
    }
    let a = admit(op, library, plan, alu, bounds, meter)?;
    let deps: Vec<_> = library
        .entries()
        .filter(|(key, _)| *key == a.id)
        .flat_map(|(_, entry)| entry.dependencies.iter().map(ToString::to_string))
        .collect();
    let mut provenance = json!({
        "mode":Mode::Acquired.name(),"composed_from":deps,
        "acquisition":{"request":source.request.to_string(),"search":source.search,"steps":source.steps,
        "max_steps":source.max_steps,"claim":source.claim},
        "bounds":{"work":bounds.work,"store_bits":bounds.store_bits,"result_bits":result_bits,"work_bits":work_bits,"max_steps":max_steps},
        "verification":super::json::verification_json(&a.verification)
    });
    let digest = capability::provenance_id(a.id, &provenance);
    provenance["record_id"] = json!(digest.to_string());
    Ok(ProgramPromotion {
        id: a.id,
        new: a.new,
        operation: a.operation,
        provenance,
    })
}
