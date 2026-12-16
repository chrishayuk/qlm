//! Supplied ALU operations as programs: each binary ALU operation a derivation offers is a one-node program
//! graph, executed by the one program executor (`qlm_program::exec`, through [`Invocable`]) exactly as an
//! acquired capability is. There is then one execution path for supplied and acquired operations (RETIREMENT-PLAN
//! T1.1; review C1/H1). A supplied operation stays labelled Supplied on the graph: it is the same
//! [`Transform::Alu`] as before, so derivations, their order and their provenance are unchanged.

use crate::invoke::Invocable;
use crate::quantity::Domain;
use qlm_alu::{Alu, AluOp, Value};
use qlm_program::contract::{Limit, Outcome};
use qlm_program::primitive::{alu_operation, run, Refusal, PRIMITIVE_ARITY, PRIMITIVE_STEPS};
use std::sync::OnceLock;

/// The supplied operations as capability-library entries (T1.2a): every binary ALU operation as its one-node program,
/// built once per process and shared. Each entry's identity is its program's content id, the same in every build of
/// one engine revision; a Result of a supplied operation names that id (`Provenance::by`), as a Result of an acquired
/// capability names its own, so there is one operation identity. The set is engine machinery, never persisted: its
/// content is fixed by the engine revision, which every run records, and [`SuppliedSet::id`] hashes it for checking.
pub struct SuppliedSet {
    entries: Vec<(AluOp, Invocable)>,
    id: String,
}

impl SuppliedSet {
    fn build() -> Result<SuppliedSet, String> {
        let entries = (AluOp::ALL.into_iter())
            .filter(|op| op.arity() == PRIMITIVE_ARITY)
            .map(|op| Ok((op, supplied(op)?)))
            .collect::<Result<Vec<_>, String>>()?;
        let bytes: Vec<u8> = entries.iter().flat_map(|(_, e)| e.id.bytes()).collect();
        Ok(SuppliedSet {
            id: qlm_format::sha256_hex(&bytes),
            entries,
        })
    }

    /// The entry of `op` (None: not an operation a derivation can be offered).
    pub fn get(&self, op: AluOp) -> Option<&Invocable> {
        self.entries.iter().find(|e| e.0 == op).map(|e| &e.1)
    }

    /// The operation whose entry has content id `id`, if one does.
    pub fn op_of(&self, id: &[u8; 32]) -> Option<AluOp> {
        (self.entries.iter())
            .find(|e| &e.1.id.bytes() == id)
            .map(|e| e.0)
    }

    /// A content hash of the set (SHA-256 of its entries' ids, in operation order).
    pub fn id(&self) -> &str {
        &self.id
    }

    /// The operations, in order.
    pub fn ops(&self) -> impl Iterator<Item = AluOp> + '_ {
        self.entries.iter().map(|e| e.0)
    }
}

static SET: OnceLock<Result<SuppliedSet, String>> = OnceLock::new();

/// The supplied set, built on first use.
pub fn set() -> Result<&'static SuppliedSet, String> {
    SET.get_or_init(SuppliedSet::build)
        .as_ref()
        .map_err(Clone::clone)
}

/// What one application of a supplied operation gave: its value, or nothing, and whether a caller bound (the ALU's
/// result or work bits) refused it, as [`qlm_alu::ErrorClass::Resource`] does for a direct ALU call.
pub fn apply(op: &Invocable, a: &Value, b: &Value, alu: &Alu) -> (Option<Value>, bool) {
    // No allowance beyond the program's own: the execution is bounded by `min(work, allowance)` = the supplied
    // program's `work` ([`PRIMITIVE_STEPS`]) and by its declared step bound (max 6), and the ALU's bit limits
    // are the caller's `alu`. u64::MAX here hides no limit; it only adds none.
    match op
        .apply_outcome(&[a.clone(), b.clone()], alu, u64::MAX)
        .outcome
    {
        Outcome::Success(mut v) if v.len() == 1 => (v.pop(), false),
        Outcome::Exhausted(Limit::ResultBits | Limit::WorkBits) => (None, true),
        _ => (None, false),
    }
}

/// The binary ALU operation `op` as its one-node program ([`qlm_program::primitive`], built once, in [`set`]). Its id
/// is the program's content id; its domain is every value (the ALU's own refusals are the program's); its step allowance
/// covers the one node with room to spare (the node is one step whatever its arguments).
pub fn supplied(op: AluOp) -> Result<Invocable, String> {
    let program = alu_operation(op)?;
    let id = qlm_program::capability::id(&program)
        .map_err(|e| format!("supplied {}: {e:?}", op.name()))?;
    let c = Invocable {
        id,
        name: format!("supplied.{}", op.name()),
        op: program,
        domain: Domain::Any,
        work: PRIMITIVE_STEPS,
        store_bits: u64::MAX,
        contract: None,
    };
    c.check()?;
    Ok(c)
}

/// Applies the supplied binary operation `op` through its program, run by the one executor
/// ([`qlm_program::primitive::run`]): its
/// value, or the ALU's own refusal with the ALU's own text (exactly what a direct ALU call gave, so callers that report
/// it are unchanged). The one way the numeric read's mentions and the comparisons apply an ALU operation.
pub fn apply_op(op: AluOp, a: &Value, b: &Value, alu: &Alu) -> Result<Value, String> {
    let entry = set()?
        .get(op)
        .ok_or_else(|| format!("{} is not a supplied binary operation", op.name()))?;
    match run(&entry.op, &[a.clone(), b.clone()], alu).result {
        Ok(v) => Ok(v),
        Err(Refusal::Alu(e)) => Err(e.to_string()),
        Err(Refusal::Exec(e)) => Err(format!("{} {a} {b}: {e:?}", op.name())),
    }
}
