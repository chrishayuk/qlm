//! A contract resolved against its program: the contract of the program and, for each program it calls, the
//! resolved contract its `calls` names, in the order of the program's operations. Built once, so that a checked
//! execution looks nothing up and hashes nothing at a call.

use super::{Contract, ContractError, ContractId, Contracts};
use crate::capability::id;
use crate::graph::{Operation, MAX_DEPTH};

/// See the module documentation. `nested[k]` is for the program's operation number `k`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    pub id: ContractId,
    pub contract: Contract,
    pub nested: Vec<Plan>,
}

impl Plan {
    /// The plan of `contract` for `op`: `contract` is in `contracts` and is a contract for `op`
    /// ([`Contract::check`]), and so, at every depth, is the contract each caller names for each program it
    /// calls (never "whichever accepts").
    pub fn new(
        contracts: &Contracts,
        contract: ContractId,
        op: &Operation,
    ) -> Result<Plan, ContractError> {
        Plan::level(contracts, contract, op, MAX_DEPTH)
    }

    fn level(
        contracts: &Contracts,
        contract: ContractId,
        op: &Operation,
        depth: usize,
    ) -> Result<Plan, ContractError> {
        if depth == 0 {
            return Err(ContractError::TooDeep);
        }
        let c = (contracts.get(contract)).ok_or(ContractError::Unresolved(contract))?;
        c.check(op)?;
        let mut nested = Vec::new();
        for o in &op.graph.operations {
            let program = id(o).map_err(ContractError::Operation)?;
            // `check` has shown that `calls` names it
            let Some(inner) = c.calls.get(&program) else {
                return Err(ContractError::Calls {
                    missing: vec![program],
                    extra: Vec::new(),
                });
            };
            nested.push(Plan::level(contracts, *inner, o, depth - 1)?);
        }
        Ok(Plan {
            id: contract,
            contract: c.clone(),
            nested,
        })
    }
}
