//! A model-declared numerical envelope. Work is cumulative over a demand
//! and its retry. Store and trace are simultaneous, per-attempt capacities.
use super::*;
use qlm_program::{
    exec::{self, BitLimits, ExecError, Failure, Projection},
    graph::{Action, Control, Next},
};
use qlm_step::{Instr, Operand, StepError};

#[derive(Clone, Copy, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Policy {
    domain: DomainPolicy,
    result_bits: u64,
    work_bits: u64,
    trace_bits: u64,
}
#[derive(Clone, Copy, serde::Deserialize, serde::Serialize)]
enum DomainPolicy {
    #[serde(rename = "integer-and-node/1")]
    IntegerAndNode,
}
impl Policy {
    pub(super) fn validate(self, store_bits: u64) -> Result<Projection, String> {
        if !(1..=4096).contains(&self.result_bits)
            || !(1..=8192).contains(&self.work_bits)
            || !(1..=65536).contains(&self.trace_bits)
        {
            return Err("unsupported graph numerical bounds".into());
        }
        Ok(Projection {
            limits: BitLimits {
                result_bits: self.result_bits,
                work_bits: self.work_bits,
                store_bits,
            },
            trace_bits: self.trace_bits,
        })
    }
}

/// A deferred node read is an indivisible transport. A larger program can
/// read a closed projection, but it cannot publish a partial machine state.
pub(super) fn admit(cap: &Invocable, view: wiring::View, policy: Projection) -> Result<(), String> {
    if cap.op.data > 64
        || cap.op.constants.len() > 64
        || cap.op.graph.nodes.len() > 128
        || !cap.op.graph.operations.is_empty()
        || cap.op.constants.iter().any(|v| !matches!(v, Value::Int(_)))
    {
        return Err("unsupported graph call frame".into());
    }
    if !matches!(view, wiring::View::Link | wiring::View::Payload) {
        return Ok(());
    }
    let [node] = cap.op.graph.nodes.as_slice() else {
        return Err("node view requires one read".into());
    };
    let Action::Instr(Instr::Read {
        addr: Operand::Reg(src),
        dst,
    }) = &node.action
    else {
        return Err("expected a direct node read".into());
    };
    // Even identical destinations still evaluate a comparison. A suspended
    // transport cannot promise a comparison of a late reference and an integer.
    let stops = matches!(node.control, Control::Always(Some(Next::Halt)));
    if cap.op.inputs.first() != Some(src) || cap.op.outputs.as_slice() != [*dst] || !stops {
        return Err("unbound node read".into());
    }
    if view == wiring::View::Link && (cap.work < 2 || policy.trace_bits < 128) {
        return Err("no room for a demand and its retry".into());
    }
    Ok(())
}

pub(super) enum Read {
    Complete(Value),
    Missing(Address),
}
pub(super) struct Record {
    pub result: Read,
    pub bits: u64,
}
impl Bound {
    pub(super) fn call_read(
        &self,
        args: &[Value],
        work: &mut Work,
        read: impl FnMut(&Address) -> Option<Value>,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Record, String> {
        if args
            .iter()
            .any(|v| !matches!(v, Value::Int(_) | Value::Ref(_)))
        {
            return Err("invalid graph operand".into());
        }
        let attempt = self
            .policy
            .call(&self.cap.op, args, work, read, cancel)
            .map_err(|e| format!("{e:?}"))?;
        let result = match attempt.outcome {
            Ok(mut vs) if vs.len() == 1 => Read::Complete(vs.remove(0)),
            Err(Failure::Execution(ExecError::Step(StepError::Store(StoreError::Unset {
                address,
            })))) => Read::Missing(address),
            other => return Err(format!("read failed {other:?}")),
        };
        Ok(Record {
            result,
            bits: attempt.trace_bits,
        })
    }

    pub(super) fn call_value(
        &self,
        args: &[Value],
        cancel: &dyn Fn() -> bool,
    ) -> Result<(Value, u64, u64), String> {
        if args.iter().any(|v| !matches!(v, Value::Int(_))) {
            return Err("expected integer operands".into());
        }
        let mut work = Work::new(self.cap.work);
        let trace = self
            .policy
            .call_pure(&self.cap.op, args, &mut work, cancel)
            .map_err(|e| format!("{e:?}"))?;
        let mut values = trace
            .outcome
            .map_err(|e| format!("consumer refused {e:?}"))?;
        if values.len() != 1 || !matches!(values[0], Value::Int(_)) {
            return Err("invalid graph value result".into());
        }
        let bits = trace.trace_bits;
        Ok((values.remove(0), work.used, bits))
    }
}
impl Bound {
    /// Graph and offer identity plus the exact producing use. Never accept
    /// machine state or a program counter from the holder of a demand.
    pub(super) fn seal(&self, q: usize, producer: usize, target: RefId) -> Value {
        let mut h = ContentHasher::new("graph-demand/seal/1");
        h.id(self.content());
        h.n(q as u64);
        h.n(producer as u64);
        h.n(target.0);
        Value::Int(qlm_alu::BigInt::from_bytes_be(
            qlm_alu::BigInt::from(1).sign(),
            &h.finish().bytes(),
        ))
    }

    pub(super) fn retry_fits(&self, args: &[Value], work: Work) -> Result<(), String> {
        use qlm_step::{record_bits, Site};
        use qlm_store::{Location, Write};
        // All references have the same storage width. Account a successful
        // read and its HALT without fetching the future target.
        let op = &self.cap.op;
        let Value::Ref(target) = args[0] else {
            return Err("missing role".into());
        };
        let width = Value::Ref(target);
        let read = record_bits(
            &[
                (Site::Reg(op.inputs[0]), width.clone()),
                (Site::Mem(Address::Node(target)), width.clone()),
            ],
            &[Write {
                to: Location::Reg(op.outputs[0]),
                value: width.clone(),
            }],
        );
        let trace = read + record_bits(&[], &[]);
        let mut frame = vec![Value::int(0); op.data];
        for (reg, x) in op.inputs.iter().zip(args) {
            frame[reg.0] = x.clone();
        }
        frame[op.outputs[0].0] = width;
        let bits = frame
            .iter()
            .chain(&op.constants)
            .map(qlm_store::size_bits)
            .sum::<u64>();
        if work.used >= work.limit
            || exec::allowance(op, args) < 2
            || trace > self.policy.trace_bits
            || bits > self.policy.limits.store_bits
        {
            return Err("insufficient capacity for a node retry".into());
        }
        Ok(())
    }
}
