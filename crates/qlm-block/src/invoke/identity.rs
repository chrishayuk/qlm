//! An offer is more specific than a program. A retained execution under a
//! contract must also establish the contract and the actual integer arguments
//! and answer. Keep both separate from the program id in a learned template.
use super::Invocable;
use crate::cycle::{DefinitionError, GraphWrite, Place};
use qlm_alu::{BigInt, Value};
use qlm_program::{capability::Id, template::ContentHasher};
use qlm_wgraph::Graph;

/// A v1 checked execution over integer inputs and one integer output.
/// As with provenance, this is evidence on the graph, not authentication
/// against a writer able to forge arbitrary graph records.
pub(crate) const CHECKED: &str = "invoke.checked.v1";

pub(crate) const PRODUCER: &str = "invoke.producer.v1";

impl Invocable {
    /// Identity of the original producer, distinct from each later use.
    pub(crate) fn producer(offer: Id) -> GraphWrite {
        GraphWrite::Attr {
            at: Place::New(0),
            name: PRODUCER.into(),
            value: Value::Int(BigInt::from_signed_bytes_be(&offer.bytes())),
        }
    }

    pub(crate) fn checked_offer(&self) -> Result<Id, DefinitionError> {
        self.check()?;
        self.offer_id()
            .ok_or_else(|| DefinitionError::CapabilityShape {
                name: self.name.clone(),
            })
    }

    /// The offered definition including execution limits and reporting name.
    /// The address score is external to the definition.
    pub(crate) fn offer_id(&self) -> Option<Id> {
        let mut h = ContentHasher::new("qlm.invoke.offer/1");
        h.id(self.id);
        h.id(qlm_program::capability::execution_id(&self.op).ok()?);
        h.text(&self.name);
        h.text(self.domain.name());
        h.n(self.work);
        h.n(self.store_bits);
        if let Some(p) = &self.contract {
            h.id(Id::from_bytes(p.id.bytes()));
        }
        Some(h.finish())
    }

    fn evidence(&self, args: &[Value], value: &Value) -> Option<Value> {
        let p = self.contract.as_ref()?;
        let mut h = ContentHasher::new(CHECKED);
        h.id(Id::from_bytes(p.id.bytes()));
        h.n(args.len() as u64);
        for v in args.iter().chain([value]) {
            h.text(&v.to_string());
        }
        Some(Value::Int(BigInt::from_signed_bytes_be(
            &h.finish().bytes(),
        )))
    }

    pub(crate) fn check_write(&self, args: &[Value], value: &Value) -> Option<GraphWrite> {
        Some(GraphWrite::Attr {
            at: Place::New(0),
            name: CHECKED.into(),
            value: self.evidence(args, value)?,
        })
    }

    pub(crate) fn reuse_check(&self, g: &Graph, n: usize, args: &[Value], value: &Value) -> bool {
        let stored = g.types.get(CHECKED).and_then(|ty| g.attr(n, ty));
        (self.contract.is_none() || matches!(value, Value::Int(_)))
            && stored == self.evidence(args, value).as_ref()
    }
}
