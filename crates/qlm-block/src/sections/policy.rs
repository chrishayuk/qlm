//! The parameters of a derivation policy, by name, and what they mean. [`super::ReadTemplates`] says which of them the
//! engine's scorer reads.
use super::{bad, Result};
use serde_json::Value;

/// One learned parameter: a vector or a table, by rows.
#[derive(Clone, Debug, PartialEq)]
pub struct Parameter {
    pub shape: Vec<usize>,
    pub data: Vec<f64>,
}

/// A named policy's parameters and their description.
#[derive(Clone, Debug, PartialEq)]
pub struct ReadPolicySection {
    /// The name a policy is registered under (e.g. "numop/fec6c71").
    pub name: String,
    /// What the parameters mean: strings, integers, flags (no reals).
    pub description: Value,
    /// The parameters by name, in order.
    pub params: Vec<(String, Parameter)>,
}

/// What [`ReadPolicySection::content_id`] hashes, and how.
pub const READ_POLICY_ID_SEMANTICS: &str =
    "qlm.read_policy.id/1: name, description (canonical JSON), each parameter's name, shape and f64 bits in order";

impl ReadPolicySection {
    /// The policy's content id: its name, what its parameters mean, and every parameter exactly. The id a read under
    /// the engine's own scorer reports ([`crate::cycle::DerivationPolicy::content_id`]).
    pub fn content_id(&self) -> qlm_program::capability::Id {
        let mut h = qlm_program::template::ContentHasher::new(READ_POLICY_ID_SEMANTICS);
        h.text(&self.name);
        h.text(&self.description.to_string());
        h.n(self.params.len() as u64);
        for (name, a) in &self.params {
            h.text(name);
            h.n(a.shape.len() as u64);
            for &s in &a.shape {
                h.n(s as u64);
            }
            h.n(a.data.len() as u64);
            for &x in &a.data {
                h.f64(x);
            }
        }
        h.finish()
    }
}

fn has_real(v: &Value) -> bool {
    match v {
        Value::Number(n) => !(n.is_u64() || n.is_i64()),
        Value::Array(a) => a.iter().any(has_real),
        Value::Object(o) => o.values().any(has_real),
        _ => false,
    }
}

impl ReadPolicySection {
    pub fn check(&self) -> Result<()> {
        if self.name.is_empty() {
            return bad("a read policy needs a name");
        }
        if has_real(&self.description) {
            return bad("the read policy's description holds a real (use a decimal string)");
        }
        let mut names: Vec<&str> = self.params.iter().map(|(n, _)| n.as_str()).collect();
        names.sort_unstable();
        let ok =
            |n: &str| !n.is_empty() && n.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
        if names.iter().any(|n| !ok(n)) || names.windows(2).any(|w| w[0] == w[1]) {
            return bad("read policy parameter names: distinct, [A-Za-z0-9_]+");
        }
        if let Some((n, _)) =
            (self.params.iter()).find(|(_, a)| a.data.iter().any(|x| !x.is_finite()))
        {
            return bad(format!("read policy parameter {n} is not finite"));
        }
        let fills = |a: &Parameter| a.shape.iter().product::<usize>() == a.data.len();
        if let Some((n, _)) = self.params.iter().find(|(_, a)| !fills(a)) {
            return bad(format!("read policy parameter {n} does not fill its shape"));
        }
        Ok(())
    }

    /// A parameter by name.
    pub fn param(&self, name: &str) -> Option<&Parameter> {
        self.params.iter().find(|(n, _)| n == name).map(|(_, a)| a)
    }
}
