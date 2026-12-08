//! One step of the cycle: address capabilities, bind them to operands, execute, write.

use super::bind::BindTable;
use super::constant::is_constant;
#[cfg(doc)]
use super::keys::CountedKeys;
use crate::quantity::graph::{write_result, QuantityTypes};
use crate::quantity::{Domain, Transform};
use qlm_alu::{Alu, Value};
use qlm_program::capability::Id;
use qlm_program::exec::{call_one, Work};
use qlm_program::graph::Operation;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Graph, Mode, ModelRef, NodeKind, Provenance};

/// A capability offered to the cycle (and to the derivation enumeration, `crate::quantity::DeriveConfig`): its
/// identity, program, declared domain and every bound, stated by the caller. It is applied only to arguments in its
/// declared domain (where it was acquired and checked); outside it the application is refused, never guessed. The
/// identity is checked ([`Invocable::check`]): it must be the program's own content id, since it is the provenance
/// written on results.
#[derive(Clone, Debug, PartialEq)]
pub struct Invocable {
    pub id: Id,
    pub name: String,
    /// One output; any number of inputs.
    pub op: Operation,
    pub domain: Domain,
    /// Steps one execution may use.
    pub work: u64,
    pub store_bits: u64,
}

impl Invocable {
    pub fn check(&self) -> Result<(), String> {
        if self.op.outputs.len() != 1 || self.op.inputs.is_empty() || !self.op.is_valid() {
            return Err(format!(
                "{}: a capability with inputs and one output",
                self.name
            ));
        }
        if self.op.memory != qlm_program::graph::Memory::None {
            return Err(format!("{}: reads memory", self.name));
        }
        match qlm_program::capability::id(&self.op) {
            Ok(id) if id == self.id => Ok(()),
            _ => Err(format!(
                "{}: an id that is not the program's content id",
                self.name
            )),
        }
    }
    pub fn arity(&self) -> usize {
        self.op.inputs.len()
    }
    /// op(args) exactly, or None outside the domain, on failure, or past the work bound. The second value is
    /// true when the failure was the work bound (a resource refusal, as the ALU's).
    pub fn apply(&self, args: &[Value], alu: &Alu) -> (Option<Value>, bool) {
        if !args.iter().all(|a| self.domain.admits(a)) {
            return (None, false);
        }
        let mut w = Work::new(self.work);
        match call_one(&self.op, args, alu, self.store_bits, None, &mut w) {
            Ok(v) => (Some(v), false),
            Err(_) => (None, w.used >= self.work),
        }
    }

    /// The transformation a derivation records for it.
    pub fn transform(&self) -> Transform {
        Transform::Capability {
            id: self.id,
            name: self.name.clone(),
        }
    }
}

/// How a capability's input slots may be filled from the operands (engine requirement R11a).
///
/// Bindings are enumerated in lexicographic order of operand indices (slot 0 most significant), and
/// `max_bindings` bounds the number enumerated per capability in either mode; enumeration past it is refused.
/// - `Distinct`: k-permutations of distinct operands (n!/(n-k)! bindings); a k-input capability needs k operands.
/// - `WithRepetition`: every k-tuple, an operand in several slots (n^k bindings), so `square = multiply(x, x)` and
///   `double = add(x, x)` are expressible; one operand suffices. The distinct tuples come in the same relative
///   order as under `Distinct` (both are lexicographic), the repeated ones interleaved in their lexicographic place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bindings {
    Distinct,
    WithRepetition,
}

/// The step's bounds and switches.
#[derive(Clone, Debug, PartialEq)]
pub struct InvokeConfig {
    /// Capabilities considered, best first by the address, among those the state admits.
    pub top_caps: usize,
    /// Operands considered (refused beyond: the caller states the bound).
    pub max_operands: usize,
    /// Bindings enumerated per capability (refused beyond), in either [`Bindings`] mode.
    pub max_bindings: usize,
    /// Whether an operand may fill several slots of one binding.
    pub bindings: Bindings,
    /// An operand every binding must use (the previous step's result, to chain).
    pub require: Option<NodeId>,
    /// Write the candidates as Result nodes (off: the "graph writes disabled" control).
    pub write: bool,
}

/// A node a capability may read, with the features binding scores it by.
#[derive(Clone, Debug, PartialEq)]
pub struct Operand {
    pub node: NodeId,
    pub feats: Vec<String>,
}

/// One executed candidate of a step.
#[derive(Clone, Debug, PartialEq)]
pub struct StepCandidate {
    /// Index into the offered capabilities.
    pub cap: usize,
    /// The operand nodes bound to its slots, in slot order.
    pub operands: Vec<NodeId>,
    pub value: Value,
    /// Probability among the step's candidates.
    pub prob: f64,
    /// Its Result node, when written.
    pub node: Option<NodeId>,
}

/// Operand nodes of the graph carrying a value, in three groups, each in node order:
/// 1. Quantity nodes, features `kind:quantity`, `rank:<i>` (order among these);
/// 2. caller-declared constants ([`super::write_constant`]), features `kind:constant`, `constant:<value>`
///    (they take no rank, so declaring a constant leaves the quantities' features unchanged);
/// 3. Result nodes, features `kind:result`, `rank:result`;
///
/// each followed by `extra(node)`.
pub fn operands(
    g: &Graph,
    t: &QuantityTypes,
    extra: &dyn Fn(NodeId) -> Vec<String>,
) -> Vec<Operand> {
    let mut out = Vec::new();
    let quantities: Vec<NodeId> = (g.nodes_of(NodeKind::Quantity).into_iter())
        .filter(|&n| g.attr(n, t.value).is_some())
        .collect();
    for (i, &n) in quantities
        .iter()
        .filter(|&&n| !is_constant(g, n))
        .enumerate()
    {
        let mut feats = vec!["kind:quantity".to_string(), format!("rank:{i}")];
        feats.extend(extra(n));
        out.push(Operand { node: n, feats });
    }
    for &n in quantities.iter().filter(|&&n| is_constant(g, n)) {
        let v = g.attr(n, t.value).expect("filtered on a value");
        let mut feats = vec!["kind:constant".to_string(), format!("constant:{v}")];
        feats.extend(extra(n));
        out.push(Operand { node: n, feats });
    }
    for n in g.nodes_of(NodeKind::Result) {
        if g.attr(n, t.value).is_none() {
            continue;
        }
        let mut feats = vec!["kind:result".to_string(), "rank:result".to_string()];
        feats.extend(extra(n));
        out.push(Operand { node: n, feats });
    }
    out
}

/// Features of the typed state: how many quantities and results it holds (capped), and which
/// kinds of value. Caller-declared constants are not part of the problem's state and are not counted.
pub fn state_features(g: &Graph, t: &QuantityTypes) -> Vec<String> {
    let quantities: Vec<NodeId> = (g.nodes_of(NodeKind::Quantity).into_iter())
        .filter(|&n| !is_constant(g, n))
        .collect();
    let q = quantities.len();
    let r = g.nodes_of(NodeKind::Result).len();
    let mut f = vec![
        format!("state:quantities={}", q.min(4)),
        format!("state:results={}", r.min(2)),
    ];
    let vals = (quantities.into_iter())
        .chain(g.nodes_of(NodeKind::Result))
        .filter_map(|n| g.attr(n, t.value).cloned());
    let (mut b, mut ratio) = (false, false);
    for v in vals {
        match v {
            Value::Bool(_) => b = true,
            Value::Rat(_) => ratio = true,
            _ => {}
        }
    }
    if b {
        f.push("state:bool-values".into());
    }
    if ratio {
        f.push("state:ratio-values".into());
    }
    f
}

/// The bindings of `k` slots over `n` operands in lexicographic order (see [`Bindings`]), at most `limit`.
fn bindings(
    n: usize,
    k: usize,
    mode: Bindings,
    limit: usize,
    out: &mut Vec<Vec<usize>>,
) -> Result<(), String> {
    fn rec(
        n: usize,
        k: usize,
        reuse: bool,
        cur: &mut Vec<usize>,
        used: &mut [bool],
        out: &mut Vec<Vec<usize>>,
        limit: usize,
    ) -> bool {
        if cur.len() == k {
            if out.len() >= limit {
                return false;
            }
            out.push(cur.clone());
            return true;
        }
        for i in 0..n {
            if used[i] && !reuse {
                continue;
            }
            let was = used[i];
            used[i] = true;
            cur.push(i);
            let ok = rec(n, k, reuse, cur, used, out, limit);
            cur.pop();
            used[i] = was;
            if !ok {
                return false;
            }
        }
        true
    }
    let reuse = mode == Bindings::WithRepetition;
    if rec(
        n,
        k,
        reuse,
        &mut Vec::new(),
        &mut vec![false; n],
        out,
        limit,
    ) {
        Ok(())
    } else {
        Err(format!(
            "more than {limit} bindings of {k} slots over {n} operands"
        ))
    }
}

fn logsumexp(xs: &[f64]) -> f64 {
    let m = xs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    if !m.is_finite() {
        return m;
    }
    m + xs.iter().map(|x| (x - m).exp()).sum::<f64>().ln()
}

/// One step: given the address's log-scores of the capabilities (`address[i]` for `caps[i]`, from
/// any scorer: [`CountedKeys::log_posterior`] over graph features, or another), filter by arity,
/// domain and definedness, bind (`bind`), execute, and write. Candidates are returned most probable
/// first.
#[allow(clippy::too_many_arguments)]
pub fn invoke_step(
    g: &mut Graph,
    t: &QuantityTypes,
    goal: NodeId,
    caps: &[Invocable],
    address: &[f64],
    bind: &BindTable,
    ops: &[Operand],
    cfg: &InvokeConfig,
    alu: &Alu,
) -> Result<Vec<StepCandidate>, String> {
    if address.len() != caps.len() {
        return Err(format!(
            "{} address scores for {} capabilities",
            address.len(),
            caps.len()
        ));
    }
    if address.iter().any(|x| x.is_nan() || *x == f64::INFINITY) {
        return Err("an address score is NaN or +inf".into());
    }
    if cfg.write && g.kind(goal).is_none() {
        return Err(format!("goal {goal} is not a node"));
    }
    if ops.len() > cfg.max_operands {
        return Err(format!(
            "{} operands, at most {}",
            ops.len(),
            cfg.max_operands
        ));
    }
    for c in caps {
        c.check()?;
    }
    let values: Vec<Value> = (ops.iter())
        .map(|o| {
            g.attr(o.node, t.value)
                .cloned()
                .ok_or(format!("operand {} has no value", o.node))
        })
        .collect::<Result<_, _>>()?;
    let lp = address;
    let mut order: Vec<usize> = (0..caps.len()).collect();
    order.sort_by(|&a, &b| lp[b].total_cmp(&lp[a]).then(a.cmp(&b)));
    // (cap, binding, value, log P(cap) + log P(binding | cap))
    let mut cands: Vec<(usize, Vec<usize>, Value, f64)> = Vec::new();
    let mut taken = 0;
    for c in order {
        if taken >= cfg.top_caps {
            break;
        }
        let k = caps[c].arity();
        let enough = match cfg.bindings {
            Bindings::Distinct => k <= ops.len(),
            Bindings::WithRepetition => !ops.is_empty(),
        };
        // -inf: the caller masks the capability (not proposed).
        if !enough || lp[c] == f64::NEG_INFINITY {
            continue;
        }
        let mut perms = Vec::new();
        bindings(ops.len(), k, cfg.bindings, cfg.max_bindings, &mut perms)?;
        let mut mine: Vec<(Vec<usize>, Value, f64)> = Vec::new();
        for p in perms {
            if let Some(r) = cfg.require {
                if !p.iter().any(|&i| ops[i].node == r) {
                    continue;
                }
            }
            let args: Vec<Value> = p.iter().map(|&i| values[i].clone()).collect();
            let (Some(v), _) = caps[c].apply(&args, alu) else {
                continue;
            };
            let per: Vec<&[String]> = p.iter().map(|&i| ops[i].feats.as_slice()).collect();
            let s = bind.score(c, &per);
            if s == f64::NEG_INFINITY {
                continue; // the binding table excludes it
            }
            mine.push((p, v, s));
        }
        if mine.is_empty() {
            continue; // the state admits no binding: not proposed
        }
        taken += 1;
        let z = logsumexp(&mine.iter().map(|m| m.2).collect::<Vec<_>>());
        for (p, v, s) in mine {
            cands.push((c, p, v, lp[c] + s - z));
        }
    }
    let z = logsumexp(&cands.iter().map(|c| c.3).collect::<Vec<_>>());
    let mut out: Vec<StepCandidate> = (cands.into_iter())
        .map(|(cap, p, value, s)| StepCandidate {
            cap,
            operands: p.iter().map(|&i| ops[i].node).collect(),
            value,
            prob: (s - z).exp(),
            node: None,
        })
        .collect();
    out.sort_by(|a, b| b.prob.total_cmp(&a.prob).then(a.cap.cmp(&b.cap)));
    if cfg.write {
        let e = |e: qlm_wgraph::StateError| format!("{e:?}");
        // Every write is checked before the first, so a refusal leaves the graph unchanged.
        if let Some(c) = out.iter().find(|c| !c.prob.is_finite()) {
            return Err(format!("candidate probability {} is not finite", c.prob));
        }
        let widest = out.iter().map(|c| c.operands.len()).max().unwrap_or(0);
        // the current scope's budgets: inside a region, the region's
        let b = g.scope_budgets().map_err(e)?;
        if widest > b.max_edges {
            return Err(format!("{widest} operands, at most {} edges", b.max_edges));
        }
        g.room_for(out.len(), &[(goal, out.len())]).map_err(e)?;
        for c in &mut out {
            let cap = &caps[c.cap];
            let prov = Provenance {
                mode: Mode::Acquired,
                by: Some(ModelRef(cap.id.bytes())),
                op: cap.name.clone(),
            };
            let types = (t.value, t.derived_from);
            let n = write_result(g, types, c.value.clone(), &c.operands, prov).map_err(e)?;
            g.add_edge(goal, t.candidate, n, c.prob).map_err(e)?;
            c.node = Some(n);
        }
    }
    Ok(out)
}
