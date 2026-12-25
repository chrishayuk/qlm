//! Lower ordered uses and branch demands from the declared graph.
use super::*;
use crate::ModelLibrary;

use qlm_program::{
    graph::Memory,
    template::{Kind, Ref, Template},
};
use serde_json::Value as Json;

pub(super) const DAG: &str = "research-dependency-graph/2";
#[derive(Clone, Copy, Debug, serde::Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(super) enum View {
    Index,
    Link,
    Payload,
    Prefix,
    Value,
}
#[derive(serde::Deserialize, serde::Serialize, Clone)]
#[serde(deny_unknown_fields)]
pub(super) struct Declaration {
    pub layout: Layout,
    pub calls: Json,
    pub output: usize,
    pub constants: Vec<i64>,
    pub work: u64,
    pub store_bits: u64,
    pub policy: contract::Policy,
    pub gain_per_mille: u32,
}

#[derive(Clone)]
pub(super) struct Wire {
    pub observed_words: u32,
    pub(super) declared: usize,
    pub emit: bool,
    pub map: feedback::Map,

    pub choice: Option<choice::Choice>,
    pub(super) when: Option<bool>,
    pub operands: Vec<Ref>,
    pub to: String,
    pub from: String,
    pub link: bool,
    pub prefix: bool,
    pub frames: Vec<String>,
    pub guard_frames: Vec<String>,
    pub(super) constants: Vec<i64>,
    pub gain: f64,
    pub(super) parents: std::collections::BTreeMap<usize, (String, Id)>,

    pub(super) chain: Id,
}
impl Wire {
    pub(super) fn hash(&self, h: &mut ContentHasher) {
        h.text("observed-word-pairs-and-one-output/1");
        h.n(self.observed_words.into());
        h.f64(self.gain);
        self.map.hash(h);
        if let Some(choice) = self.choice {
            choice.hash(h);
        }
        h.text(DAG);
        {
            h.id(self.chain);
            h.text(&self.from);
            h.text(&self.to);
            h.n(self.constants.len() as u64);
            for c in &self.constants {
                h.n(*c as u64);
            }
        }
    }
    pub(super) fn bind(
        &self,
        input: Option<Value>,
        output: Option<Value>,
    ) -> Result<Vec<Value>, String> {
        self.operands
            .iter()
            .map(|r| {
                match r {
                    Ref::Input(_) => input.clone(),
                    Ref::Step { output: 0, .. } => output.clone(),
                    Ref::Constant(i) => self.constants.get(*i).copied().map(Value::int),
                    _ => None,
                }
                .ok_or_else(|| "unbound operand".into())
            })
            .collect()
    }
}

// Visit each call occurrence once, recursively following the sink's ordered
// inputs. Six steps bound both recursion and the number of live suppliers.
struct Plan {
    template: Template,
    roles: Vec<View>,
    choice: Option<choice::Choice>,
    positions: Vec<Option<usize>>,
}
fn ordered(
    d: &Declaration,
    views: &[View],
    select: Option<choice::Select>,
) -> Result<Plan, String> {
    use qlm_program::template::TemplateStep;
    let raw = Template::from_json(&d.calls)?;
    let n = raw.steps.len();
    if !(2..=6).contains(&n) {
        return Err("unsupported call count".into());
    }
    if views.len() != n {
        return Err("missing call view".into());
    }
    struct Order<'a> {
        source: &'a [TemplateStep],
        views: &'a [View],
        constants: usize,
        visiting: Vec<bool>,
        positions: Vec<Option<usize>>,
        steps: Vec<TemplateStep>,
        normalized: Vec<View>,
    }
    impl Order<'_> {
        fn visit(&mut self, i: usize) -> Result<usize, String> {
            let mut s = self.source.get(i).ok_or("dangling call")?.clone();
            if let Some(k) = self.positions[i] {
                return Ok(k);
            }
            if self.visiting[i] {
                return Err("dependency cycle".into());
            }
            self.visiting[i] = true;
            if s.kind != Kind::Invoke {
                return Err("invoke only".into());
            }

            for operand in &mut s.operands {
                match operand {
                    Ref::Input(0) => {}
                    Ref::Constant(k) if *k < self.constants => {}
                    Ref::Step { step, output: 0 } => {
                        *step = self.visit(*step)?;
                    }
                    _ => return Err("unsupported or unbound operand".into()),
                }
            }
            let k = self.steps.len();
            if k != 0 && s.operands.iter().any(|r| matches!(r, Ref::Input(_))) {
                return Err("unexpected second source".into());
            }
            let view = self.views[i];
            self.normalized.push(view);
            self.steps.push(s);
            self.positions[i] = Some(k);
            self.visiting[i] = false;
            Ok(k)
        }
    }
    let mut order = Order {
        source: &raw.steps,
        views,
        constants: d.constants.len(),
        visiting: vec![false; n],
        positions: vec![None; n],
        steps: vec![],
        normalized: vec![],
    };
    let choice = if let Some(s) = select {
        let test = order.visit(s.test)?;
        let yes = order.visit(d.output)?;
        let no = order.visit(s.otherwise)?;
        Some(choice::Choice { test, yes, no })
    } else {
        order.visit(d.output)?;
        None
    };
    if order.steps.len() != n {
        return Err("disconnected declarations".into());
    }
    Ok(Plan {
        template: Template { steps: order.steps },
        roles: order.normalized,
        choice,
        positions: order.positions,
    })
}
pub(super) fn lower(
    d: Declaration,
    library: &ModelLibrary,
    views: &[View],
    select: Option<choice::Select>,
    map: feedback::Map,
    observed_words: u32,
) -> Result<Vec<Bound>, String> {
    map.check(&d.layout)?;
    if !views.contains(&View::Link) || d.layout.mention + 2 >= d.layout.limit {
        return Err("invalid stream declaration".into());
    }
    if d.layout.limit != 24
        || d.constants.len() > 8
        || !(1..=8).contains(&d.work)
        || !(1..=65536).contains(&d.store_bits)
        || !(1..=1000).contains(&d.gain_per_mille)
    {
        return Err("unsupported limits or gain".into());
    }
    let Plan {
        template: t,
        roles,
        choice,
        positions,
    } = ordered(&d, views, select)?;
    // Compare computation using literal values. Keep the original slots in
    // the model, call identity and provenance. Never compare two different
    // occurrences by their materialised values.
    let mut keys = t.steps.clone();
    for step in &mut keys {
        for arg in &mut step.operands {
            if let Ref::Constant(k) = arg {
                let literal = d.constants.get(*k).ok_or("unbound constant")?;
                *k = d
                    .constants
                    .iter()
                    .position(|c| c == literal)
                    .ok_or("unbound constant")?;
            }
        }
    }
    let demands = choice.map(|c| c.demands(&t)).transpose()?;
    let payloads = roles.iter().filter(|r| **r == View::Payload).count();
    if roles.iter().filter(|r| **r == View::Index).count() != 1 || payloads == 0 {
        return Err("unknown or repeated memory role".into());
    }

    let mut id = t.id().map_err(|e| e.to_string())?;
    {
        // Template identity deliberately folds equivalent supplier contents.
        // Session identity also depends on ordered occurrence uses.
        let mut h = ContentHasher::new("research/normalized-uses/1");
        h.id(id);
        h.text(&qlm_format::canonical(&t.to_json()).map_err(|e| e.to_string())?);
        for v in &roles {
            h.text(match v {
                View::Index => "index",
                View::Payload => "payload",
                View::Link => "link",
                View::Value => "value",
                View::Prefix => projection::PREFIX,
            });
        }
        id = h.finish();
    }
    let mut ops: Vec<Bound> = Vec::new();
    let frames: Vec<_> = roles
        .iter()
        .enumerate()
        .filter(|(_, v)| **v == View::Link)
        .map(|(i, _)| node::pending(&choice::relation(i)))
        .collect();
    let mut guard_frames = vec![];
    {
        if let Some(c) = choice {
            // A changed guard must deliver a stimulus to the newly required
            // arm. Reject graphs needing independent control-only wake-ups.
            // Each bit names a concrete, normalized call, bounded above by six.
            if [c.test, c.yes, c.no]
                .iter()
                .any(|&i| !matches!(roles[i], View::Payload | View::Value | View::Prefix))
            {
                return Err("reference cannot be a decision or an output".into());
            }
            let mut inputs = Vec::<u8>::new();
            for (i, step) in t.steps.iter().enumerate() {
                let dependencies = step
                    .operands
                    .iter()
                    .filter_map(Ref::step)
                    .fold(0u8, |a, j| a | inputs[j]);
                if demands.as_ref().is_some_and(|d| d[i].is_some())
                    && (dependencies & inputs[c.test]) != inputs[c.test]
                {
                    return Err("arm needs independent control wake".into());
                }
                inputs.push(dependencies | if roles[i] == View::Link { 1u8 << i } else { 0 });
            }
            // Only an actual wait upstream of the test can explain
            // why an arriving sibling has no decision yet.
            for j in 0..=c.test {
                if inputs[c.test] & (1u8 << j) != 0 {
                    guard_frames.push(node::pending(&choice::relation(j)));
                }
            }
        }
        if !matches!(
            roles.last(),
            Some(View::Value | View::Payload | View::Prefix)
        ) {
            return Err("cannot emit an unmaterialised reference".into());
        }
        for (i, step) in keys.iter().enumerate() {
            if (0..i).any(|j| roles[j] == roles[i] && keys[j] == *step) {
                return Err("use shared producer edges".into());
            }
        }
    }
    let policy = d.policy.validate(d.store_bits)?;
    for (i, s) in t.steps.iter().enumerate() {
        let view = roles[i];
        if i == 0 && !matches!(s.operands.first(), Some(Ref::Input(0))) {
            return Err("ordinal query required".into());
        }
        let cap = if view != View::Value {
            if library.execution_contracts().is_some() {
                return Err("unsupported checked memory binding".into());
            }
            let cap = Invocable {
                id: s.op,
                name: s.op.to_string(),
                op: library.get(s.op).ok_or("missing read capability")?.clone(),
                domain: Domain::Any,
                work: d.work,
                store_bits: d.store_bits,
                contract: None,
            };
            cap.check_memory(Memory::ReadOnly)
                .map_err(|e| e.to_string())?;
            cap
        } else {
            library.invocable(s.op, &s.op.to_string(), Domain::Any, d.work, d.store_bits)?
        };
        if s.operands.len() != cap.arity() || cap.contract.is_some() || cap.op.outputs.len() != 1 {
            return Err("unsupported contract or arity".into());
        }
        if view != View::Value
            && (cap.op.memory != Memory::ReadOnly || !cap.op.graph.operations.is_empty())
        {
            return Err("read-only projection required".into());
        }
        if !matches!(view, View::Value | View::Prefix) {
            match (view, s.operands.as_slice()) {
                (View::Index, [Ref::Input(0), Ref::Constant(_)]) if i == 0 => {}
                (View::Payload | View::Link, [Ref::Step { step, output: 0 }, Ref::Constant(_)])
                    if matches!(roles[*step], View::Index | View::Link) => {}
                _ => return Err("unsupported address role".into()),
            }
        } else {
            if !s.operands.iter().any(|r| r.step().is_some())
                || s.operands
                    .iter()
                    .filter_map(Ref::step)
                    .any(|j| matches!(roles[j], View::Index | View::Link))
            {
                return Err("value call requires a materialised result".into());
            }
            if view == View::Value {
                cap.check().map_err(|e| format!("{e:?}"))?;
            }
        }
        let to = if view == View::Index {
            READY.to_string()
        } else if choice.is_none() && i + 1 == t.steps.len() {
            NEXT.to_string()
        } else {
            choice::relation(i)
        };
        let parent = s.operands.iter().find_map(Ref::step);
        let from = parent
            .map(|j| ops[j].wire.to.clone())
            .unwrap_or_else(|| START.into());
        let parents = s
            .operands
            .iter()
            .filter_map(Ref::step)
            .map(|j| (j, (ops[j].wire.to.clone(), ops[j].cap.id)))
            .collect();
        let parent = parent.map(|j| ops[j].cap.id);
        let when = demands.as_ref().and_then(|d| d[i]);
        let wire = Wire {
            declared: positions
                .iter()
                .position(|&n| n == Some(i))
                .ok_or("missing source call")?,
            observed_words,
            map,
            link: view == View::Link,
            prefix: view == View::Prefix,
            frames: frames.clone(),
            guard_frames: guard_frames.clone(),

            emit: i + 1 == t.steps.len(),
            choice,
            when,
            parents,

            operands: s.operands.clone(),
            from,
            to: to.clone(),
            constants: d.constants.clone(),
            gain: f64::from(d.gain_per_mille) / 1000.,
            chain: id,
        };
        contract::admit(&cap, view, policy)?;
        ops.push(Bound {
            policy,
            layout: d.layout.clone(),
            cap,
            parent,
            wire,
        });
    }
    Ok(ops)
}
