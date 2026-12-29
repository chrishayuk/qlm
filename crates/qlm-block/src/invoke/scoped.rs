//! Declared calls over a sealed observation scope and its live graph references.
//! Inputs, results and pending dependencies belong to the document.
use crate::state::{Graph, Mode, ModelRef, NodeKind, Provenance};
use crate::{
    compose::*,
    cycle::{
        identity::{resolve_checked, revision},
        selection::{names::DERIVED_FROM, EligibilityError, Empty, Visit},
        *,
    },
    invoke::Invocable,
    mix::Floor,
    Domain,
};
use qlm_alu::{NodeId as RefId, Value};
use qlm_program::store::{Address, StoreError};
use qlm_program::{capability::Id, exec::Work, template::ContentHasher};
use std::sync::Arc;
use GraphWrite as W;
use Place::{New, Node, Token};

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Layout {
    // The first address supplies a word. Each further address names an
    // editable relationship on an occurrence in this document.
    input: usize,
    mention: usize,
    start: u32,
    key: u32,
    limit: usize,
}
#[derive(Clone)]
/// A verified program use. Construction requires the complete model declaration.
pub struct Bound {
    layout: Layout,
    cap: Invocable,
    policy: qlm_program::exec::Projection,
    parent: Option<Id>,
    wire: wiring::Wire,
}
// Compare occurrence identities, including equal words. Complete the walk
// even on a mismatch so a malformed suffix keeps its original error priority.
// Callers reserve their existing whole-chain bound before reaching this check.
fn verified_order(g: &Graph) -> Result<bool, String> {
    let mut expected = g.token_nodes().iter();
    let matches = g
        .fold_tokens(true, |same, node| *same &= expected.next() == Some(&node))
        .map_err(|e| format!("{e:?}"))?;
    Ok(matches && expected.next().is_none())
}

mod choice;
mod consumer;
mod contract;
mod evidence;
mod feedback;
pub mod language;
mod node;
mod observed;
pub use evidence::{bounded_invocations, invocations};
mod opening;
mod projection;
mod state;
pub mod status;
mod stream;

mod wiring;
use state::*;
impl Bound {
    pub(crate) fn bind_limit(&mut self, n: usize) {
        self.layout.limit = self.layout.limit.min(n)
    }
    pub(crate) fn frames(&self) -> &[String] {
        &self.wire.frames
    }

    // A previous output closes this bounded projection. Its token remains
    // inspectable with its actual origin. It never opens a new assertion.
    fn require_open(&self, g: &Graph, v: &mut Visit<'_>) -> Result<(), String> {
        {
            charge(v, 2, 0)?;
            if let Some(&n) = g.token_nodes().last() {
                if !g.provenance(n).is_some_and(|p| p.mode == Mode::Observed) {
                    return Err("observed prefix already closed".into());
                }
            }
        }
        Ok(())
    }
    fn proposal(&self, word: usize) -> Result<(Selection, ReadProposal), String> {
        let p = ReadProposal::new(self.wire.gain, vec![(word, 1.)], Scale::Gate)
            .map_err(|e| format!("{e:?}"))?;
        let select = Selection {
            opens: Opens::Always,
            floor: Floor::None,
            empty: Empty::Skip,
        };
        Ok((select, p))
    }
    fn resolved_word(
        &self,
        g: &Graph,
        width: usize,
        v: &mut Visit<'_>,
    ) -> Result<Option<(usize, usize)>, String> {
        let mention = self.located(g, v)?.mention;
        if g.token_nodes().len() <= mention {
            return Ok(None);
        }
        charge(v, 3, 0)?;
        let q = place(g, mention)?;
        let mut checks = selection::Eligibility::new(g);
        if Self::waiting(g, q, &self.wire.frames, v, &mut checks)? {
            return Ok(None);
        }
        let answer = match self.wire.choice {
            Some(choice) => choice.selected(g, q, v, &mut checks)?,
            None => last(g, q, NEXT),
        };
        let Some(answer) = answer else {
            return Ok(None);
        };
        if checks
            .inspect(answer, v)
            .map_err(|e| format!("{e:?}"))?
            .is_some()
        {
            return Err("stale answer".into());
        }
        let word = usize::try_from(num(g, answer, VALUE)?).map_err(|_| "oversize output")?;
        if word >= width {
            return Err("graph output outside prediction support".into());
        }
        Ok(Some((answer, word)))
    }
}
impl Operator for Bound {
    fn content(&self) -> Id {
        let mut h = ContentHasher::new("graph-demand/1");
        h.id(self.cap.id);
        let l = &self.layout;
        for x in [
            l.input as u64,
            l.mention as u64,
            u64::from(l.start),
            l.key as u64,
            l.limit as u64,
            self.policy.limits.result_bits,
            self.policy.limits.work_bits,
            self.policy.trace_bits,
        ] {
            h.n(x);
        }
        self.wire.hash(&mut h);
        h.n(self.cap.work);
        h.n(self.cap.store_bits);
        if let Some(id) = self.parent {
            h.id(id);
        }
        h.finish()
    }
    fn derived_types(&self) -> Vec<String> {
        [
            START,
            SEAL,
            NEED,
            READY,
            NEXT,
            VALUE,
            INPUT,
            SPENT,
            TRACE,
            WANT,
            USED,
            stream::SUBJECT,
            stream::OBJECT,
            stream::ROLE,
            stream::PIN,
            opening::ANCHOR,
            opening::POSITION,
        ]
        .into_iter()
        .map(String::from)
        .chain((0..self.work()).map(projection::witness))
        .chain([self.wire.to.clone()])
        .chain(self.wire.frames.iter().cloned())
        .chain(self.wire.choice.map(|_| choice::CONDITION.into()))
        .chain((0..self.wire.operands.len()).map(|i| format!("scope.operand.{i}")))
        .collect()
    }
    fn work(&self) -> u64 {
        self.cap.work
    }
    fn physical(&self, _: &Graph) -> Physical {
        Physical::default()
    }
    fn accepts_evidence(
        &self,
        g: &Graph,
        origin: Option<Mode>,
        word: u32,
        width: usize,
        v: &mut Visit<'_>,
    ) -> Result<bool, String> {
        let words = self.wire.observed_words;
        if self.parent.is_none() {
            self.require_open(g, v)?;
        }
        match origin {
            Some(Mode::Observed) if word < words => Ok(true),
            Some(Mode::Observed) => Err("expected an observed lexical symbol".into()),
            Some(Mode::Statistical) => {
                // A prefix can have a distribution before its current pair is
                // complete. A generated symbol must never complete that pair.
                if self.parent.is_none() {
                    let mention = self.located(g, v)?.mention;
                    let n = g.token_nodes().len();
                    if n > mention && !(n - mention - 1).is_multiple_of(2) {
                        return Err("incomplete observation group".into());
                    }
                }
                if self.wire.emit && self.resolved_word(g, width, v)?.is_none() {
                    return Err("no resolved output".into());
                }
                Ok(false)
            }
            _ => Err("expected observation or statistical output".into()),
        }
    }
    fn needs_declaration(&self) -> bool {
        true
    }
    fn token_room(&self) -> (usize, usize) {
        (0, 8)
    }
    fn requirements(&self) -> (StepAllowance, u64) {
        (StepAllowance::STANDARD, 4)
    }
    fn settle_metered(
        &self,
        g: &Graph,
        _: usize,
        word: u32,
        v: &mut Visit<'_>,
    ) -> Result<Option<Settlement>, String> {
        if self.parent.is_some() {
            return Ok(None);
        }
        let len = g.token_nodes().len();
        let l = &self.located(g, v)?;
        if len >= l.limit {
            return Err("scope capacity".into());
        }
        let map = self.wire.map;
        {
            let writes = map.observe(g, l, word, v)?;
            let pair = map.stream;
            {
                if len < l.input || (len > l.mention && (len - l.mention - 1) % 2 == pair.object())
                {
                    charge(v, 2, 4)?;
                    let mut settlement = writes.unwrap_or(Settlement {
                        rows: vec![],
                        writes: vec![],
                    });
                    self.mark_opening(g, l, word, v, &mut settlement.writes)?;
                    settlement.writes.extend([
                        W::Node {
                            kind: NodeKind::Entity,
                            provenance: Provenance {
                                mode: Mode::Supplied,
                                by: Some(ModelRef(self.content().bytes())),
                                op: stream::ROLE.into(),
                            },
                        },
                        edge(Token, stream::ROLE, New(0)),
                        edge(New(0), DERIVED_FROM, Token),
                    ]);
                    return Ok(Some(settlement));
                }
            }
            Ok(writes)
        }
    }
    fn react(
        &self,
        g: &Graph,
        token: usize,
        delta: &AppliedWrites,
        v: &mut Visit<'_>,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Option<(Settlement, u64)>, String> {
        if self.wire.prefix || self.cap.op.memory == qlm_program::graph::Memory::None {
            return self.use_result(g, delta, v, cancel);
        }
        if let Some(parent) = self.parent {
            return self.read_node(g, parent, delta, v, cancel);
        }
        charge(v, delta.attrs.len() as u64, 0)?;
        if !delta
            .attrs
            .iter()
            .any(|(n, k, _)| *n == token && k == START)
        {
            return Ok(None);
        }
        self.read_index(g, token, v, cancel)
    }
    fn apply(&self, g: &Graph, a: usize, b: usize, row: &[f64]) -> Result<Output, String> {
        self.apply_metered(g, a, b, row, &mut |_, _| Ok(()))
    }
    fn apply_metered(
        &self,
        g: &Graph,
        _: usize,
        _: usize,
        row: &[f64],
        v: &mut Visit<'_>,
    ) -> Result<Output, String> {
        let unchanged = || Output {
            row: row.to_vec(),
            work: 0,
            counted: Physical::default(),
        };
        if !self.wire.emit {
            return Ok(unchanged());
        }
        self.require_open(g, v)?;
        let Some((_, word)) = self.resolved_word(g, row.len(), v)? else {
            return Ok(unchanged());
        };
        let (select, p) = self.proposal(word)?;
        Ok(Output {
            row: select.apply(row, Some(&p)).map_err(|e| e.to_string())?,
            work: 1,
            counted: Physical::default(),
        })
    }
}
