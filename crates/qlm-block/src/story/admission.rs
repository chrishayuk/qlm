//! **Admission of a story's sentences to its readers** (engine requirement 14).
//!
//! A story session holds two readers of earlier sentences: the story read ([`super::StoryRead`])
//! and the story memory ([`super::StoryMemory`]). Under a [`StoryAdmission`] each sees only the
//! completed sentences its [`Admission`] admits, as if the others had never been in the story:
//! - the story read takes its window, and numbers its distances, over the admitted sentences;
//! - the memory's counts, triggers, "previous sentence" and opening test are over the admitted
//!   sentences.
//!
//! The sentence in progress is always visible to both, whatever its origin. A sentence is
//! admitted or not when its END is taken.
//!
//! **Origin.** Every token comes with the [`Mode`] that produced it. A sentence is of the mode of
//! its last token that was not [`Mode::Observed`], and observed only if all of it was: a prompt
//! the model continued is not an observation.
//!
//! **Where it is kept.** On the graph path, only on the graph: a completed sentence is its Sentence
//! node, its mode that node's provenance and its words the Token nodes after it, read when a reader
//! needs them. The array path has no graph and keeps its own record.

use super::{IndexMismatch, StoryLimits, StoryState};
use crate::state::NodeId;
use crate::state::{Graph, Mode};
use crate::story::{Admission, Admit};
use crate::token_graph::TokenGraph;
use serde_json::{json, Map, Value};

/// Per reader, what it admits (`None`: every sentence).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StoryAdmission {
    pub story_read: Option<Admission>,
    pub memory: Option<Admission>,
}

impl StoryAdmission {
    /// From [`StoryAdmission::to_json`]'s form; a reader not given admits every sentence.
    pub fn from_json(v: &Value) -> Result<StoryAdmission, String> {
        let mut out = StoryAdmission::default();
        for (reader, rules) in v.as_object().ok_or("an admission policy is an object")? {
            let slot = match reader.as_str() {
                "story_read" => &mut out.story_read,
                "memory" => &mut out.memory,
                r => return Err(format!("unknown reader {r:?} (story_read, memory)")),
            };
            if rules.is_null() {
                continue;
            }
            let rule = |(mode, admit): (&String, &Value)| {
                let m = Mode::from_name(mode).ok_or_else(|| format!("unknown mode {mode:?}"))?;
                match (admit.as_u64(), admit.as_str()) {
                    (Some(n), _) => Ok((m, Admit::Last(n as usize))),
                    (_, Some("all")) => Ok((m, Admit::All)),
                    _ => Err(format!("a rule is \"all\" or a count, not {admit}")),
                }
            };
            let rules = rules.as_object().ok_or("a reader's rules are an object")?;
            *slot = Some(Admission::new(
                rules.iter().map(rule).collect::<Result<_, String>>()?,
            )?);
        }
        Ok(out)
    }

    /// `{"story_read": RULES, "memory": RULES}`: per mode `"all"` or a count, `null` for a reader
    /// that admits every sentence.
    pub fn to_json(&self) -> Value {
        let rules = |a: &Option<Admission>| {
            let a = a.as_ref()?;
            let rule = |m: Mode| match a.rule(m)? {
                Admit::All => Some((m.name().to_string(), json!("all"))),
                Admit::Last(n) => Some((m.name().to_string(), json!(n))),
            };
            Some(
                Mode::ALL
                    .into_iter()
                    .filter_map(rule)
                    .collect::<Map<_, _>>(),
            )
        };
        json!({"story_read": rules(&self.story_read), "memory": rules(&self.memory)})
    }
}

/// A completed sentence.
enum Completed {
    /// Its Sentence node.
    Node(NodeId),
    /// Array path: its mode and its words (END excluded).
    Array(Mode, Vec<usize>),
}

/// The Token nodes of the words of the sentence at node `s` (END excluded).
fn word_nodes(g: &Graph, s: NodeId, end: usize) -> Vec<NodeId> {
    let mut tokens = g
        .sentence_order(s)
        .expect("completed sentence")
        .into_owned();
    tokens.retain(|&n| g.token(n) != Some(end as _));
    tokens
}

impl Completed {
    fn mode(&self, g: Option<&Graph>) -> Mode {
        match self {
            Completed::Array(mode, _) => *mode,
            Completed::Node(s) => {
                let p = g.and_then(|g| g.provenance(*s));
                p.expect("a completed sentence's node").mode
            }
        }
    }

    fn words(&self, g: Option<&Graph>, end: usize) -> Vec<usize> {
        match self {
            Completed::Array(_, words) => words.clone(),
            Completed::Node(s) => {
                let g = g.expect("the sentence's graph");
                let word = |&n: &NodeId| g.token(n).expect("a token node") as usize;
                word_nodes(g, *s, end).iter().map(word).collect()
            }
        }
    }
}

/// The story as its readers see it under an admission policy. The methods that read completed
/// sentences take the story's token graph (`None` on the array path).
pub(super) struct AdmittedStory {
    policy: StoryAdmission,
    window: usize,
    /// The completed sentences, oldest first.
    done: Vec<Completed>,
    /// The story memory's state, and the sentences folded into it.
    memory: StoryState,
    folded: Vec<usize>,
}

impl AdmittedStory {
    /// An empty story whose story read reaches back `window` admitted sentences.
    pub(super) fn new(
        policy: StoryAdmission,
        end: usize,
        limits: StoryLimits,
        window: usize,
    ) -> Self {
        AdmittedStory {
            policy,
            window,
            done: Vec::new(),
            memory: StoryState::new(end, limits),
            folded: Vec::new(),
        }
    }

    pub(super) fn policy(&self) -> &StoryAdmission {
        &self.policy
    }

    pub(super) fn memory(&self) -> &StoryState {
        &self.memory
    }

    /// Equal counts do not establish that the same sentence positions supplied them.
    pub(super) fn same_memory(&self, other: &Self) -> bool {
        self.folded == other.folded && self.memory.same_story(&other.memory)
    }

    fn eligible(&self, policy: &Option<Admission>, g: Option<&Graph>) -> Vec<usize> {
        match policy {
            None => (0..self.done.len()).collect(),
            Some(p) => p.eligible(&self.done.iter().map(|s| s.mode(g)).collect::<Vec<_>>()),
        }
    }

    /// The sentences the story read may read, oldest first.
    fn read(&self, g: Option<&Graph>) -> impl Iterator<Item = &Completed> {
        let mut e = self.eligible(&self.policy.story_read, g);
        e.drain(..e.len().saturating_sub(self.window));
        e.into_iter().map(|i| &self.done[i])
    }

    /// Those sentences' words (END excluded).
    pub(super) fn recent(&self, tg: Option<&TokenGraph>) -> Vec<Vec<usize>> {
        let g = tg.map(TokenGraph::graph);
        let g = g.as_ref().map(|g| g.borrow());
        let (g, end) = (g.as_deref(), self.memory.end());
        self.read(g).map(|s| s.words(g, end)).collect()
    }

    /// Those sentences' words as their Token nodes (none on the array path).
    pub(super) fn nodes(&self, g: &Graph) -> Vec<NodeId> {
        let mut out = Vec::new();
        for s in self.read(Some(g)) {
            if let Completed::Node(s) = s {
                out.extend(word_nodes(g, *s, self.memory.end()));
            }
        }
        out
    }

    /// Resolve admission again from sentence provenance before comparing counts.
    /// Replaying the cached positions would let a stale fold certify itself.
    pub(super) fn rebuilt_memory(
        &self,
        g: &Graph,
        current: &[usize],
    ) -> Result<StoryState, IndexMismatch> {
        let eligible = self.eligible(&self.policy.memory, Some(g));
        if eligible != self.folded {
            return Err(IndexMismatch::Memory);
        }
        let (end, limits) = (self.memory.end(), self.memory.limits());
        let folded = (eligible.iter())
            .flat_map(|&i| self.done[i].words(Some(g), end).into_iter().chain([end]));
        StoryState::of_tokens(
            end,
            limits,
            self.memory.kept(),
            folded.chain(current.iter().copied()),
        )
        .map_err(IndexMismatch::MemoryNotAStory)
    }

    /// Takes a word of the sentence in progress, which the story has accepted.
    pub(super) fn word(&mut self, tok: usize) {
        self.memory.push(tok).expect("within the story's limits");
    }

    /// Closes the sentence in progress, of mode `mode`, whose END the story has accepted and (on
    /// the graph path) whose nodes and their provenance are written. Returns whether the memory's
    /// completed sentences changed (its sentence terms are unchanged otherwise).
    pub(super) fn close(&mut self, mode: Mode, tg: Option<&TokenGraph>) -> bool {
        let new = self.done.len();
        self.done.push(match tg {
            Some(tg) => Completed::Node(tg.sentence()),
            None => Completed::Array(mode, self.memory.current().to_vec()),
        });
        let g = tg.map(TokenGraph::graph);
        let g = g.as_ref().map(|g| g.borrow());
        let g = g.as_deref();
        let now = self.eligible(&self.policy.memory, g);
        if now == self.folded {
            self.memory.discard_sentence();
            return false;
        }
        let (end, limits) = (self.memory.end(), self.memory.limits());
        if now.split_last() == Some((&new, &self.folded)) {
            self.memory.push(end).expect("within the story's limits");
        } else {
            // a sentence folded earlier is no longer admitted: fold the admitted ones afresh
            self.memory = StoryState::new(end, limits);
            for &i in &now {
                for w in self.done[i].words(g, end).into_iter().chain([end]) {
                    self.memory.push(w).expect("within the story's limits");
                }
            }
        }
        self.folded = now;
        true
    }

    pub(super) fn reset(&mut self) {
        let (end, limits) = (self.memory.end(), self.memory.limits());
        *self = AdmittedStory::new(self.policy.clone(), end, limits, self.window);
    }
}
