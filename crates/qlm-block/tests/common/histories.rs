//! Random histories of requests on a composed session, against the engine's own contract for a replay: after a Token
//! edit the session is what a new session is that was given the same requests with the edited words. The new session
//! computes every distribution it is asked for, and a replay does not.
use qlm_block::compose::edit_request::GraphEditRequest;
use qlm_block::compose::graph_edit::NODE_MARK;
use qlm_block::compose::ComposedSession;
use qlm_block::state::{Graph, Mode};
use qlm_block::Model;
use std::ops::Deref;

/// How evidence is refused at a position that was read. An edit forgets that it was.
const ALREADY_READ: &str = "AlreadyRead";

/// How a distribution past its work limit is refused.
pub const PAST_ITS_LIMIT: &str = "did not finish (Exhausted)";

/// Refusals of a word edit that a new session given the edited words does not make: the log would have another number of
/// transitions, because the edit adds or removes the read a push makes at a word start, or a Token would be said by
/// another author.
const NOT_REALIGNED: [&str; 3] = [
    "transition count changed",
    "transition kind or anchor changed",
    "said/author",
];

/// How many requests apart the session is compared with its own replay, which costs the whole history.
const REPLAY_EVERY: usize = 5;

/// What the requests are drawn from.
pub struct Plan {
    pub histories: u64,
    pub requests: usize,
    /// The words that are pushed and the words that edits write, as often as they are listed.
    pub pushed: Vec<u32>,
    pub written: Vec<u32>,
    pub end: u32,
    /// The stand-in of a spelled word, which no edit takes.
    pub unknown: Option<u32>,
    /// A row a caller may ask for.
    pub row: &'static str,
}

/// How often each case came up.
#[derive(Debug, Default)]
pub struct Seen {
    pub word_edits: usize,
    pub link_edits: usize,
    pub refused: usize,
    pub spelled: usize,
    pub evidence: usize,
    /// Edits that left a read in the log whose distribution the edited words cannot afford.
    pub unaffordable: usize,
    /// Histories that ended because the edited session reached a work limit before the new one.
    pub limit_first: usize,
    /// Comparisons of the whole graph, and of the Tokens alone ([`assert_same_tokens`]).
    pub whole: usize,
    pub tokens: usize,
}

/// One request, by numbers that mean the same on both sessions.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Request {
    Next,
    Evidence,
    Base,
    Row,
    Push(u32),
    Scored(u32),
    Word { token: usize, word: u32 },
    Link { token: usize, attached: bool },
}

impl Request {
    fn reads(self) -> bool {
        matches!(self, Self::Next | Self::Evidence | Self::Base | Self::Row)
    }
}

/// A fixed sequence of numbers.
struct Draws(u64);
impl Draws {
    fn below(&mut self, n: usize) -> usize {
        self.0 = (self.0.wrapping_mul(6364136223846793005)).wrapping_add(1442695040888963407);
        (self.0 >> 33) as usize % n
    }
    fn of<T: Copy>(&mut self, from: &[T]) -> T {
        from[self.below(from.len())]
    }
}

/// An accepted request, and the Token that a push of a word made.
type Accepted = (Request, Option<usize>);

pub struct Check<'a, M: Deref<Target = Model> + Clone> {
    pub plan: Plan,
    pub new: &'a dyn Fn() -> ComposedSession<M>,
}

impl<M: Deref<Target = Model> + Clone> Check<'_, M> {
    fn draw(&self, d: &mut Draws, s: &ComposedSession<M>) -> Request {
        let p = &self.plan;
        let id = match s.spell().map(|x| x.vocab()) {
            Some(v) if s.spelling() => match d.below(8) {
                0..=3 => v.eow_id(),
                _ => v.first_char_id() + d.below(v.n_sym()) as u32,
            },
            Some(v) if d.below(8) == 0 => v.spell_id(),
            _ => d.of(&p.pushed),
        };
        // mostly a word of a finished sentence, the only ones that take an edit; now and then any Token
        let tokens = s.document().tokens();
        let finished = tokens.iter().rposition(|&t| t == p.end).unwrap_or(0);
        let plain = (0..finished).filter(|&i| tokens[i] != p.end && Some(tokens[i]) != p.unknown);
        let targets: Vec<usize> = match d.below(6) {
            0 => (0..tokens.len()).collect(),
            _ => plain.collect(),
        };
        match d.below(12) {
            0 | 1 => Request::Next,
            2 => Request::Base,
            3 => Request::Row,
            4 => Request::Evidence,
            5 => Request::Scored(id),
            6 | 7 if !targets.is_empty() => Request::Word {
                token: d.of(&targets),
                word: d.of(&p.written),
            },
            8 if !targets.is_empty() => Request::Link {
                token: d.of(&targets),
                attached: d.below(2) == 0,
            },
            _ => Request::Push(id),
        }
    }

    /// What a request answered, every number by its bits. `Err`: refused.
    fn answer(&self, s: &mut ComposedSession<M>, r: Request) -> Result<Vec<u64>, String> {
        let bits = |x: Vec<f64>| x.into_iter().map(f64::to_bits).collect::<Vec<_>>();
        let node = |s: &ComposedSession<M>, token: usize| s.document().graph().token_nodes()[token];
        let edit = |s: &mut ComposedSession<M>, e: GraphEditRequest| {
            let e = e.at(s.epoch());
            let e = s.apply_graph_edit(e);
            e.map(|_| Vec::new()).map_err(|e| format!("{e:?}"))
        };
        match r {
            Request::Next => s.next_log_probs().map(bits),
            Request::Evidence => {
                (s.next_with_evidence().map(|x| bits(x.0))).map_err(|e| format!("{e:?}"))
            }
            Request::Base => s.base_log_probs().map(bits),
            Request::Row => s
                .position_row(self.plan.row)
                .map(|x| x.map(bits).unwrap_or_default()),
            Request::Push(id) => s.push_unscored_from(id, Mode::Observed).map(|_| Vec::new()),
            Request::Scored(id) => s.push_from(id, Mode::Observed).map(|x| vec![x.to_bits()]),
            Request::Word { token, word } => {
                let node = node(s, token);
                edit(s, GraphEditRequest::TokenSet { node, token: word })
            }
            Request::Link { token, attached } => {
                let token = node(s, token);
                edit(s, GraphEditRequest::FormLink { token, attached })
            }
        }
    }

    /// A new session given `history`, and which of its reads the words cannot afford.
    fn given(&self, history: &[Accepted]) -> Result<(ComposedSession<M>, Vec<usize>), String> {
        let (mut s, mut unaffordable) = ((self.new)(), Vec::new());
        for (i, (r, _)) in history.iter().enumerate() {
            let mut said = self.answer(&mut s, *r);
            if said.as_ref().is_err_and(|e| e == ALREADY_READ) {
                said = self.answer(&mut s, Request::Next);
            }
            match said {
                Ok(_) => {}
                Err(e) if r.reads() && e.contains(PAST_ITS_LIMIT) => unaffordable.push(i),
                Err(e) => return Err(format!("request {i}, {r:?}: {e}")),
            }
        }
        Ok((s, unaffordable))
    }

    pub fn run(&self) -> Seen {
        let mut seen = Seen::default();
        for seed in 0..self.plan.histories {
            self.history(seed, &mut seen);
        }
        seen
    }

    fn history(&self, seed: u64, seen: &mut Seen) {
        let mut d = Draws(seed);
        let mut live = (self.new)();
        let mut history: Vec<Accepted> = Vec::new();
        // the session given the edited words, once there was an edit
        let mut other: Option<ComposedSession<M>> = None;
        // whether an edit left the form of a word that nothing holds any more: the new session never had it
        let mut retired = false;
        for i in 0..self.plan.requests {
            let r = self.draw(&mut d, &live);
            let at = format!("history {seed}, request {i}: {r:?}");
            let before = live.document().tokens().len();
            let said = self.answer(&mut live, r);
            seen.refused += usize::from(said.is_err());
            seen.spelled += usize::from(live.spelling());
            seen.evidence += usize::from(r == Request::Evidence && said.is_ok());
            if let Request::Word { token, word } = r {
                let mut edited = history.clone();
                let push = edited.iter_mut().find(|h| h.1 == Some(token));
                if let Some((Request::Push(id) | Request::Scored(id), _)) = push {
                    *id = word;
                }
                match &said {
                    Ok(_) => {
                        let (s, unaffordable) =
                            self.given(&edited).unwrap_or_else(|e| panic!("{at}: {e}"));
                        seen.word_edits += 1;
                        seen.unaffordable += usize::from(!unaffordable.is_empty());
                        (history, other) = (edited, Some(s));
                    }
                    // beside those, a replay refuses only what the edited words themselves refuse
                    Err(e) if e.contains("Reconstruct") => {
                        let known = NOT_REALIGNED.iter().any(|x| e.contains(x));
                        assert!(known || self.given(&edited).is_err(), "{at}: {e}")
                    }
                    Err(_) => {}
                }
            } else {
                if let Some(s) = &mut other {
                    let mut expected = self.answer(s, r);
                    // an edit forgets that this position was read, and the new session was asked for that read
                    if said.is_ok() && expected.as_ref().is_err_and(|e| e == ALREADY_READ) {
                        expected = self.answer(s, Request::Next);
                    }
                    // An edited session can reach a work limit before a new one does, whichever way it replays its
                    // reads: its graph also holds what its edits left. Nothing more can be compared then.
                    if expected.is_ok() && said.as_ref().is_err_and(|e| e.contains(PAST_ITS_LIMIT))
                    {
                        seen.limit_first += 1;
                        return;
                    }
                    let worded =
                        |x: &Result<Vec<u64>, String>| x.clone().map_err(|e| unnumbered(&e));
                    assert_eq!(worded(&said), worded(&expected), "{at}");
                }
                if said.is_ok() {
                    seen.link_edits += usize::from(matches!(r, Request::Link { .. }));
                    let made = live.document().tokens().len() > before;
                    history.push((r, made.then_some(before)));
                }
            }
            if let Some(s) = &other {
                let (a, b) = (live.document().graph(), s.document().graph());
                retired |= a.len() != b.len();
                match retired {
                    false => assert_same(&a, &b, &at),
                    true => assert_same_tokens(&a, &b, &at),
                }
                *(if retired {
                    &mut seen.tokens
                } else {
                    &mut seen.whole
                }) += 1;
            }
            // the live session computed what it was asked for since the last edit: its own replay must agree
            if i % REPLAY_EVERY == 0 || i + 1 == self.plan.requests {
                assert_eq!(live.replay_difference().unwrap(), None, "{at}");
            }
        }
    }
}

/// A refusal without the node ids and the places in the log it names: an edited session holds other nodes and transitions.
fn unnumbered(refusal: &str) -> String {
    refusal.chars().filter(|c| !c.is_ascii_digit()).collect()
}

/// The whole graph and its type names in order, but for the mark that an edit leaves.
fn assert_same(a: &Graph, b: &Graph, at: &str) {
    assert_eq!(a.first_difference(b, &|n| n == NODE_MARK), None, "{at}");
    let names = |g: &Graph| -> Vec<String> {
        let all = (0..g.types.len()).map(|t| g.types.name(t as _).to_string());
        all.filter(|n| n != NODE_MARK).collect()
    };
    assert_eq!(names(a), names(b), "{at}");
}

/// Every dense row of every Token and its word, by name: for graphs that number their other nodes differently.
fn assert_same_tokens(a: &Graph, b: &Graph, at: &str) {
    assert_eq!(a.token_nodes().len(), b.token_nodes().len(), "{at}");
    let rows = |g: &Graph, n| -> Vec<(String, Vec<u64>)> {
        let all = (0..g.types.len()).filter_map(|t| {
            let row = g.dense(n, t as _)?.iter().map(|x| x.to_bits()).collect();
            Some((g.types.name(t as _).to_string(), row))
        });
        let mut all: Vec<_> = all.collect();
        all.sort();
        all
    };
    for (&n, &m) in a.token_nodes().iter().zip(b.token_nodes()) {
        assert_eq!(a.token(n), b.token(m), "{at}");
        assert_eq!(rows(a, n), rows(b, m), "{at}");
    }
}
