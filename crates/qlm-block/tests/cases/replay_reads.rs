//! A replay repeats what a read leaves on the graph and does not compute its distribution. Random histories of reads,
//! pushes, spelled words, refused requests and Token edits run on two sessions: one replays as the engine does, the
//! other computes every distribution again. They must agree exactly after every request, edits included, with one
//! declared difference: an edit is not refused because of a distribution that nobody asked for again.
use super::*;
use qlm_block::compose::edit_request::GraphEditRequest;
use qlm_block::compose::reconstruct::ReplayedReads;

type Session = ComposedSession<Arc<Model>>;

const HISTORIES: u64 = 16;
const REQUESTS: usize = 60;
/// Few enough that some histories fill the session.
const ROOM: usize = 32;

/// How a distribution past its work limit is refused.
const PAST_ITS_LIMIT: &str = "did not finish (Exhausted)";

/// Its scores depend on how many reads it has begun, so a replay that makes them in another order differs.
struct Counting(usize);
impl ReadPolicy for Counting {
    fn initial(&self) -> Box<dyn ReadPolicy> {
        Box::new(Counting(0))
    }
    fn begin(&mut self, _: &str) -> Result<(), String> {
        self.0 += 1;
        Ok(())
    }
}
impl DerivationPolicy for Counting {
    fn identity(&self) -> qlm_block::PolicyIdentity {
        qlm_block::PolicyIdentity::Caller
    }
    fn score(
        &mut self,
        _: &QuantityState,
        _: &[Derivation],
        new: Range<usize>,
    ) -> Result<Vec<f64>, qlm_block::PolicyError> {
        Ok(new.map(|i| -((i * self.0 % 5) as f64)).collect())
    }
}

/// A fixed sequence of numbers.
struct Draws(u64);
impl Draws {
    fn below(&mut self, n: usize) -> usize {
        self.0 = (self.0.wrapping_mul(6364136223846793005)).wrapping_add(1442695040888963407);
        (self.0 >> 33) as usize % n
    }
}

/// One request, by numbers that mean the same on both sessions.
#[derive(Clone, Debug)]
enum Request {
    Next,
    Base,
    Row,
    Push(u32),
    Scored(u32),
    Edit { token: usize, word: u32 },
}

fn draw(d: &mut Draws, s: &Session, m: &Model) -> Request {
    let v = s.spell().unwrap().vocab();
    let end = m.end() as u32;
    let words = [10, 11, 12, 13, 14, 20, 5, 7, 22, UNK, end, end, end, end];
    let id = match (s.spelling(), d.below(8)) {
        (true, 0..=3) => v.eow_id(),
        (true, _) => v.first_char_id() + d.below(v.n_sym()) as u32,
        (false, 0) => v.spell_id(),
        (false, _) => words[d.below(words.len())],
    };
    // mostly a word of a finished sentence, the only ones that take an edit; now and then any Token
    let tokens = s.document().tokens();
    let finished = tokens.iter().rposition(|&t| t == end).unwrap_or(0);
    let plain = (0..finished).filter(|&i| ![end, UNK].contains(&tokens[i]));
    let targets: Vec<usize> = match d.below(6) {
        0 => (0..tokens.len()).collect(),
        _ => plain.collect(),
    };
    match d.below(10) {
        0 | 1 => Request::Next,
        2 => Request::Base,
        3 => Request::Row,
        4 => Request::Scored(id),
        5 | 6 if !targets.is_empty() => Request::Edit {
            token: targets[d.below(targets.len())],
            word: [5, 7, 20, 22][d.below(4)],
        },
        _ => Request::Push(id),
    }
}

/// What a request answered, every number by its bits.
fn answer(s: &mut Session, r: &Request) -> String {
    let bits = |x: Vec<f64>| x.into_iter().map(f64::to_bits).collect::<Vec<_>>();
    match *r {
        Request::Next => format!("{:?}", s.next_log_probs().map(bits)),
        Request::Base => format!("{:?}", s.base_log_probs().map(bits)),
        Request::Row => format!("{:?}", s.position_row("block.x").map(|x| x.map(bits))),
        Request::Push(id) => format!("{:?}", s.push_unscored_from(id, Mode::Observed)),
        Request::Scored(id) => {
            format!("{:?}", s.push_from(id, Mode::Observed).map(f64::to_bits))
        }
        Request::Edit { token, word } => {
            let node = s.document().graph().token_nodes()[token];
            let edit = GraphEditRequest::TokenSet { node, token: word }.at(s.epoch());
            format!("{:?}", s.apply_graph_edit(edit))
        }
    }
}

/// The whole graph, its type names in order, the log and the record.
fn assert_equal(a: &Session, b: &Session, at: &str) {
    let (g, h) = (a.document().graph(), b.document().graph());
    assert_eq!(g.first_difference(&h, &|_| false), None, "{at}");
    let names = |g: &qlm_block::state::Graph| -> Vec<String> {
        (0..g.types.len())
            .map(|t| g.types.name(t as _).to_string())
            .collect()
    };
    assert_eq!(names(&g), names(&h), "{at}");
    assert_eq!(g.open_regions(), h.open_regions(), "{at}");
    assert!(a.transitions().eq(b.transitions()), "{at}");
    assert_eq!(a.record().to_string(), b.record().to_string(), "{at}");
    // A replay that computes leaves the last position's distribution cached, and the next read of it uncounted. One
    // that does not has it computed, and counted, when it is asked for. So `a`, which replays without computing, never
    // reports less work.
    let (x, y) = (a.step_costs(), b.step_costs());
    assert!(x.applications >= y.applications && x.work >= y.work, "{at}");
    assert!(x.nodes_read_bound >= y.nodes_read_bound, "{at}");
    assert_eq!(x.held_bound_peak, y.held_bound_peak, "{at}");
}

fn start(c: &Composition, m: &Arc<Model>, how: ReplayedReads) -> Session {
    let policy = Some(Box::new(Counting(0)) as _);
    let mut s = (c.session_with(m.clone(), Policy::Threshold, ROOM, policy)).unwrap();
    s.replay_reads(how);
    s
}

#[test]
fn a_replay_without_distributions_equals_one_that_computes_them() {
    let m = model();
    let c = composition(&m, params(&m, 0.0));
    let (mut edits, mut refused, mut spelled, mut past_limit) = (0, 0, 0, 0);
    for history in 0..HISTORIES {
        let mut d = Draws(history);
        let mut a = start(&c, &m, ReplayedReads::Ready);
        let mut b = start(&c, &m, ReplayedReads::Computed);
        for i in 0..REQUESTS {
            let r = draw(&mut d, &a, &m);
            let at = format!("history {history}, request {i}: {r:?}");
            let said = answer(&mut a, &r);
            let computed = answer(&mut b, &r);
            if said != computed && matches!(r, Request::Edit { .. }) {
                // The one declared difference: in the edited text a distribution that was read once is past its
                // work limit. Computing it again refuses the whole edit. The engine takes the edit, and refuses that
                // distribution if it is asked for.
                // Where both refuse, the engine got further first.
                assert!(computed.contains(PAST_ITS_LIMIT), "{at}: {computed}");
                past_limit += 1;
                if said.starts_with("Ok") {
                    break;
                }
                continue;
            }
            assert_eq!(said, computed, "{at}");
            assert_equal(&a, &b, &at);
            let ok = !said.starts_with("Err");
            edits += usize::from(ok && matches!(r, Request::Edit { .. }));
            refused += usize::from(!ok);
            spelled += usize::from(a.spelling());
        }
        assert_eq!(a.replay_difference().unwrap(), None, "history {history}");
    }
    // the histories hold what the comparison is about
    assert!(
        edits > HISTORIES as usize && refused > 0 && spelled > 0,
        "{edits} {refused} {spelled} {past_limit}"
    );
}

#[test]
fn a_replay_that_skips_a_read_is_found() {
    let m = model();
    let c = composition(&m, params(&m, 0.0));
    let mut s = start(&c, &m, ReplayedReads::Skipped);
    s.push_unscored_from(20, Mode::Observed).unwrap();
    s.next_log_probs().unwrap();
    assert!(!matches!(s.replay_difference(), Ok(None)));
    s.replay_reads(ReplayedReads::Ready);
    assert_eq!(s.replay_difference().unwrap(), None);
}
