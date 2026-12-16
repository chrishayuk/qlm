//! Readout terms over named rows on the working graph (readout step 2): each term's row at a position is a dense row
//! of type `readout.term{i}` on the position's query node, the readout multiplies the row it reads there, and
//! replacing a row is an intervention.
//! - inspection: the terms' rows and contributions add up to the session's logits bit for bit;
//! - on the graph: every term's row is on the query node, equal to what the readout reads, at every position;
//! - intervention: a replaced row is what the readout multiplies; restoring the computed row restores the logits bit
//!   for bit; the next position is computed afresh from the story; refusals change nothing;
//! - reset: a new story's first rows are a fresh session's.

mod common;

use common::readout_terms::*;
use qlm_block::story::StoryError;
use qlm_block::*;
use qlm_wgraph::Mode;

fn bits(z: &[f64]) -> Vec<u64> {
    z.iter().map(|x| x.to_bits()).collect()
}

/// A decayed mean with an origin policy and a term filtered to the story's unseen outcomes.
fn origin_and_unseen(m: &Model) -> readout::rows::ReadoutRows {
    let mut both = decay_rows_from(
        m,
        readout::rows::OriginWeights::only(&["observed"]).unwrap(),
    );
    both.terms[1].target = readout::rows::Target::UnseenInStory;
    let v1 = both.v1();
    readout::rows::ReadoutRows::new(both.before, both.tables, both.terms, v1).unwrap()
}

/// The rows of the readout terms on the session's query node, read from the graph by type name.
fn rows_on_graph<M: std::ops::Deref<Target = Model> + Clone>(
    s: &StorySession<M>,
    n: usize,
) -> Vec<Vec<f64>> {
    let tg = s
        .token_graph_ref()
        .expect("readout terms run on the token graph");
    let g = tg.graph();
    let q = tg.query();
    (0..n)
        .map(|i| {
            let t = (g.borrow_mut().types).id(&format!("{}{i}", token_graph::READOUT_TERM));
            let row = g.borrow().dense(q, t).expect("written").to_vec();
            row
        })
        .collect()
}

/// Readout terms are inspectable (requirement 32 inspectability): at every position, each term's reading has the
/// row the term reads and its contribution after its filters, and the plain model's logits plus the contributions,
/// added in list order, are the session's logits bit for bit. Covers a lookup term, a decayed mean, a term filtered
/// to unseen outcomes, and an origin policy.
#[test]
fn readout_terms_are_read_out_and_add_up_to_the_logits_bit_for_bit() {
    let m = base_model();
    let both = origin_and_unseen(&m);
    let mut positions = 0;
    for rr in [filtered_rows(&m), decay_rows(&m), both] {
        let with = m.clone().with_readout_rows(Some(rr.clone())).unwrap();
        for story in stories(&m) {
            let mut a = StorySession::new(&with, Policy::Threshold, LIMITS).unwrap();
            let mut b = StorySession::new(&m, Policy::Threshold, LIMITS).unwrap();
            assert!(b.readout_terms().is_empty());
            for &y in story.iter().flatten() {
                let terms = a.readout_terms();
                assert_eq!(terms.len(), rr.terms.len());
                let mut z = b.base_logits();
                for (t, term) in terms.iter().zip(&rr.terms) {
                    assert_eq!(term.w.len(), t.row.len() * z.len(), "row width");
                    z.iter_mut()
                        .zip(&t.contribution)
                        .for_each(|(s, &c)| *s += c);
                }
                assert_eq!(bits(&a.base_logits()), bits(&z));
                // reading changes nothing
                assert_eq!(a.readout_terms(), terms);
                a.push_from(y, Mode::Observed).unwrap();
                b.push_from(y, Mode::Observed).unwrap();
                positions += 1;
            }
        }
    }
    assert!(positions > 0);
}

/// Every term's row at the next position is a named dense row on the position's query node (the sentence node at
/// a sentence's first position, else the token node before it), equal to the row the readout reads and the
/// inspection reports, at every position of every story, sentence ends included.
#[test]
fn each_terms_row_is_a_named_row_on_the_positions_query_node() {
    let m = base_model();
    let mut positions = 0;
    for rr in [
        filtered_rows(&m),
        decay_rows(&m),
        origin_and_unseen(&m),
        rows(&m),
    ] {
        let with = m.clone().with_readout_rows(Some(rr.clone())).unwrap();
        for story in stories(&m) {
            let mut a = StorySession::new(&with, Policy::Threshold, LIMITS).unwrap();
            for &y in story.iter().flatten() {
                let read = a.readout_rows().expect("a model with readout terms");
                assert_eq!(read.len(), rr.terms.len());
                assert_eq!(rows_on_graph(&a, rr.terms.len()), read);
                let inspected: Vec<_> = a.readout_terms().into_iter().map(|t| t.row).collect();
                assert_eq!(inspected, read);
                a.push_from(y, Mode::Observed).unwrap();
                positions += 1;
            }
            // the position after the story's last END
            assert_eq!(rows_on_graph(&a, rr.terms.len()), a.readout_rows().unwrap());
        }
    }
    assert!(positions > 0);
    // without readout terms: no rows, no row types
    let s = StorySession::new(&m, Policy::Threshold, LIMITS).unwrap();
    assert!(s.readout_rows().is_none());
}

/// An intervention replaces the terms' rows on the query node and the readout multiplies the replaced rows: the
/// logits are the plain model's plus the replaced rows' contributions, bit for bit. Restoring the computed rows
/// restores the logits bit for bit. After the next token the position is computed afresh from the story, so an
/// intervened session continues as an untouched one. Refused, with nothing changed: a model without readout terms, a
/// count or a width that is not the terms', a value that is not finite.
#[test]
fn an_intervention_replaces_a_terms_row_and_the_readout_reads_it() {
    let m = base_model();
    let mut changed = 0;
    for rr in [filtered_rows(&m), origin_and_unseen(&m)] {
        let with = m.clone().with_readout_rows(Some(rr.clone())).unwrap();
        for story in stories(&m) {
            let mut a = StorySession::new(&with, Policy::Threshold, LIMITS).unwrap();
            let mut b = StorySession::new(&with, Policy::Threshold, LIMITS).unwrap();
            let mut plain = StorySession::new(&m, Policy::Threshold, LIMITS).unwrap();
            for &y in story.iter().flatten() {
                let before = a.base_logits();
                let rows = a.readout_rows().unwrap();
                let mut new = rows.clone();
                new[1].iter_mut().for_each(|x| *x = 2.0 * *x + 0.25);
                a.set_readout_rows(&new).unwrap();
                assert_eq!(a.readout_rows().unwrap(), new);
                assert_eq!(rows_on_graph(&a, new.len()), new);
                // the readout reads the replaced rows
                let terms = a.readout_terms();
                assert_eq!(terms.iter().map(|t| t.row.clone()).collect::<Vec<_>>(), new);
                let mut z = plain.base_logits();
                for t in &terms {
                    z.iter_mut()
                        .zip(&t.contribution)
                        .for_each(|(s, &c)| *s += c);
                }
                let after = a.base_logits();
                assert_eq!(bits(&after), bits(&z));
                changed += usize::from(bits(&after) != bits(&before));
                // refusals change nothing
                assert!(a.set_readout_rows(&new[..1]).is_err());
                let mut wide = new.clone();
                wide[0].push(0.0);
                assert!(a.set_readout_rows(&wide).is_err());
                let mut bad = new.clone();
                bad[0][0] = f64::NAN;
                assert!(a.set_readout_rows(&bad).is_err());
                bad[0][0] = f64::INFINITY;
                assert!(a.set_readout_rows(&bad).is_err());
                assert_eq!(a.readout_rows().unwrap(), new);
                assert_eq!(bits(&a.base_logits()), bits(&after));
                // restoring the computed rows restores the logits
                a.set_readout_rows(&rows).unwrap();
                assert_eq!(bits(&a.base_logits()), bits(&before));
                // intervene again; the next position is computed afresh from the story
                a.set_readout_rows(&new).unwrap();
                a.push_from(y, Mode::Observed).unwrap();
                b.push_from(y, Mode::Observed).unwrap();
                plain.push_from(y, Mode::Observed).unwrap();
                assert_eq!(a.readout_rows(), b.readout_rows());
                assert_eq!(bits(&a.base_logits()), bits(&b.base_logits()));
            }
        }
    }
    assert!(changed > 0, "the interventions changed the logits");
    let mut p = StorySession::new(&m, Policy::Threshold, LIMITS).unwrap();
    assert!(matches!(
        p.set_readout_rows(&[]),
        Err(StoryError::Unsupported(_))
    ));
}

/// A reset begins a new story: its first position's rows are a fresh session's (the decayed sums start again), and
/// the new story's rows and logits are a fresh session's at every position, bit for bit.
#[test]
fn a_reset_writes_the_new_storys_first_rows() {
    let m = base_model();
    for rr in [decay_rows(&m), origin_and_unseen(&m)] {
        let with = m.clone().with_readout_rows(Some(rr.clone())).unwrap();
        let all = stories(&m);
        let mut a = StorySession::new(&with, Policy::Threshold, LIMITS).unwrap();
        for &y in all[0].iter().flatten() {
            a.push_from(y, Mode::Observed).unwrap();
        }
        a.reset().unwrap();
        let mut fresh = StorySession::new(&with, Policy::Threshold, LIMITS).unwrap();
        for &y in all[1].iter().flatten() {
            assert_eq!(a.readout_rows(), fresh.readout_rows());
            assert_eq!(
                rows_on_graph(&a, rr.terms.len()),
                fresh.readout_rows().unwrap()
            );
            assert_eq!(bits(&a.base_logits()), bits(&fresh.base_logits()));
            a.push_from(y, Mode::Observed).unwrap();
            fresh.push_from(y, Mode::Observed).unwrap();
        }
    }
}
