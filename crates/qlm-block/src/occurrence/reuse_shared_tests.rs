//! What the declared evaluator shares and where it stops: the declarations a read evaluates for one subject read
//! each distinct quantity once, and a count is walked only as far as some declaration tells counts apart. Every
//! value is the one the whole walk gives; only the edges followed fall.
use super::tests::{base, document, gated, END, UNKNOWN_ID, WIDTH};
use super::*;
use crate::declared::{Keep, Origin, Path as Walk, Quantity, Reach, Shape, Step, When};
use crate::lexical::FORM;
use qlm_wgraph::StateError;

/// The named sentence bins and the products built on them: one quantity, read seven times.
const BINNED: [Path; 7] = [
    Path::SameSentence,
    Path::Gap1,
    Path::Gap2,
    Path::Gap3To4,
    Path::RaritySameSentence,
    Path::RarityGap1,
    Path::BaseLogpSameSentence,
];

/// The value a declaration has from the exact count `n` of its sentence quantity, the inputs read as they are.
fn expected(f: &Feature, n: u64, frame: &Frame<'_>, s: &Subject) -> Outcome {
    match &f.of {
        Quantity::Product(a, b) => match (expected(a, n, frame, s), expected(b, n, frame, s)) {
            (Outcome::Value(x), Outcome::Value(y)) => f.shape.of_real(x * y),
            _ => Outcome::Absent,
        },
        Quantity::Measure { .. } => f.shape.of_count(n),
        _ => frame.value(f, s).unwrap(),
    }
}

fn bits(o: &[Outcome]) -> Vec<Option<u64>> {
    let one = |o: &Outcome| match o {
        Outcome::Value(v) => Some(v.to_bits()),
        Outcome::Absent => None,
    };
    o.iter().map(one).collect()
}

/// On generated documents, at every position and for every candidate: the seven values together, and each alone,
/// equal bit for bit what the exact count of sentences gives them. Together they follow one edge to the use's
/// sentence and at most five along the sentences (the widest bin, three to four, tells five from four and no
/// more); the exact count follows one for every later sentence, and each alone as far as its own bin tells apart.
#[test]
fn the_sentence_bins_share_one_walk_that_stops_where_they_stop_telling_counts_apart() {
    let declarations: Vec<Feature> = BINNED.iter().map(|p| p.declaration().unwrap()).collect();
    let Quantity::Measure {
        reach,
        pick,
        measure,
    } = &declarations[0].of
    else {
        panic!("SameSentence is a measure at the latest use")
    };
    let exact = Feature::new(
        Quantity::Measure {
            reach: reach.clone(),
            pick: pick.clone(),
            measure: measure.clone(),
        },
        Shape::Identity,
    );
    let shared = Shared::of(&declarations);
    assert_eq!(shared.len(), 7);
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = |bound: u64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state % bound
    };
    let (mut values, mut stopped, mut saved) = (0, 0, 0);
    for _ in 0..400 {
        let length = 1 + next(16) as usize;
        // words 0..2, the unknown word and END, END as often as all three words
        let ids: Vec<u32> = (0..length)
            .map(|_| match next(7) {
                w @ 0..=2 => w as u32,
                3 => UNKNOWN_ID,
                _ => END,
            })
            .collect();
        for k in 0..=ids.len() {
            let d = document(&ids[..k]);
            let g = d.graph();
            let frame = Frame::read(&g, &[FORM], &[], WIDTH, 16, None).unwrap();
            let groups: Vec<NodeId> = frame.groups().map(|(node, _)| node).collect();
            for node in groups {
                let s = Subject {
                    node: Some(node),
                    rarity: Some(1.5),
                    base: Some(-0.75),
                    native_odds: None,
                };
                let spent = |f: &dyn Fn() -> Vec<Outcome>| {
                    let before = frame.followed();
                    let found = f();
                    (found, frame.followed() - before)
                };
                let (count, full) = spent(&|| vec![frame.value(&exact, &s).unwrap()]);
                let Outcome::Value(n) = count[0] else {
                    panic!("a candidate has a latest use")
                };
                let n = n as u64;
                assert_eq!(full as u64, 1 + n);
                let want: Vec<Outcome> = declarations
                    .iter()
                    .map(|f| expected(f, n, &frame, &s))
                    .collect();
                let (together, edges) = spent(&|| frame.values(&shared, &s).unwrap());
                assert_eq!(bits(&together), bits(&want), "{:?} at {k}", &ids[..k]);
                assert_eq!(edges as u64, 1 + n.min(5));
                for (f, w) in declarations.iter().zip(&want) {
                    let (alone, edges) = spent(&|| vec![frame.value(f, &s).unwrap()]);
                    assert_eq!(bits(&alone), bits(&[*w]));
                    let bin = |shape: Shape| shape.enough().unwrap();
                    let own = match &f.of {
                        Quantity::Product(_, b) => bin(b.shape),
                        _ => bin(f.shape),
                    };
                    assert_eq!(edges as u64, 1 + n.min(own));
                }
                values += 1;
                stopped += usize::from(n > 5);
                saved += 7 * full - edges;
            }
        }
    }
    assert!(values > 1000 && stopped > 50, "{values} {stopped}");
    println!(
        "{values} candidates, {stopped} stopped before the open sentence, {saved} edges saved"
    );
}

/// A bin walks only as far as it tells counts apart, and is refused only when that is more than its bound: one
/// step may follow as many edges as there are Tokens (six here). A count with every value told apart needs all
/// seven edges and is refused; a bin that tells apart up to two, or up to five, needs three or six and is read;
/// one that tells apart up to six needs seven and is refused. Read together, each quantity is walked as far as
/// its furthest reader needs, so the whole is refused exactly when one of them alone is.
#[test]
fn a_bin_is_refused_only_when_what_it_tells_apart_needs_more_than_its_bound() {
    const PART: &str = "test.part";
    let d = document(&[1, 0, 2, 1, 0, 1]);
    let found = gated(&[(Input::NativeOdds, 1.0)], &[(Path::Uses2, 0.5)]);
    let forms: Vec<NodeId> = found
        .read(&d.graph(), &base())
        .unwrap()
        .candidates
        .iter()
        .map(|c| c.form)
        .collect();
    {
        let mut g = d.graph_mut();
        let part = g.types.id(PART);
        let tokens = g.token_nodes().to_vec();
        // the first form is a whole of seven nodes: the six Tokens and the second form
        for &whole in tokens.iter().chain([&forms[1]]) {
            g.add_edge(forms[0], part, whole, 1.0).unwrap();
        }
    }
    let g = d.graph();
    let parts = Walk::new(Origin::Subject, vec![Step::out(PART)]);
    let walks = [&parts];
    let frame = Frame::read(&g, &[FORM], &walks, WIDTH, 6, None).unwrap();
    let s = Subject {
        node: Some(forms[0]),
        ..Subject::default()
    };
    let of = |shape| Feature::new(Quantity::Count(Reach::Path(parts.clone())), shape);
    let within = |lo, hi| Shape::Within { lo, hi: Some(hi) };
    let over = Err(ReadError::Graph(StateError::Budget("path links")));
    let read = |f: &Feature| {
        let before = frame.followed();
        (frame.value(f, &s), frame.followed() - before)
    };
    assert_eq!(read(&of(Shape::Identity)).0, over);
    assert_eq!(read(&of(within(1, 2))), (Ok(Outcome::Value(0.0)), 3));
    assert_eq!(
        read(&of(Shape::Within { lo: 3, hi: None })),
        (Ok(Outcome::Value(1.0)), 3)
    );
    assert_eq!(read(&of(within(0, 5))), (Ok(Outcome::Value(0.0)), 6));
    assert_eq!(read(&of(within(0, 6))).0, over);
    // together: the furthest reader decides
    let (narrow, wide) = (of(within(1, 2)), of(within(0, 5)));
    let fits = Shared::of([&narrow, &wide]);
    assert_eq!(frame.values(&fits, &s), Ok(vec![Outcome::Value(0.0); 2]));
    let exact = of(Shape::Identity);
    let refused = Shared::of([&narrow, &exact]);
    assert_eq!(frame.values(&refused, &s), over.map(|o| vec![o]));
}

/// A bin over a path with tests walks the whole path: which reached nodes pass is not known until each is tested, so
/// the walk cannot stop where the bin stops telling counts apart. Here the one node that passes is the last of seven
/// reached, and a bin that tells zero from one or more still counts it.
#[test]
fn a_bin_over_a_path_with_tests_is_not_stopped_before_the_nodes_that_pass() {
    const PART: &str = "test.part";
    const MARK: &str = "test.mark";
    let d = document(&[1, 0, 2, 1, 0, 1]);
    let found = gated(&[(Input::NativeOdds, 1.0)], &[(Path::Uses2, 0.5)]);
    let forms: Vec<NodeId> = found
        .read(&d.graph(), &base())
        .unwrap()
        .candidates
        .iter()
        .map(|c| c.form)
        .collect();
    {
        let mut g = d.graph_mut();
        let (part, mark) = (g.types.id(PART), g.types.id(MARK));
        let tokens = g.token_nodes().to_vec();
        for &whole in tokens.iter().chain([&forms[1]]) {
            g.add_edge(forms[0], part, whole, 1.0).unwrap();
        }
        // only the second form, reached last, passes the test
        g.add_edge(forms[1], mark, forms[0], 1.0).unwrap();
    }
    let g = d.graph();
    let mut marked = Walk::new(Origin::Subject, vec![Step::out(PART)]);
    marked.keep.push(Keep {
        steps: vec![Step::out(MARK)],
        when: When::Meets,
        of: None,
    });
    let walks = [&marked];
    let frame = Frame::read(&g, &[FORM], &walks, WIDTH, 32, None).unwrap();
    let s = Subject {
        node: Some(forms[0]),
        ..Subject::default()
    };
    let of = |shape| Feature::new(Quantity::Count(Reach::Path(marked.clone())), shape);
    assert_eq!(
        frame.value(&of(Shape::Identity), &s),
        Ok(Outcome::Value(1.0))
    );
    let any = of(Shape::Within { lo: 1, hi: None });
    assert_eq!(frame.value(&any, &s), Ok(Outcome::Value(1.0)));
    assert_eq!(
        frame.values(&Shared::of([&any]), &s),
        Ok(vec![Outcome::Value(1.0)])
    );
}
