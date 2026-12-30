//! A repository that holds several models, and what other writers and stopped ones leave in it.
use super::{
    small::{bits, model, publish},
    tools::{provenance, with_property, Dir},
};
use knotrail::{
    ordered2::{commit, Durability, Failure, Graph, Repository, Store, Value},
    Error, Pin,
};
use qlm_block::saved::{
    self,
    revision::{look, open_to_edit, Revision},
    schema::{label, MAIN, MODEL_ID},
    Refusal,
};

/// A distance prior of the base model.
const PRIOR: &str = "distance_1";

/// The commit that changes one number of the model at `from`.
fn next(store: &Store<'_>, from: Pin, to: f64) -> knotrail::ordered2::Commit {
    let s = Revision::new(Graph::open(store, from).unwrap());
    let edit = with_property(&s, MODEL_ID, PRIOR, Value::Float(to));
    commit(store, &[from], &[edit]).unwrap()
}

#[test]
fn a_changed_model_is_another_revision_and_the_first_one_stays() {
    let dir = Dir::new("history");
    let first = publish(&dir.file());
    let second = {
        let (mut to, store) = open_to_edit(&dir.file()).unwrap();
        to.publish(MAIN, &next(&store, first, 9.0), &[]).unwrap()
    };
    assert_ne!(first, second);
    let (was, now) = (
        saved::open(&dir.file(), first).unwrap().model,
        saved::open(&dir.file(), second).unwrap().model,
    );
    assert_eq!(bits(&was), bits(&model()));
    assert_eq!((was.relevance.bb[1], now.relevance.bb[1]), (0.25, 9.0));
    assert_eq!(was.id, saved::name_of(&first));
    assert_eq!(now.id, saved::name_of(&second));
    // what the first number was makes the first model's content again
    let back = {
        let (mut to, store) = open_to_edit(&dir.file()).unwrap();
        to.publish(MAIN, &next(&store, second, 0.25), &[]).unwrap()
    };
    assert_eq!(
        bits(&saved::open(&dir.file(), back).unwrap().model),
        bits(&model())
    );
    let store = look(&dir.file()).unwrap();
    let state = |at| Graph::open(&store, at).unwrap().state();
    assert_eq!(state(first), state(back));
}

#[test]
fn of_two_writers_that_read_the_same_revision_the_second_is_refused() {
    let dir = Dir::new("writers");
    let first = publish(&dir.file());
    let (mut one, a) = open_to_edit(&dir.file()).unwrap();
    let (mut two, b) = open_to_edit(&dir.file()).unwrap();
    let kept = one
        .publish_packed(MAIN, &next(&a, first, 2.0), &[])
        .unwrap();
    let late = two.publish_packed(MAIN, &next(&b, first, 3.0), &[]);
    assert!(
        matches!(late, Err(Failure::Graph(Error::Stale))),
        "{late:?}"
    );
    assert_eq!(two.head(MAIN).unwrap(), Some(kept));
    assert!(
        two.unreferenced().unwrap().is_empty(),
        "the refused pack is gone"
    );
    drop((one, two));
    assert_eq!(
        saved::open(&dir.file(), kept).unwrap().model.relevance.bb[1],
        2.0
    );
}

#[test]
fn a_repository_that_was_stopped_before_its_model_was_published_has_none() {
    let dir = Dir::new("stopped");
    drop(Repository::create(&dir.file(), Durability::Device).unwrap());
    let named = saved::commit(super::small::parts(
        &provenance(&Default::default()),
        &model(),
    ))
    .unwrap();
    let said = saved::open(&dir.file(), named.pin()).unwrap_err();
    assert!(matches!(said, Refusal::Graph(Error::Missing)), "{said:?}");
    // the path is taken, and nothing writes over what somebody may still want to look at
    let provenance = provenance(&Default::default());
    let again = saved::save(super::small::parts(&provenance, &model()), &dir.file());
    assert!(matches!(again, Err(Refusal::Taken(_))), "{again:?}");
}

#[test]
fn a_revision_that_holds_something_else_is_no_model() {
    use knotrail::{
        ordered2::{load, Body},
        pin,
    };
    let dir = Dir::new("other");
    let body = Body::new(label::WORD, 1, &[]).unwrap();
    let one = Ok((MODEL_ID, body, vec![]));
    let other = load(&Store::new(), pin(b"words"), [one]).unwrap();
    let at = {
        let mut to = Repository::create(&dir.file(), Durability::Device).unwrap();
        to.publish(MAIN, &other, &[]).unwrap()
    };
    let said = saved::open(&dir.file(), at).unwrap_err();
    assert!(
        matches!(&said, Refusal::NotAModel(found) if found == label::WORD),
        "{said}"
    );
}

/// Whichever of two writers is first, one model is saved whole and the other writer is told that it saved none.
#[test]
fn two_models_saved_to_one_place_at_once_leave_one_whole() {
    const ROUNDS: usize = 8;
    let (words, sections) = (super::small::words(), qlm_block::Sections::default());
    let provenance = provenance(&sections);
    for round in 0..ROUNDS {
        let dir = Dir::new(&format!("at-once-{round}"));
        let start = std::sync::Barrier::new(2);
        let save = |scale: f64| {
            let mut m = model();
            m.readout.w[0] = scale;
            let parts = saved::Parts {
                model: &m,
                sections: &sections,
                words: &words,
                provenance: &provenance,
            };
            start.wait();
            saved::save(parts, &dir.file())
        };
        let done = std::thread::scope(|s| {
            let writers = [1., 2.].map(|scale| s.spawn(move || save(scale)));
            writers.map(|w| w.join().unwrap())
        });
        let saved_as: Vec<_> = done.iter().flatten().collect();
        assert_eq!(saved_as.len(), 1, "round {round}: {done:?}");
        let opened = saved::open(&dir.file(), *saved_as[0]).unwrap();
        assert_eq!(opened.model.id, saved::name_of(saved_as[0]));
    }
}
