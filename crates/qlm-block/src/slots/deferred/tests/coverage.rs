//! Exact fallback for a shared observation is the same wake, one request
//! at a time. A singleton has no later request to share the proof with.
use super::*;

const LIMITS: StepLimits = StepLimits {
    max_nodes_read: 10000,
    max_held: 256,
};

fn add_request(g: &mut Graph, roles: [NodeId; 3], class: u32) -> NodeId {
    let event = g.len();
    let [h, t, end] = roles.map(Place::Node);
    let mut writes = vec![];
    request(&mut writes, h, t, end, class, 1);
    apply_writes(g, None, &writes).unwrap();
    event
}

fn wake(g: &mut Graph, t: NodeId, events: &[NodeId], costs: &mut StepCosts) -> Result<(), Error> {
    resume(g, (t, None), events.to_vec(), 4, LIMITS, costs, &|| false)
}

#[derive(Clone, Copy, Debug)]
enum Case {
    Covered,
    SecondWriter,
    SameHolder,
    InterveningWrite,
}

#[test]
fn shared_covering_is_exactly_the_single_request_walk() {
    use Case::*;
    fn add_holder(g: &mut Graph, holder: NodeId) -> NodeId {
        let token = g.len();
        g.add(0);
        apply_writes(g, None, &[identify(token, holder)]).unwrap();
        token
    }

    for case in [Covered, SecondWriter, SameHolder, InterveningWrite] {
        let (mut g, [h, t, end], holder) = waiting();
        let first = affected(&g, h, LIMITS, &mut StepCosts::default(), &|| false).unwrap()[0];
        let other = add_holder(&mut g, holder);
        let writer = add_holder(&mut g, holder);
        let mut pending = vec![first];
        if matches!(case, InterveningWrite) {
            pending.push(add_request(&mut g, [h, t, end], 0));
        }
        let owner = if matches!(case, SameHolder) {
            writer
        } else {
            other
        };
        let second = add_request(&mut g, [owner, t, end], 1);
        pending.push(second);

        let observed = add_request(&mut g, [writer, t, end], 1);
        wake(&mut g, t, &[observed], &mut StepCosts::default()).unwrap();
        let v = binding(&g, observed).unwrap().unwrap().effect.unwrap();
        if matches!(case, SecondWriter) {
            // Two events claiming the same effect cannot prove a sole writer.
            let duplicate = add_request(&mut g, [writer, t, end], 1);
            apply_writes(
                &mut g,
                None,
                &[edge(Place::Node(duplicate), DONE, Place::Node(v))],
            )
            .unwrap();
        }
        versions::commit_binding(
            &mut g,
            super::super::super::Binding {
                source: holder,
                class: 1,
                target: holder + 1,
                revision: 2,
            },
            4,
        )
        .unwrap();
        assert_eq!(
            versions::not_current_charged(&g, v, |_| Ok::<_, Error>(())).unwrap(),
            Some(versions::NotCurrentCause::Superseded)
        );
        let mut coverage = peers::Coverage::default();
        let mut costs = StepCosts::default();
        let mut scan = peers::Scan {
            g: &g,
            limits: LIMITS,
            costs: &mut costs,
            cancel: &|| false,
            retained: 0,
        };
        let op = |id| binding(&g, id).unwrap().unwrap();
        let cached = scan
            .same_observation(
                &op(first),
                holder,
                peers::Role::Covering(Some(&mut coverage)),
            )
            .unwrap();
        let uncached = scan
            .same_observation(&op(first), holder, peers::Role::Covering(None))
            .unwrap();
        assert_eq!(cached, uncached, "{case:?}");
        assert_eq!(
            coverage.covers(&op(second), &scan.current(owner).unwrap()),
            matches!(case, Covered | InterveningWrite)
        );
        let mut exact = g.clone();
        let mut single_cost = StepCosts::default();
        let expected = pending
            .iter()
            .try_for_each(|&n| wake(&mut exact, t, &[n], &mut single_cost));
        let mut batch_cost = StepCosts::default();
        let actual = wake(&mut g, t, &pending, &mut batch_cost);
        assert_eq!(actual, expected, "{case:?}");
        if matches!(case, SameHolder) {
            assert_eq!(actual, Err(Error::Revision));
        } else {
            actual.unwrap();
        }
        assert_eq!(g.first_difference(&exact, &|_| false), None, "{case:?}");
        assert_eq!(g.mutation_revision(), exact.mutation_revision());
        assert_eq!(batch_cost.applications, single_cost.applications);
        assert_eq!(batch_cost.work, single_cost.work);
        assert_eq!(binding(&g, second).unwrap().unwrap().effect, None);
        match case {
            Covered => assert!(batch_cost.nodes_read_bound < single_cost.nodes_read_bound),
            InterveningWrite => {
                assert!(binding(&g, pending[1]).unwrap().unwrap().effect.is_some());
                // The independent write need not change the outcome. The
                // final request must still pay for its fresh inspection.
                assert_eq!(batch_cost.nodes_read_bound, 272);
            }
            SecondWriter | SameHolder => assert_eq!(batch_cost.applications, 0),
        }
    }
}
