use super::*;
use qlm_program::graph::{Control, GraphNode, Next, ProgramGraph};
use qlm_synth::library::Block;
fn block() -> Block {
    let space = Space::new(&task()).unwrap();
    Block {
        binding: vec![0, 1, 2],
        entry: 0,
        graph: ProgramGraph {
            nodes: vec![
                GraphNode {
                    action: space.actions[0].clone(),
                    control: Control::Always(Some(Next::Node(1))),
                },
                GraphNode {
                    action: space.actions[0].clone(),
                    control: Control::Always(Some(Next::Halt)),
                },
            ],
            operations: vec![],
        },
    }
}
#[test]
fn completed_program_keeps_halts_and_redirects_internal_edges() {
    let b = block();
    assert_eq!(schedule::compose(&b, None), b.graph);
    let g = schedule::compose(&b, Some(&b.graph.nodes[0].action));
    for (i, to) in [Next::Node(1), Next::Node(2), Next::Halt]
        .into_iter()
        .enumerate()
    {
        assert_eq!(g.nodes[i].control, Control::Always(Some(to)))
    }
    g.validate().unwrap();
}
#[test]
fn exact_work_and_one_short() {
    let b = block();
    let ex = [example(0, vec![], 0, 2)];
    let judge = |m: &mut Meter| schedule::score(&task(), &b.graph, &ex, m);
    let mut m = Meter::new(1, 64);
    assert_eq!(judge(&mut m).unwrap(), 1);
    assert!(judge(&mut m).is_err());
    assert!(m.work.used > 1);
    assert_eq!(judge(&mut Meter::new(1, m.work.used)).unwrap(), 1);
    assert!(judge(&mut Meter::new(1, m.work.used - 1)).is_err());
}
#[test]
fn determinism_and_malformed_spec() {
    let mut s = Space::new(&task()).unwrap();
    let mut copy = s.clone();
    schedule::shuffle(&mut s.actions, &mut 987);
    schedule::shuffle(&mut copy.actions, &mut 987);
    assert_eq!(s, copy);
    for mode in ["", "order,0,-", "order,1,-"] {
        assert!(schedule::prepare(mode, &task(), &[], &mut s, &mut Meter::new(1, 3)).is_err());
    }
}
