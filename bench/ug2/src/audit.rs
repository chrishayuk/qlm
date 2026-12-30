use crate::{data::*, program::*, revision::Revision};
use serde_json::json;
pub fn cases(r: Revision) -> serde_json::Value {
    let s = &r.spec;
    let code = r.stages.last().unwrap().choices["grow"].code.as_ref();
    let mut xs = generate(&s.world, s.tests, "long", 12 << 40);
    let normal = evaluate(&xs, code, s.lim.bound, true);
    let longer = evaluate(&xs, code, 64, false);
    let boundary = generate(&s.world, s.tests, "boundary", 13 << 40);
    let far = evaluate(&boundary, code, 64, false);
    for x in &mut xs {
        x.text[x.revoke] = u32::MAX;
        assert!(x.other > 0);
        x.referent = x.other;
        x.goal = x.text[x.referent]
    }
    let edited = evaluate(&xs, code, s.lim.bound, false);
    let extension = evaluate(&xs, code, 64, false);
    assert_eq!(edited.refs, normal.revoke);
    let errors = xs
        .iter()
        .enumerate()
        .filter_map(|(j, x)| {
            let want = x.referent + 1;
            if code.is_some() && edited.pred[j] != want {
                Some(json!([j, want, edited.pred[j], extension.pred[j]]))
            } else {
                None
            }
        })
        .collect::<Vec<_>>();
    json!({"seed":s.world,"fit":code.is_some(),"n":s.tests,"before":normal.refs,
        "normal_extended":longer.refs,"post":edited.refs,"post_extended":extension.refs,
        "far":far.refs,"missing":edited.missing,"errors":errors,"nodes":edited.nodes,"nodes_extended":extension.nodes,
        "us":edited.us,"extended_us":extension.us})
}
