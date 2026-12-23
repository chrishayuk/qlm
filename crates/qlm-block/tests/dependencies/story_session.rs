use super::*;
#[path = "panel.rs"]
mod panel;
use panel::{probe, Rows};
#[test]
fn dependency_story_session() {
    let run = |p: &StoryParams| -> Result<Rows, String> {
        let m = model(true, *p);
        let mut s = StorySession::new(&m, Policy::Threshold, LIMITS).unwrap();
        let mut out = vec![];
        let mut scores = vec![];
        for t in story(m.v, 3).into_iter().flatten() {
            out.extend(panel::bits(&s.next_log_probs()));
            scores.push(s.push(t).unwrap().to_bits());
        }
        Ok((scores, out))
    };
    macro_rules! term {($($k:ident),*)=>{$(
    probe("B2.4,B3.2,B5.5",stringify!($k),&PARAMS,[0.,PARAMS.$k+0.01,2.25],|x,v|x.$k=v,run);
)*}}
    term!(cache_content, cache_stop, trigger, signed, in_sentence);
}
