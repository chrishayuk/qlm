//! The token-edit capability (qlm_wgraph::TokenEditCapability) is claimed once per process. When a caller outside the
//! logged edit route claims it first, a composed session is refused at construction, typed (no session can then
//! apply an unlogged Token edit's counterpart, and none panics later). Its own test binary: the claim is
//! process-wide, and every other binary's sessions take it.

use qlm_block::bench_data;
use qlm_block::compose::edit_request::TokenEditUnavailable;
use qlm_block::compose::*;
use qlm_block::*;
use std::sync::Arc;

const UNK: u32 = 3;

#[test]
fn a_lost_claim_refuses_every_composed_session() {
    let m = Arc::new(bench_data::model(bench_data::Sizes::SMALL, false, 21));
    let config = ComposeConfig {
        end: m.end() as u32,
        unk: UNK,
        stages: vec![],
        spell: None,
        top: vec![],
    };
    let c = Composition::new(config, ComposeData::default(), m.v1()).unwrap();
    // claimed outside the route, before any session exists
    let taken = qlm_wgraph::TokenEditCapability::claim();
    assert!(taken.is_some());
    for _ in 0..2 {
        match c.session(m.clone(), Policy::Threshold, 20) {
            Err(e) => assert_eq!(e, TokenEditUnavailable.to_string()),
            Ok(_) => panic!("a session was built after the claim was lost"),
        }
    }
}
