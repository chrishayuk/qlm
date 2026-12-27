//! Correction cost in retired instructions (a measurement, not a contract). Instructions are what this process
//! has retired (proc_pid_rusage, RUSAGE_INFO_V4, ri_instructions), read before and after a block in a process that
//! runs one test on one thread: they repeat to about 1% on a loaded machine where wall time varies 2x.
//!
//! Ignored: each needs the checkpoint and ids of correction_cost.rs (QLM_CORRECTION_CKPT, QLM_CORRECTION_IDS).
//! Run with --test-threads=1 and RAYON_NUM_THREADS=1.
//!   instructions_load          opening the checkpoint
//!   instructions_build         sessions of QLM_INSTR_LENGTHS (default 200,1000,3000): totals, per 500-token block,
//!                              and per token in the windows of 50 at 100, 1000 and 2500
//!   instructions_reuse_work    at each window position: the reuse read's own work (uses, edges its declared walks
//!                              follow, run comparisons) and the instructions of the read and its parts in isolation
//!   instructions_correction    one TokenSet correction at L = QLM_INSTR_L (default 1000) against a cold rebuild
//!   sampled_windows            the windows run through named functions, for /usr/bin/sample to attribute
#![cfg(target_os = "macos")]
use qlm_block::compose::edit_request::{GraphEditError, GraphEditRequest};
use qlm_block::declared::{Frame, Subject};
use qlm_block::occurrence::reuse::Path as Named;
use qlm_block::occurrence::{Form, Reuse};
use qlm_wgraph::path::{reached, Step, Times, Way};
use qlm_wgraph::sequence::{IN_SENTENCE, NEXT_SENTENCE};
use qlm_wgraph::{Graph, Mode};

mod correction_support;
use correction_support::{bits, open, ordinary, stream, Opened, Session};

/// Instructions this process has retired.
fn instructions() -> u64 {
    let mut info: libc::rusage_info_v4 = unsafe { std::mem::zeroed() };
    let out = &mut info as *mut _ as *mut libc::rusage_info_t;
    let pid = std::process::id() as i32;
    assert_eq!(
        unsafe { libc::proc_pid_rusage(pid, libc::RUSAGE_INFO_V4, out) },
        0
    );
    info.ri_instructions
}

/// What one reading costs itself: the median of many back-to-back pairs.
fn overhead() -> u64 {
    let mut d: Vec<u64> = (0..201)
        .map(|_| {
            let a = instructions();
            instructions() - a
        })
        .collect();
    d.sort();
    d[d.len() / 2]
}

fn env() -> (Opened, Vec<u32>) {
    let ckpt = std::env::var("QLM_CORRECTION_CKPT").expect("QLM_CORRECTION_CKPT");
    let ids = std::env::var("QLM_CORRECTION_IDS").expect("QLM_CORRECTION_IDS");
    (open(&ckpt), stream(&ids))
}

const WINDOWS: [usize; 3] = [100, 1000, 2500];
const WIDTH: usize = 50;

fn step(s: &mut Session, t: u32) {
    s.next_log_probs().unwrap();
    s.push_unscored_from(t, Mode::Statistical).unwrap();
}

#[test]
#[ignore]
fn instructions_load() {
    let ckpt = std::env::var("QLM_CORRECTION_CKPT").expect("QLM_CORRECTION_CKPT");
    let c = overhead();
    println!("reading overhead {c} instructions");
    for rep in 0..3 {
        let a = instructions();
        let o = open(&ckpt);
        let b = instructions();
        let s = o.session();
        let e = instructions();
        drop(s);
        println!(
            "rep {rep}: open {} instructions, empty session {}",
            b - a - c,
            e - b - c
        );
    }
}

#[test]
#[ignore]
fn instructions_build() {
    let (o, all) = env();
    let lengths: Vec<usize> = std::env::var("QLM_INSTR_LENGTHS")
        .unwrap_or_else(|_| "200,1000,3000".into())
        .split(',')
        .map(|n| n.trim().parse().unwrap())
        .collect();
    let c = overhead();
    println!("reading overhead {c} instructions");
    for &l in &lengths {
        let start = instructions();
        let mut s = o.session();
        let made = instructions();
        let mut per = Vec::with_capacity(l);
        let mut last = made;
        for &t in &all[..l] {
            step(&mut s, t);
            let now = instructions();
            per.push(now - last - c);
            last = now;
        }
        let total = last - start;
        println!(
            "L {l}: total {total} instructions (session creation {}), {:.0} per token",
            made - start - c,
            total as f64 / l as f64
        );
        for (b, block) in per.chunks(500).enumerate() {
            let sum: u64 = block.iter().sum();
            println!(
                "  block {}..{}: {:.0} per token",
                b * 500,
                b * 500 + block.len(),
                sum as f64 / block.len() as f64
            );
        }
        for w in WINDOWS.into_iter().filter(|&w| w + WIDTH <= l) {
            let mut v: Vec<u64> = per[w..w + WIDTH].to_vec();
            let mean = v.iter().sum::<u64>() as f64 / WIDTH as f64;
            v.sort();
            println!(
                "  window {w}..{}: mean {mean:.0}, median {}, min {}, max {}",
                w + WIDTH,
                v[WIDTH / 2],
                v[0],
                v[WIDTH - 1]
            );
        }
    }
}

/// The reuse read's own work at the pending position of g, as its declared walks would follow it.
struct Work {
    tokens: usize,
    candidates: usize,
    uses: usize,
    unresolved: usize,
    /// Edges of one sentence walk (out in_sentence, then next_sentence any) from each candidate's latest use, summed.
    sentence_edges: usize,
    /// Edges of the open sentence's walk (back in_sentence).
    open_edges: usize,
    /// Pairs compared tracing each place's match back from the pending position, each run and the pair that ends it.
    run_pairs: usize,
}

const SENTENCE_WALKS: usize = 7; // SameSentence, Gap1, Gap2, Gap3To4, and the three products with SameSentence or Gap1
const OPEN_WALKS: usize = 2; // the gate's Position and SentenceStart

impl Work {
    fn edges(&self) -> usize {
        SENTENCE_WALKS * self.sentence_edges + OPEN_WALKS * self.open_edges
    }
}

fn sentence_walk() -> [Step<'static>; 2] {
    [
        Step {
            relation: IN_SENTENCE,
            way: Way::Out,
            times: Times::Once,
        },
        Step {
            relation: NEXT_SENTENCE,
            way: Way::Out,
            times: Times::Any,
        },
    ]
}

fn walked(g: &Graph, from: qlm_wgraph::basics::NodeId, steps: &[Step<'_>]) -> usize {
    let mut left = usize::MAX;
    reached(g, [from], steps.iter().copied(), &mut left).unwrap();
    usize::MAX - left
}

fn run_pairs(ids: &[u32], depth: usize) -> usize {
    let n = ids.len();
    (0..n)
        .map(|j| {
            let mut k = 0;
            while k < j && k < depth && ids[j - 1 - k] == ids[n - 1 - k] {
                k += 1;
            }
            k + usize::from(k < j && k < depth)
        })
        .sum()
}

fn reuse_of(o: &Opened) -> &Reuse {
    match o.occurrences.as_ref().expect("an occurrence read") {
        Form::Reuse(r) => r,
        _ => panic!("not the reuse form"),
    }
}

#[test]
#[ignore]
fn instructions_reuse_work() {
    let (o, all) = env();
    let r = reuse_of(&o);
    let c = overhead();
    let named: Vec<_> = [
        Named::SameSentence,
        Named::Gap1,
        Named::Gap2,
        Named::Gap3To4,
        Named::RaritySameSentence,
        Named::RarityGap1,
        Named::BaseLogpSameSentence,
    ]
    .iter()
    .map(|p| p.declaration().unwrap())
    .collect();
    let all_named: Vec<_> = r
        .paths
        .iter()
        .filter_map(|w| w.evidence.declaration())
        .collect();
    println!(
        "reading overhead {c}; paths {}, run_limit {:?}",
        r.paths.len(),
        r.run_limit
    );
    println!("pos\ttokens\tcands\tuses\tunres\tsent_edges\topen_edges\twalk_edges\trun_pairs\tI_read\tI_frame\tI_values18\tI_walk7\tI_reached\tI_walk7/edge\tI_reached/edge");
    let mut s = o.session();
    let last = WINDOWS[2] + WIDTH;
    for (n, &t) in all[..last].iter().enumerate() {
        let row = s.next_log_probs().unwrap();
        if WINDOWS.iter().any(|&w| n >= w && n < w + WIDTH) {
            let doc = s.document();
            let g = doc.graph();
            let a = instructions();
            let reading = r.read(&g, &row).unwrap();
            let i_read = instructions() - a - c;
            let a = instructions();
            let frame = Frame::read(
                &g,
                &[qlm_wgraph::occurrence::FORM],
                &[],
                r.width,
                r.max_tokens,
                r.run_limit,
            )
            .unwrap();
            let i_frame = instructions() - a - c;
            let subject = |cand: &qlm_block::occurrence::reuse::Candidate| Subject {
                node: Some(cand.form),
                rarity: Some(r.rarity[cand.word as usize]),
                base: Some(row[cand.word as usize]),
                native_odds: None,
            };
            let a = instructions();
            for cand in &reading.candidates {
                for f in &all_named {
                    std::hint::black_box(frame.value(f, &subject(cand)).unwrap());
                }
            }
            let i_values = instructions() - a - c;
            let a = instructions();
            for cand in &reading.candidates {
                for f in &named {
                    std::hint::black_box(frame.value(f, &subject(cand)).unwrap());
                }
            }
            let i_walk = instructions() - a - c;
            let latest: Vec<_> = reading
                .candidates
                .iter()
                .map(|c| *c.witnesses.last().unwrap())
                .collect();
            let steps = sentence_walk();
            let a = instructions();
            for _ in 0..SENTENCE_WALKS {
                for &l in &latest {
                    std::hint::black_box(walked(&g, l, &steps));
                }
            }
            let i_reached = instructions() - a - c;
            let sentence_edges = latest.iter().map(|&l| walked(&g, l, &steps)).sum();
            let back = [Step {
                relation: IN_SENTENCE,
                way: Way::In,
                times: Times::Once,
            }];
            let open_edges = g
                .open_sentence()
                .unwrap()
                .map_or(0, |o| walked(&g, o, &back));
            let w = Work {
                tokens: g.token_nodes().len(),
                candidates: reading.candidates.len(),
                uses: reading.candidates.iter().map(|c| c.witnesses.len()).sum(),
                unresolved: reading.unresolved.len(),
                sentence_edges,
                open_edges,
                run_pairs: run_pairs(&all[..n], r.run_limit.unwrap_or(0)),
            };
            let e = w.edges();
            let sent = SENTENCE_WALKS * w.sentence_edges;
            println!(
                "{n}\t{}\t{}\t{}\t{}\t{}\t{}\t{e}\t{}\t{i_read}\t{i_frame}\t{i_values}\t{i_walk}\t{i_reached}\t{:.0}\t{:.0}",
                w.tokens, w.candidates, w.uses, w.unresolved, w.sentence_edges, w.open_edges, w.run_pairs,
                i_walk as f64 / sent.max(1) as f64,
                i_reached as f64 / sent.max(1) as f64,
            );
        }
        s.push_unscored_from(t, Mode::Statistical).unwrap();
    }
}

#[test]
#[ignore]
fn instructions_correction() {
    let (o, all) = env();
    let l: usize = std::env::var("QLM_INSTR_L").map_or(1000, |n| n.parse().unwrap());
    let vocab = o.text.vocab().to_vec();
    let end = o.model.end() as u32;
    let ids = &all[..l];
    let c = overhead();
    let last_end = ids.iter().rposition(|&t| t == end).unwrap();
    let prev_end = ids[..last_end]
        .iter()
        .rposition(|&t| t == end)
        .map_or(0, |i| i + 1);
    println!("L\tpos\tidx\told->new\tI_build\tI_apply\tI_edit+next\tI_cold+next\tedit/cold\treplays\tbits");
    for (name, from) in [("early", l / 20), ("middle", l / 2), ("late", prev_end)] {
        let a = instructions();
        let mut s = o.pushed(ids);
        let i_build = instructions() - a - c;
        let r0 = s.replays_run();
        let mut done = None;
        for i in (from..last_end).filter(|&i| ordinary(&vocab, ids[i])) {
            let new = ["dog", "cat", "tree"]
                .iter()
                .map(|w| vocab.iter().position(|v| v == w).unwrap() as u32)
                .find(|&n| n != ids[i])
                .unwrap();
            let node = s.document().graph().token_nodes()[i];
            let a = instructions();
            match s.apply_graph_edit(GraphEditRequest::TokenSet { node, token: new }) {
                Ok(()) => {
                    let applied = instructions() - a - c;
                    let after = s.next_log_probs().unwrap();
                    let edited_total = instructions() - a - c;
                    done = Some((i, new, applied, edited_total, after));
                    break;
                }
                Err(GraphEditError::MentionsQuantity { .. }) => continue,
                Err(e) => panic!("refused at {i}: {e:?}"),
            }
        }
        let (i, new, applied, edited, after) = done.expect("an editable word");
        let replays = s.replays_run() - r0;
        let mut edited_ids = ids.to_vec();
        edited_ids[i] = new;
        let a = instructions();
        let mut cold = o.pushed(&edited_ids);
        let reference = cold.next_log_probs().unwrap();
        let i_cold = instructions() - a - c;
        println!(
            "{l}\t{name}\t{i}\t{}->{}\t{i_build}\t{applied}\t{edited}\t{i_cold}\t{:.3}\t{replays}\t{}",
            vocab[ids[i] as usize], vocab[new as usize], edited as f64 / i_cold as f64, bits(&after) == bits(&reference)
        );
        assert_eq!(bits(&after), bits(&reference));
    }
}

#[inline(never)]
fn outside_windows(s: &mut Session, ids: &[u32]) {
    // a distinct constant on each side keeps the functions apart: identical bodies are folded into one symbol
    std::hint::black_box(1u32);
    ids.iter().for_each(|&t| step(s, t));
    std::hint::black_box(1u32);
}
#[inline(never)]
fn window_p100(s: &mut Session, ids: &[u32]) {
    // a distinct constant on each side keeps the functions apart: identical bodies are folded into one symbol
    std::hint::black_box(100u32);
    ids.iter().for_each(|&t| step(s, t));
    std::hint::black_box(100u32);
}
#[inline(never)]
fn window_p1000(s: &mut Session, ids: &[u32]) {
    // a distinct constant on each side keeps the functions apart: identical bodies are folded into one symbol
    std::hint::black_box(1000u32);
    ids.iter().for_each(|&t| step(s, t));
    std::hint::black_box(1000u32);
}
#[inline(never)]
fn window_p2500(s: &mut Session, ids: &[u32]) {
    // a distinct constant on each side keeps the functions apart: identical bodies are folded into one symbol
    std::hint::black_box(2500u32);
    ids.iter().for_each(|&t| step(s, t));
    std::hint::black_box(2500u32);
}

#[test]
#[ignore]
fn sampled_windows() {
    let (o, all) = env();
    let reps: usize = std::env::var("QLM_INSTR_REPS").map_or(1, |n| n.parse().unwrap());
    eprintln!("pid {}", std::process::id());
    for _ in 0..reps {
        let mut s = o.session();
        let w = |i: usize| WINDOWS[i];
        outside_windows(&mut s, &all[..w(0)]);
        window_p100(&mut s, &all[w(0)..w(0) + WIDTH]);
        outside_windows(&mut s, &all[w(0) + WIDTH..w(1)]);
        window_p1000(&mut s, &all[w(1)..w(1) + WIDTH]);
        outside_windows(&mut s, &all[w(1) + WIDTH..w(2)]);
        window_p2500(&mut s, &all[w(2)..w(2) + WIDTH]);
    }
    eprintln!("sampled done");
    // idle until the sampler ends and stops the process: the idle stack is outside every window
    let idle: u64 = std::env::var("QLM_INSTR_IDLE").map_or(0, |n| n.parse().unwrap());
    std::thread::sleep(std::time::Duration::from_secs(idle));
}
