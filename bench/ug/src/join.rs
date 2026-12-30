//! Exact bounded join. Only supports finite reference programs. Uses the
//! graph for every prefix and suffix. Joins are search evidence only.
use crate::{graph::*, library::Bank, search::*, world::*};
use std::time::Instant;
pub fn join(cases: &[Case], lim: Limits, bank: &Bank, max_maps: usize, max_pairs: usize) -> Fit {
    let now = Instant::now();
    let (input, qa) = pack(cases);
    let mut f = Fit {
        train: qa.len(),
        ..Default::default()
    };
    let mut vocab = if bank.exclusive { vec![] } else { atoms() };
    vocab.extend(bank.register(&mut Plan::default()));
    let mut words = vec![vec![String::new()]];
    let mut best = qa.len() + 1;
    'search: for d in 1..=lim.depth {
        let l = d / 2;
        let r = d - l;
        if words.len() <= r {
            if words[r - 1].len() * vocab.len() > max_maps {
                break;
            }
            let next = words[r - 1]
                .iter()
                .flat_map(|s| vocab.iter().map(move |a| format!("{s}{a}")))
                .collect();
            words.push(next);
        }
        if f.examined + words[l].len() * words[r].len() > max_pairs {
            break 'search;
        }
        let mut p = Plan::default();
        bank.register(&mut p);
        let a = words[l]
            .iter()
            .map(|s| p.path(if s.is_empty() { "I" } else { s }))
            .collect::<Vec<_>>();
        let b = words[r].iter().map(|s| p.path(s)).collect::<Vec<_>>();
        p.run(input.clone(), lim.repeat, |_, session| {
            let data = input.data();
            let left = a
                .iter()
                .map(|&id| {
                    let map = session.value(0, id).unwrap().map();
                    qa.iter().map(|&(q, _)| map[q] as usize).collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            for (j, &id) in b.iter().enumerate() {
                let suffix = session.value(0, id).unwrap().map();
                for (i, row) in left.iter().enumerate() {
                    let mut miss = 0;
                    for (&x, &(_, y)) in row.iter().zip(&qa) {
                        f.prep += 1;
                        let k = suffix[x] as usize;
                        miss += usize::from(k == 0 || data[k][2] != data[y][2]);
                        if miss > best {
                            break;
                        }
                    }
                    f.examined += 1;
                    if miss < best {
                        best = miss;
                        f.winner = format!("{}{}", words[l][i], words[r][j]);
                        f.hits = qa.len() - best;
                        f.tied.clear();
                    }
                    if miss == 0 {
                        f.first_exact.get_or_insert(f.examined);
                        f.tied.push(format!("{}{}", words[l][i], words[r][j]));
                    }
                }
            }
        });
        f.nodes += p.n;
        f.edges += p.edges;
        f.trace.push((d, best, f.winner.clone(), 0));
        if best == 0 {
            break;
        }
    }
    f.us = now.elapsed().as_micros();
    f
}
