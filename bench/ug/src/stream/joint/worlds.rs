use super::*;
pub(super) struct Scene {
    pub obs: Case,
    pub twin: usize,
}
pub(super) fn generate(c: &Spec, n: usize, h: usize, kind: &str, seed: u64) -> Vec<Scene> {
    let mut r = Rng(c.seed ^ 0x990133);
    let mut meanings = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    r.shuffle(&mut meanings);
    // Each operator defines two simultaneous arcs on a latent population.
    // Conflicting arcs use an independently random priority.
    let priority = (0..c.k).map(|_| r.pick(2)).collect::<Vec<_>>();
    let mut rng = Rng(c.seed ^ seed);
    let mut scenes = vec![];
    for scene in 0..n {
        let mut ids = BTreeSet::new();
        let width = if matches!(kind, "novel" | "alias" | "cross") {
            7
        } else {
            4
        };
        while ids.len() < width {
            ids.insert(20 + rng.pick(500_000_000) as u32);
        }
        let mut ids = ids.into_iter().collect::<Vec<_>>();
        let mut word = (0..h).map(|_| rng.pick(c.k)).collect::<Vec<_>>();
        if kind == "train" {
            while word.windows(2).any(|x| x == [0, 1]) {
                word = (0..h).map(|_| rng.pick(c.k)).collect()
            }
        }
        if kind == "novel" || kind == "cross" {
            let t = rng.pick(h - 1);
            word[t] = 0;
            word[t + 1] = 1
        }
        if kind == "contrast" {
            word[h - 1] = scene % c.k;
        }
        let initial = ids[rng.pick(ids.len())];
        let mut rows = vec![vec![initial]];
        let mut via = vec![];
        let mut current = [(initial, 0); 2];
        for (t, &symbol) in word.iter().enumerate() {
            rng.shuffle(&mut ids);
            let [u, v, w] = meanings[symbol % meanings.len()];
            let mut row = vec![
                ids[0],
                ids[1],
                ids[2],
                symbol as u32 + 1,
                (600_000_000 + t) as u32,
            ];
            if matches!(kind, "menu" | "alias" | "cross") && rng.pick(2) == 0 {
                let i = rng.pick(3);
                let j = (i + 1 + rng.pick(2)) % 3;
                row[j] = row[i]
            }
            if kind == "contrast" && t + 1 == h {
                assert_eq!(current[0], current[1]);
                let key = current[0].0;
                row[u] = key;
                row[v] = key;
                row[w] = *ids.iter().find(|&&x| x != key).unwrap();
            }
            for (twin, s) in current.iter_mut().enumerate() {
                let mut moves = [(u, v), (v, w)];
                if priority[symbol] ^ twin != 0 {
                    moves.reverse()
                }
                if let Some((_, j)) = moves.into_iter().find(|&(i, _)| row[i] == s.0) {
                    *s = (row[j], 1 + 5 * t + j);
                }
            }
            via.push(current[0].1);
            rows.push(row)
        }
        if kind == "contrast" {
            assert_ne!(current[0].0, current[1].0)
        }
        if matches!(kind, "train" | "control") {
            assert_eq!(current[0], current[1])
        }
        scenes.push(Scene {
            obs: Case {
                rows,
                gold: current[0].1,
                via,
            },
            twin: current[1].1,
        })
    }
    scenes
}
