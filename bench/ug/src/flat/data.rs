//! Synthetic oracle for a flat string. No hidden type reaches the graph.
use super::*;
#[derive(Clone)]
pub struct Example {
    oracle: Vec<[usize; 5]>,
    pub obs: Case,
    pub twin: usize,
}
fn draw(r: &mut Rng, used: &mut BTreeSet<u32>) -> u32 {
    loop {
        let x = 1 + r.pick(1000000000) as u32;
        if used.insert(x) {
            return x;
        }
    }
}
pub struct Law {
    keys: [u32; 3],
    peers: [u32; 3],
    side: [usize; 3],
    dest: [usize; 3],
    backward: bool,
}
impl Law {
    pub fn new(c: &Spec) -> Self {
        let mut r = Rng(c.seed ^ 0x710da2);
        let mut seen = BTreeSet::new();
        let keys = std::array::from_fn(|_| draw(&mut r, &mut seen));
        let peers = std::array::from_fn(|_| draw(&mut r, &mut seen));
        let side = std::array::from_fn(|_| r.pick(2));
        // At least one of each orientation.
        let mut dest = [0, 3, 3 * r.pick(2)];
        r.shuffle(&mut dest);
        Self {
            keys,
            peers,
            side,
            dest,
            backward: r.pick(2) == 0,
        }
    }
    pub fn marks(&self, m: &Model) -> (usize, usize, bool, bool) {
        let mut right = 0;
        let mut wrong = 0;
        let mut moves = true;
        for (j, &token) in m.vocab.iter().enumerate() {
            if let Some(g) = self.keys.iter().position(|&x| x == token) {
                right += usize::from(m.actions[j] != Action::Keep);
                let i = self.side[g] as i8 + 1;
                let dest = self.dest[g] as i8;
                moves &= m.actions[j] == Action::Guard(3 - dest - i, dest - i);
            } else {
                wrong += usize::from(m.actions[j] != Action::Keep)
            }
        }
        (
            right,
            wrong,
            self.backward == m.back,
            moves && right == 3 && wrong == 0 && self.backward == m.back,
        )
    }
    pub fn generate(&self, c: &Spec, n: usize, h: usize, kind: &str, salt: u64) -> Vec<Example> {
        let mut rng = Rng(c.seed ^ salt);
        let mut used = self.keys.into_iter().chain(self.peers).collect();
        (0..n)
            .map(|index| {
                let mut word = (0..h).map(|_| rng.pick(3)).collect::<Vec<_>>();
                if kind == "train" {
                    while word.windows(2).any(|w| w == [0, 1]) {
                        word = (0..h).map(|_| rng.pick(3)).collect();
                    }
                } else {
                    let at = rng.pick(h - 1);
                    word[at] = 0;
                    word[at + 1] = 1;
                }
                let width = if h > c.h { 6 } else { 3 };
                let mut pool = (0..width)
                    .map(|_| draw(&mut rng, &mut used))
                    .collect::<Vec<_>>();
                let mut text = vec![pool[rng.pick(width)]];
                let mut gaps = vec![0; h + 1];
                for _ in 0..h {
                    gaps[rng.pick(h + 1)] += 1
                }
                gaps[0] += 2;
                gaps[h] += 2;
                let mut operations = BTreeMap::new();
                for (j, &k) in word.iter().enumerate() {
                    for _ in 0..gaps[j] {
                        text.push(draw(&mut rng, &mut used))
                    }
                    rng.shuffle(&mut pool);
                    let i = text.len();
                    let random_partner = rng.pick(3);
                    let peer = if kind == "broken"
                        || kind == "long"
                        || kind == "unknown"
                        || (kind == "train" && index < c.breaks)
                    {
                        self.peers[random_partner]
                    } else {
                        self.peers[k]
                    };
                    let mut tokens = [pool[0], peer, peer, pool[1]];
                    tokens[1 + self.side[k]] = self.keys[k];
                    let extra = draw(&mut rng, &mut used);
                    if kind == "unknown" {
                        tokens[2 - self.side[k]] = extra
                    }
                    if kind == "erase" {
                        tokens[1 + self.side[k]] = extra
                    }
                    if kind == "shift" {
                        tokens.swap(1, 2)
                    }
                    text.extend(tokens);
                    operations.insert(
                        i + 1 + (self.side[k] ^ usize::from(kind == "shift")),
                        (i + 3 - self.dest[k], i + self.dest[k]),
                    );
                }
                for _ in 0..gaps[h] {
                    text.push(draw(&mut rng, &mut used))
                }
                let mut state = 0;
                let mut via = vec![];
                let mut oracle = vec![];
                let mut twin = 0;
                let mut positions = (3..text.len() - 2).collect::<Vec<_>>();
                if self.backward {
                    positions.reverse()
                }
                for j in positions {
                    if let Some(&(x, y)) = operations.get(&j) {
                        oracle.push([j, x + y - j, x, y, usize::from(text[j] == self.keys[0])]);
                        if text[x] == text[state] {
                            state = y
                        }
                        if kind != "erase" && text[x] == text[twin] {
                            twin = y
                        }
                    }
                    via.push(twin);
                }
                Example {
                    obs: Case {
                        rows: vec![text],
                        gold: twin,
                        via,
                    },
                    twin: state,
                    oracle,
                }
            })
            .collect()
    }
}

impl Example {
    pub fn answer(&self, position: usize, law: &str) -> usize {
        let d = &self.obs.rows[0];
        let mut state = 0;
        for &[key, peer, x, y, special] in &self.oracle {
            assert_ne!(x, position);
            assert_ne!(y, position);
            let enabled = match law {
                "ordinary" => position != key,
                "local" => position != key && (special == 0 || position != peer),
                "both" => position != key && position != peer,
                "either" => true,
                _ => panic!(),
            };
            if enabled && d[x] == d[state] {
                state = y
            }
        }
        state
    }
}
