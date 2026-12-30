//! Separate active-learning fixture. The oracle tracks an integer state and
//! updates it by table lookup. Neither the state nor the table is exposed.
use crate::world::{Case, Rng};
#[derive(Clone)]
pub struct Machine {
    width: usize,
    keys: Vec<Vec<u32>>,
    edges: Vec<Vec<[usize; 4]>>,
    order: Vec<Vec<usize>>,
    padding: Vec<Vec<usize>>,
    start: usize,
}
impl Machine {
    pub fn new(g: &mut Rng, h: usize, w: usize) -> Self {
        let mut names = std::collections::BTreeSet::new();
        let mut fresh = || loop {
            let k = 2_100_000_000 + g.pick(1_000_000_000) as u32;
            if names.insert(k) {
                break k;
            }
        };
        let keys = (0..=h)
            .map(|j| {
                (0..if j == h { w * 4 } else { w })
                    .map(|_| fresh())
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let mut edges = vec![];
        let mut order = vec![];
        let mut padding = vec![];
        for j in 0..h {
            let mut o = (0..w).collect::<Vec<_>>();
            g.shuffle(&mut o);
            order.push(o);
            let mut rows = vec![];
            let mut pads = vec![];
            for i in 0..w {
                let mut a = [0; 4];
                for (k, x) in a.iter_mut().enumerate() {
                    *x = if j + 1 == h { 4 * i + k } else { g.pick(w) }
                }
                rows.push(a);
                pads.push(g.pick(4));
            }
            edges.push(rows);
            padding.push(pads)
        }
        Self {
            width: w,
            keys,
            edges,
            order,
            padding,
            start: g.pick(w),
        }
    }
    pub fn intervene(&mut self, g: &mut Rng, sham: bool) {
        let i = g.pick(self.edges.len() - 1);
        if sham {
            let a = g.pick(self.width);
            let b = (a + 1 + g.pick(self.width - 1)) % self.width;
            self.order[i].swap(a, b);
        } else {
            let j = g.pick(self.width);
            let k = g.pick(4);
            let x = &mut self.edges[i][j][k];
            *x = (*x + 1 + g.pick(self.width - 1)) % self.width;
        }
    }
    pub fn present(&self, word: &[usize]) -> Case {
        self.render(word, "standard")
    }
    pub fn render(&self, word: &[usize], layout: &str) -> Case {
        let mut state = self.start;
        let mut rows = vec![vec![self.keys[0][state]]];
        let mut pos = 1;
        let mut via = vec![];
        let mut noise = 3_300_000_000u32;
        for (layer, &symbol) in word.iter().enumerate() {
            let next = self.edges[layer][state][symbol];
            for &j in &self.order[layer] {
                let pad = self.padding[layer][j];
                let edge = layout == "edge"
                    || layout == "early"
                    || (layout == "mixed" && (layer + j) % 2 == 1);
                let slots = if edge {
                    [0, pad + 1, pad + 3, 7]
                } else {
                    [pad, pad + 1, pad + 3, pad + 4]
                };
                let center = pad + 2;
                let mut row = vec![];
                for col in 0..8 {
                    if col == center {
                        row.push(self.keys[layer][j]);
                    } else if let Some(i) = slots.iter().position(|&x| x == col) {
                        row.push(self.keys[layer + 1][self.edges[layer][j][i]]);
                    } else {
                        row.push(noise);
                        noise += 1
                    }
                }
                if j == state {
                    via.push(pos + center);
                    via.push(pos + slots[symbol]);
                }
                pos += row.len();
                rows.push(row)
            }
            state = next;
        }
        let gold = *via.last().unwrap();
        assert_eq!(
            rows.iter().flatten().nth(gold),
            Some(&self.keys[word.len()][state])
        );
        let case = Case { rows, gold, via };
        if layout == "early" {
            crate::world::reverse_case(case)
        } else {
            case
        }
    }
}
pub fn word(seed: u64, h: usize) -> Vec<usize> {
    let mut g = Rng(seed ^ 0x728139);
    (0..h).map(|_| g.pick(4)).collect()
}
