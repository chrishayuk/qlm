use qlm_lexical::MAX_STORY_BYTES;
use sha2::{Digest, Sha256};

pub const FAMILIES: [&str; 6] = [
    "uniform",
    "harmonic",
    "permutation",
    "order2",
    "common",
    "rare",
];
pub struct Stream(u64);
impl Stream {
    pub fn new(label: &str) -> Self {
        let hash = Sha256::digest(format!("independent-lexical-v1/{label}"));
        Self(u64::from_le_bytes(hash[..8].try_into().unwrap()))
    }
    pub fn draw(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut v = self.0;
        v = (v ^ (v >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        v = (v ^ (v >> 27)).wrapping_mul(0x94d049bb133111eb);
        (((v ^ (v >> 31)) as u128 * n as u128) >> 64) as usize
    }
}
pub fn population(f: &str, partition: &str, world: usize, n: usize) -> Vec<String> {
    let mut rng = Stream::new(&format!("{f}/{partition}/{world}"));
    if f == "permutation" {
        let lines: Vec<_> = include_str!("../../fixtures/teaching.txt")
            .lines()
            .cycle()
            .take(n)
            .collect();
        let mut bytes = lines.concat().into_bytes();
        assert!(bytes.is_ascii());
        for i in (1..bytes.len()).rev() {
            bytes.swap(i, rng.draw(i + 1));
        }
        let mut start = 0;
        return lines
            .iter()
            .map(|s| {
                let end = start + s.len();
                let text = String::from_utf8(bytes[start..end].to_vec()).unwrap();
                start = end;
                text
            })
            .collect();
    }
    (0..n)
        .map(|_| {
            let mut history = [rng.draw(8), rng.draw(8), rng.draw(8)];
            let mut doc = String::new();
            while rng.draw(128) != 0 {
                assert!(doc.len() < MAX_STORY_BYTES);
                let [a, b, c] = history;
                let trigger = match f {
                    "order2" => Some(b),
                    "common" if c == 1 => Some(b),
                    "rare" if [b, c] == [1, 2] => Some(a),
                    _ => None,
                };
                let letter = if f == "harmonic" {
                    // Cumulative weights 840 divided by the 1-based rank.
                    let r = rng.draw(2283);
                    [840, 1260, 1540, 1750, 1918, 2058, 2178, 2283].partition_point(|&v| v <= r)
                } else if let Some(prev) = trigger.filter(|_| rng.draw(8) != 0) {
                    (prev + 1) % 8
                } else {
                    rng.draw(8)
                };
                doc.push((b'a' + letter as u8) as char);
                history = [b, c, letter];
            }
            doc
        })
        .collect()
}
pub fn positive(f: &str, key: &[u8]) -> bool {
    match f {
        "order2" => key.len() == 2,
        "common" => matches!(key, [_, b'b']),
        "rare" => matches!(key, [_, b'b', b'c']),
        _ => false,
    }
}
pub fn planted(f: &str) -> usize {
    match f {
        "order2" => 64,
        "common" | "rare" => 8,
        _ => 0,
    }
}
