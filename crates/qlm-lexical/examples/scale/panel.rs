use super::Fallible;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{collections::HashSet, path::Path};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Panel {
    pub train: Vec<String>,
    pub held: Vec<String>,
}
pub fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
fn synthetic(n: usize) -> Panel {
    // Deliberately small vocabulary with many reusable partial histories.
    let names = ["Ada", "Li", "Noa", "Zoë", "Sam", "Ari", "Lea", "Pia"];
    let pairs = [
        ("puppy", "ball."),
        ("kitten", "milk."),
        ("bird", "seed."),
        ("rabbit", "carrot."),
    ];
    let places = ["gate", "oak", "shed", "lake", "hill", "mill", "barn"];
    let colours = ["red", "green", "blue", "pink", "grey"];
    let mut state = 0x45464131u64;
    let mut draw = |n: usize| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 32) as usize) % n
    };
    let train=(0..n).map(|i|{
        let (animal,ending)=pairs[draw(pairs.len())];
        let place=places[draw(places.len())];
        let name=names[draw(names.len())];
        let colour=colours[draw(colours.len())];
        format!("{name} saw a {colour} {animal} by the {place}. The {animal} wanted the {ending} {}",i%113)
    }).collect();
    let held = (0..64)
        .map(|i| {
            let (animal, mut ending) = pairs[i % 4];
            if i % 11 == 0 {
                ending = "flibberwock.";
            }
            let name = if i % 5 == 0 {
                "Névo"
            } else {
                names[(i / 4) % 8]
            };
            format!(
                "At {} {name} saw a {} {animal}. The {animal} wanted the {ending}",
                500 + i,
                colours[i % 5]
            )
        })
        .collect();
    Panel { train, held }
}

pub fn load(n: usize, external: &[String]) -> Fallible<(Panel, String)> {
    let bytes = match external {
        [] => serde_json::to_vec(&synthetic(n))?,
        [path, sha] => {
            let path = Path::new(path);
            if !path.is_file() || path.metadata()?.len() > 200_000_000 {
                return Err("input bound".into());
            }
            let raw = std::fs::read(path)?;
            if &hash(&raw) != sha {
                return Err("panel checksum mismatch".into());
            }
            raw
        }
        _ => return Err("use no panel arguments or PATH SHA256".into()),
    };
    let panel: Panel = serde_json::from_slice(&bytes)?;
    if panel.train.len() != n || panel.held.is_empty() || panel.held.len() > 1000 {
        return Err("panel sizes".into());
    }
    let train: HashSet<_> = panel.train.iter().collect();
    let mut unique = HashSet::new();
    for s in &panel.held {
        if s.len() > 8192
            || s.trim_ascii_end() != s
            || !s.contains(' ')
            || s.ends_with(' ')
            || train.contains(s)
            || !unique.insert(s)
        {
            return Err(
                "held stories must be distinct from all others and end with a space-delimited form"
                    .into(),
            );
        }
        let (p, last) = s.rsplit_once(' ').unwrap();
        if p.is_empty()
            || p.trim_ascii_end() != p
            || last.split_ascii_whitespace().next() != Some(last)
        {
            return Err("invalid probe boundary".into());
        }
    }
    Ok((panel, hash(&bytes)))
}
