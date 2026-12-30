//! Controlled language fixtures. Only the token stream reaches acquisition.
use crate::{
    graph::Case,
    stream::{row, Lex},
    Rng,
};
use serde::{Deserialize, Serialize};
const PEOPLE: &str =
    "mara ava rose iris omar theo jules alice harry dave beth jane luca kyle eric sue";
const NEW: &str =
    "harper leo finn mia nora zara lily edgar ian sienna victor rita aziz gus nate peter";
const ITEMS:&str="pear bell cup kite ring bag fork pen cat book lamp drum watch ball brush doll scarf boot seed coin";
const OTHER:&str="shell stone fan glass toy rosebud button melon stick card shellfish block hat string feather mask letter towel wheel key";
#[derive(Clone, Serialize, Deserialize)]
pub struct Spec {
    pub seed: u64,
    pub labels: usize,
    pub tests: usize,
    pub style: String,
    pub cap: crate::cover::Limits,
}
fn story(r: &mut Rng, lex: &mut Lex, style: &str, name: &str) -> (Case, [u32; 3]) {
    let known = matches!(name, "train" | "iid" | "age" | "phrase");
    let mut actors = if known { PEOPLE } else { NEW }
        .split_whitespace()
        .collect::<Vec<_>>();
    let mut goods = if known { ITEMS } else { OTHER }
        .split_whitespace()
        .collect::<Vec<_>>();
    r.perm(&mut actors);
    r.perm(&mut goods);
    let width = if name == "wide" { 7 } else { 4 };
    let versions = match name {
        "third" => 3,
        "age" => 3 + r.pick(2),
        "more" | "combined" | "cross" | "noise" | "verb_long" => 5 + r.pick(4),
        _ => 2,
    };
    let person = r.pick(width);
    let history = r.pick(2) == 1 && style == "time";
    let mut result = vec![];
    let mut mentions = vec![];
    let mut addresses = vec![];
    let mut order = (0..width)
        .flat_map(|i| std::iter::repeat_n(i, versions))
        .collect::<Vec<_>>();
    r.perm(&mut order);
    let mut passive = order
        .iter()
        .map(|_| r.pick(2) == 1 && style != "active")
        .collect::<Vec<_>>();
    if name == "active" || name == "passive" {
        passive.fill(name == "passive")
    }
    let (verb, past, base) = if matches!(name, "verb" | "verb_long") {
        ("bought", "bought", "buy")
    } else {
        ("chose", "chosen", "choose")
    };
    let mut earlier = vec![];
    for (j, &i) in order.iter().enumerate() {
        let a = actors[i];
        let v = if name == "collision" {
            goods[j % 3]
        } else {
            goods[j % goods.len()]
        };
        let position = if passive[j] {
            let pos = result.len();
            result.extend([v, "was", past, "by", a, "."]);
            if name == "cross" {
                result.insert(pos + 1, "eventually")
            }
            pos
        } else {
            result.push(a);
            if name == "adverb" {
                result.push("quietly")
            }
            if name == "phrase" {
                if r.pick(2) == 1 {
                    result.push("very")
                }
                result.push("quietly")
            }
            if matches!(
                name,
                "padding" | "combined" | "cross" | "noise" | "verb_long"
            ) {
                let adv = ["after", "a", "very", "long", "pause", "for", "thought"];
                result.extend(&adv[..5 + 2 * r.pick(2)])
            }
            result.push(verb);
            let pos = result.len();
            result.extend([v, "."]);
            pos
        };
        if i == person {
            addresses.push(1 + result.iter().rposition(|&x| x == actors[person]).unwrap() as u32);
            mentions.push(position)
        } else {
            earlier.push(position)
        }
    }
    if matches!(name, "negative" | "noise") {
        result.extend([actors[person], "rejected", goods[15], "."])
    }
    let first = history ^ (name == "switch");
    let time = if first { "first" } else { "last" };
    result.extend(["what", "did", actors[person], base, time, "?"]);
    let index = mentions[usize::from(!first) * (mentions.len() - 1)];
    if name == "payload" {
        result[index] = goods[17]
    }
    if name == "sham" {
        result[earlier[0]] = goods[17]
    }
    let mut values = result.iter().map(|w| lex.id(w)).collect::<Vec<_>>();
    if name == "separator" {
        for (i, w) in result.iter().enumerate() {
            if *w == "." {
                values[i] = lex.id(&format!("marker{i}"))
            }
        }
    }
    if name == "cipher" {
        for v in &mut values {
            *v = lex.id(&format!("anon{v}"))
        }
    }
    let j = usize::from(!first) * (mentions.len() - 1);
    let k = mentions.len() - 1 - j;
    (
        row(values.clone(), values[index], index as u32 + 1),
        [addresses[j], addresses[k], mentions[k] as u32 + 1],
    )
}
pub fn data(s: &Spec, lex: &mut Lex, name: &str) -> Vec<Case> {
    traced(s, lex, name).0
}
pub fn traced(s: &Spec, lex: &mut Lex, name: &str) -> (Vec<Case>, Vec<[u32; 3]>) {
    let train = name == "train";
    let mut r = Rng(s.seed
        ^ match name {
            "train" => 0x3280,
            "age" => 0x3711ffaa,
            "phrase" => 0x55a1e763,
            _ => 0xaa5509,
        });
    (0..if train { s.labels } else { s.tests })
        .map(|_| story(&mut r, lex, &s.style, name))
        .unzip()
}
