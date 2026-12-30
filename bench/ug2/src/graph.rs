//! Knotrail is the sole execution scheduler. A vector lane is a token occurrence.
//! A relation returns an absolute occurrence, never a symbol. 0 means absent.
use knotrail::{
    compute::{Call, Limits, Operations, Session},
    ordered2::{commit, Body, EdgeDecl, Edit, Graph, Store, Value},
    snapshot::{pin, Id, Pin},
};
use std::collections::BTreeMap;
pub const INPUT: Id = 1;
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum V {
    Data(Vec<[u32; 3]>),
    Map(Vec<u32>),
}
impl V {
    pub fn data(&self) -> &[[u32; 3]] {
        if let Self::Data(a) = self {
            a
        } else {
            panic!()
        }
    }
    pub fn map(&self) -> &[u32] {
        if let Self::Map(a) = self {
            a
        } else {
            panic!()
        }
    }
}
fn relation(data: &[[u32; 3]], op: u8) -> V {
    let mut seen = BTreeMap::new();
    let mut out = vec![0u32; data.len()];
    for i in 1..data.len() {
        let key = (data[i][0], data[i][2]);
        out[i] = match op {
            b'I' => i as u32,
            b'L' if data[i - 1][0] == key.0 => i as u32 - 1,
            b'R' if i + 1 < data.len() && data[i + 1][0] == key.0 => i as u32 + 1,
            b'L' | b'R' => 0,
            b'P' | b'N' => {
                let prev = seen.insert(key, i).unwrap_or(0);
                if op == b'N' {
                    if prev > 0 {
                        out[prev] = i as u32
                    };
                    0
                } else {
                    prev as u32
                }
            }
            _ => panic!(),
        }
    }
    V::Map(out)
}
pub fn agrees(d: &[[u32; 3]], a: usize, b: usize) -> bool {
    a != 0 && b != 0 && d[a][2] == d[b][2]
}
pub struct Kernel(pub usize);
impl Operations for Kernel {
    type Value = V;
    type Error = &'static str;
    fn version(&self) -> Pin {
        pin(format!("ug2-square/{}", self.0).as_bytes())
    }
    fn identity(&self, v: &V) -> Pin {
        let mut b = vec![];
        let it: &[u32] = match v {
            V::Data(d) => {
                b.push(0);
                d.as_flattened()
            }
            V::Map(m) => {
                b.push(1);
                m
            }
        };
        for i in it {
            b.extend(i.to_le_bytes())
        }
        pin(&b)
    }
    fn size(&self, v: &V) -> usize {
        32 + match v {
            V::Data(d) => d.capacity() * 12,
            V::Map(m) => m.capacity() * 4,
        }
    }
    fn run(&self, c: Call<'_, V>) -> Result<V, Self::Error> {
        let arg = |i: usize| c.inputs[i].value().unwrap();
        let record = c.node.record;
        Ok(match record.label {
            "if_equal" => {
                let d = arg(0).data();
                let l = arg(1).map();
                let r = arg(2).map();
                let yes = arg(3).map();
                let no = arg(4).map();
                V::Map(
                    (0..l.len())
                        .map(|i| {
                            if agrees(d, l[i] as usize, r[i] as usize) {
                                yes[i]
                            } else {
                                no[i]
                            }
                        })
                        .collect(),
                )
            }
            "axis0" | "axis1" => {
                let data = arg(0).data();
                let mut start = 1;
                let mut out = vec![0];
                while start < data.len() {
                    let mut stop = start + 1;
                    while stop < data.len() && data[stop][0] == data[start][0] {
                        stop += 1
                    }
                    if (stop - start) * (stop - start) + out.len() > 2000000 {
                        return Err("pair domain");
                    }
                    for i in start..stop {
                        for j in start..stop {
                            out.push(if record.label == "axis0" {
                                i as u32
                            } else {
                                j as u32
                            })
                        }
                    }
                    start = stop;
                }
                V::Map(out)
            }
            "null_like" => V::Map(vec![0; arg(0).map().len()]),
            "advance" => {
                let data = arg(0).data();
                let before = arg(1).map();
                let after = arg(2).map();
                let mut width = vec![0; data.len()];
                let mut at = 1;
                while at < data.len() {
                    let mut end = at + 1;
                    while end < data.len() && data[end][0] == data[at][0] {
                        end += 1
                    }
                    width[at..end].fill(end - at);
                    at = end
                }
                if before.len() != after.len() {
                    return Err("incompatible pair domains");
                }
                let mut out = vec![0; before.len()];
                for i in 1..before.len() {
                    let a = before[i] as usize;
                    let b = after[i] as usize;
                    if b == 0 {
                        continue;
                    }
                    if a == 0 || data[a][0] != data[b][0] {
                        return Err("cross-scope map");
                    }
                    let j = i
                        .checked_add_signed((b as isize - a as isize) * width[a] as isize)
                        .ok_or("invalid pair")?;
                    if j >= before.len() || before[j] != after[i] {
                        return Err("not axis zero");
                    }
                    out[i] = j as u32;
                }
                V::Map(out)
            }
            "prior" => {
                let n = arg(0).data().len();
                let mut v = vec![1u32; n];
                v[0] = 0;
                V::Map(v)
            }
            "none" => V::Map(vec![0; arg(0).data().len()]),
            "observations" => c.observed.ok_or("missing")?.clone(),
            "relation" => {
                let Some(Value::Int(o)) = record.get("op") else {
                    return Err("op");
                };
                relation(arg(0).data(), o as u8)
            }
            "compose" => {
                let b = arg(1).map();
                V::Map(arg(0).map().iter().map(|&x| b[x as usize]).collect())
            }
            _ => return Err("operation"),
        })
    }
}
#[derive(Default)]
pub struct Plan {
    pub edits: Vec<Edit>,
    pub n: Id,
    pub edges: Id,
    pub names: BTreeMap<String, Id>,
}
impl Plan {
    pub fn add(&mut self, label: &str, o: u8, uses: &[Id]) -> Id {
        self.n += 1;
        self.edits.push(Edit::PutNode(
            self.n,
            Body::new(label, 1, &[("op", Value::Int(o as i64))]).unwrap(),
        ));
        let row = uses
            .iter()
            .enumerate()
            .map(|(k, &target)| {
                self.edges += 1;
                EdgeDecl {
                    id: self.edges,
                    target,
                    port: 0,
                    weight: 1.,
                    body: Body::new(
                        if label == "choose" && k > 0 {
                            "option"
                        } else {
                            "reads"
                        },
                        1,
                        &[],
                    )
                    .unwrap(),
                }
            })
            .collect();
        self.edits.push(Edit::SetRow(self.n, row));
        self.n
    }
    pub fn path(&mut self, s: &str) -> Id {
        if let Some(&id) = self.names.get(s) {
            return id;
        }
        if self.n == 0 {
            self.add("observations", 0, &[]);
        }
        if s.is_empty() {
            return self.path("I");
        }
        let id = if s.len() == 1 {
            self.add("relation", s.as_bytes()[0], &[INPUT])
        } else {
            let (pre, b) = s.split_at(s.len() - 1);
            let a = self.path(pre);
            let b = self.path(b);
            self.add("compose", 0, &[a, b])
        };
        self.names.insert(s.to_owned(), id);
        id
    }
    pub fn run<T>(
        &self,
        input: V,
        bound: usize,
        cb: impl FnOnce(&Graph<'_>, &mut Session<Kernel>) -> T,
    ) -> T {
        assert!(self.n <= 150000 && bound > 0);
        let mut store = Store::new();
        let rev = commit(&store, &[], &self.edits)
            .unwrap()
            .admit(&mut store)
            .unwrap();
        let g = Graph::open(&store, rev).unwrap();
        let mut session = Session::new(
            Kernel(bound),
            &g,
            Limits {
                operations: self.n as usize + 1,
                workers: 1,
                remembered: 0,
            },
        )
        .unwrap();
        session.observe(&g, [(INPUT, input)]).unwrap();
        cb(&g, &mut session)
    }
}
