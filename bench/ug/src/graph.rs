//! Knotrail is the sole execution scheduler. A vector lane is a token occurrence.
//! A relation returns an absolute occurrence, never a symbol. 0 means absent.
use knotrail::{
    compute::{Call, Limits, Operations, Session},
    ordered2::{commit, Body, EdgeDecl, Edit, Graph, Outgoing, Store, Value},
    snapshot::{pin, Id, Pin},
};
use std::collections::BTreeMap;
pub const ALPHA: &[u8] = b"LRFTAEPNUD";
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
    let mut out = vec![0; data.len()];
    let mut rows = vec![];
    let mut same = BTreeMap::<(u32, u32), Vec<usize>>::new();
    for (i, &[w, r, s]) in data.iter().enumerate().skip(1) {
        if i == 1 || r != data[i - 1][1] {
            rows.push(i)
        }
        same.entry((w, s)).or_default().push(i);
    }
    rows.push(data.len());
    for (k, p) in rows.windows(2).enumerate() {
        let (l, h) = (p[0], p[1]);
        for i in l..h {
            let [w, _, s] = data[i];
            let eq = &same[&(w, s)];
            let j = match op {
                b'L' if i > l => i - 1,
                b'R' if i + 1 < h => i + 1,
                b'F' => l,
                b'T' => h - 1,
                b'A' | b'E' | b'P' | b'N' => {
                    let (a, b) = (
                        eq.partition_point(|&v| v < l),
                        eq.partition_point(|&v| v < h),
                    );
                    match op {
                        b'A' if a > 0 => eq[0],
                        b'E' if b < eq.len() => *eq.last().unwrap(),
                        b'A' | b'N' if b < eq.len() => eq[b],
                        b'E' | b'P' if a > 0 => eq[a - 1],
                        _ => 0,
                    }
                }
                b'U' if k > 0 && data[l - 1][0] == w && rows[k - 1] + i - l < l => {
                    rows[k - 1] + i - l
                }
                b'D' if h < data.len() && data[h][0] == w && h + i - l < rows[k + 2] => h + i - l,
                b'I' => i,
                _ => 0,
            };
            out[i] = j as u32;
        }
    }
    V::Map(out)
}
pub struct Kernel(pub usize);
impl Operations for Kernel {
    type Value = V;
    type Error = &'static str;
    fn version(&self) -> Pin {
        pin(format!("ug4/{}", self.0).as_bytes())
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
    fn is_candidate(&self, e: &Outgoing<'_>) -> bool {
        e.record.label == "option"
    }
    fn select(&self, c: &Call<'_, V>) -> Result<Vec<Id>, Self::Error> {
        let choices = c.inputs[0].value().ok_or("choice")?.map();
        let mut selected = vec![false; c.inputs.len() - 1];
        for &j in choices {
            *selected.get_mut(j as usize).ok_or("range")? = true;
        }
        Ok(selected
            .into_iter()
            .enumerate()
            .filter_map(|(i, yes)| yes.then_some(c.inputs[i + 1].edge.id))
            .collect())
    }
    fn run(&self, c: Call<'_, V>) -> Result<V, Self::Error> {
        let arg = |i: usize| c.inputs[i].value().unwrap();
        let record = c.node.record;
        Ok(match record.label {
            "field" => {
                let Some(Value::Int(o)) = record.get("op") else {
                    return Err("field");
                };
                let data = arg(0).data();
                let mut start = 1;
                let mut m = vec![0u32; data.len()];
                for i in 1..data.len() {
                    if i == 1 || data[i - 1][0] != data[i][0] {
                        start = i
                    }
                    let j = start + o as usize;
                    if j < data.len() && data[j][0] == data[i][0] {
                        m[i] = j as u32
                    }
                }
                V::Map(m)
            }
            "if_equal" => {
                let d = arg(0).data();
                let l = arg(1).map();
                let r = arg(2).map();
                let yes = arg(3).map();
                let no = arg(4).map();
                V::Map(
                    (0..l.len())
                        .map(|i| {
                            if l[i] == 0 || r[i] == 0 {
                                0
                            } else if d[l[i] as usize][2] == d[r[i] as usize][2] {
                                yes[i]
                            } else {
                                no[i]
                            }
                        })
                        .collect(),
                )
            }
            "from_end" => {
                let Some(Value::Int(o)) = record.get("op") else {
                    return Err("slot");
                };
                let data = arg(0).data();
                V::Map(vec![data[data.len() - 1 - o as usize][2]])
            }
            "none" => V::Map(vec![0; arg(0).data().len()]),
            "payload" => {
                let d = arg(0).data();
                V::Map(arg(1).map().iter().map(|&x| d[x as usize][2]).collect())
            }
            "choose" => {
                let choices = arg(0).map();
                if choices.len() == 1 {
                    arg(choices[0] as usize + 1).clone()
                } else {
                    V::Map(
                        choices
                            .iter()
                            .enumerate()
                            .map(|(i, &x)| arg(x as usize + 1).map()[i])
                            .collect(),
                    )
                }
            }
            "number" if c.observed.is_some() => c.observed.unwrap().clone(),
            "number" => {
                let Some(Value::Int(o)) = record.get("op") else {
                    return Err("op");
                };
                V::Map(vec![o as u32])
            }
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
            "filter" => {
                let Some(Value::Int(test)) = record.get("op") else {
                    return Err("test");
                };
                V::Map(
                    arg(0)
                        .map()
                        .iter()
                        .enumerate()
                        .map(|(i, &k)| {
                            let keep = match test {
                                0 => k == 0,
                                1 => k > 0,
                                2 => k as usize == i,
                                _ => false,
                            };
                            if keep {
                                i as u32
                            } else {
                                0
                            }
                        })
                        .collect(),
                )
            }
            "repeat" => {
                let a = arg(0).map();
                V::Map(
                    (0..a.len())
                        .map(|i| {
                            let mut j = i;
                            for _ in 0..self.0 {
                                if a[j] == 0 {
                                    return j as u32;
                                }
                                j = a[j] as usize;
                            }
                            if a[j] == 0 {
                                j as u32
                            } else {
                                0
                            }
                        })
                        .collect(),
                )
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
        let (prefix, c) = s.split_at(s.len() - 1);
        let id = if let Some(n) = s.as_bytes()[0]
            .checked_sub(b'a')
            .filter(|v| *v < 10 && prefix.is_empty())
        {
            let a = self.path(&(ALPHA[n as usize] as char).to_string());
            self.add("filter", 0, &[a])
        } else if prefix.is_empty() && s.as_bytes()[0].is_ascii_lowercase() {
            let n = s.as_bytes()[0] - b'k';
            let a = self.path(&(ALPHA[n as usize] as char).to_string());
            self.add("filter", 1, &[a])
        } else if prefix.is_empty() && s.as_bytes()[0].is_ascii_digit() {
            let n = s.as_bytes()[0] - b'0';
            let a = self.path(&(ALPHA[n as usize] as char).to_string());
            self.add("filter", 2, &[a])
        } else if prefix.is_empty() {
            self.add("relation", c.as_bytes()[0], &[INPUT])
        } else {
            let x = self.path(prefix);
            if c == "*" {
                self.add("repeat", 0, &[x])
            } else {
                let y = self.path(c);
                self.add("compose", 0, &[x, y])
            }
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
