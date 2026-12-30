//! Audit exact operand positions in an already executed Knotrail graph.
//! The audit never computes a prediction.
use crate::{ambiguity::*, graph::*};
use knotrail::{
    compute::Session,
    ordered2::{Edit, Value},
};
pub struct Audit<'a> {
    pub p: &'a Plan,
    pub session: &'a Session<Kernel>,
    pub choices: &'a Arena,
    pub start: usize,
}
impl Audit<'_> {
    fn token(&self, j: usize) -> u16 {
        if j == 0 {
            0
        } else {
            self.choices.var[j - self.start]
        }
    }
    pub fn support(&self, id: u64, i: usize) -> u16 {
        if i == 0 {
            return 0;
        }
        let k = 2 * (id as usize - 1);
        let (Edit::PutNode(node, body), Edit::SetRow(row, deps)) =
            (&self.p.edits[k], &self.p.edits[k + 1])
        else {
            panic!()
        };
        assert_eq!((*node, *row), (id, id));
        let rec = body.record();
        let src = |j: usize| deps[j].target;
        let value = |a| self.session.value(0, a).unwrap().map()[i] as usize;
        let raw = self.session.value(0, INPUT).unwrap().data();
        match rec.label {
            "none" => 0,
            "relation" => {
                let Some(Value::Int(code)) = rec.get("op") else {
                    panic!()
                };
                let op = code as u8;
                if matches!(op, b'L' | b'R' | b'I') {
                    return 0;
                }
                assert!(op == b'P' || op == b'N');
                let dest = value(id);
                let end = if dest != 0 {
                    dest
                } else if op == b'P' {
                    self.start
                } else {
                    self.start + self.choices.length() - 1
                };
                let mut m = self.token(i);
                let sym = raw[i][2];
                for k in i.min(end)..=i.max(end) {
                    let t = k - self.start;
                    if self.choices.obs[t] == sym || self.choices.alternate[t] == sym {
                        m |= self.token(k)
                    }
                }
                m
            }
            "compose" => self.support(src(0), i) | self.support(src(1), value(src(0))),
            "if_equal" => {
                let a = value(src(1));
                let b = value(src(2));
                let edge = if agrees(raw, a, b) { 3 } else { 4 };
                self.support(src(1), i)
                    | self.support(src(2), i)
                    | self.token(a)
                    | self.token(b)
                    | self.support(src(edge), i)
            }
            _ => panic!("unsupported dependency"),
        }
    }
    pub fn result(&self, id: u64, i: usize) -> u16 {
        self.support(id, i) | self.token(self.session.value(0, id).unwrap().map()[i] as usize)
    }
}
