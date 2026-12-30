//! Lower learned conditional paths into one ordinary Knotrail plan.
use crate::{cover::*, graph::*};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    time::Instant,
};
#[derive(Serialize, Deserialize, Default, Debug)]
pub struct Predictions {
    pub words: Map,
    pub picks: Map,
    pub exact: usize,
    pub refs: usize,
    pub local: usize,
    pub null: usize,
    pub nodes: u64,
    pub edges: u64,
    pub us: u128,
}
fn reach(p: &mut Plan, ops: &[u64], paths: &mut BTreeMap<Path, u64>, steps: &[usize]) -> u64 {
    if let Some(&id) = paths.get(steps) {
        return id;
    }
    let last = steps.len() - 1;
    let x = reach(p, ops, paths, &steps[..last]);
    let id = p.add("then", 0, &[x, ops[steps[last]]]);
    paths.insert(steps.to_vec(), id);
    id
}
pub fn apply(rows: &[Case], rules: &[Rule]) -> Predictions {
    let start = Instant::now();
    if rules.is_empty() {
        return Predictions {
            picks: vec![0; rows.len()],
            words: vec![0; rows.len()],
            null: rows.len(),
            ..Predictions::default()
        };
    }
    let mut b = Batch::new(rows.iter().map(|c| &c.obs));
    let size = b.values.len();
    let id = b.maps.len();
    b.maps.push((0..size as u32).collect());
    b.maps.push(b.values.clone());
    let mut lex = BTreeSet::new();
    let mut literals = BTreeSet::new();
    for r in rules {
        if let Test::Is(_, v) = r.guard {
            lex.insert(v);
        }
        if let Emit::Word(v) = r.action {
            literals.insert(v);
        }
    }
    let mut dictionary = BTreeMap::new();
    let mut answers = BTreeMap::new();
    for v in lex {
        dictionary.insert(v, b.maps.len());
        b.maps.push(vec![v])
    }
    for v in literals {
        answers.insert(v, b.maps.len());
        let mut refs = vec![b.values.len() as u32; size];
        refs[0] = 0;
        b.values.push(v);
        b.maps.push(refs)
    }
    let mut p = Plan::default();
    let ops = p.basis(b.maps.len());
    let mut paths = BTreeMap::new();
    paths.insert(vec![], ops[id]);
    let mut masks = BTreeMap::new();
    let mut root = None;
    for r in rules {
        let mut choice = match &r.action {
            Emit::Read(w) => reach(&mut p, &ops, &mut paths, w),
            Emit::Word(x) => ops[answers[x]],
        };
        if let Test::Is(w, _) | Test::Present(w) = &r.guard {
            let mut g = reach(&mut p, &ops, &mut paths, w);
            if let Test::Is(_, v) = r.guard {
                let mask = *masks
                    .entry(v)
                    .or_insert_with(|| p.add("eqmap", 0, &[ops[id + 1], ops[dictionary[&v]]]));
                g = p.add("then", 0, &[g, mask])
            }
            choice = p.add("when", 0, &[g, choice])
        }
        if let Some(x) = root {
            choice = p.add("or", 0, &[choice, x])
        }
        root = Some(choice)
    }
    p.run(&b, |_, s| {
        let out = s.value(0, root.unwrap()).unwrap();
        let mut y = Predictions {
            nodes: p.n,
            edges: p.edges,
            ..Predictions::default()
        };
        for (i, &j) in b.q.iter().enumerate() {
            let a = out[j];
            let v = b.values[a as usize];
            let addr = if a as usize >= size {
                u32::MAX
            } else {
                b.local(i, a)
            };
            y.words.push(v);
            y.picks.push(addr);
            y.exact += usize::from(v == b.y[i]);
            y.refs += usize::from(addr > 0 && addr != u32::MAX && addr == rows[i].target);
            y.local += usize::from(addr > 0 && addr != u32::MAX);
            y.null += usize::from(a == 0)
        }
        y.us = start.elapsed().as_micros();
        y
    })
}
pub fn verify(rows: &[Case], z: &List) -> Predictions {
    let y = apply(rows, &z.rules);
    assert_eq!(y.exact, z.hits);
    assert_eq!(z.valid + y.null, z.n);
    y
}

/// Audit the intermediate as a causal variable, after fitting is complete.
pub fn intervene(
    rows: &[Case],
    truth: &[[u32; 3]],
    program: &crate::hinge::Block,
) -> serde_json::Value {
    extended(rows, truth, program, &[])
}
pub fn extended(
    rows: &[Case],
    truth: &[[u32; 3]],
    program: &crate::hinge::Block,
    extra: &[crate::orbit::Loop],
) -> serde_json::Value {
    use serde_json::json;
    let start = Instant::now();
    let mut b = Batch::new(rows.iter().map(|c| &c.obs));
    let id = b.maps.len();
    b.maps.push((0..b.values.len() as u32).collect());
    b.maps.push(b.values.clone());
    let mut lex = BTreeMap::new();
    for c in [&program.a, &program.b] {
        if let Test::Is(_, k) = c.cond {
            lex.insert(k, b.maps.len());
            b.maps.push(vec![k]);
        }
    }
    crate::orbit::literals(&mut b, &mut lex, extra);
    let mut p = Plan::default();
    let ops = p.basis(b.maps.len());
    let mut axes = ops[..id].to_vec();
    axes.extend(crate::orbit::lower(&mut p, &ops, id, &lex, extra));
    let mut paths = BTreeMap::new();
    paths.insert(vec![], ops[id]);
    let mut labels = vec![];
    for c in [&program.a, &program.b] {
        let mut g = match &c.cond {
            Test::Always => ops[id],
            Test::Present(w) | Test::Is(w, _) => reach(&mut p, &axes, &mut paths, w),
        };
        if let Test::Is(_, k) = c.cond {
            let eq = p.add("eqmap", 0, &[ops[id + 1], ops[lex[&k]]]);
            g = p.add("then", 0, &[g, eq])
        }
        let v = reach(&mut p, &axes, &mut paths, &c.yes);
        let w = reach(&mut p, &axes, &mut paths, &c.no);
        labels.push(p.add("branch", 0, &[g, v, w]))
    }
    let root = p.add("then", 0, &labels);
    p.run(&b,|graph,s|{
  let x=s.value(0,labels[0]).unwrap().clone();let y=s.value(0,labels[1]).unwrap().clone();
  let out=s.value(0,root).unwrap().clone();
  let read=|m:&Map|b.q.iter().enumerate().map(|(i,&j)|b.local(i,m[j])).collect::<Map>();
  let middle=read(&x);let endpoint=read(&out);
  let latent=middle.iter().zip(truth).filter(|(a,t)|**a==t[0]).count();
  let refs=endpoint.iter().zip(rows).filter(|(a,r)|**a==r.target).count();
  let hits=rows.len()-b.loss(&out);let original=s.provenance(0,root);let mut interventions=vec![];
  let us=start.elapsed().as_micros();
  for mode in ["redirect","sham","remove"]{
   let mut swap=x.clone();
   for(i,&q)in b.q.iter().enumerate(){
    let (lo,hi)=b.limits[i];
    if mode=="sham"{let a=if q==lo{hi-1}else{lo};swap[a]=if swap[a]==0{q as u32}else{0}}
    else{swap[q]=if mode=="remove"{0}else{lo as u32-1+truth[i][1]}}
   }
   let expected:Map=swap.iter().map(|&j|y[j as usize]).collect();
   let t=Instant::now();
   s.probe(|probe|{
    let report=probe.intervene(graph,0,labels[0],Some(swap)).unwrap();
    let z=probe.value(0,root).unwrap();assert_eq!(z,&expected);
    let picks=read(z);
    if mode=="sham"{assert_eq!(picks,endpoint)}
    if mode=="remove"{assert!(picks.iter().all(|&a|a==0))}
    let moved=picks.iter().zip(&endpoint).filter(|(a,b)|a!=b).count();
    let alternate=picks.iter().zip(truth).filter(|(a,t)|**a==t[2]).count();
    let joint=picks.iter().zip(truth).zip(endpoint.iter().zip(rows)).filter(|((a,t),(b,c))|**a==t[2]&&**b==c.target).count();
    interventions.push(json!({"mode":mode,"picks":picks,"moved":moved,"alternate":alternate,"joint":joint,"ran":report.ran(),"us":t.elapsed().as_micros()}))
   });
   assert_eq!(s.value(0,root).unwrap(),&out);assert_eq!(s.provenance(0,root),original)
  }
  json!({"latent":latent,"refs":refs,"hits":hits,"middle":middle,"endpoint":endpoint,"interventions":interventions,"us":us,"nodes":p.n,"edges":p.edges})
 })
}
