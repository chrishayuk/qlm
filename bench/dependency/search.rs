use qlm_block::{declared::{Feature,Shape,Reach,Quantity,Measure,Origin,Pick,When,Step as S,Path as Walk,Named,Declarations}, lexical::FORM, occurrence::{Form,reuse::{Reuse,Weighted,Path as Use},gate::Input}, sections::{NativeModel,EntryPoint,write_native}};
use qlm_format::{Checkpoint,sha256_hex,native::NativeHashes};
use qlm_wgraph::{sequence::{PRECEDES as NEXT,IN_SENTENCE as IN},Mode};
use std::path::Path;
type Result7<T>=Result<T,Box<dyn std::error::Error>>;
type Session=ComposedSession<Arc<Model>>;
const WIDTH:usize=66;
const LEN:usize=128;
fn load(path:&Path)->Result7<(Shell,Reuse)> {
 let ck=Checkpoint::open(path)?;
 let sections=Sections::from_checkpoint(&ck)?;
 let Some(Form::Reuse(read))=sections.occurrences.clone() else{return Err("wrong checkpoint".into())};
 let c=Composition::from_sections(sections,&ck.vocab)?;
 Ok((Shell{m:Arc::new(Model::from_checkpoint_base_only(&ck)?),c},read))
}
fn save(base:&Checkpoint,read:Reuse,out:&Path,hash:&str)->Result7<String>{
 let config=&base.manifest["config"];
 let sections=Sections{occurrences:Some(read.into()),composition:vec![CompositionStage::Occurrences],..Default::default()};
 let model=NativeModel{arrays:base.arrays.clone(),ints:base.ints.clone(),vocab:base.vocab.clone(),provenance:base.provenance()["model"].clone(),config:config.as_object().unwrap().iter().filter(|(k,_)| !["requires","policies","occurrence_read","composition"].contains(&k.as_str())).map(|(k,v)|(k.clone(),v.clone())).collect()};
 let rec=json!({"writer":"experimental/dependency-07","sources":[{"path":"examples","sha256":hash}],"base":base.id});
 let provenance=["occurrence_read","composition"].map(|k|(k.into(),rec.clone())).into();
 let hashes=NativeHashes{engine:sha256_hex(&fs::read(std::env::current_exe()?)?),population:hash.into()};
 Ok(write_native(&model,&sections,config["policies"].clone(),&provenance,&[],&hashes,EntryPoint::ReuseTask,out,"2026-12-27T18:45:00Z")?)
}
fn template()->Result7<Reuse>{
 let mut r:Reuse=serde_json::from_value(json!({"version":3,"text":"sentences/1","width":WIDTH,"unknown":null,"max_tokens":LEN,"rarity_floor":"0.01","gate":[Weighted{evidence:Input::Constant,scale:1.,weight:12.}],"fitted_words":64,"paths":[Weighted{evidence:Use::Rarity,scale:1.,weight:0.}]}))?;
 r.rarity=vec![0.;WIDTH];Ok(r)
}
fn shift(n:i32)->Vec<S>{
 vec![if n<0{S::back(NEXT)}else{S::out(NEXT)};n.unsigned_abs() as usize]
}
fn vocabulary()->Vec<Named>{
 let mut all=vec![];
 for q in 0..4 {
  for a in -4..=5 {
   for b in -4..=4 {
    if a==0 && b!=0 {continue}
    for outside in [false,true]{
     let mut anchor=shift(-q);
     anchor.push(S::out(FORM));
     if b!=0 {anchor.push(S::back(FORM));anchor.extend(shift(b));anchor.push(S::out(FORM));}
     let mut steps=shift(a);
     if a==5{steps=vec![S::out(IN),S::back(IN)]}
     steps.push(S::out(FORM));
     let mut p=Walk::new(Origin::Subject,vec![S::back(FORM)]).keeping(steps,When::Meets,Walk::new(Origin::Latest,anchor));
     if outside{p=p.keeping(vec![S::out(IN)],When::Misses,Walk::new(Origin::Latest,vec![S::out(IN)]))}
     for shape in [Shape::Reciprocal,Shape::Identity]{
      let feature=Feature::new(Quantity::Measure{reach:Reach::Path(p.clone()),pick:Pick::Latest,measure:Measure::Steps},shape);
      all.push(Named{name:format!("q{q}_a{a}_b{b}_closed{outside}_{shape:?}"),feature});
     }
    }
   }
  }
 }
 all.sort_by_key(|w|w.feature.paths().map(|x|x.size()).sum::<usize>());
 all
}
fn set(r:&mut Reuse,choice:&Named){
 r.version=5;
 let weight=if choice.feature.shape==Shape::Reciprocal{512.}else{1.};
 r.declared=Some(Declarations{gate:vec![],paths:vec![Weighted{evidence:choice.clone(),weight,scale:1.}]});
}
fn session(sh:&Shell,x:&[u32])->Result7<Session>{
 if x.is_empty()|| x.len()>LEN ||x.iter().any(|&i|i>=66||i==64){return Err("inputs".into())}
 let mut s=sh.c.session(sh.m.clone(),qlm_block::Policy::Threshold,LEN)?;
 for &i in x {s.push_unscored_from(i,Mode::Observed)?;}
 Ok(s)
}
fn arg(row:&[f64])->u32{
 row.iter().enumerate().max_by(|a,b|a.1.total_cmp(b.1).then(b.0.cmp(&a.0))).unwrap().0 as u32
}
fn predict(r:&Reuse,s:&Session)->Result7<Vec<f64>>{
 let g=s.document().graph();
 Ok(r.predict(&g,&[-(WIDTH as f64).ln();WIDTH]).map_err(|e|format!("{e:?}"))?)
}
fn fit(base:&Checkpoint,initial:&Path,path:&Path,out:&Path,limit:usize)->Result7<()>{
 let raw=fs::read(path)?;
 let samples:Vec<(Vec<u32>,u32)>=serde_json::from_slice(&raw)?;
 if !(1..=128).contains(&samples.len()){return Err("examples".into())}
 let (sh,mut r)=load(initial)?;
 let data=samples.iter().map(|(x,y)|Ok((session(&sh,x)?,*y))).collect::<Result7<Vec<_>>>()?;
 let mut results=vec![];
 let all=vocabulary();
 if all.len()>limit{return Err("search cap".into())}
 for (i,w) in all.iter().enumerate(){
  set(&mut r,w);
  r.check(WIDTH).map_err(|e|format!("{}: {e:?}",w.name))?;
  let mut errors=0;
  for (s,y) in &data {errors+=usize::from(arg(&predict(&r,s)?)!=*y)}
  results.push((errors,i,w.name.clone()));
 }
 results.sort();
 let choice=&all[results[0].1];
 set(&mut r,choice);
 let id=save(base,r.clone(),out,&sha256_hex(&raw))?;
 let (live,loaded)=load(out)?;
 for (x,_) in samples.iter(){
  let mut s=session(&live,x)?;
  assert_eq!(predict(&loaded,&s)?,predict(&r,&s)?);
  assert_eq!(arg(&predict(&r,&s)?),arg(&s.next_log_probs()?));
 }
 println!("{}",json!({"id":id,"feature":choice,"scores":results,"n":samples.len()}));Ok(())
}
