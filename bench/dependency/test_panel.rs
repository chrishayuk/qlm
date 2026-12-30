pub(super) fn trial()->Result7<()>{
 let v=std::env::args().collect::<Vec<_>>();
 let p=|i:usize|Path::new(&v[i]);
 match v[1].as_str(){
 "init"=>{let ck=Checkpoint::open(p(2))?;println!("{}",save(&ck,template()?,p(3),&sha256_hex(b"empty"))?);},
 "fit"=>fit(&Checkpoint::open(p(2))?,p(3),p(4),p(5),v[6].parse()?)?,
 _=>return Err("mode".into())
 };Ok(())
}
