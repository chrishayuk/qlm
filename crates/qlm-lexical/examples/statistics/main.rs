//! Frozen synthetic investigation, separate from operational qualification.
mod world;
use qlm_lexical::{Error, Evidence, Model, Result};
use serde::Serialize;
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    fs,
    io::{BufWriter, Write},
    path::Path,
    time::Instant,
};
use world::{planted, population, positive, Stream, FAMILIES};

const WORLDS: usize = 64;
const FUTURE: usize = 24;
fn error(e: impl std::fmt::Display) -> Error {
    Error::Other(e.to_string())
}
fn out(p: &Path, name: &str) -> Result<BufWriter<fs::File>> {
    Ok(BufWriter::new(
        fs::File::create_new(p.join(name)).map_err(error)?,
    ))
}
fn emit(w: &mut impl Write, v: impl Serialize) -> Result<()> {
    serde_json::to_writer(&mut *w, &v).map_err(error)?;
    writeln!(w).map_err(error)
}
fn digest(bytes: &[u8]) -> String {
    knotrail::pin(bytes)
        .iter()
        .map(|v| format!("{v:02x}"))
        .collect()
}

fn keys(m: &Model) -> Result<Vec<Evidence>> {
    let mut unique = BTreeMap::new();
    for (i, s) in m.stories().iter().enumerate().take(m.rule().fit_stories) {
        for end in 1..=s.len() {
            for e in m.spans_at(i, end)? {
                unique.entry(e.key.clone()).or_insert(e);
            }
        }
    }
    Ok(unique.into_values().collect())
}
#[derive(Debug, Serialize)]
struct Counts {
    tp: usize,
    fp: usize,
}
fn count(f: &str, es: &[Evidence], allow: impl Fn(&Evidence) -> bool) -> Counts {
    let mut n = Counts { tp: 0, fp: 0 };
    for e in es.iter().filter(|e| allow(e)) {
        if positive(f, &e.key) {
            n.tp += 1
        } else {
            n.fp += 1
        }
    }
    n
}
fn summarize(f: &str, series: &[Counts]) -> Value {
    let mut fp = 0;
    let mut tp = 0;
    let mut worlds = 0;
    let mut rates = vec![];
    for c in series {
        fp += c.fp;
        tp += c.tp;
        worlds += usize::from(c.fp > 0);
        rates.push(c.fp as f64 / (c.tp + c.fp).max(1) as f64);
    }
    let n = series.len();
    let mut rng = Stream::new("whole-world-bootstrap");
    let mut resamples: Vec<_> = (0..2000)
        .map(|_| (0..n).map(|_| rates[rng.draw(n)]).sum::<f64>() / n as f64)
        .collect();
    resamples.sort_by(f64::total_cmp);
    let possible = n * planted(f);
    json!({"worlds":n,"false_worlds":worlds,"fp":fp,"tp":tp,"fdr":rates.iter().sum::<f64>()/n as f64,
 "bootstrap95":[resamples[49],resamples[1949]],"possible":possible,"sensitivity":if possible == 0 { None } else { Some(tp as f64/possible as f64) }})
}
fn main() -> Result<()> {
    let dir = std::env::args().nth(1).ok_or("supply fresh output path")?;
    let p = Path::new(&dir);
    fs::create_dir(p).map_err(error)?;
    let mut records = out(p, "worlds.jsonl")?;
    let mut receipts = out(p, "paired.jsonl")?;
    let mut threshold = 1f64;
    let mut summary = vec![];
    let start = Instant::now();
    for partition in ["calibration", "confirmation"] {
        if partition == "confirmation" {
            emit(&mut out(p, "threshold.json")?, json!({"bits":threshold}))?;
        }
        for &f in &FAMILIES {
            if partition == "calibration" && planted(f) > 0 {
                continue;
            }
            let mut maxima = vec![];
            let mut arms: [Vec<Counts>; 3] = Default::default();
            let (mut candidates, mut eligible, mut discoverable) = (0, 0, 0);
            let (mut helped, mut hurt, mut ties, mut absent) = (0, 0, 0, 0);
            let (mut gross, mut loss) = (0., 0.);
            let mut timings = vec![];
            for w in 10000..10000 + WORLDS {
                let group = format!("{f}/{partition}/{w}");
                let docs = population(f, partition, w, 100);
                let tmp = tempfile::tempdir().map_err(error)?;
                let path = tmp.path().join("world.db");
                let since = Instant::now();
                let pin = Model::build(&path, &docs)?;
                let fit = since.elapsed().as_micros();
                let since = Instant::now();
                let m = Model::open(&path, &pin)?;
                let reopen = since.elapsed().as_micros();
                let es = keys(&m)?;
                let size = es.len();
                assert_eq!(
                    m.inventory(),
                    (size, es.iter().filter(|e| e.passes_screen).count())
                );
                candidates += size;
                discoverable += count(f, &es, |_| true).tp;
                let supported = count(f, &es, |e| e.checks >= 2);
                eligible += supported.tp;
                let max = es
                    .iter()
                    .filter(|e| e.checks >= 2)
                    .map(|e| e.gain)
                    .fold(1., f64::max);
                maxima.push(max);
                let charge = 1. + libm::log2(size.max(1) as f64);
                let raw = count(f, &es, |e| e.passes_screen);
                let charged = count(f, &es, |e| e.checks >= 2 && e.gain > charge);
                let calibrated = count(f, &es, |e| e.checks >= 2 && e.gain > threshold);
                emit(
                    &mut records,
                    json!({"group":group,"pin":pin,"fit_us":fit,"open_us":reopen,"candidates":size,"eligible":supported,"max":max,"raw":raw,"charge":charged,"calibrated":(partition=="confirmation").then_some(&calibrated)}),
                )?;
                timings.push((fit, reopen));
                arms[0].push(raw);
                arms[1].push(charged);
                arms[2].push(calibrated);
                if partition != "confirmation" {
                    continue;
                }
                let best = es
                    .iter()
                    .filter(|e| e.passes_screen)
                    .max_by(|a, b| a.gain.total_cmp(&b.gain).then_with(|| b.key.cmp(&a.key)));
                let Some(best) = best else {
                    absent += 1;
                    emit(
                        &mut receipts,
                        json!({"group":group,"key":null,"producer":pin,"family":size}),
                    )?;
                    continue;
                };
                let off = Model::set_span(&path, &pin, &best.key, false)?;
                let control = Model::open(&path, &off)?;
                let future = population(f, "future", w, FUTURE);
                let mut before = vec![];
                let mut after = vec![];
                let key = digest(&best.key);
                for (i, text) in future.iter().enumerate() {
                    let origin = format!("{f}/future/{w}/{i}");
                    let a = control.score(text)?.bits;
                    let b = m.score(text)?.bits;
                    before.push((origin.clone(), Some(-a)));
                    after.push((origin.clone(), Some(-b)));
                    emit(
                        &mut receipts,
                        json!({"group":group,"origin":origin,"partition":"future","key":key,"family":size,"producer":pin,"control":off,"scorer":"lexical-native-v3-libm-joint","fit_gain":best.gain,"ancestry":"passing-prefixes-80/20-max","enabled_bits":b,"withheld_bits":a,"gain":a-b}),
                    )?;
                }
                let paired = knotrail_learn::qualify_scores(&before, &after).map_err(error)?;
                gross += paired.gross_gain;
                loss += paired.gross_loss;
                if paired.net > 0. {
                    helped += 1
                } else if paired.net < 0. {
                    hurt += 1
                } else {
                    ties += 1
                }
            }
            maxima.sort_by(f64::total_cmp);
            if partition == "calibration" {
                threshold = threshold.max(maxima[61]);
            }
            let report = json!({"partition":partition,"family":f,"candidates":candidates,"discoverable_true":discoverable,"eligible_true":eligible,"order62":maxima[61],
 "original":summarize(f,&arms[0]),"count_charge":summarize(f,&arms[1]),"max_screen":(partition=="confirmation").then(||summarize(f,&arms[2])),
 "followup":(partition=="confirmation").then(||json!({"helped":helped,"hurt":hurt,"ties":ties,"absent":absent,"gross_bits":gross,"loss_bits":loss,"net_bits":gross-loss})),
 "total_fit_us":timings.iter().map(|x|x.0).sum::<u128>(),"total_open_us":timings.iter().map(|x|x.1).sum::<u128>()});
            println!("{partition} {f} {:.1}s", start.elapsed().as_secs_f64());
            summary.push(report);
            records.flush().map_err(error)?;
            receipts.flush().map_err(error)?;
        }
    }
    let mut dest = out(p, "summary.json")?;
    serde_json::to_writer_pretty(
        &mut dest,
        &json!({"threshold":threshold,"families":summary,"elapsed_ms":start.elapsed().as_millis()}),
    )
    .map_err(error)?;
    dest.flush().map_err(error)
}
