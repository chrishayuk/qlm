//! Fit a base model from prepared text, count a finished one's exact memory again from another text, or fit a composed
//! read (the reuse, clause or selected read) over a finished one. The request file declares which, with every source,
//! setting and budget.
use crate::interrupt;
use qlm_api::base::{Event, Product, Refusal, Stage, Task};
use qlm_block::sections::EntryPoint;
use serde_json::{json, Value};
use std::{cell::RefCell, fs, io::Write, path::Path, time::Instant};

const PLAN: &str = "--plan";
pub const USAGE: &str = "qlm fit REQUEST OUT PROGRESS CREATED | qlm fit REQUEST --plan";

pub fn main(args: &[String]) {
    if let Err(e) = run(args) {
        super::fail(&e)
    }
}

fn text(e: impl std::fmt::Display) -> String {
    e.to_string()
}

fn run(args: &[String]) -> Result<(), String> {
    interrupt::watch();
    let request = |path: &String| fs::read(path).map_err(|e| format!("{path}: {e}"));
    match args {
        [path, flag] if flag == PLAN => {
            let task = Task::new(&request(path)?, &interrupt::requested).map_err(text)?;
            println!("{}", task.summary());
            Ok(())
        }
        [path, out, progress, created] => train(&request(path)?, Path::new(out), progress, created),
        _ => Err(USAGE.into()),
    }
}

/// One flushed JSON object a line, and the finished stages for the final report.
struct Log {
    file: fs::File,
    began: Instant,
    stages: Vec<Value>,
    error: Option<std::io::Error>,
}

impl Log {
    fn line(&mut self, stage: &str, event: Value) -> Value {
        let mut row = json!({"stage": stage, "elapsed_s": self.began.elapsed().as_secs_f64(),
            "process_peak_bytes": peak_bytes()});
        if let (Value::Object(row), Value::Object(event)) = (&mut row, event) {
            row.extend(event);
        }
        // a failed write must not stop a long fit; it is reported at the end
        if let Err(e) = writeln!(self.file, "{row}").and_then(|()| self.file.flush()) {
            self.error.get_or_insert(e);
        }
        row
    }

    fn event(&mut self, stage: Stage, event: Event) {
        let (event, finished) = match event {
            Event::Done(mark, result) => {
                let mut row = json!(mark);
                row["result"] = result;
                (row, true)
            }
            other => (json!(other), false),
        };
        let row = self.line(stage.name(), event);
        if finished {
            self.stages.push(row);
        }
    }
}

/// Why no checkpoint was written, and the event the progress log ends with.
struct Stopped {
    event: &'static str,
    reason: String,
}

impl From<Refusal> for Stopped {
    fn from(e: Refusal) -> Self {
        let event = match e {
            Refusal::Cancelled(_) => "cancelled",
            _ => "refused",
        };
        Self {
            event,
            reason: e.to_string(),
        }
    }
}

fn train(request: &[u8], out: &Path, progress: &str, created: &str) -> Result<(), String> {
    if out.exists() {
        return Err(format!("{} already exists", out.display()));
    }
    let engine = super::engine_digest()?;
    let log = RefCell::new(Log {
        file: fs::File::create_new(progress).map_err(|e| format!("{progress}: {e}"))?,
        began: Instant::now(),
        stages: vec![],
        error: None,
    });
    let model = || -> Result<(Value, String, Option<Value>), Stopped> {
        let task = Task::new(request, &interrupt::requested)?;
        let corpus = task.summary();
        let row = json!({"event": "done", "result": corpus.clone()});
        log.borrow_mut().line(Stage::Corpus.name(), row);
        let observe = |stage, event| log.borrow_mut().event(stage, event);
        let fitted = task.fit(&interrupt::requested, &observe)?;
        let by = match fitted {
            Product::Base(_) => EntryPoint::FitCommand,
            Product::Recount(_) => EntryPoint::RecountCommand,
            // recorded by the task itself
            Product::Composed(_) => EntryPoint::FitCommand,
        };
        let report = fitted.report();
        let id = fitted.save(out, by, engine.clone(), created)?;
        drop(fitted);
        // the model that was written, as a later process will read it
        qlm_api::load(&out.to_string_lossy(), 1).map_err(|e| Stopped {
            event: "refused",
            reason: format!("{e:?}"),
        })?;
        Ok((corpus, id, report))
    }();
    let mut log = log.into_inner();
    let (corpus, id, report) = match model {
        Ok(done) => done,
        Err(e) => {
            log.line("fit", json!({"event": e.event, "reason": e.reason}));
            return Err(e.reason);
        }
    };
    log.line("fit", json!({"event": "saved", "checkpoint_id": id}));
    let lost = log.error.map(text);
    println!(
        "{}",
        json!({"checkpoint_id": id, "engine": engine, "corpus": corpus, "stages": log.stages,
            "result": report, "progress_error": lost})
    );
    Ok(())
}

/// Not measured on this platform.
#[cfg(not(unix))]
fn peak_bytes() -> Option<u64> {
    None
}

/// The most memory this process has held so far (it never falls, so a stage's own peak is at most this).
#[cfg(unix)]
fn peak_bytes() -> Option<u64> {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::zeroed();
    // SAFETY: getrusage fills the struct it is given, and it is read only when the call reports success.
    let usage = unsafe {
        if libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) != 0 {
            return None;
        }
        usage.assume_init()
    };
    // macOS counts bytes, Linux kibibytes
    let unit = if cfg!(target_os = "macos") { 1 } else { 1024 };
    u64::try_from(usage.ru_maxrss).ok().map(|n| n * unit)
}
