//! Version 1. One worker holds one verified checkpoint and at most one live document.
use super::*;
use serde::Deserialize;

pub const VERSION: &str = "qlm/1";
#[derive(Debug)]
pub enum Refusal {
    Invalid(String),
    Unsupported,
    StaleSession,
    Engine(String),
    Occurrence(qlm_block::occurrence::ReadError),
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid(s) | Self::Engine(s) => f.write_str(s),
            Self::Occurrence(e) => write!(f, "{e}"),
            Self::Unsupported => f.write_str("Unsupported operation"),
            Self::StaleSession => f.write_str("Unknown or stale session"),
        }
    }
}
impl std::error::Error for Refusal {}
impl From<qlm_block::occurrence::ReadError> for Refusal {
    fn from(e: qlm_block::occurrence::ReadError) -> Self {
        Self::Occurrence(e)
    }
}
impl From<String> for Refusal {
    fn from(message: String) -> Self {
        Self::Engine(message)
    }
}
impl From<&str> for Refusal {
    fn from(message: &str) -> Self {
        Self::Invalid(message.into())
    }
}

pub struct Engine {
    id: String,
    model: Loaded,
    header: Value,
    serial: u64,
    live: Option<Session>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    jsonrpc: String,
    method: String,
    params: Option<Map<String, Value>>,
}

/// Measure the wire payload without building a second serialized report.
/// The graph visitor separately charges traversal and logical scratch.
struct EvidenceSize {
    limit: u64,
    bytes: u64,
}
impl std::io::Write for EvidenceSize {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        let len = bytes.len() as u64;
        if len > self.limit - self.bytes {
            return Err(std::io::Error::other(
                "invocation evidence exceeds byte limit",
            ));
        }
        self.bytes += len;
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Engine {
    pub fn open(path: &str, budget: usize) -> Result<Self, Refusal> {
        if budget == 0 {
            return Err(Refusal::Invalid("zero budget".into()));
        }
        let (model, header) = load(path, budget)?;
        let id = header["checkpoint_id"]
            .as_str()
            .ok_or_else(|| Refusal::Engine("Missing checkpoint ID".into()))?
            .to_owned();
        Ok(Self {
            id,
            model,
            header,
            serial: 0,
            live: None,
        })
    }
    pub fn id(&self) -> &str {
        &self.id
    }
    pub fn info(&self) -> Value {
        let mut info = self.header.clone();
        info["api"] = json!(VERSION);
        info["max_edits"] = json!(MAX_EDITS);
        info["max_tokens"] = json!(self.model.max_tokens);
        info["capabilities"] = json!({"generation":true,"position_evidence":true,"occurrence_links":self.model.occurrences.as_ref().is_some_and(|f| f.rules().is_some()),"identity_links":self.model.clauses.is_some() || self.model.occurrences.as_ref().is_some_and(|f| f.rules().is_none())});
        if self.model.composition.graph_call_limit().is_some() {
            info["capabilities"]["invocations"] = json!("graph-calls/1");
        }
        info
    }
    pub fn generate(&self, request: Generate) -> Result<Value, Refusal> {
        let budget = request.max_tokens;
        let input = json!(request);
        let params = &input;
        self.check(params)?;
        let (mut answer, _, end) = self.model.run_document(params, false)?;
        let ids = answer["ids"]
            .as_array()
            .ok_or_else(|| Refusal::Engine("Missing generated IDs".into()))?;
        let limited = ids.len() == budget && ids.last() != Some(&json!(end));
        answer["finish_reason"] = json!(if limited { "length" } else { "stop" });
        Ok(answer)
    }
    pub fn run(&self, params: &Value) -> Result<Value, Refusal> {
        self.check(params)?;
        self.model
            .run_document(params, false)
            .map(|(out, _, _)| out)
    }
    fn check(&self, params: &Value) -> Result<(), Refusal> {
        if params["max_tokens"]
            .as_u64()
            .is_none_or(|n| n > self.model.max_tokens as u64)
        {
            return Err(Refusal::Invalid("missing or excessive max_tokens".into()));
        }
        Ok(())
    }
    pub fn open_session(&mut self, params: &Value) -> Result<Value, Refusal> {
        self.check(params)?;
        let (answer, s, _) = self.model.run_document(params, false)?;
        if let Some(err) = answer["error"].as_str() {
            return Err(Refusal::Engine(err.into()));
        }
        self.serial = self.serial.checked_add(1).ok_or(Refusal::Unsupported)?;
        self.live = Some(s);
        Ok(json!({"session":self.serial,"answer":answer}))
    }
    pub fn session(&self, id: u64) -> Result<&Session, Refusal> {
        self.live
            .as_ref()
            .filter(|_| id == self.serial)
            .ok_or(Refusal::StaleSession)
    }
    pub fn explain(&self, id: u64, position: usize) -> Result<Value, Refusal> {
        self.session(id)?
            .evidence(position)
            .map(|e| e.to_json())
            .map_err(|e| Refusal::Engine(format!("{e:?}")))
    }
    // Inspect the committed document only. Charge the inspection separately
    // so a short report budget cannot affect generation or the next replay.
    fn invocations(
        &self,
        id: u64,
        max_reads: u64,
        max_scratch: u64,
        max_evidence_bytes: u64,
    ) -> Result<Value, Refusal> {
        use qlm_block::cycle::selection::EligibilityError::Budget;
        let session = self.session(id)?;
        if self.model.composition.graph_call_limit().is_none() {
            return Err(Refusal::Unsupported);
        }
        let mut reads = 0u64;
        let mut peak = 0;
        let evidence = qlm_block::invoke::scoped::invocations(session, &mut |n, held| {
            reads = reads.checked_add(n).ok_or(Budget)?;
            peak = peak.max(held);
            if reads > max_reads || peak > max_scratch {
                return Err(Budget);
            }
            Ok(())
        })
        .map_err(Refusal::Engine)?;
        let mut measured = EvidenceSize {
            limit: max_evidence_bytes,
            bytes: 0,
        };
        serde_json::to_writer(&mut measured, &evidence)
            .map_err(|e| Refusal::Engine(e.to_string()))?;
        let mut report = json!({"inspection":{"reads":reads,"peak_scratch":peak,"evidence_bytes":measured.bytes}});
        report["evidence"] = evidence;
        Ok(report)
    }
    fn call(&mut self, r: Request) -> Result<Value, Refusal> {
        let params = r.params.unwrap_or_default();
        let count = params.len();
        let p = Value::Object(params);
        let num = |k: &str| p[k].as_u64().ok_or_else(|| Refusal::Invalid(k.into()));
        match r.method.as_str() {
            "model.info" if count == 0 => Ok(self.info()),
            "model.run" => self.run(&p),
            "session.open" => self.open_session(&p),
            "graph.invocations" if count == 4 => self.invocations(
                num("session")?,
                num("max_reads")?,
                num("max_scratch")?,
                num("max_evidence_bytes")?,
            ),
            "graph.explain" if count == 2 => self.explain(
                num("session")?,
                usize::try_from(num("position")?)
                    .map_err(|_| Refusal::Invalid("position".into()))?,
            ),
            "session.replay" if count == 1 => {
                let diff = self
                    .session(num("session")?)?
                    .replay_difference()
                    .map_err(|e| Refusal::Engine(format!("{e:?}")))?;
                if let Some(d) = diff {
                    return Err(Refusal::Engine(format!("{d:?}")));
                }
                Ok(json!({"replay_equal":true}))
            }
            "session.close" if count == 1 => {
                self.session(num("session")?)?;
                self.live = None;
                Ok(Value::Null)
            }
            _ => Err(Refusal::Unsupported),
        }
    }
    pub fn rpc(&mut self, line: &str) -> Option<Value> {
        let mut obj = match serde_json::from_str::<Value>(line) {
            Ok(Value::Object(o)) => o,
            Ok(_) => return Some(error(Value::Null, -32600, "Invalid Request")),
            Err(_) => return Some(error(Value::Null, -32700, "Parse error")),
        };
        let id = obj.remove("id");
        if id
            .as_ref()
            .is_some_and(|i| !i.is_null() && !i.is_string() && !i.is_number())
        {
            return Some(error(Value::Null, -32600, "Invalid ID"));
        }
        let Ok(req) = serde_json::from_value::<Request>(Value::Object(obj)) else {
            return Some(error(Value::Null, -32600, "Invalid Request"));
        };
        if req.jsonrpc != "2.0" {
            return Some(error(Value::Null, -32600, "JSON-RPC 2.0 required"));
        }
        let result = self.call(req);
        let id = id?;
        Some(match result {
            Ok(value) => {
                let mut response = json!({"jsonrpc":"2.0","id":id});
                response["result"] = value;
                response
            }
            Err(Refusal::Invalid(s)) => error(id, -32602, &s),
            Err(Refusal::Unsupported) => error(id, -32601, "Unsupported method or parameters"),
            Err(Refusal::StaleSession) => error(id, -32001, "Unknown or stale session"),
            Err(Refusal::Occurrence(e)) => error(id, -32003, &e.to_string()),
            Err(Refusal::Engine(s)) => error(id, -32002, &s),
        })
    }
}
fn error(id: Value, code: i32, message: &str) -> Value {
    json!({"jsonrpc":"2.0","id":id,"error":{"code":code,"message":message}})
}
