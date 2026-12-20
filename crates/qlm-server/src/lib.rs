//! Local-only transports. State and decisions stay in qlm-api.
use axum::{
    extract::{DefaultBodyLimit, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use qlm_api::rpc::Engine;
use serde_json::{json, Value};
use std::io::{BufRead, Read, Write};
use std::sync::Arc;
mod wire;

const LIMIT: usize = 1024 * 1024;
pub fn start(args: &[String]) -> Result<(), String> {
    let usage = "qlm rpc CKPT --max-tokens N | qlm serve --model CKPT --port PORT --max-tokens N";
    let (path, n, port) = match args {
        [cmd, path, m, n] if cmd == "rpc" && m == "--max-tokens" => (path, n, None),
        [cmd, k, path, p, v, m, n]
            if cmd == "serve" && k == "--model" && p == "--port" && m == "--max-tokens" =>
        {
            (path, n, Some(v.parse::<u16>().map_err(|_| usage)?))
        }
        _ => return Err(usage.into()),
    };
    let limit = n.parse().map_err(|_| usage)?;
    if let Some(port) = port {
        return tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|e| e.to_string())?
            .block_on(serve(path.clone(), limit, port))
            .map_err(|e| e.to_string());
    }
    let mut engine = Engine::open(path, limit).map_err(|e| format!("{e:?}"))?;
    let mut input = std::io::stdin().lock();
    let mut out = std::io::stdout().lock();
    loop {
        let mut line = String::new();
        let len = (&mut input)
            .take(LIMIT as u64 + 1)
            .read_line(&mut line)
            .map_err(|e| e.to_string())?;
        if len == 0 {
            return Ok(());
        }
        if len > LIMIT {
            return Err("RPC line too large".into());
        }
        if let Some(r) = engine.rpc(&line) {
            writeln!(out, "{r}")
                .and_then(|_| out.flush())
                .map_err(|e| e.to_string())?
        }
    }
}

type Job = (
    bool,
    Value,
    tokio::sync::oneshot::Sender<Result<Value, String>>,
);
#[derive(Clone)]
struct Service {
    info: Arc<Value>,
    jobs: tokio::sync::mpsc::Sender<Job>,
}
async fn serve(path: String, limit: usize, port: u16) -> std::io::Result<()> {
    let listener = tokio::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, port)).await?;
    let (jobs, mut rx) = tokio::sync::mpsc::channel::<Job>(4);
    let (ready, loaded) = tokio::sync::oneshot::channel();
    std::thread::spawn(move || {
        let engine = match Engine::open(&path, limit) {
            Ok(e) => e,
            Err(e) => {
                let _ = ready.send(Err(std::io::Error::other(format!("{e:?}"))));
                return;
            }
        };
        if ready.send(Ok(engine.info())).is_err() {
            return;
        }
        while let Some((generate, p, tx)) = rx.blocking_recv() {
            if !tx.is_closed() {
                let _ = tx.send(
                    (if generate {
                        serde_json::from_value(p)
                            .map_err(|e| qlm_api::Refusal::Invalid(e.to_string()))
                            .and_then(|request| engine.generate(request))
                    } else {
                        engine.run(&p)
                    })
                    .map_err(|e| format!("{e:?}")),
                );
            }
        }
    });
    let info = loaded.await.map_err(std::io::Error::other)??;
    eprintln!(
        "http://{} model={}",
        listener.local_addr()?,
        info["checkpoint_id"]
    );
    let state = Service {
        info: Arc::new(info),
        jobs,
    };
    let app = Router::new()
        .route("/v1/models", get(models))
        .route("/v1/responses", post(responses))
        .route("/v1/chat/completions", post(chat))
        .route(
            "/qlm/v1/capabilities",
            get(async |State(s): State<Service>| Json((*s.info).clone())),
        )
        .route("/qlm/v1/run", post(native))
        .layer(DefaultBodyLimit::max(LIMIT))
        .with_state(state);
    axum::serve(listener, app).await
}

async fn models(State(s): State<Service>) -> Json<Value> {
    Json(
        json!({"object":"list","data":[{"id":s.info["checkpoint_id"],"object":"model","created":0,"owned_by":"local"}]}),
    )
}
async fn responses(State(s): State<Service>, headers: HeaderMap, Json(v): Json<Value>) -> Response {
    request(s, headers, v, Some(false)).await
}
async fn chat(State(s): State<Service>, headers: HeaderMap, Json(v): Json<Value>) -> Response {
    request(s, headers, v, Some(true)).await
}
async fn native(State(s): State<Service>, headers: HeaderMap, Json(v): Json<Value>) -> Response {
    request(s, headers, v, None).await
}
fn fail(status: StatusCode, code: &str, message: &str) -> Response {
    (
        status,
        Json(json!({"error":{"type":"invalid_request_error","code":code,"message":message}})),
    )
        .into_response()
}
async fn request(s: Service, headers: HeaderMap, v: Value, chat: Option<bool>) -> Response {
    if headers.contains_key("origin") {
        return fail(StatusCode::FORBIDDEN, "origin", "Browser requests disabled");
    }
    let model = &s.info["checkpoint_id"];
    let (params, stream) = if let Some(chat) = chat {
        if v.get("model") != Some(model) {
            return fail(
                StatusCode::NOT_FOUND,
                "model_not_found",
                "Use the checkpoint ID from /v1/models",
            );
        }
        match wire::decode(v, chat, s.info["max_tokens"].as_u64().unwrap()) {
            Ok(args) => args,
            Err(e) => return fail(StatusCode::BAD_REQUEST, "unsupported_request", &e),
        }
    } else {
        (v, false)
    };
    let (tx, rx) = tokio::sync::oneshot::channel();
    if s.jobs.try_send((chat.is_some(), params, tx)).is_err() {
        return fail(
            StatusCode::SERVICE_UNAVAILABLE,
            "busy",
            "Engine unavailable",
        );
    }
    let answer = match rx.await {
        Ok(Ok(r)) => r,
        Ok(Err(e)) => return fail(StatusCode::BAD_REQUEST, "refused", &e),
        Err(_) => {
            return fail(
                StatusCode::INTERNAL_SERVER_ERROR,
                "execution_failed",
                "Worker stopped",
            )
        }
    };
    let Some(chat) = chat else {
        return Json(answer).into_response();
    };
    if let Some(err) = answer["error"].as_str() {
        return fail(StatusCode::BAD_REQUEST, "refused", err);
    }
    wire::encode(model, &answer, chat, stream)
}
