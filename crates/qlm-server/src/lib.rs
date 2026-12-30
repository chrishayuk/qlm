//! Offline, loopback-only, single prepared model. No publication over HTTP.
use axum::{
    extract::{DefaultBodyLimit, State},
    http::StatusCode,
    routing::{get, post},
    Json, Router,
};
use qlm_api::{Result, Runner};
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};
type Handle = Arc<Mutex<Runner>>;
type Reply = std::result::Result<Json<Value>, (StatusCode, Json<Value>)>;
fn bad(e: impl ToString) -> (StatusCode, Json<Value>) {
    (
        StatusCode::BAD_REQUEST,
        Json(json!({"error":{"message":e.to_string()}})),
    )
}
async fn call(h: Handle, m: &'static str, v: Value) -> Reply {
    let mut r = h.try_lock().map_err(|_| {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"error":"busy"})),
        )
    })?;
    r.execute(m, v, &|| false).map(Json).map_err(bad)
}
async fn run(State(h): State<Handle>, Json(v): Json<Value>) -> Reply {
    call(h, "model.run", v).await
}
async fn info(State(h): State<Handle>) -> Reply {
    call(h, "model.info", json!({})).await
}
async fn models(State(h): State<Handle>) -> Reply {
    let v = info(State(h)).await?.0;
    Ok(Json(
        json!({"object":"list","data":[{"object":"model","id":v["result"]["pin"]}]}),
    ))
}
async fn complete(State(h): State<Handle>, Json(p): Json<Value>) -> Reply {
    external(h, p, "completion").await
}
async fn chat(State(h): State<Handle>, Json(p): Json<Value>) -> Reply {
    external(h, p, "chat").await
}
async fn responses(State(h): State<Handle>, Json(p): Json<Value>) -> Reply {
    external(h, p, "response").await
}
async fn external(h: Handle, p: Value, kind: &str) -> Reply {
    let meta = info(State(h.clone())).await?.0;
    let v = &meta["result"];
    if p["model"] != v["pin"] || p.get("stream").is_some_and(|x| x != false) {
        return Err(bad("select the pinned model and non-streaming mode"));
    }
    let (key, budget) = match kind {
        "chat" => ("messages", "max_tokens"),
        "response" => ("input", "max_output_tokens"),
        _ => ("prompt", "max_tokens"),
    };
    if p.as_object()
        .ok_or_else(|| bad("expected object"))?
        .keys()
        .any(|s| !["model", key, budget, "seed", "stream"].contains(&s.as_str()))
    {
        return Err(bad("unsupported sampling or request parameter"));
    }
    let prompt = if kind == "chat" {
        match p[key].as_array().map(Vec::as_slice) {
            Some([m]) if m["role"] == "user" && m.as_object().is_some_and(|o| o.len() == 2) => {
                &m["content"]
            }
            _ => {
                return Err(bad(
                    "single user completion only, use experiment.turn for transcripts",
                ))
            }
        }
    } else {
        &p[key]
    };
    let res=call(h,"model.run",json!({"prompt":prompt,"steps":p[budget],"seed":p["seed"],"evidence_offset":0,"evidence_limit":0})).await?.0;
    let r = &res["result"];
    let text = &r["continuation"];
    let id = format!("qlm-{}", qlm_api::sha256(p.to_string().as_bytes()));
    let finish = if r["stop"] == "limit" {
        "length"
    } else {
        "stop"
    };
    let obj = match kind {
        "response" => {
            json!({"object":"response","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":text}]}]})
        }
        "chat" => {
            json!({"object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":text},"finish_reason":finish}]})
        }
        _ => {
            json!({"object":"text_completion","choices":[{"index":0,"text":text,"finish_reason":finish}]})
        }
    };
    let mut out = obj;
    out["model"] = v["pin"].clone();
    out["id"] = json!(id);
    out["qlm_stop"] = r["stop"].clone();
    Ok(Json(out))
}
pub fn serve(r: Runner, port: u16) -> Result<()> {
    let app = Router::new()
        .route("/qlm/v1/run", post(run))
        .route("/qlm/v1/capabilities", get(info))
        .route("/v1/models", get(models))
        .route("/v1/completions", post(complete))
        .route("/v1/chat/completions", post(chat))
        .route("/v1/responses", post(responses))
        .layer(DefaultBodyLimit::max(1048576))
        .with_state(Arc::new(Mutex::new(r)));
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| e.to_string())?
        .block_on(async {
            let sock = tokio::net::TcpListener::bind(("127.0.0.1", port))
                .await
                .map_err(|e| e.to_string())?;
            eprintln!(
                "Listening on {}",
                sock.local_addr().map_err(|e| e.to_string())?
            );
            axum::serve(sock, app).await.map_err(|e| e.to_string())
        })
}
