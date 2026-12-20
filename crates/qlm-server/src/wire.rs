//! Narrow, single-turn text compatibility. No chat template, prompt rewriting or model selection.
use super::*;
use axum::response::{sse::Event, Sse};
use std::sync::atomic::{AtomicU64, Ordering};

pub fn decode(v: Value, chat: bool, budget: u64) -> Result<(Value, bool), String> {
    let mut obj = v.as_object().ok_or("Expected object")?.clone();
    obj.remove("model");
    let stream = serde_json::from_value::<bool>(obj.remove("stream").unwrap_or(json!(false)))
        .map_err(|_| "Expected boolean stream")?;
    let (text, limit) = if chat {
        let messages = obj.remove("messages").ok_or("Missing messages")?;
        let [msg] = messages
            .as_array()
            .ok_or("Expected messages array")?
            .as_slice()
        else {
            return Err("Only one user message is supported".into());
        };
        if msg["role"] != "user" || msg.as_object().is_none_or(|m| m.len() != 2) {
            return Err("Expected user role and text content only".into());
        }
        (
            msg["content"].clone(),
            obj.remove("max_completion_tokens")
                .or_else(|| obj.remove("max_tokens")),
        )
    } else {
        (
            obj.remove("input").ok_or("Missing input")?,
            obj.remove("max_output_tokens"),
        )
    };
    if let Some(k) = obj.keys().next() {
        return Err(format!("Unsupported parameter {k}"));
    }
    if !text.is_string() {
        return Err("Only text input is supported".into());
    }
    let limit = limit.unwrap_or(json!(budget));
    if limit.as_u64().is_none_or(|n| n == 0 || n > budget) {
        return Err("Output limit outside worker budget".into());
    }
    Ok((json!({"prompt":text,"max_tokens":limit}), stream))
}

pub fn encode(model: &Value, a: &Value, chat: bool, stream: bool) -> Response {
    static COUNTER: AtomicU64 = AtomicU64::new(1);
    let serial = COUNTER.fetch_add(1, Ordering::Relaxed);
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let text = &a["text"];
    let invalid = || {
        fail(
            StatusCode::INTERNAL_SERVER_ERROR,
            "invalid_answer",
            "Incomplete engine answer",
        )
    };
    let (Some(input), Some(output)) = (a["prompt_ids"].as_array(), a["ids"].as_array()) else {
        return invalid();
    };
    if !text.is_string() || !matches!(a["finish_reason"].as_str(), Some("length" | "stop")) {
        return invalid();
    }
    let (input, output) = (input.len(), output.len());
    let mut events = Vec::new();
    let limit = a["finish_reason"] == "length";
    if chat {
        let id = format!("chatcmpl-{created}-{serial}");
        let reason = if limit { "length" } else { "stop" };
        let mut body = json!({"id":id,"object":"chat.completion","created":created,"model":model,"choices":[{"index":0,"message":{"role":"assistant","content":text},"finish_reason":reason}],"usage":{"prompt_tokens":input,"completion_tokens":output,"total_tokens":input+output}});
        if !stream {
            return Json(body).into_response();
        }
        body["object"] = json!("chat.completion.chunk");
        let Some(fields) = body.as_object_mut() else {
            return invalid();
        };
        fields.remove("usage");
        for choice in [
            json!({"index":0,"delta":{"role":"assistant","content":text},"finish_reason":null}),
            json!({"index":0,"delta":{},"finish_reason":reason}),
        ] {
            body["choices"] = json!([choice]);
            events.push(Event::default().data(body.to_string()))
        }
        events.push(Event::default().data("[DONE]"));
    } else {
        let id = format!("resp_{created}_{serial}");
        let mid = format!("msg_{created}_{serial}");
        let status = if limit { "incomplete" } else { "completed" };
        let part = json!({"type":"output_text","text":text,"annotations":[],"logprobs":[]});
        let item =
            json!({"id":mid,"type":"message","role":"assistant","content":[part],"status":status});
        let body = json!({"id":id,"object":"response","created_at":created,"model":model,"status":status,"incomplete_details":limit.then(||json!({"reason":"max_output_tokens"})),"output":[item],"usage":{"input_tokens":input,"output_tokens":output,"total_tokens":input+output}});
        if !stream {
            return Json(body).into_response();
        }
        let mut begin = body.clone();
        begin["status"] = json!("in_progress");
        begin["output"] = json!([]);
        begin["usage"] = Value::Null;
        begin["incomplete_details"] = Value::Null;
        let mut add = |kind: &str, mut value: Value| {
            value["type"] = json!(kind);
            value["sequence_number"] = json!(events.len());
            events.push(Event::default().event(kind).data(value.to_string()))
        };
        add("response.created", json!({"response":begin}));
        add(
            "response.output_item.added",
            json!({"output_index":0,"item":{"id":mid,"type":"message","role":"assistant","content":[],"status":"in_progress"}}),
        );
        add(
            "response.content_part.added",
            json!({"item_id":mid,"output_index":0,"content_index":0,"part":{"type":"output_text","text":"","annotations":[],"logprobs":[]}}),
        );
        add(
            "response.output_text.delta",
            json!({"item_id":mid,"output_index":0,"content_index":0,"delta":text,"logprobs":[]}),
        );
        add(
            "response.output_text.done",
            json!({"item_id":mid,"output_index":0,"content_index":0,"text":text,"logprobs":[]}),
        );
        add(
            "response.content_part.done",
            json!({"item_id":mid,"output_index":0,"content_index":0,"part":part}),
        );
        add(
            "response.output_item.done",
            json!({"output_index":0,"item":item}),
        );
        add(
            if limit {
                "response.incomplete"
            } else {
                "response.completed"
            },
            json!({"response":body}),
        );
    }
    Sse::new(futures_util::stream::iter(
        events.into_iter().map(Ok::<_, std::convert::Infallible>),
    ))
    .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn preserve_text_and_refuse_unsupported_semantics() {
        let text = " π\n3+5 \t";
        for (chat, input) in [
            (false, json!({"input":text})),
            (true, json!({"messages":[{"role":"user","content":text}]})),
        ] {
            let (p, stream) = decode(input.clone(), chat, 16).unwrap();
            assert!(!stream);
            assert_eq!(p, json!({"prompt":text,"max_tokens":16}));
            for field in [
                "tools",
                "temperature",
                "previous_response_id",
                "instructions",
            ] {
                let mut bad = input.clone();
                bad[field] = json!("unsupported");
                assert!(decode(bad, chat, 16).is_err());
            }
        }
        assert!(decode(
            json!({"messages":[{"role":"system","content":"x"}]}),
            true,
            10
        )
        .is_err());
        assert!(decode(json!({"input":"a","max_output_tokens":11}), false, 10).is_err());
    }

    #[test]
    fn malformed_answer_is_a_worker_error() {
        let response = encode(&json!("local"), &json!({}), true, false);
        assert_eq!(
            response.status(),
            axum::http::StatusCode::INTERNAL_SERVER_ERROR
        );
    }
}
