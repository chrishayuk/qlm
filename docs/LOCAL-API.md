# Local QLM API · qlm/1 preview

Build with `cargo build --locked --release -p qlm-cli`. Set `CKPT` to a
compatible checkpoint directory. The worker loads one checkpoint at startup.
Its verified checkpoint ID is the model name. No alias or automatic fallback
is configured. Stop the process to unload it.

## Rust boundary

`qlm_api::Engine::open(path, max_tokens)` loads a checkpoint. Use `info` to
inspect its identity and advertised capabilities, `generate(Generate { prompt,
max_tokens })` for greedy continuation and `run` for the full document protocol.
The CLI and transports call the same checkpoint runner. The typed acquisition
entry points are re-exported under `qlm_api::acquisition`. Only the CLI and
Rust library expose acquisition. HTTP cannot open arbitrary checkpoint paths.

The version identifies this preview protocol. Some model errors still arrive
as strings inside an engine refusal. Session mutation after opening, benchmark
execution, full native Python bindings and a stable schema for every evidence
family remain open. No app score qualifies until its transport and display
have independently matched the engine.

## Standard I/O transport

Workbench's token-by-token **Models** page uses this transport. Chat uses `qlm serve` over HTTP.

```sh
./target/release/qlm rpc "$CKPT" --max-tokens 64
```

Send one JSON-RPC 2.0 object per line on standard input. Match response IDs.
A line including its newline is limited to 1 MiB. Malformed UTF-8 and oversized
frames terminate the worker. Use a fresh worker after a transport failure.

```jsonl
{"jsonrpc":"2.0","id":1,"method":"model.info","params":{}}
{"jsonrpc":"2.0","id":2,"method":"session.open","params":{"prompt":"Lily gave Tom the apple. Lily gave Sam the pear. Tom ate the","max_tokens":1,"distribution":true}}
{"jsonrpc":"2.0","id":3,"method":"graph.explain","params":{"session":1,"position":14}}
{"jsonrpc":"2.0","id":4,"method":"session.replay","params":{"session":1}}
{"jsonrpc":"2.0","id":5,"method":"session.close","params":{"session":1}}
```

The example assumes a fresh worker and the qualified empirical occurrence
checkpoint. Use the returned session number and actual token positions.
A successful open replaces the one retained document. An unsuccessful open
leaves the previous handle intact. `model.run` takes the same params as
`session.open` and returns a stateless answer. Use the [run request fields](../crates/qlm-cli/src/run.rs)
and [occurrence edit contract](architecture/occurrence-acquisition.md#evaluation-boundary).
Pass link edits and their inverse in order in the request. Check replay and
compare restored evidence. Historical evidence reports what each available
read supplied, including coverage gaps. Never infer missing witnesses.

The application must display the engine's generated IDs and decoded text.
Do not choose a token from the distribution or merge case variants. A zero
generation budget is an inspection request. Handle RPC errors and check
each answer for a partial generation error. A stale handle gives -32001.
Engine failures give -32002, occurrence refusals -32003 and invalid parameters -32602. No long-lived handle survives a restart.

### Resolved options

Native answers include `settings` with the required output `max_tokens`
and the resolved values of `ends` (1), `close` (false), `derivations`
(false) and `sample` (null for greedy generation). When sampling, supply
`uniforms` explicitly. The answer reports the temperature (default 1.0)
and top cutoff (default null, no truncation). Omitted `distribution` means
no distribution is returned. The frozen CLI omits this extra settings
object to preserve its record schema. The Rust API distinguishes invalid
requests, stale sessions, unsupported operations, occurrence refusals and
engine failures. Older internal engine errors can still carry text.

The `max_edits` capability reports the separate `MAX_EDITS` limit of 64
edit requests per document. This is independent of the token budget.

## Loopback HTTP

```sh
./target/release/qlm serve --model "$CKPT" --port 8080 --max-tokens 64
```

The listener binds to 127.0.0.1. Use only on a trusted local machine. The
worker has no authentication or TLS. Any local process can submit requests.
Do not proxy the port to a network. All routes require a single Host of
`127.0.0.1` or `localhost` with the listening port (optional on port 80).
Requests with an Origin header are refused on every route. One worker serialises execution, with room for four
queued requests. Request bodies are capped at 1 MiB. The document budget
includes the prompt. Set a smaller output limit to leave room for input.

| Route | Supported input |
|---|---|
| GET /v1/models | One checkpoint ID |
| POST /v1/responses | `model`, plain string `input`, optional `max_output_tokens` and `stream` |
| POST /v1/chat/completions | `model`, one user message with string content, optional `max_completion_tokens` or `max_tokens`, and `stream` |
| GET /qlm/v1/capabilities | Worker identity, limits and capability flags |
| POST /qlm/v1/run | Native document request including distributions, evidence and supported edits |

The compatibility subset handles independent greedy requests. It rejects
unsupported fields, model IDs and message forms. No tool calls, response
storage, previous response IDs or embeddings. SSE delivers a single buffered
text delta after generation. No token latency measurement can be inferred
from it. The client supplies a dummy API key locally. No OpenAI account or
remote inference service is needed.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="qlm-local")
model = client.models.list().data[0].id
prompt = "Lily gave Tom the apple. Lily gave Sam the pear. Tom ate the"
response = client.responses.create(model=model, input=prompt, max_output_tokens=1)
print(response.output_text)
chat = client.chat.completions.create(
    model=model, messages=[{"role": "user", "content": prompt}], max_tokens=1
)
print(chat.choices[0].message.content)
```

## Reproduce parity

Run `cargo test --locked -p qlm-cli --test occurrence`. The fixture compares
Rust, CLI and the stdio protocol on the same checkpoint, prompt, supplied
random draw and relationship edit. It checks the entire answer including
evidence and intervention records. Run `cargo test --locked -p qlm-server`
for input-preservation and refusal tests. Keep UI parity, release packaging
and independent qualification separate from these protocol checks.

## macOS client

The [Workbench preview](../apps/workbench/README.md) uses both transports. Chat sends every message to `qlm serve` (`/qlm/v1/run`). The token-by-token **Models** page uses `qlm rpc` over standard I/O. Its build requires the HTTP row to equal the stdio `model.run` row, and the stdio rows to equal `qlm run` for predictions, sampled runs and link removals on two names.
