# Serving a prepared model

Start with the [CLI lesson](cli.md). Use one bounded outstanding request per stdio worker. RPC accepts newline-delimited JSON-RPC 2.0, string or integer IDs and frames up to 16 MiB. All [public read methods](api.md) return the CLI envelope inside the JSON-RPC result.

```bash
printf '%s\n' '{"jsonrpc":"2.0","id":1,"method":"model.run","params":{"prompt":"Jo has a","steps":3,"evidence_offset":0,"evidence_limit":4}}' |
  "$q" rpc "$db" "${b[@]}"
```

Cancel with a notification whose method is `$/cancelRequest` and whose params contain the active id. Cancellation is cooperative. A cancelled read returns -32800. A concurrent second request returns -32001. Check the new request ID and model pin before displaying evidence.

```bash
"$q" serve "$db" --port 7171 "${b[@]}"
```

HTTP binds IPv4 loopback only. It has a 1 MiB request limit and no authentication. Use trusted local clients. GET /qlm/v1/capabilities returns the selected model information. POST /qlm/v1/run accepts model.run params including capture. GET /v1/models advertises the selected pin.

The non-streaming completion subset accepts POST /v1/completions with prompt, /v1/chat/completions with a single user message, or /v1/responses with string input. Supply the advertised pin as model, max_tokens (max_output_tokens for responses), and optionally seed. Unsupported parameters are refused. Chat is a literal continuation. Use experiment.turn over RPC for replayable multi-turn history. HTTP has no publication or live cancellation endpoint.
