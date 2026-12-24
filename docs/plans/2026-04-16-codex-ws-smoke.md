# Codex CLI subscription smoke test

Start LunaRoute with `lunaroute-server serve`. Use a trusted HTTPS origin that forwards HTTP/1.1 Upgrade and streams SSE without buffering. The proxy listener defaults to `http://127.0.0.1:8081`. Set `LUNAROUTE_PUBLIC_BASE_URL` to the external origin for the printed setup instructions. Codex workspace discovery may require HTTPS even for a local proxy.

Run `codex login` and select ChatGPT. Confirm `codex login status` reports ChatGPT. Put these settings before the first table in `~/.codex/config.toml`, using your HTTPS host and optional port.

```toml
openai_base_url = "https://proxy.example.com:8443/backend-api/codex"
chatgpt_base_url = "https://proxy.example.com:8443/backend-api/"
```

To test without changing the file, use the same origin in both overrides.

```bash
base=https://proxy.example.com:8443
codex -c "openai_base_url=\"$base/backend-api/codex\"" \
      -c "chatgpt_base_url=\"$base/backend-api/\"" exec "reply with PONG"
```

1. Verify `PONG` and an HTTP 101 upgrade on `GET /backend-api/codex/responses`. On the server, check `curl -s http://127.0.0.1:8081/metrics | grep ^lunaroute_ws_` for new connections and frames in each direction.
2. Repeat with the prompt `Use the shell tool exactly once to run printf PONG, then reply with only its output.` Expect one tool invocation and a follow-up request in the same session.
3. To test SSE fallback, use a test ingress that returns 426 only for the WebSocket upgrade. Repeat the tool request in a fresh Codex process. Verify HTTP POSTs with streaming responses on the same path. Remove the test rule.
4. Open `http://127.0.0.1:8082/sessions` on the server. Compare the session detail with `~/.lunaroute/sessions/<date>/<session_id>.jsonl` and the database. Each inference has one completion. Cached and reasoning tokens are subsets of input and output. Check log and recording files for sensitive header names and credential values without printing matching lines.

```bash
sqlite3 ~/.lunaroute/sessions.db '
SELECT session_id, model_used, success, input_tokens, output_tokens,
       cache_read_tokens, reasoning_tokens, total_tokens, total_duration_ms
FROM sessions WHERE listener = "responses" ORDER BY started_at DESC LIMIT 5;
SELECT session_id, tool_name, call_count FROM tool_stats ORDER BY rowid DESC LIMIT 5;'
```

For a separate API key client use `$base/v1`. Claude Code uses `ANTHROPIC_BASE_URL=$base`. Both can run alongside the subscription test.
