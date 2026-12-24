# Codex Responses transport

`/backend-api/codex/responses`, `/responses` and `/v1/responses` accept HTTP POST and WebSocket GET. The explicit ChatGPT prefix selects the subscription backend. On shared paths a ChatGPT account header or JWT-shaped bearer selects Codex and an OpenAI API key selects the API origin. The proxy rejects conflicting credentials before contacting an upstream. The [smoke test](../../plans/2026-04-16-codex-ws-smoke.md) covers both transports.

## Upgrade

LunaRoute sends an HTTP/1.1 upgrade to the selected Responses URL using the original query, key, protocol and extension offers. HTTPS uses TLS on the upstream connection. A non-101 reply is streamed back as HTTP, allowing Codex to handle authentication failures and 426 fallback. A 101 requires a matching WebSocket accept value. The client receives the negotiated protocol, extensions, routing headers and cookies.

Two independent copy loops relay wire bytes, including masks, fragmentation, control frames and close reasons. Prewarming, response IDs, continuation and cancellation belong to the endpoints. The upstream must support WebSocket to complete an upgrade.

## Recording

A bounded queue carries copies of wire bytes to an observer. Each direction has its own frame decoder, fragmentation state and per-message deflate context. If the queue fills, observation for that direction stops. The relay continues. The observer handles messages up to 16 MiB and skips unrecognized payloads.

HTTP uses the same per-request recorder. Only the observation copy is decoded, with a 32 MiB budget. Each inference has a request ID and uses the client session ID or prompt cache key when available. A WebSocket prewarm with `generate: false` counts toward traffic metrics only. The recorder extracts text, tool calls and usage from deltas and terminal events, deduplicates calls by ID, and marks an unfinished turn as interrupted. Credentials and OAuth exchanges stay outside session storage.
