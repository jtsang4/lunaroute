# LunaRoute Integration Tests

This crate contains end-to-end integration tests for LunaRoute.

## Test Types

### Local HTTP and WebSocket tests

Tests use Wiremock to mock provider APIs. These run by default with `cargo test`.

```bash
cargo test --package lunaroute_integration_tests
```

#### Available Mock Test Suites

**Passthrough Mode with Session Recording** (`tests/passthrough_streaming_recording.rs`)
- OpenAI passthrough (streaming & non-streaming) with session event recording
- Anthropic passthrough (streaming & non-streaming) with session event recording
- Verifies SessionEvent lifecycle (Started, RequestRecorded, StreamStarted, ResponseRecorded, Completed)

**Cross-Provider Translation** (`tests/openai_to_anthropic_translation.rs`, `tests/anthropic_to_openai_translation.rs`)
- OpenAI → Anthropic translation (basic requests, temperature, system messages, streaming)
- Anthropic → OpenAI translation (basic requests, temperature, conversation history, streaming)
- Verifies request/response format conversion between providers

**Error Handling with Recording** (`tests/error_handling_with_recording.rs`)
- 4xx client errors (400 Bad Request, 401 Unauthorized, 429 Rate Limit)
- 5xx server errors (500 Internal Server Error with retry handling)
- Streaming errors
- Verifies error events are captured in session recording

**Provider contracts** (`tests/provider_contracts.rs`)

The same requests exercise OpenAI and Anthropic completions, system instructions, streaming, model errors and cross-provider translation. Local fixtures also check the outbound authentication headers and payloads.

```bash
cargo test -p lunaroute_integration_tests --test provider_contracts
```

### Optional live API checks

Live requests incur provider charges. Set `OPENAI_API_KEY` and `ANTHROPIC_API_KEY` in the environment or a local `.env` file. Explicitly opt in for a single command.

```bash
LUNAROUTE_LIVE_API_TESTS=1 cargo test -p lunaroute_integration_tests --test provider_contracts

# Individual checks require only the selected provider's API key.
LUNAROUTE_LIVE_API_TESTS=1 cargo test -p lunaroute_integration_tests --test provider_contracts openai_completion
LUNAROUTE_LIVE_API_TESTS=1 cargo test -p lunaroute_integration_tests --test provider_contracts anthropic_completion
```

Live mode uses the providers' public endpoints. Missing credentials fail the selected test. See the [subscription smoke test](../../docs/plans/2026-04-16-codex-ws-smoke.md) for Codex with ChatGPT.
