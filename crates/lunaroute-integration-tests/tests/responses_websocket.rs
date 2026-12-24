//! Native Responses upgrades through the same automatic routing layer as the server.
mod common;
use axum::{Router, http::HeaderMap};
use common::InMemorySessionStore;
use futures::{SinkExt, StreamExt};
use lunaroute_core::SessionStore;
use lunaroute_egress::openai::{CodexUpstreams, OpenAIConfig, OpenAIConnector};
use lunaroute_ingress::{BypassProvider, with_auto_bypass};
use lunaroute_routing::PathClassifier;
use lunaroute_session::SessionEvent;
use std::{sync::Arc, time::Duration};
use tokio::{net::TcpListener, time::timeout};
use tokio_tungstenite::{
    accept_hdr_async, connect_async,
    tungstenite::{
        Message,
        client::IntoClientRequest,
        handshake::server::{Request, Response},
        protocol::{CloseFrame, frame::coding::CloseCode},
    },
};

async fn listen() -> TcpListener {
    TcpListener::bind("127.0.0.1:0").await.unwrap()
}

async fn serve(app: Router) -> String {
    let listener = listen().await;
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    format!("http://{addr}")
}

async fn proxy(upstream: &str, store: Arc<dyn SessionStore>) -> String {
    let connector = OpenAIConnector::new(
        OpenAIConfig::new("server-key").with_base_url(format!("{upstream}/v1")),
    )
    .await
    .unwrap()
    .with_codex_upstreams(CodexUpstreams {
        chatgpt_base_url: Some(format!("{upstream}/backend-api")),
        ..Default::default()
    });
    let app = lunaroute_ingress::openai::passthrough_router(
        Arc::new(connector),
        None,
        None,
        Some(store),
        15,
        false,
        None,
    );
    let provider = Arc::new(BypassProvider::new(
        upstream.into(),
        "server-key".into(),
        "openai".into(),
        Arc::new(reqwest::Client::new()),
        1024 * 1024,
    ));
    serve(with_auto_bypass(
        app,
        Some(provider),
        None,
        Arc::new(PathClassifier::new(true)),
    ))
    .await
}

fn client(base: &str, path: &str) -> Request {
    let mut request = format!("{}{path}?a=%2F&a=+", base.replace("http://", "ws://"))
        .into_client_request()
        .unwrap();
    let headers = request.headers_mut();
    for (name, value) in [
        ("authorization", "Bearer abc.subscription.jwt"),
        ("chatgpt-account-id", "account"),
        ("user-agent", "codex_cli_rs/0.180.0"),
        ("originator", "codex_cli_rs"),
        ("cookie", "private-cookie"),
        ("session_id", "ws-session"),
        ("openai-beta", "responses_websockets=2026-02-06"),
        ("x-codex-turn-state", "turn-in"),
        ("sec-websocket-protocol", "responses"),
    ] {
        headers.insert(name, value.parse().unwrap());
    }
    request
}

const WARMUP: &str = r#"{ "type": "response.create","generate":false,"client_metadata":{"a":1} }"#;
const WARMED: &str = r#"{"type":"response.completed","response":{"id":"warmup-upstream"}}"#;
const FIRST: &str = r#"{ "type":"response.create","model":"gpt-test","input":"hello","previous_response_id":"warmup-upstream","client_metadata":{"future":42},"generate":true }"#;
const SECOND: &str = r#"{"type":"response.create","model":"gpt-test","previous_response_id":"real","input":[{"type":"function_call_output","call_id":"call","output":"ok"}]}"#;
const DONE: &str = r#"{"type":"response.completed","response":{"id":"real","model":"gpt-actual","usage":{"input_tokens":10,"input_tokens_details":{"cached_tokens":4},"output_tokens":7,"output_tokens_details":{"reasoning_tokens":2}},"output":[{"type":"function_call","call_id":"call","name":"exec","arguments":"{}"},{"type":"custom_tool_call","call_id":"c2","name":"patch","input":"sample"},{"type":"local_shell_call","id":"c3","action":{"command":["pwd"]}}]}}"#;
const END: &str =
    r#"{"type":"response.completed","response":{"usage":{"input_tokens":2,"output_tokens":3}}}"#;

async fn exercise(path: &str, store: Arc<dyn SessionStore>) {
    let listener = listen().await;
    let base = proxy(&format!("http://{}", listener.local_addr().unwrap()), store).await;
    let mut req = client(&base, path);
    let expected = req.headers().clone();
    for (name, value) in [("cf-connecting-ip", "203.0.113.1"), ("cf-ray", "client")] {
        req.headers_mut().insert(name, value.parse().unwrap());
    }
    let upstream = tokio::spawn(async move {
        let (tcp, _) = listener.accept().await.unwrap();
        #[expect(
            clippy::result_large_err,
            reason = "tungstenite fixes the handshake error type"
        )]
        let mut ws = accept_hdr_async(tcp, move |req: &Request, mut res: Response| {
            assert!(!req.headers().keys().any(|k| k.as_str().starts_with("cf-")));
            assert_eq!(req.uri(), "/backend-api/codex/responses?a=%2F&a=+");
            for (key, value) in expected.iter().filter(|(key, _)| *key != "host") {
                assert_eq!(req.headers()[key], *value, "{key}");
            }
            for (name, value) in [
                ("sec-websocket-protocol", "responses"),
                ("x-codex-turn-state", "turn-out"),
                ("x-models-etag", "models"),
                ("x-codex-websocket-max-message-bytes", "1234567"),
                ("set-cookie", "one=secret"),
                ("set-cookie", "two=secret"),
            ] {
                res.headers_mut().append(name, value.parse().unwrap());
            }
            Ok(res)
        })
        .await
        .unwrap();
        for (input, output) in [(WARMUP, WARMED), (FIRST, DONE), (SECOND, END)] {
            assert_eq!(ws.next().await.unwrap().unwrap(), Message::text(input));
            if input == FIRST {
                for message in [
                    "not json",
                    r#"{"type":"response.future"}"#,
                    r#"{"type":"response.output_item.added","item":{"type":"function_call","id":"item","call_id":"call","name":"exec"}}"#,
                    r#"{"type":"response.function_call_arguments.delta","item_id":"item","delta":"{}"}"#,
                ] {
                    ws.send(Message::text(message)).await.unwrap();
                }
            }
            ws.send(Message::text(output)).await.unwrap();
        }
        assert_eq!(
            ws.next().await.unwrap().unwrap(),
            Message::Binary(vec![0, 255].into())
        );
        ws.send(Message::Binary(vec![255, 0].into())).await.unwrap();
        assert_eq!(
            ws.next().await.unwrap().unwrap(),
            Message::Ping(vec![1].into())
        );
        ws.flush().await.unwrap();
        ws.send(Message::Ping(vec![2].into())).await.unwrap();
        assert_eq!(
            ws.next().await.unwrap().unwrap(),
            Message::Pong(vec![2].into())
        );
        let close = Some(CloseFrame {
            code: CloseCode::Away,
            reason: "done".into(),
        });
        ws.send(Message::Close(close.clone())).await.unwrap();
        assert_eq!(ws.next().await.unwrap().unwrap(), Message::Close(close));
    });
    let (mut ws, res) = connect_async(req).await.unwrap();
    let h = res.headers();
    assert_eq!(h["sec-websocket-protocol"], "responses");
    assert_eq!(h["x-codex-turn-state"], "turn-out");
    assert_eq!(h["x-models-etag"], "models");
    assert_eq!(h["x-codex-websocket-max-message-bytes"], "1234567");
    assert_eq!(h.get_all("set-cookie").iter().count(), 2);
    for (input, output) in [(WARMUP, WARMED), (FIRST, DONE), (SECOND, END)] {
        ws.send(Message::text(input)).await.unwrap();
        if input == FIRST {
            assert_eq!(ws.next().await.unwrap().unwrap(), Message::text("not json"));
            assert_eq!(
                ws.next().await.unwrap().unwrap(),
                Message::text(r#"{"type":"response.future"}"#)
            );
            for _ in 0..2 {
                assert!(ws.next().await.unwrap().unwrap().is_text());
            }
        }
        assert_eq!(ws.next().await.unwrap().unwrap(), Message::text(output));
    }
    ws.send(Message::Binary(vec![0, 255].into())).await.unwrap();
    assert_eq!(
        ws.next().await.unwrap().unwrap(),
        Message::Binary(vec![255, 0].into())
    );
    ws.send(Message::Ping(vec![1].into())).await.unwrap();
    assert_eq!(
        ws.next().await.unwrap().unwrap(),
        Message::Pong(vec![1].into())
    );
    assert_eq!(
        ws.next().await.unwrap().unwrap(),
        Message::Ping(vec![2].into())
    );
    ws.flush().await.unwrap();
    assert_eq!(
        ws.next().await.unwrap().unwrap(),
        Message::Close(Some(CloseFrame {
            code: CloseCode::Away,
            reason: "done".into()
        }))
    );
    ws.flush().await.unwrap();
    upstream.await.unwrap();
}

#[tokio::test]
async fn native_frames_handshake_and_turns_persist_to_sqlite_and_jsonl() {
    use lunaroute_session_sqlite::SqliteSessionStore;
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("test.db");
    let logs = dir.path().join("logs");
    let store = Arc::new(
        SqliteSessionStore::new(Some(&db), Some(&logs))
            .await
            .unwrap(),
    );
    timeout(
        Duration::from_secs(10),
        exercise("/backend-api/codex/responses", store.clone()),
    )
    .await
    .unwrap();
    let pool = sqlx::SqlitePool::connect(db.to_str().unwrap())
        .await
        .unwrap();
    timeout(Duration::from_secs(5), async {
        loop {
            if sqlx::query_scalar::<_, i64>("SELECT COUNT(*) FROM session_stats")
                .fetch_one(&pool)
                .await
                .unwrap()
                == 2
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .unwrap();
    store.flush().await.unwrap();
    let row: (i64, i64, i64, i64, i64, String, bool) = sqlx::query_as(
        "SELECT input_tokens, output_tokens, cache_read_tokens, reasoning_tokens,
                total_tokens, model_used, success
         FROM sessions WHERE session_id = 'ws-session' AND request_text = 'hello'",
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(row, (12, 10, 4, 2, 22, "gpt-test".into(), true));
    let turns: Vec<(String, i64, i64, i64, i64)> = sqlx::query_as(
        "SELECT model_name, input_tokens, output_tokens, cache_read_tokens, reasoning_tokens
         FROM session_stats WHERE session_id = 'ws-session'
             AND request_id != session_id AND user_agent = 'codex_cli_rs/0.180.0' ORDER BY id",
    )
    .fetch_all(&pool)
    .await
    .unwrap();
    assert_eq!(
        turns,
        [
            ("gpt-actual".into(), 10, 7, 4, 2),
            ("gpt-test".into(), 2, 3, 0, 0)
        ]
    );
    let tools: Vec<String> =
        sqlx::query_scalar("SELECT tool_name FROM tool_call_executions ORDER BY tool_name")
            .fetch_all(&pool)
            .await
            .unwrap();
    assert_eq!(tools, ["exec", "local_shell_call", "patch"]);
    let file = std::fs::read_dir(logs)
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path()
        .join("ws-session.jsonl");
    let contents = std::fs::read_to_string(file).unwrap();
    for secret in [
        "private-cookie",
        "one=secret",
        "two=secret",
        "abc.subscription.jwt",
    ] {
        assert!(!contents.contains(secret));
    }
    let events: Vec<SessionEvent> = contents
        .lines()
        .map(|s| serde_json::from_str(s).unwrap())
        .collect();
    assert_eq!(
        events
            .iter()
            .filter(|e| matches!(e, SessionEvent::Completed { success: true, .. }))
            .count(),
        2
    );
    assert!(events.iter().any(
        |e| matches!(e, SessionEvent::ResponseRecorded {model_used,..} if model_used=="gpt-actual")
    ));
}

#[tokio::test]
async fn short_routes_relay_with_a_failed_recorder() {
    for path in ["/responses", "/v1/responses"] {
        timeout(
            Duration::from_secs(10),
            exercise(path, Arc::new(InMemorySessionStore::failing())),
        )
        .await
        .unwrap();
    }
}

#[tokio::test]
async fn upstream_upgrade_rejections_preserve_status_headers_and_body() {
    for status in [401, 403, 426, 502] {
        let app = Router::new().route(
            "/v1/responses",
            axum::routing::get(move |headers: HeaderMap| async move {
                assert_eq!(headers["authorization"], "Bearer sk-test");
                axum::response::Response::builder()
                    .status(status)
                    .header("x-codex-turn-state", "rejected")
                    .header("set-cookie", "a=1")
                    .header("set-cookie", "b=2")
                    .body(axum::body::Body::from("raw upstream error"))
                    .unwrap()
            }),
        );
        let base = proxy(&serve(app).await, Arc::new(InMemorySessionStore::new())).await;
        let response = reqwest::Client::new()
            .get(format!("{base}/v1/responses"))
            .header("authorization", "Bearer sk-test")
            .header("connection", "Upgrade")
            .header("upgrade", "websocket")
            .header("sec-websocket-version", "13")
            .header("sec-websocket-key", "dGhlIHNhbXBsZSBub25jZQ==")
            .send()
            .await
            .unwrap();
        assert_eq!(response.status().as_u16(), status);
        assert_eq!(response.headers()["x-codex-turn-state"], "rejected");
        assert_eq!(response.headers().get_all("set-cookie").iter().count(), 2);
        assert_eq!(response.text().await.unwrap(), "raw upstream error");
    }
}

#[tokio::test]
async fn api_key_websocket_relays_oversize_and_records_failures_and_disconnects() {
    let listener = listen().await;
    let store = Arc::new(InMemorySessionStore::new());
    let url = proxy(
        &format!("http://{}", listener.local_addr().unwrap()),
        store.clone(),
    )
    .await;
    let upstream = tokio::spawn(async move {
        let (tcp, _) = listener.accept().await.unwrap();
        #[expect(
            clippy::result_large_err,
            reason = "tungstenite fixes the handshake error type"
        )]
        let mut ws = accept_hdr_async(tcp, |req: &Request, res: Response| {
            assert_eq!(req.uri(), "/v1/responses");
            assert_eq!(req.headers()["authorization"], "Bearer sk-api");
            assert!(!req.headers().contains_key("chatgpt-account-id"));
            Ok(res)
        })
        .await
        .unwrap();
        assert_eq!(ws.next().await.unwrap().unwrap(), Message::text(FIRST));
        ws.send(Message::text(
            r#"{"type":"response.failed","response":{"error":{"message":"secret"}}}"#,
        ))
        .await
        .unwrap();
        assert_eq!(ws.next().await.unwrap().unwrap(), Message::text(SECOND));
        ws.send(Message::Binary(vec![9; 17 * 1024 * 1024].into()))
            .await
            .unwrap();
        ws.send(Message::text("opaque final")).await.unwrap();
    });
    let mut request = format!("{}/responses", url.replace("http://", "ws://"))
        .into_client_request()
        .unwrap();
    request
        .headers_mut()
        .insert("authorization", "Bearer sk-api".parse().unwrap());
    let config = tokio_tungstenite::tungstenite::protocol::WebSocketConfig::default()
        .max_frame_size(Some(20 * 1024 * 1024));
    let (mut ws, _) = tokio_tungstenite::connect_async_with_config(request, Some(config), false)
        .await
        .unwrap();
    ws.send(Message::text(FIRST)).await.unwrap();
    assert!(
        ws.next()
            .await
            .unwrap()
            .unwrap()
            .to_text()
            .unwrap()
            .contains("secret")
    );
    ws.send(Message::text(SECOND)).await.unwrap();
    assert_eq!(ws.next().await.unwrap().unwrap().len(), 17 * 1024 * 1024);
    assert_eq!(
        ws.next().await.unwrap().unwrap(),
        Message::text("opaque final")
    );
    upstream.await.unwrap();
    drop(ws);
    timeout(Duration::from_secs(5), async {
        loop {
            let events = store.get_events();
            let errors: Vec<_> = events
                .iter()
                .filter_map(|event| match event {
                    SessionEvent::Completed {
                        success: false,
                        error,
                        ..
                    } => error.as_deref(),
                    _ => None,
                })
                .collect();
            if errors.len() == 2 {
                assert_eq!(errors, ["failed", "interrupted"]);
                assert!(!serde_json::to_string(&events).unwrap().contains("secret"));
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn additional_backend_upgrades_relay_without_a_responses_schema() {
    let listener = listen().await;
    let store = Arc::new(InMemorySessionStore::new());
    let base = proxy(
        &format!("http://{}", listener.local_addr().unwrap()),
        store.clone(),
    )
    .await;
    let upstream = tokio::spawn(async move {
        let (tcp, _) = listener.accept().await.unwrap();
        #[expect(
            clippy::result_large_err,
            reason = "tungstenite fixes the handshake error type"
        )]
        let mut ws = accept_hdr_async(tcp, |req: &Request, res: Response| {
            assert_eq!(req.uri(), "/backend-api/codex/future/socket?version=next");
            assert_eq!(req.headers()["user-agent"], "codex_cli_rs/999.0.0");
            assert_eq!(req.headers()["x-future-client"], "vNext");
            Ok(res)
        })
        .await
        .unwrap();
        let message = ws.next().await.unwrap().unwrap();
        ws.send(message).await.unwrap();
    });
    let mut request = format!(
        "{}/backend-api/codex/future/socket?version=next",
        base.replace("http://", "ws://")
    )
    .into_client_request()
    .unwrap();
    for (name, value) in [
        ("authorization", "Bearer test.chatgpt.jwt"),
        ("user-agent", "codex_cli_rs/999.0.0"),
        ("x-future-client", "vNext"),
    ] {
        request.headers_mut().insert(name, value.parse().unwrap());
    }
    let (mut ws, _) = connect_async(request).await.unwrap();
    let unknown = Message::text(r#"{ "type":"future.start", "generate":false, "extra":[1,2] }"#);
    ws.send(unknown.clone()).await.unwrap();
    assert_eq!(ws.next().await.unwrap().unwrap(), unknown);
    upstream.await.unwrap();
    assert!(store.get_events().is_empty());
}
