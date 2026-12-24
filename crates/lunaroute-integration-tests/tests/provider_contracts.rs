//! Exercise both connectors and the cross-dialect routers against local HTTP
//! fixtures. LUNAROUTE_LIVE_API_TESTS=1 explicitly selects the billable APIs.

use axum::{body::Body, http::Request};
use futures::StreamExt;
use lunaroute_core::{
    normalized::{
        FinishReason, Message, MessageContent, NormalizedRequest, NormalizedStreamEvent, Role,
    },
    provider::Provider,
};
use lunaroute_egress::{
    anthropic::{AnthropicConfig, AnthropicConnector},
    openai::{OpenAIConfig, OpenAIConnector},
};
use serde_json::{Value, json};
use std::sync::Arc;
use tower::ServiceExt;
use wiremock::{
    Mock, MockServer, ResponseTemplate,
    matchers::{header, method, path},
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Api {
    OpenAI,
    Anthropic,
}
use Api::{Anthropic, OpenAI};

const SYSTEM: &str = "Reply with exactly PONG and no other text.";
const USER: &str = "Please follow the system instruction.";
const INVALID_MODEL: &str = "invalid-model-name-that-does-not-exist";

impl Api {
    fn model(self) -> &'static str {
        match self {
            OpenAI => "gpt-5-mini",
            Anthropic => "claude-sonnet-4-5",
        }
    }

    fn endpoint(self) -> &'static str {
        match self {
            OpenAI => "/v1/chat/completions",
            Anthropic => "/v1/messages",
        }
    }

    fn request(self, system: bool, stream: bool) -> NormalizedRequest {
        NormalizedRequest {
            messages: vec![Message {
                role: Role::User,
                content: MessageContent::Text(
                    if system { USER } else { "Reply with PONG." }.into(),
                ),
                name: None,
                tool_calls: vec![],
                tool_call_id: None,
            }],
            system: system.then(|| SYSTEM.to_string()),
            model: self.model().into(),
            max_tokens: Some(512),
            stream,
            temperature: None,
            top_p: None,
            top_k: None,
            stop_sequences: vec![],
            tools: vec![],
            tool_results: vec![],
            tool_choice: None,
            metadata: Default::default(),
        }
    }

    async fn connector(
        self,
        request: &NormalizedRequest,
    ) -> (Arc<dyn Provider>, Option<MockServer>) {
        let live = std::env::var("LUNAROUTE_LIVE_API_TESTS").as_deref() == Ok("1");
        let (key, origin, server) = if live {
            let (name, host) = match self {
                OpenAI => ("OPENAI_API_KEY", "https://api.openai.com"),
                Anthropic => ("ANTHROPIC_API_KEY", "https://api.anthropic.com"),
            };
            let key = dotenv::var(name).unwrap_or_else(|_| panic!("Missing {name} for live tests"));
            assert!(!key.trim().is_empty(), "Missing {name} for live tests");
            (key, host.to_string(), None)
        } else {
            let server = MockServer::start().await;
            let auth = match self {
                OpenAI => header("authorization", "Bearer local-openai"),
                Anthropic => header("x-api-key", "local-anthropic"),
            };
            let key = if self == OpenAI {
                "local-openai"
            } else {
                "local-anthropic"
            };
            Mock::given(method("POST"))
                .and(path(self.endpoint()))
                .and(auth)
                .respond_with(self.fixture(request))
                .expect(1)
                .mount(&server)
                .await;
            (key.into(), server.uri(), Some(server))
        };
        let connector: Arc<dyn Provider> = match self {
            OpenAI => Arc::new(
                OpenAIConnector::new(OpenAIConfig::new(key).with_base_url(format!("{origin}/v1")))
                    .await
                    .unwrap(),
            ),
            Anthropic => Arc::new(
                AnthropicConnector::new(AnthropicConfig::new(key).with_base_url(origin)).unwrap(),
            ),
        };
        (connector, server)
    }

    fn fixture(self, request: &NormalizedRequest) -> ResponseTemplate {
        if request.model == INVALID_MODEL {
            return ResponseTemplate::new(404)
                .set_body_json(json!({"error":{"code":"model_not_found"}}));
        }
        let model = self.model();
        let usage = json!({"prompt_tokens":10,"completion_tokens":2,"total_tokens":12});
        if !request.stream {
            return ResponseTemplate::new(200).set_body_json(match self {
                OpenAI => json!({"id":"chat-1","model":model,"created":1,"usage":usage,
                    "choices":[{"index":0,"message":{"role":"assistant","content":"PONG"},"finish_reason":"stop"}]}),
                Anthropic => json!({"id":"msg-1","type":"message","role":"assistant","model":model,
                    "content":[{"type":"text","text":"PONG"}],"stop_reason":"end_turn",
                    "usage":{"input_tokens":10,"output_tokens":2}}),
            });
        }
        let chunks = match self {
            OpenAI => vec![
                json!({"id":"chat-1","choices":[{"index":0,"delta":{"role":"assistant","content":"PO"}}]}),
                json!({"id":"chat-1","choices":[{"index":0,"delta":{"content":"NG"}}]}),
                json!({"id":"chat-1","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}),
                json!({"id":"chat-1","choices":[],"usage":usage}),
            ],
            Anthropic => vec![
                json!({"type":"message_start","message":{"id":"msg-1","type":"message","role":"assistant","model":model,"usage":{"input_tokens":10,"output_tokens":0}}}),
                json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}),
                json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"PO"}}),
                json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"NG"}}),
                json!({"type":"content_block_stop","index":0}),
                json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}),
                json!({"type":"message_stop"}),
            ],
        };
        let mut body = chunks
            .iter()
            .map(|v| format!("data: {v}\n\n"))
            .collect::<String>();
        if self == OpenAI {
            body.push_str("data: [DONE]\n\n");
        }
        ResponseTemplate::new(200).set_body_raw(body, "text/event-stream")
    }
}

async fn completion(api: Api, system: bool, stream: bool) {
    let request = api.request(system, stream);
    let (connector, server) = api.connector(&request).await;
    let mut content = String::new();
    if stream {
        let mut events = connector.stream(request).await.unwrap();
        let mut finishes = vec![];
        let mut usage_seen = false;
        while let Some(event) = events.next().await {
            match event.unwrap() {
                NormalizedStreamEvent::Start { id, model } => {
                    assert!(!id.is_empty());
                    assert!(model.starts_with(api.model()));
                }
                NormalizedStreamEvent::Delta { delta, .. } => {
                    content.push_str(&delta.content.unwrap_or_default())
                }
                NormalizedStreamEvent::Usage { usage } => {
                    assert!(usage.total_tokens > 0);
                    usage_seen = true;
                }
                NormalizedStreamEvent::End { finish_reason } => finishes.push(finish_reason),
                _ => {}
            }
        }
        assert_eq!(finishes, [FinishReason::Stop]);
        if server.is_some() {
            assert!(usage_seen);
        }
    } else {
        let response = connector.send(request).await.unwrap();
        assert!(response.model.starts_with(api.model()));
        assert_eq!(response.choices.len(), 1);
        assert_eq!(response.choices[0].message.role, Role::Assistant);
        let MessageContent::Text(text) = &response.choices[0].message.content else {
            panic!("expected text response")
        };
        content.push_str(text);
        assert!(response.usage.prompt_tokens > 0 && response.usage.completion_tokens > 0);
        assert!(response.usage.total_tokens > 0);
    }
    assert_eq!(content.trim(), "PONG");
    if let Some(mock) = server {
        let requests = mock.received_requests().await.unwrap();
        let body: Value = requests[0].body_json().unwrap();
        assert_eq!(body["model"], api.model());
        assert_eq!(body["stream"].as_bool().unwrap_or(false), stream);
        if system {
            match api {
                OpenAI => {
                    assert_eq!(
                        body["messages"][0],
                        json!({"role":"system","content":SYSTEM})
                    );
                    assert_eq!(body["messages"][1]["content"], USER);
                }
                Anthropic => {
                    assert_eq!(body["system"], SYSTEM);
                    assert_eq!(body["messages"][0]["content"], USER);
                }
            }
        }
    }
}

#[tokio::test]
async fn openai_completion() {
    completion(OpenAI, false, false).await;
}
#[tokio::test]
async fn anthropic_completion() {
    completion(Anthropic, false, false).await;
}
#[tokio::test]
async fn openai_system_message() {
    completion(OpenAI, true, false).await;
}
#[tokio::test]
async fn anthropic_system_message() {
    completion(Anthropic, true, false).await;
}
#[tokio::test]
async fn openai_stream() {
    completion(OpenAI, false, true).await;
}
#[tokio::test]
async fn anthropic_stream() {
    completion(Anthropic, false, true).await;
}
#[tokio::test]
async fn openai_stream_with_system() {
    completion(OpenAI, true, true).await;
}
#[tokio::test]
async fn anthropic_stream_with_system() {
    completion(Anthropic, true, true).await;
}

#[tokio::test]
async fn openai_invalid_model() {
    let mut request = OpenAI.request(false, false);
    request.model = INVALID_MODEL.into();
    let (connector, _server) = OpenAI.connector(&request).await;
    let error = connector.send(request).await.unwrap_err().to_string();
    assert!(error.contains("404") && error.contains("model_not_found"));
}

async fn translate(source: Api, target: Api) -> Value {
    let (connector, _server) = target.connector(&target.request(false, false)).await;
    let router = match source {
        OpenAI => lunaroute_ingress::openai::router(connector),
        Anthropic => lunaroute_ingress::anthropic::router(connector),
    };
    let request = json!({"model":target.model(),"max_tokens":512,
        "messages":[{"role":"user","content":"Reply with PONG."}]});
    let response = router
        .oneshot(
            Request::post(source.endpoint())
                .header("content-type", "application/json")
                .body(Body::from(request.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let body: Value = serde_json::from_slice(
        &axum::body::to_bytes(response.into_body(), 1024 * 1024)
            .await
            .unwrap(),
    )
    .unwrap();
    assert!(body["model"].as_str().unwrap().starts_with(target.model()));
    body
}

#[tokio::test]
async fn anthropic_request_to_openai() {
    let response = translate(Anthropic, OpenAI).await;
    assert_eq!(response["type"], "message");
    assert_eq!(response["role"], "assistant");
    assert_eq!(response["content"][0]["text"], "PONG");
    assert_eq!(response["stop_reason"], "end_turn");
    for key in ["input_tokens", "output_tokens"] {
        assert!(response["usage"][key].as_u64().unwrap() > 0);
    }
}

#[tokio::test]
async fn openai_request_to_anthropic() {
    let response = translate(OpenAI, Anthropic).await;
    assert_eq!(response["object"], "chat.completion");
    let choice = &response["choices"][0];
    assert_eq!(choice["message"]["role"], "assistant");
    assert_eq!(choice["message"]["content"], "PONG");
    assert_eq!(choice["finish_reason"], "stop");
    for key in ["prompt_tokens", "completion_tokens", "total_tokens"] {
        assert!(response["usage"][key].as_u64().unwrap() > 0);
    }
}
