//! OpenAI ingress adapter

use crate::responses;

use crate::{
    bypass::{forwardable_headers, upstream_request_headers},
    types::{IngressError, IngressResult},
};
use axum::{
    Router,
    extract::{Json, RawQuery, State},
    response::{
        IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
    routing::{get, post},
};
use futures::StreamExt;
#[cfg(test)]
use lunaroute_core::normalized::{Choice, Usage};
use lunaroute_core::{
    normalized::{
        ContentPart, FinishReason, FunctionCall, FunctionDefinition, Message, MessageContent,
        NormalizedRequest, NormalizedResponse, NormalizedStreamEvent, Role, Tool, ToolCall,
        ToolChoice, ToolResult,
    },
    provider::Provider,
    session_store::SessionStore,
};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use uuid::Uuid;

/// Maximum size for tool arguments (1MB)
const MAX_TOOL_ARGS_SIZE: usize = 1_000_000;

/// Maximum number of SSE events to collect for async parsing (prevents OOM on very long streams)
const MAX_COLLECTED_EVENTS: usize = 10_000;

/// Detect if a tool result content indicates an error using keyword heuristics.
/// OpenAI doesn't have an explicit is_error field, so we use pattern matching.
fn detect_tool_error(content: &str) -> bool {
    let content_lower = content.to_lowercase();

    // Common error indicators
    let error_keywords = [
        "error:",
        "error occurred",
        "failed:",
        "failed to",
        "failure:",
        "exception:",
        "exception occurred",
        "traceback",
        "stack trace",
        "cannot",
        "could not",
        "unable to",
        "permission denied",
        "not found",
        "invalid",
        "syntax error",
        "runtime error",
    ];

    error_keywords
        .iter()
        .any(|keyword| content_lower.contains(keyword))
}

/// Validate tool parameter schema (must be valid JSON Schema)
fn validate_tool_schema(schema: &serde_json::Value, tool_name: &str) -> IngressResult<()> {
    // Ensure it's a valid JSON Schema object
    if !schema.is_object() {
        return Err(IngressError::InvalidRequest(format!(
            "Tool '{}': parameters must be a valid JSON Schema object",
            tool_name
        )));
    }

    // Check for required "type" field (common JSON Schema requirement)
    if schema.get("type").is_none() {
        return Err(IngressError::InvalidRequest(format!(
            "Tool '{}': schema must have 'type' field",
            tool_name
        )));
    }

    Ok(())
}

/// OpenAI chat completion request
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAIChatRequest {
    pub model: String,
    pub messages: Vec<OpenAIMessage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<OpenAITool>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<OpenAIToolChoice>,
}

/// OpenAI message
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAIMessage {
    pub role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<OpenAIToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

/// OpenAI chat completion response
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAIChatResponse {
    pub id: String,
    pub object: String,
    pub created: i64,
    pub model: String,
    pub choices: Vec<OpenAIChoice>,
    pub usage: OpenAIUsage,
}

/// OpenAI choice
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAIChoice {
    pub index: u32,
    pub message: OpenAIMessage,
    pub finish_reason: Option<String>,
}

/// OpenAI usage
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAIUsage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_details: Option<OpenAIPromptTokensDetails>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completion_tokens_details: Option<OpenAICompletionTokensDetails>,
}

/// OpenAI prompt tokens details (for caching and audio)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAIPromptTokensDetails {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_tokens: Option<u32>,
}

/// OpenAI completion tokens details (for reasoning and audio)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAICompletionTokensDetails {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_tokens: Option<u32>,
}

/// OpenAI streaming chunk (SSE format)
#[derive(Debug, Clone, Serialize, Deserialize)]
struct OpenAIStreamChunk {
    id: String,
    object: String,
    created: i64,
    model: String,
    choices: Vec<OpenAIStreamChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<OpenAIUsage>,
}

/// OpenAI streaming choice
#[derive(Debug, Clone, Serialize, Deserialize)]
struct OpenAIStreamChoice {
    index: u32,
    delta: OpenAIDelta,
    #[serde(skip_serializing_if = "Option::is_none")]
    finish_reason: Option<String>,
}

/// OpenAI delta (streaming content)
#[derive(Debug, Clone, Serialize, Deserialize)]
struct OpenAIDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<OpenAIToolCallDelta>>,
}

/// OpenAI tool call delta
#[derive(Debug, Clone, Serialize, Deserialize)]
struct OpenAIToolCallDelta {
    index: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", rename = "type")]
    tool_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    function: Option<OpenAIFunctionCallDelta>,
}

/// OpenAI function call delta
#[derive(Debug, Clone, Serialize, Deserialize)]
struct OpenAIFunctionCallDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    arguments: Option<String>,
}

/// OpenAI tool definition
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAITool {
    #[serde(rename = "type")]
    pub tool_type: String,
    pub function: OpenAIFunction,
}

/// OpenAI function definition
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAIFunction {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    pub parameters: serde_json::Value,
}

/// OpenAI tool choice
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum OpenAIToolChoice {
    String(String), // "none", "auto", "required"
    Object {
        #[serde(rename = "type")]
        tool_type: String,
        function: OpenAIFunctionChoice,
    },
}

/// OpenAI function choice
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAIFunctionChoice {
    pub name: String,
}

/// OpenAI tool call
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAIToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub tool_type: String,
    pub function: OpenAIFunctionCall,
}

/// OpenAI function call
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAIFunctionCall {
    pub name: String,
    pub arguments: String,
}

/// Validate OpenAI request parameters
fn validate_request(req: &OpenAIChatRequest) -> IngressResult<()> {
    // Validate temperature (0.0 to 2.0 for OpenAI)
    if let Some(temp) = req.temperature
        && !(0.0..=2.0).contains(&temp)
    {
        return Err(IngressError::InvalidRequest(format!(
            "temperature must be between 0.0 and 2.0, got {}",
            temp
        )));
    }

    // Validate top_p (0.0 to 1.0)
    if let Some(top_p) = req.top_p
        && !(0.0..=1.0).contains(&top_p)
    {
        return Err(IngressError::InvalidRequest(format!(
            "top_p must be between 0.0 and 1.0, got {}",
            top_p
        )));
    }

    // Validate max_tokens (positive integer)
    if let Some(max_tokens) = req.max_tokens {
        if max_tokens == 0 {
            return Err(IngressError::InvalidRequest(
                "max_tokens must be greater than 0".to_string(),
            ));
        }
        if max_tokens > 100000 {
            return Err(IngressError::InvalidRequest(format!(
                "max_tokens must be <= 100000, got {}",
                max_tokens
            )));
        }
    }

    // Validate presence_penalty (-2.0 to 2.0)
    if let Some(penalty) = req.presence_penalty
        && !(-2.0..=2.0).contains(&penalty)
    {
        return Err(IngressError::InvalidRequest(format!(
            "presence_penalty must be between -2.0 and 2.0, got {}",
            penalty
        )));
    }

    // Validate frequency_penalty (-2.0 to 2.0)
    if let Some(penalty) = req.frequency_penalty
        && !(-2.0..=2.0).contains(&penalty)
    {
        return Err(IngressError::InvalidRequest(format!(
            "frequency_penalty must be between -2.0 and 2.0, got {}",
            penalty
        )));
    }

    // Validate n (number of completions)
    if let Some(n) = req.n
        && !(1..=10).contains(&n)
    {
        return Err(IngressError::InvalidRequest(format!(
            "n must be between 1 and 10, got {}",
            n
        )));
    }

    // Validate model name is not empty
    if req.model.is_empty() {
        return Err(IngressError::InvalidRequest(
            "model field cannot be empty".to_string(),
        ));
    }

    // Validate messages array is not empty
    if req.messages.is_empty() {
        return Err(IngressError::InvalidRequest(
            "messages array cannot be empty".to_string(),
        ));
    }

    Ok(())
}

/// Convert OpenAI request to normalized request
pub fn to_normalized(req: OpenAIChatRequest) -> IngressResult<NormalizedRequest> {
    // Validate request parameters first
    validate_request(&req)?;

    let messages: Result<Vec<Message>, IngressError> = req
        .messages
        .into_iter()
        .map(|msg| {
            let role = match msg.role.as_str() {
                "system" => Role::System,
                "user" => Role::User,
                "assistant" => Role::Assistant,
                "tool" => Role::Tool,
                _ => {
                    return Err(IngressError::InvalidRequest(format!(
                        "Invalid role: {}",
                        msg.role
                    )));
                }
            };

            // Validate message content length if present
            if let Some(ref content) = msg.content
                && content.len() > 1_000_000
            {
                return Err(IngressError::InvalidRequest(format!(
                    "Message content too large: {} bytes (max 1MB)",
                    content.len()
                )));
            }

            // Convert tool_calls
            let tool_calls = if let Some(calls) = msg.tool_calls {
                calls
                    .into_iter()
                    .map(|call| {
                        // Validate tool arguments size
                        if call.function.arguments.len() > MAX_TOOL_ARGS_SIZE {
                            return Err(IngressError::InvalidRequest(format!(
                                "Tool arguments too large for '{}': {} bytes (max 1MB)",
                                call.function.name,
                                call.function.arguments.len()
                            )));
                        }

                        Ok(ToolCall {
                            id: call.id,
                            tool_type: call.tool_type,
                            function: FunctionCall {
                                name: call.function.name,
                                arguments: call.function.arguments,
                            },
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()?
            } else {
                vec![]
            };

            Ok(Message {
                role,
                content: MessageContent::Text(msg.content.unwrap_or_default()),
                name: msg.name,
                tool_calls,
                tool_call_id: msg.tool_call_id,
            })
        })
        .collect();

    let messages = messages?;

    // Extract tool results from role="tool" messages
    let tool_results: Vec<ToolResult> = messages
        .iter()
        .filter(|msg| msg.role == Role::Tool)
        .filter_map(|msg| {
            // Tool messages must have a tool_call_id
            if let Some(ref tool_call_id) = msg.tool_call_id {
                let content = match &msg.content {
                    MessageContent::Text(text) => text.clone(),
                    MessageContent::Parts(parts) => {
                        // Concatenate all text parts
                        parts
                            .iter()
                            .filter_map(|p| match p {
                                ContentPart::Text { text } => Some(text.as_str()),
                                _ => None,
                            })
                            .collect::<Vec<_>>()
                            .join("\n")
                    }
                };

                Some(ToolResult {
                    tool_call_id: tool_call_id.clone(),
                    is_error: detect_tool_error(&content),
                    content,
                    tool_name: None, // Will be filled in by SessionRecorder using tool_mapper
                })
            } else {
                None
            }
        })
        .collect();

    // Convert tools with validation
    let tools = if let Some(tools) = req.tools {
        let result: Result<Vec<Tool>, IngressError> = tools
            .into_iter()
            .map(|tool| {
                // Validate tool parameter schema
                validate_tool_schema(&tool.function.parameters, &tool.function.name)?;

                Ok(Tool {
                    tool_type: tool.tool_type,
                    function: FunctionDefinition {
                        name: tool.function.name,
                        description: tool.function.description,
                        parameters: tool.function.parameters,
                    },
                })
            })
            .collect();
        result?
    } else {
        vec![]
    };

    // Convert tool_choice
    let tool_choice = req.tool_choice.and_then(|choice| match choice {
        OpenAIToolChoice::String(s) => match s.as_str() {
            "none" => Some(ToolChoice::None),
            "auto" => Some(ToolChoice::Auto),
            "required" => Some(ToolChoice::Required),
            _ => None,
        },
        OpenAIToolChoice::Object { function, .. } => Some(ToolChoice::Specific {
            name: function.name,
        }),
    });

    Ok(NormalizedRequest {
        messages,
        system: None,
        model: req.model,
        max_tokens: req.max_tokens,
        temperature: req.temperature,
        top_p: req.top_p,
        top_k: None,
        stop_sequences: req.stop.unwrap_or_default(),
        stream: req.stream.unwrap_or(false),
        tools,
        tool_choice,
        tool_results,
        metadata: std::collections::HashMap::new(),
    })
}

/// Convert normalized response to OpenAI response
pub fn from_normalized(resp: NormalizedResponse) -> OpenAIChatResponse {
    let choices: Vec<OpenAIChoice> = resp
        .choices
        .into_iter()
        .map(|choice| {
            let content = match choice.message.content {
                MessageContent::Text(text) => {
                    if text.is_empty() && !choice.message.tool_calls.is_empty() {
                        None
                    } else {
                        Some(text)
                    }
                },
                MessageContent::Parts(parts) => {
                    // Extract text parts from multimodal content
                    let text_parts: Vec<String> = parts.iter()
                        .filter_map(|part| match part {
                            ContentPart::Text { text } => Some(text.clone()),
                            ContentPart::Image { .. } => {
                                tracing::warn!("Image content in response not supported for OpenAI format, skipping");
                                None
                            }
                        })
                        .collect();

                    if text_parts.is_empty() {
                        if choice.message.tool_calls.is_empty() {
                            tracing::warn!("No text content in multimodal response");
                        }
                        None
                    } else {
                        Some(text_parts.join("\n"))
                    }
                }
            };

            let tool_calls = if !choice.message.tool_calls.is_empty() {
                Some(choice.message.tool_calls.into_iter().map(|call| {
                    OpenAIToolCall {
                        id: call.id,
                        tool_type: call.tool_type,
                        function: OpenAIFunctionCall {
                            name: call.function.name,
                            arguments: call.function.arguments,
                        },
                    }
                }).collect())
            } else {
                None
            };

            let finish_reason = choice.finish_reason.map(|fr| match fr {
                FinishReason::Stop => "stop".to_string(),
                FinishReason::Length => "length".to_string(),
                FinishReason::ToolCalls => "tool_calls".to_string(),
                FinishReason::ContentFilter => "content_filter".to_string(),
                FinishReason::Error => "error".to_string(),
            });

            OpenAIChoice {
                index: choice.index,
                message: OpenAIMessage {
                    role: "assistant".to_string(),
                    content,
                    name: choice.message.name,
                    tool_calls,
                    tool_call_id: choice.message.tool_call_id,
                },
                finish_reason,
            }
        })
        .collect();

    OpenAIChatResponse {
        // Use ID as-is (egress already has proper format from provider)
        id: resp.id,
        object: "chat.completion".to_string(),
        created: resp.created,
        model: resp.model,
        choices,
        usage: OpenAIUsage {
            prompt_tokens: resp.usage.prompt_tokens,
            completion_tokens: resp.usage.completion_tokens,
            total_tokens: resp.usage.total_tokens,
            prompt_tokens_details: None,
            completion_tokens_details: None,
        },
    }
}

/// Convert normalized stream event to OpenAI SSE chunk
fn stream_event_to_openai_chunk(
    event: NormalizedStreamEvent,
    stream_id: &str,
    model: &str,
) -> Option<OpenAIStreamChunk> {
    match event {
        NormalizedStreamEvent::Start { .. } => {
            // OpenAI doesn't send a separate start event, it's implicit in the first delta
            None
        }
        NormalizedStreamEvent::Delta { index, delta } => Some(OpenAIStreamChunk {
            id: stream_id.to_string(),
            object: "chat.completion.chunk".to_string(),
            created: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_else(|_| std::time::Duration::from_secs(0))
                .as_secs() as i64,
            model: model.to_string(),
            choices: vec![OpenAIStreamChoice {
                index,
                delta: OpenAIDelta {
                    role: delta.role.map(|r| {
                        match r {
                            Role::System => "system",
                            Role::User => "user",
                            Role::Assistant => "assistant",
                            Role::Tool => "tool",
                        }
                        .to_string()
                    }),
                    content: delta.content,
                    tool_calls: None,
                },
                finish_reason: None,
            }],
            usage: None,
        }),
        NormalizedStreamEvent::ToolCallDelta {
            index,
            tool_call_index,
            id,
            function,
        } => Some(OpenAIStreamChunk {
            id: stream_id.to_string(),
            object: "chat.completion.chunk".to_string(),
            created: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_else(|_| std::time::Duration::from_secs(0))
                .as_secs() as i64,
            model: model.to_string(),
            choices: vec![OpenAIStreamChoice {
                index,
                delta: OpenAIDelta {
                    role: None,
                    content: None,
                    tool_calls: Some(vec![OpenAIToolCallDelta {
                        index: tool_call_index,
                        id,
                        tool_type: Some("function".to_string()),
                        function: function.map(|f| OpenAIFunctionCallDelta {
                            name: f.name,
                            arguments: f.arguments,
                        }),
                    }]),
                },
                finish_reason: None,
            }],
            usage: None,
        }),
        NormalizedStreamEvent::Usage { usage } => Some(OpenAIStreamChunk {
            id: stream_id.to_string(),
            object: "chat.completion.chunk".to_string(),
            created: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_else(|_| std::time::Duration::from_secs(0))
                .as_secs() as i64,
            model: model.to_string(),
            choices: vec![],
            usage: Some(OpenAIUsage {
                prompt_tokens: usage.prompt_tokens,
                completion_tokens: usage.completion_tokens,
                total_tokens: usage.total_tokens,
                prompt_tokens_details: None,
                completion_tokens_details: None,
            }),
        }),
        NormalizedStreamEvent::End { finish_reason } => {
            let finish_reason_str = match finish_reason {
                FinishReason::Stop => "stop",
                FinishReason::Length => "length",
                FinishReason::ToolCalls => "tool_calls",
                FinishReason::ContentFilter => "content_filter",
                FinishReason::Error => "error",
            };
            Some(OpenAIStreamChunk {
                id: stream_id.to_string(),
                object: "chat.completion.chunk".to_string(),
                created: std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_else(|_| std::time::Duration::from_secs(0))
                    .as_secs() as i64,
                model: model.to_string(),
                choices: vec![OpenAIStreamChoice {
                    index: 0,
                    delta: OpenAIDelta {
                        role: None,
                        content: None,
                        tool_calls: None,
                    },
                    finish_reason: Some(finish_reason_str.to_string()),
                }],
                usage: None,
            })
        }
        NormalizedStreamEvent::Error { .. } => {
            // Errors are handled separately, don't convert to chunk
            None
        }
    }
}

/// Chat completion handler
pub async fn chat_completions(
    State(provider): State<Arc<dyn Provider>>,
    Json(req): Json<OpenAIChatRequest>,
) -> Result<Response, IngressError> {
    let start_time = std::time::Instant::now();
    let is_streaming = req.stream.unwrap_or(false);
    let model = req.model.clone();

    // Convert to normalized format (includes validation)
    let normalized = to_normalized(req)?;

    if is_streaming {
        // Log streaming request for observability
        tracing::debug!(
            "OpenAI streaming request: model={}, messages={}",
            model,
            normalized.messages.len()
        );

        // Validate that provider supports streaming
        if !provider.capabilities().supports_streaming {
            return Err(IngressError::UnsupportedFeature(
                "Provider does not support streaming".to_string(),
            ));
        }

        // Handle streaming response
        let stream = provider
            .stream(normalized)
            .await
            .map_err(|e| IngressError::ProviderError(e.to_string()))?;

        // Generate a stream ID and wrap in Arc for efficient sharing across stream events
        let stream_id = Arc::new(format!("chatcmpl-{}", Uuid::new_v4().simple()));
        let model = Arc::new(model);

        // Convert normalized stream to OpenAI SSE format
        let sse_stream = stream.filter_map(move |result| {
            let stream_id = Arc::clone(&stream_id);
            let model = Arc::clone(&model);
            async move {
                match result {
                    Ok(event) => {
                        // Convert normalized event to OpenAI chunk
                        if let Some(chunk) =
                            stream_event_to_openai_chunk(event, stream_id.as_str(), model.as_str())
                        {
                            // Serialize to JSON
                            match serde_json::to_string(&chunk) {
                                Ok(json) => Some(Ok(Event::default().data(json))),
                                Err(e) => Some(Err(IngressError::Internal(format!(
                                    "Failed to serialize SSE chunk: {}",
                                    e
                                )))),
                            }
                        } else {
                            None
                        }
                    }
                    Err(e) => {
                        // Send error event with proper JSON serialization to prevent injection
                        let error_json = serde_json::json!({
                            "error": {
                                "message": e.to_string()
                            }
                        });
                        match serde_json::to_string(&error_json) {
                            Ok(error_msg) => Some(Ok(Event::default().data(error_msg))),
                            Err(_) => Some(Ok(Event::default()
                                .data(r#"{"error":{"message":"Failed to serialize error"}}"#))),
                        }
                    }
                }
            }
        });

        // Add [DONE] message at the end
        let sse_stream = sse_stream.chain(futures::stream::once(async {
            Ok::<_, IngressError>(Event::default().data("[DONE]"))
        }));

        Ok(Sse::new(sse_stream)
            .keep_alive(KeepAlive::default())
            .into_response())
    } else {
        let before_provider = std::time::Instant::now();
        let pre_provider_overhead = before_provider.duration_since(start_time);
        tracing::debug!(
            "Proxy overhead before provider call (normalization): {:.2}ms",
            pre_provider_overhead.as_secs_f64() * 1000.0
        );

        // Handle non-streaming response
        let normalized_response = provider
            .send(normalized)
            .await
            .map_err(|e| IngressError::ProviderError(e.to_string()))?;

        let after_provider = std::time::Instant::now();
        let provider_time = after_provider.duration_since(before_provider);
        tracing::debug!(
            "Provider response time: {:.2}ms",
            provider_time.as_secs_f64() * 1000.0
        );

        // Convert back to OpenAI format
        let response = from_normalized(normalized_response);

        let response_result = Ok(Json(response).into_response());

        let total_time = std::time::Instant::now().duration_since(start_time);
        let post_provider_overhead = total_time - provider_time - pre_provider_overhead;
        tracing::debug!(
            "Proxy overhead after provider response (denormalization): {:.2}ms",
            post_provider_overhead.as_secs_f64() * 1000.0
        );
        tracing::debug!(
            "Total proxy overhead: {:.2}ms (pre: {:.2}ms + post: {:.2}ms), provider: {:.2}ms, total: {:.2}ms",
            (pre_provider_overhead + post_provider_overhead).as_secs_f64() * 1000.0,
            pre_provider_overhead.as_secs_f64() * 1000.0,
            post_provider_overhead.as_secs_f64() * 1000.0,
            provider_time.as_secs_f64() * 1000.0,
            total_time.as_secs_f64() * 1000.0
        );

        response_result
    }
}

/// OpenAI Responses API request (experimental API)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAIResponsesRequest {
    pub model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,
    pub input: serde_json::Value, // Can be string or array of messages
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<OpenAITool>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u32>,
}

/// OpenAI models list response
#[derive(Debug, Clone, Serialize, Deserialize)]
struct ModelsListResponse {
    object: String,
    data: Vec<ModelObject>,
}

/// OpenAI model object
#[derive(Debug, Clone, Serialize, Deserialize)]
struct ModelObject {
    id: String,
    object: String,
    created: i64,
    owned_by: String,
}

/// Forward a native Responses, models, backend or OAuth request. Only inference
/// requests have an observer. OAuth payloads never enter the recording pipeline.
async fn native_passthrough(
    State(state): State<Arc<OpenAIPassthroughState>>,
    req: axum::extract::Request,
) -> Response {
    use crate::bypass::openai_target;
    use axum::{extract::FromRequest, http::StatusCode};

    if req.method() == axum::http::Method::GET && req.headers().contains_key("upgrade") {
        return crate::responses_ws::responses_ws_handler(State(state), req).await;
    }
    let start = std::time::Instant::now();
    let method = req.method().clone();
    let uri = req.uri().clone();
    let headers = req.headers().clone();
    let connector = &state.connector;
    let (target, suffix) = match openai_target(&uri, &headers, connector.codex_auth_enabled()) {
        Ok(route) => route,
        Err(error) => return error.into_response(),
    };
    let inference = method == axum::http::Method::POST
        && matches!(
            suffix.split('?').next(),
            Some("/responses" | "/responses/compact")
        );
    let observe = inference
        && (state.session_store.is_some()
            || state.metrics.is_some()
            || state.stats_tracker.is_some());
    let request = connector.native_request(
        target,
        method,
        suffix,
        upstream_request_headers(&headers),
        false,
    );
    let Ok(request) = request else {
        return StatusCode::BAD_GATEWAY.into_response();
    };
    let body = match bytes::Bytes::from_request(req, &state).await {
        Ok(body) => body,
        Err(rejection) => return rejection.into_response(),
    };
    let request_size = body.len();
    let payload = if observe && body.len() <= MAX_OBSERVATION {
        Some(body.clone())
    } else {
        None
    };
    let upstream = request.body(body).send().await;
    if !observe {
        if let Some(metrics) = &state.metrics {
            use lunaroute_egress::openai::OpenAITarget;
            let (name, provider) = match target {
                OpenAITarget::OAuth => ("oauth", "openai"),
                OpenAITarget::Api => ("api", "openai"),
                OpenAITarget::Codex => ("codex", "chatgpt"),
                OpenAITarget::ChatGpt => ("backend-api", "chatgpt"),
            };
            let elapsed = start.elapsed().as_secs_f64();
            match &upstream {
                Ok(r) if r.status().is_success() || r.status().is_redirection() => {
                    metrics.record_request_success(name, "none", provider, elapsed)
                }
                Ok(r) => metrics.record_request_failure(
                    name,
                    "none",
                    provider,
                    r.status().as_str(),
                    elapsed,
                ),
                Err(_) => {
                    metrics.record_request_failure(name, "none", provider, "transport", elapsed)
                }
            }
        }
        return match upstream {
            Ok(response) => raw_response(response),
            Err(_) => StatusCode::BAD_GATEWAY.into_response(),
        };
    }
    let context = responses::Context::new(state, &headers);
    let encoding = content_encoding(&headers);
    let Ok(upstream) = upstream else {
        tokio::spawn(async move {
            let request = decoded_json(payload, encoding).await;
            let turn = context.start(request, false, start, request_size).await;
            turn.finish("transport_error").await;
        });
        return StatusCode::BAD_GATEWAY.into_response();
    };
    let status = upstream.status();
    let headers = forwardable_headers(upstream.headers());
    let encoding_out = content_encoding(&headers);
    let sse = headers
        .get("content-type")
        .and_then(|h| h.to_str().ok())
        .is_some_and(|v| {
            v.split(';')
                .next()
                .is_some_and(|t| t.trim().eq_ignore_ascii_case("text/event-stream"))
        });
    let (forwarded, mut observed) =
        crate::async_stream_parser::observe_bytes(upstream.bytes_stream().boxed());
    tokio::spawn(async move {
        let request = decoded_json(payload, encoding).await;
        let streaming = sse || (status.is_success() && request["stream"] == true);
        let mut turn = context.start(request, streaming, start, request_size).await;
        if !status.is_success() {
            // Error bodies can echo credentials.
            while observed.next().await.is_some() {}
            turn.finish(&format!("HTTP {}", status.as_u16())).await;
            return;
        }
        if streaming && encoding_out.is_empty() {
            read_events(&mut turn, observed).await;
        } else {
            let mut raw = Vec::new();
            while let Some(chunk) = observed.next().await {
                let Ok(chunk) = chunk else {
                    turn.finish("interrupted").await;
                    return;
                };
                raw.extend_from_slice(&chunk);
            }
            let body = tokio::task::spawn_blocking(move || {
                crate::async_stream_parser::decode_response_body(
                    &raw,
                    &encoding_out,
                    MAX_OBSERVATION,
                )
            })
            .await
            .ok()
            .and_then(Result::ok);
            if let Some(body) = body {
                if streaming {
                    read_events(
                        &mut turn,
                        futures::stream::iter([Ok(bytes::Bytes::from(body))]).boxed(),
                    )
                    .await;
                } else if let Ok(value) = serde_json::from_slice(&body) {
                    turn.response(&value, body.len());
                }
            }
        }
        turn.finish("interrupted").await;
    });
    let mut response = Response::new(axum::body::Body::from_stream(forwarded));
    *response.status_mut() = status;
    *response.headers_mut() = headers;
    response
}

pub(crate) fn raw_response(upstream: reqwest::Response) -> Response {
    let status = upstream.status();
    let headers = forwardable_headers(upstream.headers());
    let mut response = Response::new(axum::body::Body::from_stream(upstream.bytes_stream()));
    *response.status_mut() = status;
    *response.headers_mut() = headers;
    response
}

const MAX_OBSERVATION: usize = 32 * 1024 * 1024;

fn content_encoding(headers: &axum::http::HeaderMap) -> String {
    headers
        .get_all("content-encoding")
        .iter()
        .filter_map(|v| v.to_str().ok())
        .collect::<Vec<_>>()
        .join(",")
}

async fn decoded_json(body: Option<bytes::Bytes>, encoding: String) -> serde_json::Value {
    tokio::task::spawn_blocking(move || {
        let decoded =
            crate::async_stream_parser::decode_response_body(&body?, &encoding, MAX_OBSERVATION)
                .ok()?;
        serde_json::from_slice(&decoded).ok()
    })
    .await
    .ok()
    .flatten()
    .unwrap_or_default()
}

async fn read_events(
    turn: &mut responses::Turn,
    stream: futures::stream::BoxStream<'static, Result<bytes::Bytes, std::io::Error>>,
) {
    use futures::{AsyncBufReadExt, TryStreamExt, io::BufReader};
    // Split incrementally so an unterminated line is scanned only once. The
    // observation byte budget also bounds a single event spanning many chunks.
    let mut lines = BufReader::new(stream.into_async_read());
    let mut line = Vec::new();
    let mut name = String::new();
    let mut data = Vec::new();
    loop {
        line.clear();
        match lines.read_until(b'\n', &mut line).await {
            Ok(0) => break,
            Err(_) => return,
            Ok(_) => {}
        }
        let line = line.strip_suffix(b"\n").unwrap_or(&line);
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        if line.is_empty() {
            if let Ok(json) = serde_json::from_slice(&data)
                && turn.event(&json, &name, data.len())
            {
                return;
            }
            data.clear();
            name.clear();
        } else if let Some(value) = line.strip_prefix(b"event:") {
            name = String::from_utf8_lossy(value).trim().to_owned();
        } else if let Some(value) = line.strip_prefix(b"data:") {
            if !data.is_empty() {
                data.push(b'\n');
            }
            data.extend_from_slice(value.strip_prefix(b" ").unwrap_or(value));
        }
    }
    if let Ok(json) = serde_json::from_slice(&data) {
        turn.event(&json, &name, data.len());
    }
}

/// Handler for /v1/models endpoint (stub for non-passthrough mode)
async fn list_models() -> Result<Json<ModelsListResponse>, IngressError> {
    // Return a basic list of common models
    let models = vec![
        ModelObject {
            id: "gpt-4".to_string(),
            object: "model".to_string(),
            created: 1687882411,
            owned_by: "openai".to_string(),
        },
        ModelObject {
            id: "gpt-4-turbo".to_string(),
            object: "model".to_string(),
            created: 1712361441,
            owned_by: "openai".to_string(),
        },
        ModelObject {
            id: "gpt-3.5-turbo".to_string(),
            object: "model".to_string(),
            created: 1677610602,
            owned_by: "openai".to_string(),
        },
    ];

    Ok(Json(ModelsListResponse {
        object: "list".to_string(),
        data: models,
    }))
}

/// Create OpenAI router with provider state
pub fn router(provider: Arc<dyn Provider>) -> Router {
    Router::new()
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/models", axum::routing::get(list_models))
        .with_state(provider)
}

/// Create OpenAI router with session recording for normalized routed requests.
pub fn router_with_session_store(
    provider: Arc<dyn Provider>,
    session_store: Arc<dyn SessionStore>,
    provider_name: impl Into<String>,
    listener_name: impl Into<String>,
) -> Router {
    let recording_provider = Arc::new(lunaroute_session::SessionStoreRecordingProvider::new(
        provider,
        session_store,
        provider_name,
        listener_name,
    ));
    router(recording_provider)
}

/// State for OpenAI passthrough handler (connector + optional stats tracker + metrics + session store)
pub struct OpenAIPassthroughState {
    pub connector: Arc<lunaroute_egress::openai::OpenAIConnector>,
    pub stats_tracker: Option<Arc<dyn crate::types::SessionStatsTracker>>,
    pub metrics: Option<Arc<lunaroute_observability::Metrics>>,
    pub session_store: Option<Arc<dyn SessionStore>>,
    pub tool_call_mapper: Arc<lunaroute_session::ToolCallMapper>,
    pub sse_keepalive_interval_secs: u64,
    pub sse_keepalive_enabled: bool,
    pub provider_registry: Option<Arc<crate::ProviderRegistry>>,
}

/// Create OpenAI passthrough router (for OpenAI→OpenAI direct routing)
#[allow(clippy::too_many_arguments)]
pub fn passthrough_router(
    connector: Arc<lunaroute_egress::openai::OpenAIConnector>,
    stats_tracker: Option<Arc<dyn crate::types::SessionStatsTracker>>,
    metrics: Option<Arc<lunaroute_observability::Metrics>>,
    session_store: Option<Arc<dyn SessionStore>>,
    sse_keepalive_interval_secs: u64,
    sse_keepalive_enabled: bool,
    provider_registry: Option<Arc<crate::ProviderRegistry>>,
) -> Router {
    let state = Arc::new(OpenAIPassthroughState {
        connector,
        stats_tracker,
        metrics,
        session_store,
        tool_call_mapper: Arc::new(lunaroute_session::ToolCallMapper::new()),
        sse_keepalive_interval_secs,
        sse_keepalive_enabled,
        provider_registry,
    });

    let mut router = Router::new()
        .route(
            "/v1/chat/completions",
            post(chat_completions_passthrough)
                .layer(axum::middleware::from_fn(crate::bypass::validate_route)),
        )
        .route("/v1/models", get(native_passthrough))
        .route("/models", get(native_passthrough))
        .route("/oauth/token", post(native_passthrough))
        .route("/oauth/revoke", post(native_passthrough));
    // Forward the entire namespace. New endpoints and transport upgrades
    // do not require a Codex version check or a new route.
    for path in [
        "/backend-api",
        "/backend-api/",
        "/backend-api/{*path}",
        "/responses",
        "/responses/{*path}",
        "/v1/responses",
        "/v1/responses/{*path}",
    ] {
        router = router.route(path, axum::routing::any(native_passthrough));
    }
    router.with_state(state)
}

/// Passthrough handler for OpenAI→OpenAI routing (no normalization)
/// Forwards native HTTP bytes with best-effort session and metric extraction.
pub async fn chat_completions_passthrough(
    State(state): State<Arc<OpenAIPassthroughState>>,
    headers: axum::http::HeaderMap,
    RawQuery(query): RawQuery,
    body: axum::body::Bytes,
) -> Result<Response, IngressError> {
    let start_time = std::time::Instant::now();
    tracing::debug!("OpenAI passthrough mode: skipping normalization");

    let mut req = serde_json::from_slice::<serde_json::Value>(&body).unwrap_or_default();

    // LUNAROUTE marker detection — check for provider override
    let marker_result = crate::marker::extract_marker(&req);
    let mut override_connector: Option<Arc<lunaroute_egress::openai::OpenAIConnector>> = None;
    let mut marker_provider_name: Option<String> = None;

    match &marker_result {
        crate::marker::MarkerResult::Provider(name) => {
            if let Some(registry) = &state.provider_registry {
                if let Some(entry) = registry.get(name) {
                    if entry.connector_type != crate::ProviderType::OpenAI {
                        tracing::warn!(
                            "LUNAROUTE marker '{}' targets {:?} provider but request uses OpenAI format",
                            name,
                            entry.connector_type
                        );
                        return Err(IngressError::InvalidRequest(format!(
                            "LUNAROUTE marker targets provider '{}' ({:?}) but request uses OpenAI format. Cross-dialect routing requires normalized mode.",
                            name, entry.connector_type
                        )));
                    }
                    if let Some(ref connector) = entry.openai_connector {
                        tracing::info!(
                            "LUNAROUTE marker: routing to provider '{}', model_override={:?}",
                            name,
                            entry.model_override
                        );
                        override_connector = Some(connector.clone());
                        marker_provider_name = Some(name.clone());
                        if let Some(ref model) = entry.model_override {
                            req["model"] = serde_json::Value::String(model.clone());
                        }
                    }
                } else {
                    tracing::warn!(
                        "LUNAROUTE marker references unknown provider '{}', using default",
                        name
                    );
                }
            } else {
                tracing::debug!(
                    "LUNAROUTE marker '{}' found but no provider registry available, using default",
                    name
                );
            }
            crate::marker::strip_marker(&mut req);
        }
        crate::marker::MarkerResult::Clear => {
            crate::marker::strip_marker(&mut req);
        }
        crate::marker::MarkerResult::None => {}
    }

    // Extract user-agent from headers for session tracking
    // Truncate to 255 chars to prevent database issues with extremely long user agents
    let user_agent = headers
        .get(axum::http::header::USER_AGENT)
        .and_then(|v| v.to_str().ok())
        .map(|s| {
            if s.len() > 255 {
                s.chars().take(255).collect()
            } else {
                s.to_string()
            }
        });

    // Extract session_id header for session grouping (before filtering)
    let client_session_id = headers
        .get("session_id")
        .or_else(|| headers.get("session-id"))
        .or_else(|| headers.get("x-session-id"))
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string());

    if let Some(ref sid) = client_session_id {
        tracing::debug!("📍 Using client-provided session ID: {}", sid);
    }

    let passthrough_headers = upstream_request_headers(&headers);

    // Extract session ID from metadata (reserved for future use)
    let _session_id = req
        .get("metadata")
        .and_then(|m| m.get("user_id"))
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());

    let is_streaming = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);

    let before_provider = std::time::Instant::now();
    let pre_provider_overhead = before_provider.duration_since(start_time);
    tracing::debug!(
        "Proxy overhead before provider call: {:.2}ms",
        pre_provider_overhead.as_secs_f64() * 1000.0
    );

    // Extract model before req is moved (for metrics and session recording)
    let model = req
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_string();

    // Use client-provided session ID if available, otherwise generate new one
    let recording_session_id = if state.session_store.is_some() {
        Some(client_session_id.unwrap_or_else(|| uuid::Uuid::new_v4().to_string()))
    } else {
        None
    };

    let recording_request_id = if state.session_store.is_some() {
        Some(uuid::Uuid::new_v4().to_string())
    } else {
        None
    };

    // Start session recording if enabled (using async events)
    if let (Some(session_store), Some(session_id), Some(request_id)) = (
        &state.session_store,
        &recording_session_id,
        &recording_request_id,
    ) {
        use lunaroute_session::{SessionEvent, events::SessionMetadata as V2Metadata};

        // Enqueue Started before spawning dependent events.
        let event = serde_json::to_value(SessionEvent::Started {
            session_id: session_id.clone(),
            request_id: request_id.clone(),
            timestamp: chrono::Utc::now(),
            model_requested: model.clone(),
            provider: "openai".to_string(),
            listener: "openai".to_string(),
            is_streaming,
            metadata: V2Metadata {
                client_ip: None,
                user_agent: user_agent.clone(),
                api_version: None,
                request_headers: Default::default(),
                session_tags: {
                    let mut tags = vec![];
                    if let Some(ref provider_name) = marker_provider_name {
                        tags.push(format!("lunaroute:{}", provider_name));
                        if let Some(registry) = &state.provider_registry
                            && let Some(entry) = registry.get(provider_name)
                            && let Some(ref model) = entry.model_override
                        {
                            tags.push(format!("model_override:{}", model));
                        }
                    }
                    tags
                },
            },
        })
        .ok();
        if let Some(event) = event {
            let _ = session_store.write_event(None, event).await;
        }

        // Record the request
        use lunaroute_session::events::RequestStats;

        // Extract request text from messages (best effort for passthrough mode)
        let request_text = req
            .get("messages")
            .and_then(|m| m.as_array())
            .and_then(|msgs| msgs.last())
            .and_then(|msg| msg.get("content"))
            .and_then(|c| {
                // Handle both string and array content formats
                if let Some(s) = c.as_str() {
                    Some(s.to_string())
                } else if let Some(arr) = c.as_array() {
                    // For array content, try to extract text from first text block
                    arr.iter().find_map(|item| {
                        if let Some("text") = item.get("type").and_then(|t| t.as_str()) {
                            item.get("text")
                                .and_then(|t| t.as_str())
                                .map(|s| s.to_string())
                        } else {
                            None
                        }
                    })
                } else {
                    None
                }
            })
            .unwrap_or_default();

        let message_count = req
            .get("messages")
            .and_then(|m| m.as_array())
            .map(|a| a.len())
            .unwrap_or(0);
        let has_system_prompt = req
            .get("messages")
            .and_then(|m| m.as_array())
            .and_then(|msgs| msgs.first())
            .and_then(|msg| msg.get("role").and_then(|r| r.as_str()))
            .map(|role| role == "system")
            .unwrap_or(false);
        let has_tools = req.get("tools").is_some();
        let tool_count = req
            .get("tools")
            .and_then(|t| t.as_array())
            .map(|a| a.len())
            .unwrap_or(0);

        // Record RequestRecorded event asynchronously
        let store_clone = session_store.clone();
        let session_id_clone = session_id.clone();
        let request_id_clone = request_id.clone();
        let req_size = serde_json::to_string(&req).map(|s| s.len()).unwrap_or(0);
        let req_clone = req.clone();
        tokio::spawn(async move {
            let event = SessionEvent::RequestRecorded {
                session_id: session_id_clone,
                request_id: request_id_clone,
                timestamp: chrono::Utc::now(),
                request_text,
                request_json: req_clone,
                estimated_tokens: 0,
                stats: RequestStats {
                    pre_processing_ms: pre_provider_overhead.as_secs_f64() * 1000.0,
                    request_size_bytes: req_size,
                    message_count,
                    has_system_prompt,
                    has_tools,
                    tool_count,
                },
            };
            if let Ok(json) = serde_json::to_value(event) {
                let _ = store_clone.write_event(None, json).await;
            }
        });

        // Detect and record tool results from incoming messages
        if let Some(messages) = req.get("messages").and_then(|m| m.as_array()) {
            for message in messages {
                if let Some("tool") = message.get("role").and_then(|r| r.as_str()) {
                    // This is a tool result message
                    if let Some(tool_call_id) =
                        message.get("tool_call_id").and_then(|id| id.as_str())
                    {
                        let content = message
                            .get("content")
                            .and_then(|c| c.as_str())
                            .unwrap_or("");

                        let is_error = detect_tool_error(content);

                        // Look up tool name from mapper (tool result messages don't have "name" field)
                        let tool_name = state.tool_call_mapper.lookup(tool_call_id);

                        // Only record if we can determine the tool name
                        if let Some(tool_name) = tool_name {
                            let output_size = content.len();

                            // Record ToolCallRecorded event asynchronously
                            let store_clone = session_store.clone();
                            let session_id_clone = session_id.clone();
                            let request_id_clone = request_id.clone();
                            let tool_call_id_string = tool_call_id.to_string();
                            tokio::spawn(async move {
                                use lunaroute_session::SessionEvent;
                                let event = SessionEvent::ToolCallRecorded {
                                    session_id: session_id_clone,
                                    request_id: request_id_clone,
                                    timestamp: chrono::Utc::now(),
                                    tool_name,
                                    tool_call_id: tool_call_id_string,
                                    execution_time_ms: None, // Not available in passthrough mode
                                    input_size_bytes: 0,     // Input was in previous request
                                    output_size_bytes: Some(output_size),
                                    success: Some(!is_error), // Inverted: true if no error
                                    tool_arguments: None,     // Not available for tool results
                                };
                                if let Ok(json) = serde_json::to_value(event) {
                                    let _ = store_clone.write_event(None, json).await;
                                }
                            });
                        } else {
                            tracing::warn!(
                                "Tool result for unknown tool_call_id: {}",
                                tool_call_id
                            );
                        }
                    }
                }
            }
        }

        // Detect and record Codex tool calls from input array (OpenAI Responses API format)
        if let Some(input) = req.get("input").and_then(|i| i.as_array()) {
            for item in input {
                // Check for function_call type (tool request from model)
                if let Some("function_call") = item.get("type").and_then(|t| t.as_str()) {
                    if let (Some(call_id), Some(name)) = (
                        item.get("call_id").and_then(|id| id.as_str()),
                        item.get("name").and_then(|n| n.as_str()),
                    ) {
                        let arguments =
                            item.get("arguments").and_then(|a| a.as_str()).unwrap_or("");
                        let input_size = arguments.len();

                        // Record mapping of tool_call_id -> tool_name for later lookup
                        state
                            .tool_call_mapper
                            .record_call(call_id.to_string(), name.to_string());

                        // Record ToolCallRecorded event asynchronously
                        let store_clone = session_store.clone();
                        let session_id_clone = session_id.clone();
                        let request_id_clone = request_id.clone();
                        let tool_name_string = name.to_string();
                        let tool_id_string = call_id.to_string();
                        let arguments_string = arguments.to_string();
                        tokio::spawn(async move {
                            let event = lunaroute_session::SessionEvent::ToolCallRecorded {
                                session_id: session_id_clone,
                                request_id: request_id_clone,
                                timestamp: chrono::Utc::now(),
                                tool_name: tool_name_string,
                                tool_call_id: tool_id_string,
                                execution_time_ms: None, // Model just requested the call
                                input_size_bytes: input_size,
                                output_size_bytes: None, // No result yet
                                success: None,           // Unknown until client executes
                                tool_arguments: Some(arguments_string), // Store arguments
                            };
                            if let Ok(json) = serde_json::to_value(event) {
                                let _ = store_clone.write_event(None, json).await;
                            }
                        });
                    }
                }
                // Check for function_call_output type (tool result from client)
                else if let Some("function_call_output") =
                    item.get("type").and_then(|t| t.as_str())
                    && let Some(call_id) = item.get("call_id").and_then(|id| id.as_str())
                {
                    let output = item.get("output").and_then(|o| o.as_str()).unwrap_or("");
                    let is_error = detect_tool_error(output);

                    // Look up tool name from mapper (function_call_output doesn't have "name" field)
                    let tool_name = state.tool_call_mapper.lookup(call_id);

                    // Only record if we can determine the tool name
                    if let Some(tool_name) = tool_name {
                        let output_size = output.len();

                        // Record ToolCallRecorded event asynchronously
                        let store_clone = session_store.clone();
                        let session_id_clone = session_id.clone();
                        let request_id_clone = request_id.clone();
                        let tool_call_id_string = call_id.to_string();
                        tokio::spawn(async move {
                            use lunaroute_session::SessionEvent;
                            let event = SessionEvent::ToolCallRecorded {
                                session_id: session_id_clone,
                                request_id: request_id_clone,
                                timestamp: chrono::Utc::now(),
                                tool_name,
                                tool_call_id: tool_call_id_string,
                                execution_time_ms: None, // Not available in passthrough mode
                                input_size_bytes: 0,     // Input was in previous request
                                output_size_bytes: Some(output_size),
                                success: Some(!is_error), // Inverted: true if no error
                                tool_arguments: None,     // Not available for tool results
                            };
                            if let Ok(json) = serde_json::to_value(event) {
                                let _ = store_clone.write_event(None, json).await;
                            }
                        });
                    } else {
                        tracing::warn!(
                            "Codex function_call_output for unknown call_id: {}",
                            call_id
                        );
                    }
                }
            }
        }
    }

    let body = if marker_result != crate::marker::MarkerResult::None {
        bytes::Bytes::from(
            serde_json::to_vec(&req).map_err(|error| IngressError::Internal(error.to_string()))?,
        )
    } else {
        body
    };
    let connector = override_connector.as_ref().unwrap_or(&state.connector);
    let response_result = connector
        .passthrough_response(
            "chat/completions",
            body,
            passthrough_headers,
            query.as_deref(),
        )
        .await;
    let upstream = match response_result {
        Ok(response) => response,
        Err(e) => {
            // Record error in session if recording is enabled
            if let (Some(session_store), Some(session_id), Some(request_id)) = (
                &state.session_store,
                &recording_session_id,
                &recording_request_id,
            ) {
                use lunaroute_session::{SessionEvent, events::FinalSessionStats};

                // Record error asynchronously
                let store_clone = session_store.clone();
                let session_id_clone = session_id.clone();
                let request_id_clone = request_id.clone();
                let error_msg = e.to_string();
                let duration_ms = start_time.elapsed().as_millis() as u64;
                tokio::spawn(async move {
                    let event = SessionEvent::Completed {
                        session_id: session_id_clone,
                        request_id: request_id_clone,
                        timestamp: chrono::Utc::now(),
                        success: false,
                        error: Some(error_msg),
                        finish_reason: None,
                        final_stats: Box::new(FinalSessionStats {
                            total_duration_ms: duration_ms,
                            provider_time_ms: 0,
                            proxy_overhead_ms: 0.0,
                            total_tokens: Default::default(),
                            tool_summary: Default::default(),
                            performance: Default::default(),
                            streaming_stats: None,
                            estimated_cost: None,
                        }),
                    };
                    if let Ok(json) = serde_json::to_value(event) {
                        let _ = store_clone.write_event(None, json).await;
                    }
                });
            }
            return Err(IngressError::ProviderError(e.to_string()));
        }
    };

    let status = upstream.status();
    let upstream_is_sse = upstream
        .headers()
        .get("content-type")
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| {
            value
                .split(';')
                .next()
                .unwrap_or("")
                .trim()
                .eq_ignore_ascii_case("text/event-stream")
        });
    if is_streaming || upstream_is_sse {
        let response_headers = forwardable_headers(upstream.headers());
        // Track streaming metrics using shared module
        use crate::streaming_metrics::StreamingMetricsTracker;
        use futures::StreamExt;

        let tracker = StreamingMetricsTracker::new(before_provider);
        let tracker_ref = tracker.clone();
        let tracker_for_finalize = tracker.clone();
        let metrics_clone = state.metrics.clone();
        let model_name_clone = model.clone();

        let (forwarded, observed) =
            crate::async_stream_parser::observe_bytes(upstream.bytes_stream().boxed());
        let sse_stream = eventsource_stream::EventStream::new(observed);

        // Collect events for async parsing (zero-copy - just storing references)
        let collected_events: Arc<std::sync::Mutex<Vec<eventsource_stream::Event>>> =
            Arc::new(std::sync::Mutex::new(Vec::new()));
        let collected_events_for_parsing = collected_events.clone();

        let tracked_stream = sse_stream.map(move |event_result| {
            match event_result {
                Ok(event) => {
                    let now = std::time::Instant::now();

                    // Track TTFT on first chunk
                    tracker_ref.record_ttft(now);

                    // Track chunk latency
                    let _ = tracker_ref.record_chunk_latency(now, "openai", &model_name_clone, &metrics_clone);

                    // Increment chunk count
                    tracker_ref.increment_chunk_count();

                    // Parse event data once to avoid double parsing
                    let parsed_data = match serde_json::from_str::<serde_json::Value>(&event.data) {
                        Ok(json) => json,
                        Err(e) => {
                            // Log but don't fail the stream for individual parse errors
                            tracing::warn!("Failed to parse SSE event data: {}", e);
                            // Forward raw data if JSON parsing fails
                            return Ok(());
                        }
                    };

                    // Extract text deltas from choices
                    if let Some(choices) = parsed_data.get("choices").and_then(|c| c.as_array())
                        && let Some(first_choice) = choices.first()
                        && let Some(delta) = first_choice.get("delta")
                        && let Some(content) = delta.get("content").and_then(|c| c.as_str())
                    {
                        tracker_ref.accumulate_text(content, "openai", &model_name_clone, &metrics_clone);
                    }

                    // Extract model from chunk
                    if let Some(model_str) = parsed_data.get("model").and_then(|m| m.as_str()) {
                        tracker_ref.set_model(model_str.to_string());
                    }

                    // Extract finish reason from choices
                    if let Some(choices) = parsed_data.get("choices").and_then(|c| c.as_array())
                        && let Some(first_choice) = choices.first()
                        && let Some(reason) = first_choice.get("finish_reason").and_then(|r| r.as_str())
                    {
                        tracker_ref.set_finish_reason(reason.to_string());
                    }

                    // Collect event for async parsing (clone for background processing)
                    match collected_events.lock() {
                        Ok(mut events) => {
                            if events.len() < MAX_COLLECTED_EVENTS {
                                events.push(event.clone());
                            } else if events.len() == MAX_COLLECTED_EVENTS {
                                tracing::warn!("Event collection limit reached ({}), stopping collection to prevent OOM", MAX_COLLECTED_EVENTS);
                                events.push(event.clone()); // Push one more so we can detect we hit the limit
                            }
                            // Silently drop events after limit+1
                        }
                        Err(e) => {
                            tracing::error!("Failed to acquire event collection lock (poisoned): {}", e);
                        }
                    }

                    Ok(())
                }
                Err(e) => {
                    Err(IngressError::Internal(format!("SSE stream error: {}", e)))
                }
            }
        });

        // Add completion handler to record session stats when stream ends
        let store_clone = state.session_store.clone();
        let session_id_clone = recording_session_id.clone();
        let request_id_clone = recording_request_id.clone();
        let start_clone = start_time;
        let before_provider_clone = before_provider;
        let metrics_for_finalize = state.metrics.clone();
        let model_for_finalize = model.clone();

        let completion_stream = tracked_stream.chain(futures::stream::once(async move {
            // Finalize metrics using shared module
            let finalized = tracker_for_finalize.finalize(start_clone, before_provider_clone);

            // Record to Prometheus
            finalized.record_to_prometheus(&metrics_for_finalize, "openai", &model_for_finalize);

            // Record StreamStarted and Completed events after stream ends (async)
            if let (Some(session_store), Some(session_id), Some(request_id)) = (
                store_clone.as_ref(),
                session_id_clone.as_ref(),
                request_id_clone.as_ref(),
            ) {
                use lunaroute_session::{
                    SessionEvent,
                    events::{
                        FinalSessionStats, PerformanceMetrics, TokenTotals, ToolUsageSummary,
                    },
                };

                // Record StreamStarted event asynchronously
                if finalized.ttft_ms > 0 {
                    let store = session_store.clone();
                    let sid = session_id.clone();
                    let rid = request_id.clone();
                    let ttft = finalized.ttft_ms;
                    tokio::spawn(async move {
                        let event = SessionEvent::StreamStarted {
                            session_id: sid,
                            request_id: rid,
                            timestamp: chrono::Utc::now(),
                            time_to_first_token_ms: ttft,
                        };
                        if let Ok(json) = serde_json::to_value(event) {
                            let _ = store.write_event(None, json).await;
                        }
                    });
                }

                // Record Completed event with streaming_stats asynchronously
                let store = session_store.clone();
                let sid = session_id.clone();
                let rid = request_id.clone();
                let finish_reason = finalized.finish_reason.clone();
                let streaming_stats = finalized.to_streaming_stats();
                let total_duration = finalized.total_duration_ms;
                tokio::spawn(async move {
                    let event = SessionEvent::Completed {
                        session_id: sid,
                        request_id: rid,
                        timestamp: chrono::Utc::now(),
                        success: status.is_success(),
                        error: (!status.is_success()).then(|| format!("HTTP {}", status.as_u16())),
                        finish_reason,
                        final_stats: Box::new(FinalSessionStats {
                            total_duration_ms: total_duration,
                            provider_time_ms: total_duration, // Entire duration is provider time in streaming
                            proxy_overhead_ms: 0.0, // Minimal overhead in passthrough mode
                            total_tokens: TokenTotals::default(), // Tokens will be updated by async parser
                            tool_summary: ToolUsageSummary::default(), // Tool calls will be updated by async parser
                            performance: PerformanceMetrics::default(),
                            streaming_stats: Some(streaming_stats),
                            estimated_cost: None,
                        }),
                    };
                    if let Ok(json) = serde_json::to_value(event) {
                        let _ = store.write_event(None, json).await;
                    }
                });

                // Spawn async parser to extract tokens and tool calls (zero latency for client)
                match collected_events_for_parsing.lock() {
                    Ok(mut events) if !events.is_empty() => {
                        // Take ownership of events vec instead of cloning (reduces memory usage)
                        let events_vec = std::mem::take(&mut *events);
                        // Use Infallible error type since we already have successfully parsed events
                        let event_stream = futures::stream::iter(
                            events_vec.into_iter().map(Ok::<_, eventsource_stream::EventStreamError<std::convert::Infallible>>)
                        );
                        crate::async_stream_parser::spawn_openai_parser(
                            event_stream,
                            session_id.clone(),
                            request_id.clone(),
                            session_store.clone(),
                            user_agent.clone(),
                            Some(state.tool_call_mapper.clone()),
                        );
                    }
                    Ok(_) => {
                        // Empty events, nothing to parse
                    }
                    Err(e) => {
                        tracing::error!("Failed to acquire event collection lock for async parsing (poisoned): {}", e);
                    }
                }
            }

            Ok::<(), IngressError>(())
        }));
        tokio::spawn(async move {
            completion_stream
                .for_each(|_| futures::future::ready(()))
                .await;
        });
        let mut response = Response::new(axum::body::Body::from_stream(forwarded));
        *response.status_mut() = status;
        *response.headers_mut() = response_headers;
        return Ok(response);
    }

    let response_status = upstream.status();
    let response_headers = forwardable_headers(upstream.headers());
    let response_bytes = upstream
        .bytes()
        .await
        .map_err(|error| IngressError::ProviderError(error.to_string()))?;

    let after_provider = std::time::Instant::now();
    let provider_time = after_provider.duration_since(before_provider);
    tracing::debug!(
        "Provider response time: {:.2}ms",
        provider_time.as_secs_f64() * 1000.0
    );

    let mut axum_response = Response::new(axum::body::Body::from(response_bytes.clone()));
    *axum_response.status_mut() = response_status;
    *axum_response.headers_mut() = response_headers.clone();

    if let (Some(store), Some(session_id), Some(request_id)) = (
        state.session_store.clone(),
        recording_session_id.clone(),
        recording_request_id.clone(),
    ) {
        tokio::spawn(async move {
            let event = lunaroute_session::SessionEvent::Completed {
                session_id,
                request_id,
                timestamp: chrono::Utc::now(),
                success: response_status.is_success(),
                error: (!response_status.is_success())
                    .then(|| format!("HTTP {}", response_status.as_u16())),
                finish_reason: None,
                final_stats: Box::new(lunaroute_session::events::FinalSessionStats {
                    total_duration_ms: start_time.elapsed().as_millis() as u64,
                    provider_time_ms: before_provider.elapsed().as_millis() as u64,
                    proxy_overhead_ms: 0.0,
                    total_tokens: Default::default(),
                    tool_summary: Default::default(),
                    performance: Default::default(),
                    streaming_stats: None,
                    estimated_cost: None,
                }),
            };
            if let Ok(event) = serde_json::to_value(event) {
                let _ = store.write_event(None, event).await;
            }
        });
    }

    // Spawn async parsing task to extract tool calls (zero latency for client)
    if let (Some(session_store), Some(session_id), Some(request_id)) = (
        state.session_store.clone(),
        recording_session_id.clone(),
        recording_request_id.clone(),
    ) {
        let encoded_response = response_bytes;
        let encoding = response_headers
            .get("content-encoding")
            .and_then(|value| value.to_str().ok())
            .unwrap_or("")
            .to_string();
        let user_agent_clone = user_agent.clone();
        let tool_call_mapper = state.tool_call_mapper.clone();

        tokio::spawn(async move {
            // Catch and log any panics/errors in background parsing
            let session_id_for_error = session_id.clone();
            let parse_result = std::panic::AssertUnwindSafe(async move {
                let decoded = crate::async_stream_parser::decode_response_body(
                    &encoded_response,
                    &encoding,
                    32 * 1024 * 1024,
                )
                .unwrap_or_default();
                let response_clone =
                    serde_json::from_slice::<serde_json::Value>(&decoded).unwrap_or_default();
                // Extract tool calls from response
                let mut tool_calls_map = std::collections::HashMap::new();

                if let Some(choices) = response_clone.get("choices").and_then(|c| c.as_array()) {
                    for choice in choices {
                        if let Some(message) = choice.get("message")
                            && let Some(tool_calls) =
                                message.get("tool_calls").and_then(|t| t.as_array())
                        {
                            for tool_call in tool_calls {
                                if let Some(function) = tool_call.get("function")
                                    && let Some(name) =
                                        function.get("name").and_then(|n| n.as_str())
                                {
                                    *tool_calls_map.entry(name.to_string()).or_insert(0u32) += 1;

                                    // Emit ToolCallRecorded event for each tool call
                                    if let Some(tool_id) =
                                        tool_call.get("id").and_then(|id| id.as_str())
                                    {
                                        // Record mapping of tool_call_id -> tool_name for later lookup
                                        tool_call_mapper
                                            .record_call(tool_id.to_string(), name.to_string());

                                        let arguments = function
                                            .get("arguments")
                                            .and_then(|a| a.as_str())
                                            .unwrap_or("");
                                        let input_size = arguments.len();

                                        // Record ToolCallRecorded event asynchronously
                                        let store_clone = session_store.clone();
                                        let session_id_clone = session_id.clone();
                                        let request_id_clone = request_id.clone();
                                        let tool_name_string = name.to_string();
                                        let tool_id_string = tool_id.to_string();
                                        let arguments_string = arguments.to_string();
                                        tokio::spawn(async move {
                                            let event =
                                                lunaroute_session::SessionEvent::ToolCallRecorded {
                                                    session_id: session_id_clone,
                                                    request_id: request_id_clone,
                                                    timestamp: chrono::Utc::now(),
                                                    tool_name: tool_name_string,
                                                    tool_call_id: tool_id_string,
                                                    execution_time_ms: None, // Model just requested the call
                                                    input_size_bytes: input_size,
                                                    output_size_bytes: None, // No result yet
                                                    success: None, // Unknown until client executes
                                                    tool_arguments: Some(arguments_string), // Store arguments
                                                };
                                            if let Ok(json) = serde_json::to_value(event) {
                                                let _ = store_clone.write_event(None, json).await;
                                            }
                                        });
                                    }
                                }
                            }
                        }
                    }
                }

                // Extract model
                let model_used = response_clone
                    .get("model")
                    .and_then(|m| m.as_str())
                    .map(|s| s.to_string());

                // Extract tokens with detailed breakdown
                let (
                    input_tokens,
                    output_tokens,
                    reasoning_tokens,
                    cached_tokens,
                    _audio_input,
                    _audio_output,
                ) = if let Some(usage) = response_clone.get("usage") {
                    let input = usage
                        .get("prompt_tokens")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0);
                    let output = usage
                        .get("completion_tokens")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0);

                    // Extract reasoning tokens from completion_tokens_details
                    let reasoning = usage
                        .get("completion_tokens_details")
                        .and_then(|d| d.get("reasoning_tokens"))
                        .and_then(|v| v.as_u64());

                    // Extract cached tokens from prompt_tokens_details
                    let cached = usage
                        .get("prompt_tokens_details")
                        .and_then(|d| d.get("cached_tokens"))
                        .and_then(|v| v.as_u64());

                    // Extract audio tokens
                    let audio_in = usage
                        .get("prompt_tokens_details")
                        .and_then(|d| d.get("audio_tokens"))
                        .and_then(|v| v.as_u64());
                    let audio_out = usage
                        .get("completion_tokens_details")
                        .and_then(|d| d.get("audio_tokens"))
                        .and_then(|v| v.as_u64());

                    (input, output, reasoning, cached, audio_in, audio_out)
                } else {
                    (0, 0, None, None, None, None)
                };

                // Calculate response size
                let response_size_bytes = serde_json::to_vec(&response_clone)
                    .map(|v| v.len())
                    .unwrap_or(0);

                // Count content blocks (messages in choices)
                let mut content_blocks = 0;
                let mut has_refusal = false;
                if let Some(choices) = response_clone.get("choices").and_then(|c| c.as_array()) {
                    content_blocks = choices.len();

                    // Check for refusal in finish_reason
                    for choice in choices {
                        if let Some(finish_reason) =
                            choice.get("finish_reason").and_then(|f| f.as_str())
                            && (finish_reason == "content_filter"
                                || finish_reason == "content_policy_violation")
                        {
                            has_refusal = true;
                            break;
                        }
                    }
                }

                // Build updates if we have meaningful data
                let has_tokens = input_tokens > 0 || output_tokens > 0;
                let has_tools = !tool_calls_map.is_empty();

                if has_tokens || has_tools || model_used.is_some() {
                    use lunaroute_session::events::{TokenTotals, ToolStats, ToolUsageSummary};

                    let token_updates = if has_tokens {
                        let reasoning = reasoning_tokens.unwrap_or(0);
                        let cached = cached_tokens.unwrap_or(0);
                        let audio_in = _audio_input.unwrap_or(0);
                        let audio_out = _audio_output.unwrap_or(0);
                        Some(TokenTotals {
                            total_input: input_tokens,
                            total_output: output_tokens,
                            total_thinking: 0, // OpenAI doesn't have thinking tokens (that's Anthropic)
                            total_reasoning: reasoning, // OpenAI o1/o3/o4 reasoning tokens
                            total_cached: cached, // Deprecated field, kept for backward compat
                            total_cache_read: cached, // OpenAI cached tokens (50% discount)
                            total_cache_creation: 0, // OpenAI doesn't report cache creation separately
                            total_audio_input: audio_in,
                            total_audio_output: audio_out,
                            grand_total: input_tokens + output_tokens,
                            by_model: Default::default(),
                        })
                    } else {
                        None
                    };

                    let tool_summary = if has_tools {
                        let total_calls: u32 = tool_calls_map.values().sum();
                        let mut by_tool = std::collections::HashMap::new();
                        for (name, count) in tool_calls_map {
                            by_tool.insert(
                                name,
                                ToolStats {
                                    call_count: count,
                                    total_execution_time_ms: 0,
                                    avg_execution_time_ms: 0,
                                    error_count: 0,
                                },
                            );
                        }
                        Some(ToolUsageSummary {
                            total_tool_calls: total_calls,
                            unique_tool_count: by_tool.len() as u32,
                            by_tool,
                            total_tool_time_ms: 0,
                            tool_error_count: 0,
                        })
                    } else {
                        None
                    };

                    // Record StatsUpdated event asynchronously
                    let store_clone = session_store.clone();
                    let session_id_clone = session_id.clone();
                    let request_id_clone = request_id.clone();
                    tokio::spawn(async move {
                        let event = lunaroute_session::SessionEvent::StatsUpdated {
                            session_id: session_id_clone,
                            request_id: request_id_clone,
                            timestamp: chrono::Utc::now(),
                            token_updates,
                            tool_call_updates: tool_summary,
                            model_used,
                            response_size_bytes,
                            content_blocks,
                            has_refusal,
                            user_agent: user_agent_clone,
                        };
                        if let Ok(json) = serde_json::to_value(event) {
                            let _ = store_clone.write_event(None, json).await;
                        }
                    });

                    tracing::debug!(
                        "Async parsed OpenAI non-streaming response: tokens={}, tools={}",
                        if has_tokens { "yes" } else { "no" },
                        if has_tools { "yes" } else { "no" }
                    );
                }
            });

            if let Err(e) = futures::FutureExt::catch_unwind(parse_result).await {
                tracing::error!(
                    "Panic in async OpenAI non-streaming parser for session {}: {:?}",
                    session_id_for_error,
                    e
                );
            }
        });
    }

    Ok(axum_response)
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use futures::stream;
    use lunaroute_core::provider::ProviderCapabilities;

    // Mock provider for testing
    struct MockProvider;

    #[async_trait]
    impl Provider for MockProvider {
        async fn send(
            &self,
            _request: NormalizedRequest,
        ) -> lunaroute_core::Result<NormalizedResponse> {
            Ok(NormalizedResponse {
                id: "test-123".to_string(),
                model: "gpt-4".to_string(),
                choices: vec![Choice {
                    index: 0,
                    message: Message {
                        role: Role::Assistant,
                        content: MessageContent::Text("Hello from mock".to_string()),
                        name: None,
                        tool_calls: vec![],
                        tool_call_id: None,
                    },
                    finish_reason: Some(FinishReason::Stop),
                }],
                usage: Usage {
                    prompt_tokens: 10,
                    completion_tokens: 5,
                    total_tokens: 15,
                },
                created: 1234567890,
                metadata: std::collections::HashMap::new(),
            })
        }

        async fn stream(
            &self,
            _request: NormalizedRequest,
        ) -> lunaroute_core::Result<
            Box<
                dyn futures::Stream<
                        Item = lunaroute_core::Result<
                            lunaroute_core::normalized::NormalizedStreamEvent,
                        >,
                    > + Send
                    + Unpin,
            >,
        > {
            Ok(Box::new(stream::empty()))
        }

        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities {
                supports_streaming: false,
                supports_tools: false,
                supports_vision: false,
            }
        }
    }

    #[test]
    fn test_to_normalized() {
        let req = OpenAIChatRequest {
            model: "gpt-4".to_string(),
            messages: vec![
                OpenAIMessage {
                    role: "system".to_string(),
                    content: Some("You are a helpful assistant".to_string()),
                    name: None,
                    tool_calls: None,
                    tool_call_id: None,
                },
                OpenAIMessage {
                    role: "user".to_string(),
                    content: Some("Hello!".to_string()),
                    name: None,
                    tool_calls: None,
                    tool_call_id: None,
                },
            ],
            temperature: Some(0.7),
            top_p: None,
            max_tokens: Some(100),
            stream: Some(false),
            stop: None,
            n: None,
            presence_penalty: None,
            frequency_penalty: None,
            user: None,
            tools: None,
            tool_choice: None,
        };

        let normalized = to_normalized(req).unwrap();
        assert_eq!(normalized.model, "gpt-4");
        assert_eq!(normalized.messages.len(), 2);
        assert_eq!(normalized.temperature, Some(0.7));
        assert_eq!(normalized.max_tokens, Some(100));
    }

    #[test]
    fn test_from_normalized() {
        let resp = NormalizedResponse {
            id: "test-123".to_string(),
            model: "gpt-4".to_string(),
            choices: vec![Choice {
                index: 0,
                message: Message {
                    role: Role::Assistant,
                    content: MessageContent::Text("Hello, world!".to_string()),
                    name: None,
                    tool_calls: vec![],
                    tool_call_id: None,
                },
                finish_reason: Some(FinishReason::Stop),
            }],
            usage: Usage {
                prompt_tokens: 10,
                completion_tokens: 5,
                total_tokens: 15,
            },
            created: 1234567890,
            metadata: std::collections::HashMap::new(),
        };

        let openai = from_normalized(resp);
        assert_eq!(openai.model, "gpt-4");
        assert_eq!(
            openai.choices[0].message.content,
            Some("Hello, world!".to_string())
        );
        assert_eq!(openai.usage.total_tokens, 15);
        assert_eq!(openai.choices[0].finish_reason, Some("stop".to_string()));
    }

    #[test]
    fn test_invalid_role() {
        let req = OpenAIChatRequest {
            model: "gpt-4".to_string(),
            messages: vec![OpenAIMessage {
                role: "invalid".to_string(),
                content: Some("test".to_string()),
                name: None,
                tool_calls: None,
                tool_call_id: None,
            }],
            temperature: None,
            top_p: None,
            max_tokens: None,
            stream: None,
            stop: None,
            n: None,
            presence_penalty: None,
            frequency_penalty: None,
            user: None,
            tools: None,
            tool_choice: None,
        };

        let result = to_normalized(req);
        assert!(result.is_err());
    }

    #[test]
    fn test_tool_role() {
        let req = OpenAIChatRequest {
            model: "gpt-4".to_string(),
            messages: vec![
                OpenAIMessage {
                    role: "user".to_string(),
                    content: Some("What's the weather?".to_string()),
                    name: None,
                    tool_calls: None,
                    tool_call_id: None,
                },
                OpenAIMessage {
                    role: "assistant".to_string(),
                    content: Some("".to_string()),
                    name: None,
                    tool_calls: None,
                    tool_call_id: None,
                },
                OpenAIMessage {
                    role: "tool".to_string(),
                    content: Some("Sunny, 72°F".to_string()),
                    name: Some("get_weather".to_string()),
                    tool_calls: None,
                    tool_call_id: None,
                },
            ],
            temperature: None,
            top_p: None,
            max_tokens: None,
            stream: None,
            stop: None,
            n: None,
            presence_penalty: None,
            frequency_penalty: None,
            user: None,
            tools: None,
            tool_choice: None,
        };

        let normalized = to_normalized(req).unwrap();
        assert_eq!(normalized.messages.len(), 3);
        assert_eq!(normalized.messages[2].role, Role::Tool);
        assert_eq!(normalized.messages[2].name, Some("get_weather".to_string()));
    }

    #[tokio::test]
    async fn test_chat_completions_endpoint() {
        let provider = Arc::new(MockProvider);
        let req = OpenAIChatRequest {
            model: "gpt-4".to_string(),
            messages: vec![OpenAIMessage {
                role: "user".to_string(),
                content: Some("Hello!".to_string()),
                name: None,
                tool_calls: None,
                tool_call_id: None,
            }],
            temperature: None,
            top_p: None,
            max_tokens: None,
            stream: None,
            stop: None,
            n: None,
            presence_penalty: None,
            frequency_penalty: None,
            user: None,
            tools: None,
            tool_choice: None,
        };

        let response = chat_completions(State(provider), Json(req)).await;
        assert!(response.is_ok());
    }

    #[test]
    fn test_all_finish_reasons() {
        // Test all finish reason mappings
        let finish_reasons = vec![
            (FinishReason::Stop, "stop"),
            (FinishReason::Length, "length"),
            (FinishReason::ToolCalls, "tool_calls"),
            (FinishReason::ContentFilter, "content_filter"),
            (FinishReason::Error, "error"),
        ];

        for (reason, expected) in finish_reasons {
            let resp = NormalizedResponse {
                id: "test".to_string(),
                model: "gpt-4".to_string(),
                choices: vec![Choice {
                    index: 0,
                    message: Message {
                        role: Role::Assistant,
                        content: MessageContent::Text("test".to_string()),
                        name: None,
                        tool_calls: vec![],
                        tool_call_id: None,
                    },
                    finish_reason: Some(reason),
                }],
                usage: Usage {
                    prompt_tokens: 10,
                    completion_tokens: 5,
                    total_tokens: 15,
                },
                created: 1234567890,
                metadata: std::collections::HashMap::new(),
            };

            let openai = from_normalized(resp);
            assert_eq!(openai.choices[0].finish_reason, Some(expected.to_string()));
        }
    }

    #[test]
    fn test_multiple_choices() {
        let resp = NormalizedResponse {
            id: "test".to_string(),
            model: "gpt-4".to_string(),
            choices: vec![
                Choice {
                    index: 0,
                    message: Message {
                        role: Role::Assistant,
                        content: MessageContent::Text("First choice".to_string()),
                        name: None,
                        tool_calls: vec![],
                        tool_call_id: None,
                    },
                    finish_reason: Some(FinishReason::Stop),
                },
                Choice {
                    index: 1,
                    message: Message {
                        role: Role::Assistant,
                        content: MessageContent::Text("Second choice".to_string()),
                        name: None,
                        tool_calls: vec![],
                        tool_call_id: None,
                    },
                    finish_reason: Some(FinishReason::Stop),
                },
            ],
            usage: Usage {
                prompt_tokens: 10,
                completion_tokens: 10,
                total_tokens: 20,
            },
            created: 1234567890,
            metadata: std::collections::HashMap::new(),
        };

        let openai = from_normalized(resp);
        assert_eq!(openai.choices.len(), 2);
        assert_eq!(openai.choices[0].index, 0);
        assert_eq!(openai.choices[1].index, 1);
        assert_eq!(
            openai.choices[0].message.content,
            Some("First choice".to_string())
        );
        assert_eq!(
            openai.choices[1].message.content,
            Some("Second choice".to_string())
        );
    }

    #[test]
    fn test_multimodal_parts_content() {
        use lunaroute_core::normalized::ContentPart;

        let resp = NormalizedResponse {
            id: "test".to_string(),
            model: "gpt-4-vision".to_string(),
            choices: vec![Choice {
                index: 0,
                message: Message {
                    role: Role::Assistant,
                    content: MessageContent::Parts(vec![ContentPart::Text {
                        text: "I see an image".to_string(),
                    }]),
                    name: None,
                    tool_calls: vec![],
                    tool_call_id: None,
                },
                finish_reason: Some(FinishReason::Stop),
            }],
            usage: Usage {
                prompt_tokens: 10,
                completion_tokens: 5,
                total_tokens: 15,
            },
            created: 1234567890,
            metadata: std::collections::HashMap::new(),
        };

        let openai = from_normalized(resp);
        // Extracts text from multimodal Parts
        assert_eq!(
            openai.choices[0].message.content,
            Some("I see an image".to_string())
        );
    }

    #[test]
    fn test_message_with_all_optional_fields() {
        let req = OpenAIChatRequest {
            model: "gpt-4".to_string(),
            messages: vec![OpenAIMessage {
                role: "user".to_string(),
                content: Some("Hello".to_string()),
                name: Some("Alice".to_string()),
                tool_calls: None,
                tool_call_id: None,
            }],
            temperature: Some(0.8),
            top_p: Some(0.9),
            max_tokens: Some(500),
            stream: Some(true),
            stop: Some(vec!["END".to_string()]),
            n: Some(3),
            presence_penalty: Some(0.5),
            frequency_penalty: Some(0.3),
            user: Some("user_123".to_string()),
            tools: None,
            tool_choice: None,
        };

        let normalized = to_normalized(req).unwrap();
        assert_eq!(normalized.temperature, Some(0.8));
        assert_eq!(normalized.top_p, Some(0.9));
        assert_eq!(normalized.max_tokens, Some(500));
        assert!(normalized.stream);
        assert_eq!(normalized.stop_sequences, vec!["END".to_string()]);
        assert_eq!(normalized.messages[0].name, Some("Alice".to_string()));
    }

    #[test]
    fn test_empty_messages_array() {
        let req = OpenAIChatRequest {
            model: "gpt-4".to_string(),
            messages: vec![],
            temperature: None,
            top_p: None,
            max_tokens: None,
            stream: None,
            stop: None,
            n: None,
            presence_penalty: None,
            frequency_penalty: None,
            user: None,
            tools: None,
            tool_choice: None,
        };

        // Validation should reject empty messages array
        let result = to_normalized(req);
        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("messages array cannot be empty")
        );
    }

    #[test]
    fn test_openai_router_creation() {
        let provider = Arc::new(MockProvider);
        let router = router(provider);
        // Just verify it creates without panicking
        // The router is properly configured with /v1/chat/completions endpoint
        drop(router);
    }

    // Tool schema validation tests
    #[test]
    fn test_tool_schema_invalid_not_object() {
        let req = OpenAIChatRequest {
            model: "gpt-4".to_string(),
            messages: vec![OpenAIMessage {
                role: "user".to_string(),
                content: Some("test".to_string()),
                name: None,
                tool_calls: None,
                tool_call_id: None,
            }],
            temperature: None,
            top_p: None,
            max_tokens: None,
            stream: None,
            stop: None,
            n: None,
            presence_penalty: None,
            frequency_penalty: None,
            user: None,
            tools: Some(vec![OpenAITool {
                tool_type: "function".to_string(),
                function: OpenAIFunction {
                    name: "test_func".to_string(),
                    description: None,
                    parameters: serde_json::json!("not an object"),
                },
            }]),
            tool_choice: None,
        };

        let result = to_normalized(req);
        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("parameters must be a valid JSON Schema object")
        );
    }

    #[test]
    fn test_tool_schema_missing_type_field() {
        let req = OpenAIChatRequest {
            model: "gpt-4".to_string(),
            messages: vec![OpenAIMessage {
                role: "user".to_string(),
                content: Some("test".to_string()),
                name: None,
                tool_calls: None,
                tool_call_id: None,
            }],
            temperature: None,
            top_p: None,
            max_tokens: None,
            stream: None,
            stop: None,
            n: None,
            presence_penalty: None,
            frequency_penalty: None,
            user: None,
            tools: Some(vec![OpenAITool {
                tool_type: "function".to_string(),
                function: OpenAIFunction {
                    name: "test_func".to_string(),
                    description: None,
                    parameters: serde_json::json!({"properties": {}}),
                },
            }]),
            tool_choice: None,
        };

        let result = to_normalized(req);
        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("schema must have 'type' field")
        );
    }

    #[test]
    fn test_tool_schema_valid_object() {
        let req = OpenAIChatRequest {
            model: "gpt-4".to_string(),
            messages: vec![OpenAIMessage {
                role: "user".to_string(),
                content: Some("test".to_string()),
                name: None,
                tool_calls: None,
                tool_call_id: None,
            }],
            temperature: None,
            top_p: None,
            max_tokens: None,
            stream: None,
            stop: None,
            n: None,
            presence_penalty: None,
            frequency_penalty: None,
            user: None,
            tools: Some(vec![OpenAITool {
                tool_type: "function".to_string(),
                function: OpenAIFunction {
                    name: "test_func".to_string(),
                    description: Some("Test function".to_string()),
                    parameters: serde_json::json!({
                        "type": "object",
                        "properties": {
                            "arg1": {"type": "string"}
                        }
                    }),
                },
            }]),
            tool_choice: None,
        };

        let normalized = to_normalized(req).unwrap();
        assert_eq!(normalized.tools.len(), 1);
        assert_eq!(normalized.tools[0].function.name, "test_func");
        assert_eq!(
            normalized.tools[0].function.description,
            Some("Test function".to_string())
        );
    }

    #[test]
    fn test_tool_schema_empty_object() {
        let req = OpenAIChatRequest {
            model: "gpt-4".to_string(),
            messages: vec![OpenAIMessage {
                role: "user".to_string(),
                content: Some("test".to_string()),
                name: None,
                tool_calls: None,
                tool_call_id: None,
            }],
            temperature: None,
            top_p: None,
            max_tokens: None,
            stream: None,
            stop: None,
            n: None,
            presence_penalty: None,
            frequency_penalty: None,
            user: None,
            tools: Some(vec![OpenAITool {
                tool_type: "function".to_string(),
                function: OpenAIFunction {
                    name: "test_func".to_string(),
                    description: None,
                    parameters: serde_json::json!({"type": "object"}),
                },
            }]),
            tool_choice: None,
        };

        let normalized = to_normalized(req).unwrap();
        assert_eq!(normalized.tools.len(), 1);
    }

    // Tool argument size validation tests
    #[test]
    fn test_tool_args_at_size_limit() {
        // Create arguments string at exactly 1MB
        let large_args = "x".repeat(1_000_000);

        let req = OpenAIChatRequest {
            model: "gpt-4".to_string(),
            messages: vec![
                OpenAIMessage {
                    role: "user".to_string(),
                    content: Some("test".to_string()),
                    name: None,
                    tool_calls: None,
                    tool_call_id: None,
                },
                OpenAIMessage {
                    role: "assistant".to_string(),
                    content: None,
                    name: None,
                    tool_calls: Some(vec![OpenAIToolCall {
                        id: "call_1".to_string(),
                        tool_type: "function".to_string(),
                        function: OpenAIFunctionCall {
                            name: "test_func".to_string(),
                            arguments: large_args,
                        },
                    }]),
                    tool_call_id: None,
                },
            ],
            temperature: None,
            top_p: None,
            max_tokens: None,
            stream: None,
            stop: None,
            n: None,
            presence_penalty: None,
            frequency_penalty: None,
            user: None,
            tools: None,
            tool_choice: None,
        };

        // Should succeed at exactly the limit
        let normalized = to_normalized(req).unwrap();
        assert_eq!(normalized.messages.len(), 2);
    }

    #[test]
    fn test_tool_args_exceeds_size_limit() {
        // Create arguments string exceeding 1MB
        let large_args = "x".repeat(1_000_001);

        let req = OpenAIChatRequest {
            model: "gpt-4".to_string(),
            messages: vec![
                OpenAIMessage {
                    role: "user".to_string(),
                    content: Some("test".to_string()),
                    name: None,
                    tool_calls: None,
                    tool_call_id: None,
                },
                OpenAIMessage {
                    role: "assistant".to_string(),
                    content: None,
                    name: None,
                    tool_calls: Some(vec![OpenAIToolCall {
                        id: "call_1".to_string(),
                        tool_type: "function".to_string(),
                        function: OpenAIFunctionCall {
                            name: "test_func".to_string(),
                            arguments: large_args,
                        },
                    }]),
                    tool_call_id: None,
                },
            ],
            temperature: None,
            top_p: None,
            max_tokens: None,
            stream: None,
            stop: None,
            n: None,
            presence_penalty: None,
            frequency_penalty: None,
            user: None,
            tools: None,
            tool_choice: None,
        };

        let result = to_normalized(req);
        assert!(result.is_err());
        let err_msg = result.unwrap_err().to_string();
        assert!(err_msg.contains("Tool arguments too large"));
        assert!(err_msg.contains("max 1MB"));
    }

    #[test]
    fn test_tool_args_empty_json() {
        let req = OpenAIChatRequest {
            model: "gpt-4".to_string(),
            messages: vec![
                OpenAIMessage {
                    role: "user".to_string(),
                    content: Some("test".to_string()),
                    name: None,
                    tool_calls: None,
                    tool_call_id: None,
                },
                OpenAIMessage {
                    role: "assistant".to_string(),
                    content: None,
                    name: None,
                    tool_calls: Some(vec![OpenAIToolCall {
                        id: "call_1".to_string(),
                        tool_type: "function".to_string(),
                        function: OpenAIFunctionCall {
                            name: "test_func".to_string(),
                            arguments: "{}".to_string(),
                        },
                    }]),
                    tool_call_id: None,
                },
            ],
            temperature: None,
            top_p: None,
            max_tokens: None,
            stream: None,
            stop: None,
            n: None,
            presence_penalty: None,
            frequency_penalty: None,
            user: None,
            tools: None,
            tool_choice: None,
        };

        let normalized = to_normalized(req).unwrap();
        assert_eq!(normalized.messages.len(), 2);
        assert_eq!(normalized.messages[1].tool_calls.len(), 1);
        assert_eq!(
            normalized.messages[1].tool_calls[0].function.arguments,
            "{}"
        );
    }

    // Multimodal content extraction tests
    #[test]
    fn test_multimodal_multiple_text_parts() {
        use lunaroute_core::normalized::ContentPart;

        let resp = NormalizedResponse {
            id: "test".to_string(),
            model: "gpt-4".to_string(),
            choices: vec![Choice {
                index: 0,
                message: Message {
                    role: Role::Assistant,
                    content: MessageContent::Parts(vec![
                        ContentPart::Text {
                            text: "First part".to_string(),
                        },
                        ContentPart::Text {
                            text: "Second part".to_string(),
                        },
                        ContentPart::Text {
                            text: "Third part".to_string(),
                        },
                    ]),
                    name: None,
                    tool_calls: vec![],
                    tool_call_id: None,
                },
                finish_reason: Some(FinishReason::Stop),
            }],
            usage: Usage {
                prompt_tokens: 10,
                completion_tokens: 5,
                total_tokens: 15,
            },
            created: 1234567890,
            metadata: std::collections::HashMap::new(),
        };

        let openai = from_normalized(resp);
        // Multiple text parts should be joined with newlines
        assert_eq!(
            openai.choices[0].message.content,
            Some("First part\nSecond part\nThird part".to_string())
        );
    }

    #[test]
    fn test_multimodal_mixed_text_and_images() {
        use lunaroute_core::normalized::{ContentPart, ImageSource};

        let resp = NormalizedResponse {
            id: "test".to_string(),
            model: "gpt-4-vision".to_string(),
            choices: vec![Choice {
                index: 0,
                message: Message {
                    role: Role::Assistant,
                    content: MessageContent::Parts(vec![
                        ContentPart::Text {
                            text: "I see".to_string(),
                        },
                        ContentPart::Image {
                            source: ImageSource::Url {
                                url: "https://example.com/image.jpg".to_string(),
                            },
                        },
                        ContentPart::Text {
                            text: "a cat".to_string(),
                        },
                    ]),
                    name: None,
                    tool_calls: vec![],
                    tool_call_id: None,
                },
                finish_reason: Some(FinishReason::Stop),
            }],
            usage: Usage {
                prompt_tokens: 10,
                completion_tokens: 5,
                total_tokens: 15,
            },
            created: 1234567890,
            metadata: std::collections::HashMap::new(),
        };

        let openai = from_normalized(resp);
        // Image parts should be filtered out, only text extracted
        assert_eq!(
            openai.choices[0].message.content,
            Some("I see\na cat".to_string())
        );
    }

    #[test]
    fn test_multimodal_empty_parts() {
        let resp = NormalizedResponse {
            id: "test".to_string(),
            model: "gpt-4".to_string(),
            choices: vec![Choice {
                index: 0,
                message: Message {
                    role: Role::Assistant,
                    content: MessageContent::Parts(vec![]),
                    name: None,
                    tool_calls: vec![],
                    tool_call_id: None,
                },
                finish_reason: Some(FinishReason::Stop),
            }],
            usage: Usage {
                prompt_tokens: 10,
                completion_tokens: 5,
                total_tokens: 15,
            },
            created: 1234567890,
            metadata: std::collections::HashMap::new(),
        };

        let openai = from_normalized(resp);
        // Empty parts should result in None content
        assert_eq!(openai.choices[0].message.content, None);
    }

    #[test]
    fn test_multimodal_only_images() {
        use lunaroute_core::normalized::{ContentPart, ImageSource};

        let resp = NormalizedResponse {
            id: "test".to_string(),
            model: "gpt-4-vision".to_string(),
            choices: vec![Choice {
                index: 0,
                message: Message {
                    role: Role::Assistant,
                    content: MessageContent::Parts(vec![
                        ContentPart::Image {
                            source: ImageSource::Url {
                                url: "https://example.com/image1.jpg".to_string(),
                            },
                        },
                        ContentPart::Image {
                            source: ImageSource::Base64 {
                                media_type: "image/jpeg".to_string(),
                                data: "base64data".to_string(),
                            },
                        },
                    ]),
                    name: None,
                    tool_calls: vec![],
                    tool_call_id: None,
                },
                finish_reason: Some(FinishReason::Stop),
            }],
            usage: Usage {
                prompt_tokens: 10,
                completion_tokens: 5,
                total_tokens: 15,
            },
            created: 1234567890,
            metadata: std::collections::HashMap::new(),
        };

        let openai = from_normalized(resp);
        // Only images should result in None content
        assert_eq!(openai.choices[0].message.content, None);
    }

    // Round-trip conversion tests
    #[test]
    fn test_roundtrip_basic_request() {
        let original_req = OpenAIChatRequest {
            model: "gpt-4".to_string(),
            messages: vec![
                OpenAIMessage {
                    role: "system".to_string(),
                    content: Some("You are helpful".to_string()),
                    name: None,
                    tool_calls: None,
                    tool_call_id: None,
                },
                OpenAIMessage {
                    role: "user".to_string(),
                    content: Some("Hello world".to_string()),
                    name: Some("user1".to_string()),
                    tool_calls: None,
                    tool_call_id: None,
                },
            ],
            temperature: Some(0.8),
            top_p: Some(0.9),
            max_tokens: Some(150),
            stream: Some(false),
            stop: Some(vec!["STOP".to_string()]),
            n: None,
            presence_penalty: Some(0.5),
            frequency_penalty: Some(-0.5),
            user: None,
            tools: None,
            tool_choice: None,
        };

        let normalized = to_normalized(original_req.clone()).unwrap();

        // Verify key fields are preserved in normalized format
        assert_eq!(normalized.model, "gpt-4");
        assert_eq!(normalized.messages.len(), 2);
        assert_eq!(normalized.temperature, Some(0.8));
        assert_eq!(normalized.max_tokens, Some(150));
        assert_eq!(normalized.stop_sequences, vec!["STOP".to_string()]);
    }

    #[test]
    fn test_roundtrip_request_with_tools() {
        let original_req = OpenAIChatRequest {
            model: "gpt-4".to_string(),
            messages: vec![OpenAIMessage {
                role: "user".to_string(),
                content: Some("What's the weather?".to_string()),
                name: None,
                tool_calls: None,
                tool_call_id: None,
            }],
            temperature: None,
            top_p: None,
            max_tokens: None,
            stream: None,
            stop: None,
            n: None,
            presence_penalty: None,
            frequency_penalty: None,
            user: None,
            tools: Some(vec![OpenAITool {
                tool_type: "function".to_string(),
                function: OpenAIFunction {
                    name: "get_weather".to_string(),
                    description: Some("Get weather info".to_string()),
                    parameters: serde_json::json!({
                        "type": "object",
                        "properties": {
                            "location": {"type": "string"}
                        }
                    }),
                },
            }]),
            tool_choice: Some(OpenAIToolChoice::String("auto".to_string())),
        };

        let normalized = to_normalized(original_req.clone()).unwrap();

        // Verify tools are preserved
        assert_eq!(normalized.tools.len(), 1);
        assert_eq!(normalized.tools[0].function.name, "get_weather");
        assert_eq!(
            normalized.tools[0].function.description,
            Some("Get weather info".to_string())
        );
        assert_eq!(normalized.tool_choice, Some(ToolChoice::Auto));
    }

    #[test]
    fn test_roundtrip_response() {
        let normalized_resp = NormalizedResponse {
            id: "resp-123".to_string(),
            model: "gpt-4".to_string(),
            choices: vec![Choice {
                index: 0,
                message: Message {
                    role: Role::Assistant,
                    content: MessageContent::Text("Hello back!".to_string()),
                    name: None,
                    tool_calls: vec![],
                    tool_call_id: None,
                },
                finish_reason: Some(FinishReason::Stop),
            }],
            usage: Usage {
                prompt_tokens: 20,
                completion_tokens: 10,
                total_tokens: 30,
            },
            created: 1234567890,
            metadata: std::collections::HashMap::new(),
        };

        let openai_resp = from_normalized(normalized_resp.clone());

        // Verify response fields are preserved (ID is used as-is)
        assert_eq!(openai_resp.id, "resp-123");
        assert_eq!(openai_resp.model, "gpt-4");
        assert_eq!(
            openai_resp.choices[0].message.content,
            Some("Hello back!".to_string())
        );
        assert_eq!(openai_resp.usage.total_tokens, 30);
        assert_eq!(
            openai_resp.choices[0].finish_reason,
            Some("stop".to_string())
        );
    }

    #[test]
    fn test_roundtrip_message_with_tool_calls() {
        let original_req = OpenAIChatRequest {
            model: "gpt-4".to_string(),
            messages: vec![
                OpenAIMessage {
                    role: "user".to_string(),
                    content: Some("Get weather".to_string()),
                    name: None,
                    tool_calls: None,
                    tool_call_id: None,
                },
                OpenAIMessage {
                    role: "assistant".to_string(),
                    content: None,
                    name: None,
                    tool_calls: Some(vec![OpenAIToolCall {
                        id: "call_123".to_string(),
                        tool_type: "function".to_string(),
                        function: OpenAIFunctionCall {
                            name: "get_weather".to_string(),
                            arguments: r#"{"location":"NYC"}"#.to_string(),
                        },
                    }]),
                    tool_call_id: None,
                },
                OpenAIMessage {
                    role: "tool".to_string(),
                    content: Some("72°F".to_string()),
                    name: Some("get_weather".to_string()),
                    tool_calls: None,
                    tool_call_id: Some("call_123".to_string()),
                },
            ],
            temperature: None,
            top_p: None,
            max_tokens: None,
            stream: None,
            stop: None,
            n: None,
            presence_penalty: None,
            frequency_penalty: None,
            user: None,
            tools: None,
            tool_choice: None,
        };

        let normalized = to_normalized(original_req.clone()).unwrap();

        // Verify tool calls are preserved
        assert_eq!(normalized.messages.len(), 3);
        assert_eq!(normalized.messages[1].tool_calls.len(), 1);
        assert_eq!(normalized.messages[1].tool_calls[0].id, "call_123");
        assert_eq!(
            normalized.messages[1].tool_calls[0].function.name,
            "get_weather"
        );
        assert_eq!(normalized.messages[2].role, Role::Tool);
        assert_eq!(
            normalized.messages[2].tool_call_id,
            Some("call_123".to_string())
        );
    }

    // Error path tests
    #[test]
    fn test_error_invalid_temperature_range() {
        let req = OpenAIChatRequest {
            model: "gpt-4".to_string(),
            messages: vec![OpenAIMessage {
                role: "user".to_string(),
                content: Some("test".to_string()),
                name: None,
                tool_calls: None,
                tool_call_id: None,
            }],
            temperature: Some(2.5), // Invalid: > 2.0
            top_p: None,
            max_tokens: None,
            stream: None,
            stop: None,
            n: None,
            presence_penalty: None,
            frequency_penalty: None,
            user: None,
            tools: None,
            tool_choice: None,
        };

        let result = to_normalized(req);
        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("temperature must be between 0.0 and 2.0")
        );
    }

    #[test]
    fn test_error_message_content_too_large() {
        // Create content larger than 1MB
        let large_content = "x".repeat(1_000_001);

        let req = OpenAIChatRequest {
            model: "gpt-4".to_string(),
            messages: vec![OpenAIMessage {
                role: "user".to_string(),
                content: Some(large_content),
                name: None,
                tool_calls: None,
                tool_call_id: None,
            }],
            temperature: None,
            top_p: None,
            max_tokens: None,
            stream: None,
            stop: None,
            n: None,
            presence_penalty: None,
            frequency_penalty: None,
            user: None,
            tools: None,
            tool_choice: None,
        };

        let result = to_normalized(req);
        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("Message content too large")
        );
    }

    #[test]
    fn test_error_empty_model_name() {
        let req = OpenAIChatRequest {
            model: "".to_string(), // Invalid: empty
            messages: vec![OpenAIMessage {
                role: "user".to_string(),
                content: Some("test".to_string()),
                name: None,
                tool_calls: None,
                tool_call_id: None,
            }],
            temperature: None,
            top_p: None,
            max_tokens: None,
            stream: None,
            stop: None,
            n: None,
            presence_penalty: None,
            frequency_penalty: None,
            user: None,
            tools: None,
            tool_choice: None,
        };

        let result = to_normalized(req);
        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("model field cannot be empty")
        );
    }

    #[test]
    fn test_error_invalid_max_tokens() {
        let req = OpenAIChatRequest {
            model: "gpt-4".to_string(),
            messages: vec![OpenAIMessage {
                role: "user".to_string(),
                content: Some("test".to_string()),
                name: None,
                tool_calls: None,
                tool_call_id: None,
            }],
            temperature: None,
            top_p: None,
            max_tokens: Some(200000), // Invalid: > 100000
            stream: None,
            stop: None,
            n: None,
            presence_penalty: None,
            frequency_penalty: None,
            user: None,
            tools: None,
            tool_choice: None,
        };

        let result = to_normalized(req);
        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("max_tokens must be <= 100000")
        );
    }

    // Edge case tests
    #[test]
    fn test_edge_empty_tools_array() {
        let req = OpenAIChatRequest {
            model: "gpt-4".to_string(),
            messages: vec![OpenAIMessage {
                role: "user".to_string(),
                content: Some("test".to_string()),
                name: None,
                tool_calls: None,
                tool_call_id: None,
            }],
            temperature: None,
            top_p: None,
            max_tokens: None,
            stream: None,
            stop: None,
            n: None,
            presence_penalty: None,
            frequency_penalty: None,
            user: None,
            tools: Some(vec![]), // Empty tools array
            tool_choice: None,
        };

        let normalized = to_normalized(req).unwrap();
        assert_eq!(normalized.tools.len(), 0);
    }

    #[test]
    fn test_edge_message_only_tool_calls_no_content() {
        let req = OpenAIChatRequest {
            model: "gpt-4".to_string(),
            messages: vec![
                OpenAIMessage {
                    role: "user".to_string(),
                    content: Some("test".to_string()),
                    name: None,
                    tool_calls: None,
                    tool_call_id: None,
                },
                OpenAIMessage {
                    role: "assistant".to_string(),
                    content: None, // No content
                    name: None,
                    tool_calls: Some(vec![OpenAIToolCall {
                        id: "call_1".to_string(),
                        tool_type: "function".to_string(),
                        function: OpenAIFunctionCall {
                            name: "test_func".to_string(),
                            arguments: "{}".to_string(),
                        },
                    }]),
                    tool_call_id: None,
                },
            ],
            temperature: None,
            top_p: None,
            max_tokens: None,
            stream: None,
            stop: None,
            n: None,
            presence_penalty: None,
            frequency_penalty: None,
            user: None,
            tools: None,
            tool_choice: None,
        };

        let normalized = to_normalized(req).unwrap();
        assert_eq!(normalized.messages.len(), 2);
        // Content should be empty string when None
        if let MessageContent::Text(text) = &normalized.messages[1].content {
            assert_eq!(text, "");
        } else {
            panic!("Expected Text content");
        }
        assert_eq!(normalized.messages[1].tool_calls.len(), 1);
    }

    #[test]
    fn test_edge_unicode_in_content_and_names() {
        let req = OpenAIChatRequest {
            model: "gpt-4".to_string(),
            messages: vec![OpenAIMessage {
                role: "user".to_string(),
                content: Some("Hello 世界 🌍 مرحبا".to_string()), // Unicode content
                name: Some("用户_1".to_string()),                 // Unicode name
                tool_calls: None,
                tool_call_id: None,
            }],
            temperature: None,
            top_p: None,
            max_tokens: None,
            stream: None,
            stop: None,
            n: None,
            presence_penalty: None,
            frequency_penalty: None,
            user: None,
            tools: None,
            tool_choice: None,
        };

        let normalized = to_normalized(req).unwrap();
        if let MessageContent::Text(text) = &normalized.messages[0].content {
            assert!(text.contains("世界"));
            assert!(text.contains("🌍"));
            assert!(text.contains("مرحبا"));
        } else {
            panic!("Expected Text content");
        }
        assert_eq!(normalized.messages[0].name, Some("用户_1".to_string()));
    }

    #[test]
    fn test_edge_multiple_tool_calls_in_message() {
        let req = OpenAIChatRequest {
            model: "gpt-4".to_string(),
            messages: vec![
                OpenAIMessage {
                    role: "user".to_string(),
                    content: Some("test".to_string()),
                    name: None,
                    tool_calls: None,
                    tool_call_id: None,
                },
                OpenAIMessage {
                    role: "assistant".to_string(),
                    content: None,
                    name: None,
                    tool_calls: Some(vec![
                        OpenAIToolCall {
                            id: "call_1".to_string(),
                            tool_type: "function".to_string(),
                            function: OpenAIFunctionCall {
                                name: "func1".to_string(),
                                arguments: r#"{"arg":"value1"}"#.to_string(),
                            },
                        },
                        OpenAIToolCall {
                            id: "call_2".to_string(),
                            tool_type: "function".to_string(),
                            function: OpenAIFunctionCall {
                                name: "func2".to_string(),
                                arguments: r#"{"arg":"value2"}"#.to_string(),
                            },
                        },
                        OpenAIToolCall {
                            id: "call_3".to_string(),
                            tool_type: "function".to_string(),
                            function: OpenAIFunctionCall {
                                name: "func3".to_string(),
                                arguments: r#"{"arg":"value3"}"#.to_string(),
                            },
                        },
                    ]),
                    tool_call_id: None,
                },
            ],
            temperature: None,
            top_p: None,
            max_tokens: None,
            stream: None,
            stop: None,
            n: None,
            presence_penalty: None,
            frequency_penalty: None,
            user: None,
            tools: None,
            tool_choice: None,
        };

        let normalized = to_normalized(req).unwrap();
        assert_eq!(normalized.messages.len(), 2);
        assert_eq!(normalized.messages[1].tool_calls.len(), 3);
        assert_eq!(normalized.messages[1].tool_calls[0].function.name, "func1");
        assert_eq!(normalized.messages[1].tool_calls[1].function.name, "func2");
        assert_eq!(normalized.messages[1].tool_calls[2].function.name, "func3");
    }

    // Tool failure detection tests
    #[test]
    fn test_detect_tool_error_with_error_keyword() {
        assert!(detect_tool_error("Error: File not found"));
        assert!(detect_tool_error("error occurred while processing"));
        assert!(detect_tool_error("Failed to connect to database"));
        assert!(detect_tool_error("Operation failed: timeout"));
        assert!(detect_tool_error("Failure: network unreachable"));
        assert!(detect_tool_error("Exception: null pointer"));
        assert!(detect_tool_error("exception occurred in handler"));
        assert!(detect_tool_error("Traceback (most recent call last):"));
        assert!(detect_tool_error("Stack trace:\n  at line 42"));
        assert!(detect_tool_error("Cannot open file"));
        assert!(detect_tool_error("Could not parse JSON"));
        assert!(detect_tool_error("Unable to authenticate"));
        assert!(detect_tool_error("Permission denied"));
        assert!(detect_tool_error("File not found"));
        assert!(detect_tool_error("Invalid input format"));
        assert!(detect_tool_error("Syntax error at line 10"));
        assert!(detect_tool_error("Runtime error: division by zero"));
    }

    #[test]
    fn test_detect_tool_error_case_insensitive() {
        assert!(detect_tool_error("ERROR: Something went wrong"));
        assert!(detect_tool_error("FAILED TO PROCESS"));
        assert!(detect_tool_error("Exception Occurred"));
        assert!(detect_tool_error("TRACEBACK"));
    }

    #[test]
    fn test_detect_tool_error_no_error() {
        assert!(!detect_tool_error("Success: operation completed"));
        assert!(!detect_tool_error("Result: 42"));
        assert!(!detect_tool_error("Data retrieved successfully"));
        assert!(!detect_tool_error("All systems operational"));
        assert!(!detect_tool_error("The error handling was improved")); // "error" in context, not an error message
    }

    #[test]
    fn test_tool_result_extraction_with_success() {
        let req = OpenAIChatRequest {
            model: "gpt-4".to_string(),
            messages: vec![
                OpenAIMessage {
                    role: "user".to_string(),
                    content: Some("What's the weather?".to_string()),
                    name: None,
                    tool_calls: None,
                    tool_call_id: None,
                },
                OpenAIMessage {
                    role: "assistant".to_string(),
                    content: None,
                    name: None,
                    tool_calls: Some(vec![OpenAIToolCall {
                        id: "call_123".to_string(),
                        tool_type: "function".to_string(),
                        function: OpenAIFunctionCall {
                            name: "get_weather".to_string(),
                            arguments: r#"{"location":"NYC"}"#.to_string(),
                        },
                    }]),
                    tool_call_id: None,
                },
                OpenAIMessage {
                    role: "tool".to_string(),
                    content: Some("Temperature: 72°F, Sunny".to_string()),
                    name: Some("get_weather".to_string()),
                    tool_calls: None,
                    tool_call_id: Some("call_123".to_string()),
                },
            ],
            temperature: None,
            top_p: None,
            max_tokens: None,
            stream: None,
            stop: None,
            n: None,
            presence_penalty: None,
            frequency_penalty: None,
            user: None,
            tools: None,
            tool_choice: None,
        };

        let normalized = to_normalized(req).unwrap();
        assert_eq!(normalized.tool_results.len(), 1);
        assert_eq!(normalized.tool_results[0].tool_call_id, "call_123");
        assert_eq!(
            normalized.tool_results[0].content,
            "Temperature: 72°F, Sunny"
        );
        assert!(!normalized.tool_results[0].is_error); // Should not detect error
    }

    #[test]
    fn test_tool_result_extraction_with_error() {
        let req = OpenAIChatRequest {
            model: "gpt-4".to_string(),
            messages: vec![
                OpenAIMessage {
                    role: "user".to_string(),
                    content: Some("Read file".to_string()),
                    name: None,
                    tool_calls: None,
                    tool_call_id: None,
                },
                OpenAIMessage {
                    role: "assistant".to_string(),
                    content: None,
                    name: None,
                    tool_calls: Some(vec![OpenAIToolCall {
                        id: "call_456".to_string(),
                        tool_type: "function".to_string(),
                        function: OpenAIFunctionCall {
                            name: "read_file".to_string(),
                            arguments: r#"{"path":"/tmp/data.txt"}"#.to_string(),
                        },
                    }]),
                    tool_call_id: None,
                },
                OpenAIMessage {
                    role: "tool".to_string(),
                    content: Some("Error: File not found at /tmp/data.txt".to_string()),
                    name: Some("read_file".to_string()),
                    tool_calls: None,
                    tool_call_id: Some("call_456".to_string()),
                },
            ],
            temperature: None,
            top_p: None,
            max_tokens: None,
            stream: None,
            stop: None,
            n: None,
            presence_penalty: None,
            frequency_penalty: None,
            user: None,
            tools: None,
            tool_choice: None,
        };

        let normalized = to_normalized(req).unwrap();
        assert_eq!(normalized.tool_results.len(), 1);
        assert_eq!(normalized.tool_results[0].tool_call_id, "call_456");
        assert!(normalized.tool_results[0].is_error); // Should detect error from "Error:" keyword
        assert!(
            normalized.tool_results[0]
                .content
                .contains("File not found")
        );
    }

    #[test]
    fn test_tool_result_extraction_multiple_results() {
        let req = OpenAIChatRequest {
            model: "gpt-4".to_string(),
            messages: vec![
                OpenAIMessage {
                    role: "user".to_string(),
                    content: Some("test".to_string()),
                    name: None,
                    tool_calls: None,
                    tool_call_id: None,
                },
                OpenAIMessage {
                    role: "assistant".to_string(),
                    content: None,
                    name: None,
                    tool_calls: Some(vec![
                        OpenAIToolCall {
                            id: "call_1".to_string(),
                            tool_type: "function".to_string(),
                            function: OpenAIFunctionCall {
                                name: "tool_a".to_string(),
                                arguments: "{}".to_string(),
                            },
                        },
                        OpenAIToolCall {
                            id: "call_2".to_string(),
                            tool_type: "function".to_string(),
                            function: OpenAIFunctionCall {
                                name: "tool_b".to_string(),
                                arguments: "{}".to_string(),
                            },
                        },
                    ]),
                    tool_call_id: None,
                },
                OpenAIMessage {
                    role: "tool".to_string(),
                    content: Some("Success".to_string()),
                    name: Some("tool_a".to_string()),
                    tool_calls: None,
                    tool_call_id: Some("call_1".to_string()),
                },
                OpenAIMessage {
                    role: "tool".to_string(),
                    content: Some("Failed to execute".to_string()),
                    name: Some("tool_b".to_string()),
                    tool_calls: None,
                    tool_call_id: Some("call_2".to_string()),
                },
            ],
            temperature: None,
            top_p: None,
            max_tokens: None,
            stream: None,
            stop: None,
            n: None,
            presence_penalty: None,
            frequency_penalty: None,
            user: None,
            tools: None,
            tool_choice: None,
        };

        let normalized = to_normalized(req).unwrap();
        assert_eq!(normalized.tool_results.len(), 2);

        // First result should not be an error
        let result_1 = normalized
            .tool_results
            .iter()
            .find(|r| r.tool_call_id == "call_1")
            .unwrap();
        assert!(!result_1.is_error);

        // Second result should be detected as error
        let result_2 = normalized
            .tool_results
            .iter()
            .find(|r| r.tool_call_id == "call_2")
            .unwrap();
        assert!(result_2.is_error);
    }
}
